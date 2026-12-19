"""
Whole-record (2020-2023, perfect forecast) comparison on
J = Excess/Excess_passive + R * Age_Load/Age_passive:

  rule (native)     the tuned forecast valve in its own kernel (switches inside the hour)
  rule (hourly)     the same rule applied hourly on the orifice kernel (= PPO with zero correction)
  orifice           best constant opening
  ppo:<ckpt>        deterministic PPO policy (correction on the hourly rule)

python evaluate_sf.py --R 0 --ckpts 'results/ppo_sf_R0_u*.pt' [--out results/eval_R0.json]
python evaluate_sf.py --R 0 --split train --ckpts 'results/ppo_sf_R0_train_u*.pt'
    held-out test: controllers tuned/trained on 2020-2022; every run covers the whole
    record under its own control, J is reported for 2020-2022 (selection) and for 2023
    (test; normalized by the passive cell in 2023)
python evaluate_sf.py --R 0 --split ho2020 --ckpts 'results/ppo_sf_R0_ho2020_u*.pt'
    the same with 2020 held out (tuned/trained on 2021-2023, tested on 2020)
"""
import argparse
import glob
import json
import os
import sys
from functools import partial
from multiprocessing import Pool

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from common import run_full, SPLIT_DEFS, VALIDATION_WINDOWS, three_way_marks, dev_window_and_internal_mark, rel, combine_J   # noqa: E402
from sf_env import StFrancisEnv                  # noqa: E402

RES = os.path.join(HERE, "results")
T0, T1 = 43831.0, 45291.0

# rollout()'s record=True row layout. Columns 0-8 predate this constant and are untouched
# (make_paper.py:67-68 already indexes them positionally); columns 9-12 are the 3 Dec 2026
# extension adding the four OUT_NAMES storage compartments rollout() previously never recorded
# (only "pond", column 6). Units are read from the engine's own resource-type definitions, not
# assumed: OpenHydroQual/resources/{Pond_Plugin,Sewer_system,unsaturated_soil}.json each list
# "Storage" as "m^3;..." (first/default unit) for Pond, Aggregate_storage_layer, Soil and Catch
# basin; Pond_Plugin.json/Sewer_system.json list "flow" as "m^3/day;..." for wier, controlled_
# orifice and Sewer_pipe respectively -- matching probe.py's own "m3/d" flow labeling.
RECORD_COLUMNS = ["t", "opening", "u_rule", "outflow", "weir", "valve", "pond", "dExcess", "dAge",
                  "eng", "native", "cb", "agg"]
RECORD_UNITS = {"t": "day (OHQ calendar)", "opening": "dimensionless (0-1 fraction of u_max)",
                 "u_rule": "dimensionless (same units as opening)", "outflow": "m^3/day",
                 "weir": "m^3/day", "valve": "m^3/day", "pond": "m^3",
                 "dExcess": "m^3 (per-step increment; integrand is _pos(flow-50) over flow in m^3/day)",
                 "dAge": "g (per-step increment; AgeTracker_laplace_1 concentration is declared "
                         "g/m^3 in rl.ohq, so advective_masstransfer=concentration*flow integrates to grams, "
                         "not volume -- this is a mass/age-export proxy, not a storage term)",
                 "eng": "m^3", "native": "m^3", "cb": "m^3", "agg": "m^3"}


def _resolve_features(features):
    """None means "sf_env's own default (all of FEATURES, in dict order)" -- the exact
    resolution StFrancisEnv.__init__ itself performs (`list(features) if features is not None
    else list(FEATURES)`). Codex's 18 November 13:50 review: the prior version of
    check_feature_order() treated a requested None as an empty list instead of this resolved
    default, and treated a saved-but-None features value identically to "no metadata at all" --
    conflating "explicitly recorded as the default" with "unverifiable." Both sides of the
    comparison must resolve through this same function."""
    from sf_env import FEATURES
    return list(features) if features is not None else list(FEATURES)


def _validate_features_field(ckpt, env_kwargs):
    """Codex's 23 November direct-supervision review: schema validation previously only checked
    that `env_kwargs` was present and `env` matched -- it did not inspect the shape of
    `env_kwargs["features"]` itself. A malformed sidecar (hand-edited, written by a future buggy
    producer, or corrupted) could carry a `features` value that passes those two checks but is
    not actually a valid ordered feature list -- e.g. a single string (which Python would
    happily iterate character-by-character, silently "matching" nothing sensible), a nested
    list, numbers, duplicate entries, or a name that was never a real pool entry (a typo, or a
    stale name from a since-renamed/removed FEATURES key). Each of those must raise a clear,
    specific error here rather than surface later as a confusing dimension mismatch or, worse,
    succeed with a garbage order. Does nothing (returns None) for `features=None` -- that's a
    valid, meaningful value (see _resolve_features()), not malformed."""
    from sf_env import FEATURES
    if not isinstance(env_kwargs, dict):
        raise ValueError(f"checkpoint {ckpt!r} sidecar's env_kwargs is {env_kwargs!r}, not a "
                          f"mapping -- refusing to trust its feature metadata.")
    feats = env_kwargs.get("features")
    if feats is None:
        return
    if not isinstance(feats, list):
        raise ValueError(f"checkpoint {ckpt!r} sidecar's features={feats!r} is not a list -- "
                          f"refusing to trust its feature metadata.")
    if not all(isinstance(f, str) for f in feats):
        raise ValueError(f"checkpoint {ckpt!r} sidecar's features={feats!r} contains a "
                          f"non-string member -- refusing to trust its feature metadata.")
    if len(set(feats)) != len(feats):
        raise ValueError(f"checkpoint {ckpt!r} sidecar's features={feats!r} contains a "
                          f"duplicate entry -- a real selection would never pick the same "
                          f"feature twice.")
    unknown = [f for f in feats if f not in FEATURES]
    if unknown:
        raise ValueError(f"checkpoint {ckpt!r} sidecar's features={feats!r} names {unknown!r}, "
                          f"not in sf_env.FEATURES' known pool {list(FEATURES)!r} -- a typo, or "
                          f"a stale name from a since-renamed/removed pool entry.")


def _load_checked_sidecar(ckpt):
    """Reads "<ckpt>.meta.json" if it exists and validates its schema/env before anything else
    trusts its contents (Codex's 19 November 01:47 review: "validate sidecar env/schema";
    strengthened per the 23 November direct-supervision review -- see
    _validate_features_field() above for the features-specific checks added this cycle).
    Returns None if there's no sidecar at all (ambiguous legacy checkpoint -- callers must treat
    that as unverified, not as a pass). Raises ValueError if a sidecar DOES exist but was
    clearly written for a different env, or has a malformed features field -- a schema
    violation worse than "unverified," since it means this checkpoint path's metadata cannot be
    trusted at all, not just that it's silent about features."""
    meta_path = str(ckpt) + ".meta.json"
    if not os.path.exists(meta_path):
        return None
    meta = json.load(open(meta_path))
    if not isinstance(meta, dict) or "env_kwargs" not in meta:
        raise ValueError(f"checkpoint {ckpt!r} has a sidecar {meta_path!r} that doesn't match "
                          f"the expected {{env, env_kwargs}} schema -- refusing to trust it.")
    if meta.get("env") != "stfrancis":
        raise ValueError(f"checkpoint {ckpt!r} sidecar records env={meta.get('env')!r}, not "
                          f"'stfrancis' -- refusing to trust its feature metadata for this "
                          f"stfrancis evaluation (wrong checkpoint, or a path collision).")
    _validate_features_field(ckpt, meta["env_kwargs"])
    return meta


def check_feature_order(ckpt, features):
    """A dimension check (above, in rollout()) cannot tell a permutation from a match: the
    same feature set in a different order produces the same observation width but silently
    misaligns every input slot against the weights the checkpoint actually learned. train_ppo's
    save_checkpoint() writes a "<ckpt>.meta.json" sidecar recording the exact ordered
    env_kwargs (features included) the checkpoint was saved under; this checks it.

    Returns True (order confirmed to match), raises ValueError (order or set actually differs,
    or the sidecar itself is untrustworthy -- see _load_checked_sidecar()), or returns False
    (no sidecar FILE at all, OR a sidecar that recorded features=None literally). False is not
    a pass -- callers must not treat it as "order confirmed," only as "order unverified."

    Codex's 19 November 01:47 review corrected the prior revision here: a SAVED features=None
    is no longer resolved against sf_env's CURRENT default. train_ppo.save_checkpoint() now
    resolves None to a concrete list at save time (see train_ppo.train()), so any sidecar still
    recording a literal None predates that fix -- there is no way to know, from the sidecar
    alone, whether the default in effect when it was written matches the default in effect now,
    so it is treated the same as "no sidecar," not silently trusted. The REQUESTED side is still
    safely resolved through _resolve_features() -- that's the caller's own present-tense intent,
    not a historical fact about some earlier default."""
    meta = _load_checked_sidecar(ckpt)
    if meta is None:
        return False
    saved_raw = (meta.get("env_kwargs") or {}).get("features")
    if saved_raw is None:
        return False
    saved = list(saved_raw)
    requested = _resolve_features(features)
    if saved == requested:
        return True
    if sorted(saved) == sorted(requested):
        raise ValueError(
            f"checkpoint {ckpt!r} was trained with features in order {saved!r} but "
            f"features={requested!r} was requested -- same set, different order. Loading would "
            f"silently misalign every observation slot without raising this.")
    raise ValueError(
        f"checkpoint {ckpt!r} was trained with features={saved!r} but features={requested!r} "
        f"was requested -- different feature set, not just a different order.")


def _checkpoint_features(ckpt, fallback):
    """The feature set to evaluate ONE checkpoint with. Fixes the "aggregate evaluation" gap
    Codex's 18 November 13:50 review named: run_eval() iterates over a whole glob of
    checkpoints and used to apply one single `features` value to every one of them, which
    cannot be correct if different checkpoints in that glob were trained with genuinely
    different feature sets.

    `fallback=None` ("auto mode", the documented default): resolve each checkpoint's own
    features from its own sidecar when one exists and actually records a concrete list;
    otherwise fall back to None (deferred to check_feature_order()'s own unverified handling).

    `fallback=<explicit list>`: the caller has a specific, known-correct feature set in mind.
    Codex's 19 November 01:47 review: silently preferring the sidecar's value over an explicit
    caller request hides a real mismatch instead of surfacing it. If the checkpoint's own
    sidecar disagrees with an explicit fallback, this now RAISES rather than silently
    overriding -- the caller must either fix the mismatch or pass features=None to defer to the
    checkpoint's own recorded metadata."""
    meta = _load_checked_sidecar(ckpt)
    saved = (meta.get("env_kwargs") or {}).get("features") if meta is not None else None
    if saved is None:
        return fallback
    saved = list(saved)
    if fallback is not None and list(fallback) != saved:
        raise ValueError(
            f"checkpoint {ckpt!r} was recorded with features={saved!r} but the caller explicitly "
            f"requested features={fallback!r} for this evaluation -- refusing to silently prefer "
            f"one over the other. Pass features=None to auto-resolve from this checkpoint's own "
            f"metadata, or pass the matching list explicitly.")
    return saved


def rollout(R, ckpt=None, record=False, split="full", features=None, dev_only=False, variant="half"):
    """dev_only=True: never simulate into the test window at all, not just avoid using it.
    Starts/stops at the split's own boundary so the test calendar range is never passed to the
    kernel. Requires a split with an actual test window (not "full").

    Revision-4 fix (item 1/2): three-way splits need TWO marks on every path, including this
    one -- the prior version only ever recorded a single `mark`, so main()'s
    split_three_windows() would KeyError on a "ppo"-kind result (which always routes through
    here). Now records one entry per mark actually requested, keyed by mark time, in
    out["marks"] -- for three-way splits in full mode, and ALSO for dev_only mode (where the
    one internal train/validation mark is recorded within the dev-only span, so train and
    validation can be told apart from a single run instead of pooling them -- item 3's fix)."""
    torch.set_num_threads(1)
    sfx = SPLIT_DEFS[split]["sfx"]
    three_way = VALIDATION_WINDOWS.get(sfx) is not None
    test = SPLIT_DEFS[split]["test"]
    if dev_only:
        if test is None:
            raise ValueError('dev_only=True requires a split with a test window, not "full"')
        if three_way:
            start, end, internal_mark = dev_window_and_internal_mark(split)
            want_marks = [internal_mark]
        else:
            mark = SPLIT_DEFS[split]["mark"]
            start, end = (mark, T1) if test == "before" else (T0, mark)
            want_marks = []
        env = StFrancisEnv(R=R, episode_days=end - start, split=split, features=features, variant=variant)
        obs, _ = env.reset(options={"start": start})
    else:
        want_marks = list(three_way_marks(split)) if three_way else (
            [SPLIT_DEFS[split]["mark"]] if SPLIT_DEFS[split]["mark"] is not None else [])
        env = StFrancisEnv(R=R, episode_days=T1 - T0, split=split, features=features, variant=variant)
        obs, _ = env.reset(options={"start": T0})
    model = None
    feature_order_verified = None
    if ckpt:
        from train_ppo import ActorCritic
        state = torch.load(ckpt, map_location="cpu")
        ckpt_dim = state["actor.0.weight"].shape[1]
        if ckpt_dim != env.observation_space.shape[0]:
            raise ValueError(
                f"checkpoint {ckpt!r} was trained with {ckpt_dim} observation features but "
                f"split={split!r} features={features!r} produces {env.observation_space.shape[0]} "
                f"-- pass the matching --features this checkpoint was selected/trained with")
        feature_order_verified = check_feature_order(ckpt, features)
        model = ActorCritic(env.observation_space.shape[0], 1, 64)
        model.load_state_dict(state)
    rec, done = [], False
    marks_hit = {}
    while not done:
        a = np.zeros(1, np.float32) if model is None else model.act(obs[None], deterministic=True)[0]
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        for m in want_marks:
            if abs(info["t"] - m) < 1e-6:
                marks_hit[m] = env.k.integral[env.obj].copy()
        if record:
            o = env.k.outputs()
            # Columns 0-8 are exactly the pre-existing layout (make_paper.py:67-68 indexes into
            # them positionally: t=0, opening=1, u_rule=2, outflow=3, weir=4, valve=5, pond=6,
            # dExcess=7, dAge=8) -- untouched, so no existing consumer breaks. Codex's 2 Dec
            # ~23:39 EST / 3 Dec 05:39 EST review: this branch only ever captured one of
            # common.OUT_NAMES's five storage compartments (pond), so a terminal/trajectory
            # check against this record could never have ruled out retention in the other four.
            # Columns 9-12 add the remaining four (RECORD_STORAGE_COLUMNS below names them) so a
            # full-trajectory check is possible without guessing a layout from this comment alone.
            rec.append([info["t"], info["opening"], info["u_rule"], o[env.ix["outflow"]], o[env.ix["weir"]],
                        o[env.ix["valve"]], o[env.ix["pond"]], info["dExcess"], info["dAge"],
                        o[env.ix["eng"]], o[env.ix["native"]], o[env.ix["cb"]], o[env.ix["agg"]]])
    I = env.k.integral[env.obj]
    out = {"Excess": float(I[0]), "Age_Load": float(I[1]), "failed": bool(term)}
    if ckpt:
        # True: sidecar confirmed this exact order. False: no sidecar -- a checkpoint saved
        # before this guard existed, order not verified, not assumed correct either.
        out["feature_order_verified"] = feature_order_verified
    if dev_only and not three_way:
        return (out, np.array(rec)) if record else out   # no marks at all: nothing test-derivable
    out["marks"] = {m: {"Excess": float(v[0]), "Age_Load": float(v[1])} for m, v in marks_hit.items()}
    if not dev_only and not three_way and want_marks:
        out["mark"] = out["marks"].get(want_marks[0])   # back-compat alias for two-way callers
    return (out, np.array(rec)) if record else out


def _job(job, dev_only=False, variant="half"):
    """dev_only=True. Two DIFFERENT strengths of guarantee depending on controller kind --
    stated precisely here, and the exact scope must be repeated wherever this is cited (per the
    revision-4 review: "do not assert never simulates test in report when baseline spin-up
    does so").

    - kind == "ppo" (routes through rollout()): STRICT guarantee in both directions via
      snapshot-based reset -- the test calendar range is never passed to run_to() at all,
      verified directly by test_dev_only_suppression.py's SentinelKernel.
    - kind in (rule_native, orifice, passive) (routes through run_full()): test == "after"
      gets the strict guarantee (run_full()'s t1 bound stops the loop before the test range).
      test == "before" gets a WEAKER guarantee ONLY: run_full() always spins up from the
      model's own k.t_start regardless of t0 (this path has no snapshot infrastructure), so
      the solver DOES pass through the test calendar range as fixed-initialization spin-up --
      not objective exposure (counting starts at t0, so no test-window VALUE is ever derived
      or exposed), but genuinely not "never simulated" either. Both facts must be stated
      together, not just the weaker one dropped.

    Three-way marks (revision-4 fix, item 2): uses the corrected three_way_marks()/
    dev_window_and_internal_mark() helpers, not SPLIT_DEFS[split]["window"] directly -- that
    was the actual bug (train_3way's window has T_START as its lower edge, which can never be
    a reached mark).

    `job` is normally a 4-tuple (R, kind, arg, split); an optional 5th element (features) may
    follow it (focused-next-step fix: a "ppo" kind checkpoint trained on a reduced feature set
    must be evaluated with that same set, not silently defaulted to all 16) -- kept optional,
    not required, so every existing 4-tuple call site (stepwise.py's score_run/reference,
    run_eval()'s non-ppo reference rows) keeps working unchanged."""
    R, kind, arg, split, *rest = job
    features = rest[0] if rest else None
    mark = SPLIT_DEFS[split]["mark"]
    test = SPLIT_DEFS[split]["test"]
    three_way = VALIDATION_WINDOWS.get(SPLIT_DEFS[split]["sfx"]) is not None
    internal_mark = None
    if dev_only and test is not None:
        if three_way:
            t0, t1, internal_mark = dev_window_and_internal_mark(split)
        else:
            t0, t1 = (mark, T1) if test == "before" else (T0, mark)
    else:
        t0, t1 = None, None   # run_full()'s own defaults: the whole record
    t_mark = None if (dev_only or three_way) else mark
    t_marks = None
    if three_way:
        t_marks = [internal_mark] if dev_only else list(three_way_marks(split))
    if kind == "rule_native":
        r = run_full("rule", arg, t0=t0, t1=t1, t_mark=t_mark, t_marks=t_marks, variant=variant)
    elif kind == "orifice":
        r = run_full("rl", policy=lambda t, o: arg, dt=1 / 24, t0=t0, t1=t1, t_mark=t_mark, t_marks=t_marks,
                     variant=variant)
    elif kind == "passive":
        r = run_full("passive", t0=t0, t1=t1, t_mark=t_mark, t_marks=t_marks, variant=variant)
    else:
        return rollout(R, arg, split=split, features=features, dev_only=dev_only, variant=variant)
    out = {"Excess": r["Excess"], "Age_Load": r["Age_Load"], "failed": not r["ok"]}
    if t_marks:
        out["marks"] = {m: {k: r["marks"][m][k] for k in ("Excess", "Age_Load")} for m in t_marks}
    elif not dev_only and t_mark is not None:
        out["mark"] = {k: r["mark"][k] for k in ("Excess", "Age_Load")}
    return out


def split_three_windows(r, pas_or_ref, split):
    """Carves {train, validation, test} out of a two-mark run (Gate C item 3). r/pas_or_ref are
    _job() outputs with a "marks" dict keyed by the two three_way_marks(split) boundaries.
    Window roles: "before mark0" / "between marks" / "after mark1" map onto
    {test, train, validation} if test=="before" (ho2020_3way), or
    {train, validation, test} if test=="after" (train_3way) -- in both cases train sits
    adjacent to validation and test sits on the opposite side, per common.py's SPLIT_DEFS.

    Supervisor focused-next-step fix (2026-11-05 12:02): this used to read
    SPLIT_DEFS[split]["window"] directly, which is the *training-only* sub-window, not the pair
    of marks actually recorded in r["marks"] by _job()/rollout() (those come from
    three_way_marks(split) -- the same tuple only by coincidence for ho2020_3way, not for
    train_3way, whose window's lower edge T_START is never a recorded mark at all). Reading the
    wrong pair here raised KeyError:43831.0 (T_START) for every train_3way final-mode
    evaluation -- caught by the supervisor reproducing it directly against production marks."""
    m0, m1 = three_way_marks(split)
    seg = lambda d: {  # noqa: E731
        "lo": d["marks"][m0],
        "mid": {k: d["marks"][m1][k] - d["marks"][m0][k] for k in ("Excess", "Age_Load")},
        "hi": {k: d[k] - d["marks"][m1][k] for k in ("Excess", "Age_Load")},
    }
    before = SPLIT_DEFS[split]["test"] == "before"
    role = {"test": "lo", "train": "mid", "validation": "hi"} if before \
        else {"train": "lo", "validation": "mid", "test": "hi"}
    s = seg(r)
    return {name: s[slot] for name, slot in role.items()}


def select_best_checkpoint(table, sel_window):
    """The checkpoint-selection decision: among non-failed PPO checkpoints, pick the one with
    the best `sel_window` J. Extracted from main() so it can be tested directly against the
    real production decision, not a reimplementation of it. Returns None if no non-failed PPO
    checkpoint exists."""
    ppo = [t for t in table if t["policy"].startswith("ppo:") and not t["failed"]]
    return min(ppo, key=lambda t: t[sel_window]["J"]) if ppo else None


def run_eval(R, ckpts_glob, split, mode, workers=10, out="", features=None, variant="half"):
    """The real CLI dispatch (Gate C revision-4 item 4), extracted from main() so tests can call
    it directly against FakeKernel fixtures rather than re-deriving a copy of its branching.

    mode="dev" (exploring/comparing many candidate checkpoints): every job -- including the
    reference "rule (hourly)" row and every ppo:<ckpt> row -- runs with dev_only=True, so the
    sealed test window is never simulated (strict guarantee; see test_dev_only_suppression.py)
    and never appears as a table column. Train/validation role-splitting reuses
    stepwise._dev_roles()/_with_J() directly rather than a second implementation of that split.

    mode="final" (reporting the one already-selected, frozen checkpoint): --ckpts must resolve
    to EXACTLY one file -- this is what "frozen" means operationally, a glob that could still
    match a different checkpoint tomorrow is not a frozen selection. Only this mode runs with
    dev_only=False and computes/prints/serializes the test window.

    `features` (focused-next-step fix): the observation feature set the checkpoint(s) being
    evaluated were actually selected/trained with -- mandatory reselection (Gate C item 3) means
    a frozen checkpoint will generally NOT use all 16 default features, and evaluating it with
    the wrong set either silently mismatches (caught by rollout()'s own dimension check, which
    raises before any simulation happens) or, worse, would silently succeed with garbage if
    dimensions happened to coincide. Acts as a FALLBACK only, per checkpoint, not a uniform
    override (Codex's 18 November 13:50 review named this gap: an aggregate call over a glob of
    several checkpoints was applying one single `features` value to every row, which cannot be
    correct if those checkpoints were trained with genuinely different feature sets). Each
    `ppo:<ckpt>` row now resolves its OWN features from that checkpoint's own `<ckpt>.meta.json`
    sidecar (written by train_ppo.save_checkpoint()) when one exists; `features` here is used
    only for the "rule (hourly)" reference row (which has no checkpoint of its own) and for any
    checkpoint that predates the sidecar guard entirely, where the caller must still supply the
    correct list, read from that run's own manifest/summary.json, as part of evaluation
    provenance.
    """
    if mode not in ("dev", "final"):
        raise ValueError(f'mode must be "dev" or "final", got {mode!r}')
    if variant not in ("half", "quarter"):
        raise ValueError(f"variant must be 'half' or 'quarter', got {variant!r}")
    res = RES if variant == "half" else os.path.join(HERE, "results_quarter")
    sfx = SPLIT_DEFS[split]["sfx"]
    tag = f"R{R:g}{sfx}"
    rule = json.load(open(os.path.join(res, f"rule_{tag}.json")))["params"]
    orif = json.load(open(os.path.join(res, f"orifice_{tag}.json")))["opening"]
    jobs = [("passive", (R, "passive", None, split)),
            ("rule (native)", (R, "rule_native", rule, split)),
            ("rule (hourly)", (R, "ppo", None, split, features)),
            (f"orifice {orif:.5f}", (R, "orifice", orif, split))]
    ckpt_files = sorted(glob.glob(ckpts_glob)) if ckpts_glob else []
    if mode == "final" and len(ckpt_files) != 1:
        raise ValueError(f'--mode final requires --ckpts to resolve to exactly one frozen '
                          f'checkpoint file, got {len(ckpt_files)}: {ckpt_files}')
    for c in ckpt_files:
        jobs.append((f"ppo:{os.path.basename(c)}", (R, "ppo", c, split, _checkpoint_features(c, features))))
    dev_only = mode == "dev" and SPLIT_DEFS[split]["test"] is not None
    job_fn = partial(_job, dev_only=dev_only, variant=variant)
    with Pool(workers) as pool:
        rs = pool.map(job_fn, [j for _, j in jobs])
    pas = rs[0]
    three_way = VALIDATION_WINDOWS.get(sfx) is not None
    if dev_only:
        from stepwise import _dev_roles, _with_J
        windows_for = lambda r: _with_J(_dev_roles(r, pas, split), R)  # noqa: E731
        window_names = ["train", "validation"] if three_way else ["train"]
    elif three_way:
        # Gate C item 3: real validation window, not pooled with train -- window_fn below
        # returns the {train, validation, test} dict directly from the two-mark split.
        windows_for = lambda r: split_three_windows(r, pas, split)  # noqa: E731
        window_names = (["validation", "train", "test"] if SPLIT_DEFS[split]["test"] == "before"
                         else ["train", "validation", "test"])
    elif SPLIT_DEFS[split]["test"] == "after":      # test year after the mark (2023)
        after = {k: (lambda r, k=k: r[k] - r["mark"][k]) for k in ("Excess", "Age_Load")}
        windows_for = lambda r: {"train": r["mark"], "test": {k: f(r) for k, f in after.items()}}  # noqa: E731
        window_names = ["train", "test"]
    elif SPLIT_DEFS[split]["test"] == "before":   # test year before the mark (2020)
        after = {k: (lambda r, k=k: r[k] - r["mark"][k]) for k in ("Excess", "Age_Load")}
        windows_for = lambda r: {"train": {k: f(r) for k, f in after.items()}, "test": r["mark"]}  # noqa: E731
        window_names = ["train", "test"]
    else:
        windows_for = lambda r: {"full": r}  # noqa: E731
        window_names = ["full"]
    table = []
    for (name, _), r in zip(jobs, rs):
        row = {"policy": name, "failed": r["failed"]}
        if "feature_order_verified" in r:
            # Codex's 19 November 01:47 review: this status was computed inside rollout() but
            # dropped when run_eval() assembled its own table/JSON rows -- visible only to a
            # caller inspecting rollout() directly, never in the actual output this function
            # returns or serializes. Carry it through so a reader of the final JSON can see,
            # per checkpoint, whether its feature order was confirmed (True) or unverified
            # (False) -- not just infer it worked because no exception happened to be raised.
            row["feature_order_verified"] = r["feature_order_verified"]
        line = f"{name:30s}"
        if dev_only:
            rv, pv = windows_for(r), None
        else:
            rv, pv = windows_for(r), windows_for(pas)
        for w in window_names:
            if dev_only:
                row[w] = rv[w]
                line += f"  {w}: J {rv[w]['J']:.5f} (Ex {rv[w]['Excess_rel']:.4f}, Age {rv[w]['Age_rel']:.4f})"
            else:
                v, p = rv[w], pv[w]
                ex, ag = rel(v["Excess"], p["Excess"]), rel(v["Age_Load"], p["Age_Load"])
                J = combine_J(ex, ag, R)
                row[w] = {"J": J, "Excess_rel": ex, "Age_rel": ag, "Excess": v["Excess"], "Age_Load": v["Age_Load"]}
                line += f"  {w}: J {J:.5f} (Ex {ex:.4f}, Age {ag:.4f})"
        table.append(row)
        print(line + ("  FAILED" if r["failed"] else ""), flush=True)
    if dev_only:
        assert all("test" not in row for row in table), "dev mode must never report a test-window value"
    # Gate C item 3 (the review's actual complaint): checkpoint selection must use validation
    # when it exists, not fall back to train/full. Only "full" (no held-out year at all) has no
    # validation-equivalent to select on.
    sel = "validation" if three_way else ("train" if sfx else "full")
    rule_row = table[1]
    b = select_best_checkpoint(table, sel)
    if b is not None:
        msg = f"selected PPO (best {sel} J): {b['policy']}"
        for w in window_names:
            msg += f"  | {w}: J {b[w]['J']:.5f} vs rule {rule_row[w]['J']:.5f} ({(b[w]['J'] / rule_row[w]['J'] - 1) * 100:+.1f}%)"
        print(msg)
    if out:
        json.dump(table, open(out, "w"), indent=1)
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=float, required=True)
    ap.add_argument("--ckpts", default="")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--split", choices=sorted(SPLIT_DEFS), default="full")
    ap.add_argument("--out", default="")
    ap.add_argument("--mode", choices=["dev", "final"], default="dev", help=(
        'dev (default): evaluate every candidate checkpoint on train/validation only, never '
        'the sealed test window. final: --ckpts must resolve to exactly one already-selected, '
        'frozen checkpoint; evaluates it including the test window.'))
    ap.add_argument("--features", default="", help=(
        'comma-separated feature names the checkpoint(s) were actually selected/trained with '
        '(read from that run\'s own manifest/summary.json) -- default "" means all 16. A '
        'mismatch between this and the checkpoint\'s real input dimension is rejected before '
        'any simulation runs, not after.'))
    ap.add_argument("--variant", choices=["half", "quarter"], default="half",
                    help="footprint variant (build_models.py --variant); quarter reads/writes "
                         "results_quarter/, never results/")
    a = ap.parse_args()
    features = a.features.split(",") if a.features else None
    run_eval(a.R, a.ckpts, a.split, a.mode, workers=a.workers, out=a.out, features=features, variant=a.variant)


if __name__ == "__main__":
    main()
