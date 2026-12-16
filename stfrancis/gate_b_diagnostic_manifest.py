"""
Gate B five-compartment / baseline-identity diagnostic -- runnable script, NOT executed by
importing it or by pytest collection. Implements the two bounded runs proposed in
`GATE_B_FIVE_COMPARTMENT_AND_BASELINE_IDENTITY_DIAGNOSTIC_PROPOSAL_2026-12-03.md` (Dropbox,
"OHQ RL paper"). Per Codex's 3 Dec 2026 11:38 EST review: replaces that proposal's
pseudocode/ellipsis with an entry-point-guarded, importable implementation and adds synthetic
tests (`tests/stfrancis/test_gate_b_diagnostic_manifest.py`) that exercise every helper here
against `FakeKernel`/monkeypatched rollout, so this file's own logic is tested without a real
kernel or run. Running `python3 gate_b_diagnostic_manifest.py` with no flags does nothing but
print usage.

Per Codex's 3 Dec 2026 17:44 EST follow-up review of this same script (five further
corrections, all applied here, none merely acknowledged):
1. The output directory is now reserved atomically and is unique per invocation, not merely
   per calendar day (`_reserve_output_dir`); a prior day-only name with `exist_ok=True` would
   have let a second same-day invocation silently write into the first one's files.
2. Both runs now fail closed on a reported solver failure (`ok=False`/`failed=True`) or a
   non-finite physical value, rather than silently scoring or summarizing an invalid run.
3. Manifests now capture the actual kernel(s), forcing series, and model-source identity by
   hashing the real files at run time, plus the archived comparison J's own source file and
   its hash (not a rounded literal baked into this script).
4. Run 2 now binds an explicit [start, end) validation window from `VALIDATION_WINDOWS`
   (cross-checked against `three_way_marks`'s own boundary), checks the recorded rows are
   monotonically non-decreasing in time, and reports the terminal sample time and whether it
   actually reached the window's own end.
5. `--confirm-real-run`'s help text no longer claims that passing the flag IS the separate run
   authorization; it is a technical guard only -- the authorization itself must come from the
   user/reviewer beforehand, as in every other run in this project.

Per Codex's 3 Dec 2026 23:41 EST independent-test follow-up (three further corrections, all
applied here):
6. `_write_new_json`/`_write_new_npy` used to check existence then open -- a TOCTOU race window
   between two concurrent invocations. Both now use exclusive-creation file handles (`"x"`/
   `"xb"`, i.e. `O_EXCL`) so the existence check and the create are a single atomic syscall, the
   same guarantee `_reserve_output_dir` already gives directories. New collision tests call
   each write helper twice into the same path.
7. `ok`/`failed` used to default to "success" (`res.get("ok", True)` /`out.get("failed")`
   defaulting `False`) when the key was simply absent, rather than treating an unlabeled run as
   unverified. Both now require the key to be explicitly present and raise if it is missing.
   Run 2 additionally now validates the validation-leg record's shape and timing, not just its
   finiteness/monotonicity: it rejects a record whose column count doesn't match
   `record_columns`, whose row spacing is irregular relative to its own observed step, whose row
   count disagrees with that step over the bound window, or that does not reach the window's own
   end within ~2 of that observed step -- each of these previously would have been summarized as
   an ordinary (if incomplete) result instead of being rejected.
8. Manifests omitted the passive kernel's own hash, the checkpoint's sidecar/config file, the
   engine's resource-type definition files that back `RECORD_UNITS`' physical units, and the
   git commit/dirty status of both repositories -- all now captured. The checkpoint sidecar is
   treated as a legitimate nullable field (mirroring `evaluate_sf._load_checked_sidecar`'s own
   "no sidecar at all" = unverified-but-not-an-error convention for a pre-sidecar checkpoint);
   the kernel/forcing/model-source/resource files are instead REQUIRED runtime inputs and now
   raise if missing rather than silently recording `null` for an input that is actually absent.
   On any failure in either run, a `<run>_FAILED.json` diagnostic record (never overwriting an
   existing one) is now written into `out_dir` with the stage reached, the exception, and
   whatever context had already been gathered, before the exception is re-raised -- so a failed
   attempt still leaves a forensic artifact instead of crashing with nothing on disk.

Run 1 (native-rule param-identity check): recomputes native-rule validation Excess/Age_Load
under two explicit rule parameter vectors (canonical vs seed1) via `common.run_full("rule",
params=<explicit dict>, ...)`, diffed against the archived validation J read fresh from its own
source file each time.

Run 2 (five-compartment storage trace): `evaluate_sf.rollout(..., record=True)` for the
selected checkpoint, summarized over the validation leg only (min/max/mean/terminal per
compartment), per `evaluate_sf.RECORD_COLUMNS`.

SCOPE CORRECTION (Codex 11:38 EST review): the original proposal's "rule (hourly)" reference
leg claimed independence from which rule-parameter file is canonical. That claim is false --
`StFrancisEnv.__init__` (`sf_env.py`) loads `rule_{tag}.json`'s params implicitly by filename
tag, so `rollout()`'s zero-residual baseline is tied to whichever file that tag resolves to
(the canonical file), not a parameter vector this script can independently control without a
further `sf_env.py` change (not made here). Run 1 below is therefore native-only (via
`run_full()`, which DOES take an explicit `params` dict) and does not attempt an "hourly
canonical vs seed1" comparison.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
RL_REPO = os.path.dirname(HERE)
ENGINE_REPO = os.path.join(os.path.dirname(RL_REPO), "OpenHydroQual")
ENGINE_RESOURCES = {
    name: os.path.join(ENGINE_REPO, "resources", f"{name}.json")
    for name in ("Pond_Plugin", "Sewer_system", "unsaturated_soil")
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_if_present(path):
    """For genuinely optional/nullable inputs only (Codex 23:41 EST item 8): a missing path is
    a legitimate, documented state here, not a silently-dropped required input."""
    return sha256(path) if path and os.path.exists(path) else None


def _require_hash(path, label):
    """For required runtime inputs this script resolves on its own (kernels, forcing series,
    model source, engine resource definitions): absence here means the diagnostic cannot bind
    what it actually ran against, so it must fail closed rather than record `null` as if the
    identity were simply not applicable."""
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"required input {label!r} not found at {path!r} -- refusing to "
                                 f"record a missing required identity as a null/optional field")
    return sha256(path)


def _git_provenance(repo_dir, label):
    """Best-effort commit/dirty-status snapshot (Codex 23:41 EST item 8: 'dirty source'
    identities). Environment metadata, not a correctness-critical input to either run, so a
    failure here degrades to a recorded note rather than aborting the diagnostic."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True, stderr=subprocess.STDOUT).strip()
        status_lines = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_dir, text=True, stderr=subprocess.STDOUT).strip().splitlines()
    except Exception as e:
        return {"repo": label, "path": repo_dir, "commit": None, "dirty_files": None,
                "note": f"git provenance unavailable: {e}"}
    dirty = []
    for line in status_lines:
        rel_path = line[3:].strip().strip('"')
        full_path = os.path.join(repo_dir, rel_path)
        if os.path.isdir(full_path):
            # git status --porcelain reports an untracked directory as one line (it does not
            # recurse into it); there is no single file to hash here, so record that plainly
            # rather than crashing on open()ing a directory as if it were a file.
            dirty.append({"path": rel_path, "sha256": None, "note": "untracked directory, not hashed as a single file"})
        else:
            dirty.append({"path": rel_path, "sha256": _hash_if_present(full_path)})
    return {"repo": label, "path": repo_dir, "commit": commit, "dirty_file_count": len(dirty),
            "dirty_files": dirty}


def _provenance_block():
    return {
        "rl_repo": _git_provenance(RL_REPO, "OpenHydroQual-RL"),
        "engine_repo": _git_provenance(ENGINE_REPO, "OpenHydroQual"),
    }


def _engine_resources_sha256(resources=None):
    """The engine resource-type definition files that back `evaluate_sf.RECORD_UNITS`'s
    physical units (Pond_Plugin/Sewer_system/unsaturated_soil) -- required, not optional: if
    these can't be found, the physical units this diagnostic reports are unverified."""
    resources = resources or ENGINE_RESOURCES
    return {name: _require_hash(path, f"engine resource definition {name!r}")
            for name, path in resources.items()}


RULE_PARAM_FILES = {"canonical": "rule_R1_ho2020_3way.json", "seed1": "rule_R1_ho2020_3way_seed1.json"}


def load_rule_params(label, res_dir=RES):
    """label: 'canonical' or 'seed1'. Returns (params_dict, path, sha256)."""
    path = os.path.join(res_dir, RULE_PARAM_FILES[label])
    params = json.load(open(path))["params"]
    return params, path, sha256(path)


def load_archived_native_rule_validation_J(pilot_eval_path):
    """Reads the archived 'rule (native)' validation J fresh from its own source file every
    call (full precision, not a rounded literal baked into this script) and returns
    (J, path, sha256) so the manifest can bind exactly which archived file the comparison used."""
    rows = json.load(open(pilot_eval_path))
    row = next(r for r in rows if r.get("policy") == "rule (native)")
    return row["validation"]["J"], pilot_eval_path, sha256(pilot_eval_path)


def validation_window(split="ho2020_3way"):
    from common import VALIDATION_WINDOWS, SPLIT_DEFS
    return VALIDATION_WINDOWS[SPLIT_DEFS[split]["sfx"]]


def split_sfx(split="ho2020_3way"):
    from common import SPLIT_DEFS
    return SPLIT_DEFS[split]["sfx"]


def _require_ok_and_finite(res, label, t0, t1):
    """Fail closed (Codex 17:44 EST review item 2, tightened by the 23:41 EST review item 7):
    a MISSING completion status is now itself a failure (previously `res.get("ok", True)`
    silently treated an unlabeled run as successful), as is a reported `ok=False` or a
    non-finite physical value."""
    if "ok" not in res:
        raise RuntimeError(f"{label} run over [{t0}, {t1}) returned no explicit completion "
                            f"status ('ok' key missing) -- refusing to assume success")
    if not res["ok"]:
        raise RuntimeError(f"{label} run over [{t0}, {t1}) did not complete (ok=False) -- "
                            f"refusing to score or normalize against a failed solve")
    for key in ("Excess", "Age_Load"):
        if key not in res:
            raise RuntimeError(f"{label} run over [{t0}, {t1}) is missing required field {key!r}")
        v = res[key]
        if not math.isfinite(v):
            raise RuntimeError(f"{label} run over [{t0}, {t1}) produced non-finite {key}={v!r}")


def fresh_validation_passive_reference(run_full_fn, val_start, val_end):
    """Fresh validation-leg passive Excess/Age_Load from run_full("passive", ...) over the
    validation window specifically -- never reused from a cached number from a different
    cycle's run (the manifest proposal's own explicit requirement), and NOT
    `passive_ho2020_3way.json` (that file is the training-window 2021-2022 passive reference,
    `common.SPLIT_DEFS["ho2020_3way"]["window"]` = (T_2021, T_SPLIT), not the validation window
    and not the full 2020-2023 record -- corrected per Codex's 11:38 EST review; the prior
    manifest draft mislabeled it "full-record")."""
    res = run_full_fn("passive", t0=val_start, t1=val_end)
    _require_ok_and_finite(res, "passive", val_start, val_end)
    return {"Excess": res["Excess"], "Age_Load": res["Age_Load"], "window": [val_start, val_end]}


def _write_failure_record(out_dir, run_label, stage, exc, context):
    """Codex 23:41 EST review item 8: retain a diagnostic record of a failed attempt instead of
    crashing with nothing on disk. Never overwrites a prior failure record; tries numbered
    siblings instead, same no-overwrite discipline as the real outputs."""
    record = {
        "run": run_label, "stage": stage, "error_type": type(exc).__name__,
        "error_message": str(exc), "context": context,
        "timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
    }
    os.makedirs(out_dir, exist_ok=True)
    n = 1
    while True:
        suffix = "" if n == 1 else f"_{n}"
        path = os.path.join(out_dir, f"{run_label}_FAILED{suffix}.json")
        try:
            with open(path, "x") as f:
                json.dump(record, f, indent=1)
            return path
        except FileExistsError:
            n += 1


def run1_native_param_identity(run_full_fn, rel_fn, combine_j_fn, out_dir, res_dir=RES,
                                kernel_so=None, passive_kernel_so=None, forcing_npz=None,
                                pilot_eval_path=None, R=1.0):
    """Run 1. `run_full_fn`/`rel_fn`/`combine_j_fn` are injected (not imported at module scope)
    so synthetic tests can pass FakeKernel-backed/stub implementations without a real kernel."""
    if kernel_so is None:
        kernel_so = os.path.join(HERE, "kernels", "rule", "build", "libSF_rule.so")
    if passive_kernel_so is None:
        passive_kernel_so = os.path.join(HERE, "kernels", "passive", "build", "libSF_passive.so")
    if forcing_npz is None:
        forcing_npz = os.path.join(HERE, "forecast_series.npz")
    if pilot_eval_path is None:
        pilot_eval_path = os.path.join(res_dir, "pilot_eval_R1_ho2020_3way_dev_2026-12-02.json")

    context = {"stage": "setup"}
    try:
        archived_J, archived_J_path, archived_J_sha256 = load_archived_native_rule_validation_J(pilot_eval_path)
        context["archived_J"] = archived_J

        val_start, val_end = validation_window()
        context["validation_window"] = [val_start, val_end]

        context["stage"] = "passive reference"
        passive = fresh_validation_passive_reference(run_full_fn, val_start, val_end)
        context["passive_reference"] = passive

        results = {}
        for label in ("canonical", "seed1"):
            context["stage"] = f"rule run ({label})"
            params, path, digest = load_rule_params(label, res_dir)
            res = run_full_fn("rule", params=params, t0=val_start, t1=val_end)
            _require_ok_and_finite(res, f"rule:{label}", val_start, val_end)
            excess_rel = rel_fn(res["Excess"], passive["Excess"])
            age_rel = rel_fn(res["Age_Load"], passive["Age_Load"])
            J = combine_j_fn(excess_rel, age_rel, R)
            results[label] = {"params_path": path, "params_sha256": digest, "Excess": res["Excess"],
                               "Age_Load": res["Age_Load"], "J": J}
            context["results"] = results

        context["stage"] = "provenance/hashing"
        manifest = {
            "question": "does the canonical-vs-seed1 J gap (versus the archived native-rule "
                         "validation J) trace to which rule param vector was evaluated",
            "validation_window": [val_start, val_end],
            "passive_reference": passive,
            "results": results,
            "archived_J": archived_J,
            "archived_J_source": {"path": archived_J_path, "sha256": archived_J_sha256},
            "delta_vs_archived": {label: results[label]["J"] - archived_J for label in results},
            "out_of_scope": ["rule_R1_ho2020_3way_seed{2,3,4}.json", "2020 test window",
                              "checkpoint selection (frozen at seed1_u0060, unaffected by this run)"],
            "kernel_sha256": {"rule": _require_hash(kernel_so, "rule kernel"),
                               "passive": _require_hash(passive_kernel_so, "passive kernel")},
            "forcing_sha256": _require_hash(forcing_npz, "forcing series"),
            "engine_resources_sha256": _engine_resources_sha256(),
            "provenance": _provenance_block(),
        }
    except Exception as exc:
        _write_failure_record(out_dir, "run1_native_param_identity", context["stage"], exc, context)
        raise
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "run1_native_param_identity.json")
    _write_new_json(out_path, manifest)
    return manifest, out_path


def run2_five_compartment_trace(rollout_fn, record_columns, three_way_marks_fn, out_dir, ckpt,
                                 split="ho2020_3way", validation_window_fn=None, sfx_fn=None,
                                 rl_kernel_so=None, forcing_npz=None, model_source=None,
                                 implicit_rule_params=None, implicit_passive_reward_norm=None,
                                 implicit_snapshots=None, record_units=None,
                                 features=("pond", "rain_3_12h", "agg", "ihat", "rain_past_24h",
                                           "rain_1_3d", "rain_3_7d", "rain_12_24h")):
    """Run 2. `rollout_fn`/`three_way_marks_fn`/`validation_window_fn`/`sfx_fn` are injected so
    synthetic tests can pass stand-ins. `record_columns` is `evaluate_sf.RECORD_COLUMNS`
    (injected, not imported at module scope, for the same reason).

    Codex's 7 December 11:57 EST review, stated here so it is not lost between cycles:
    (1) Every hash this function records -- including the three `implicit_*` ones -- is
    computed AFTER `rollout_fn` has already run, not before. This is a provenance record of
    what was (presumably) used, not a preflight gate: nothing here aborts a run before it
    executes on unexpected drift. An operator who wants that guarantee must independently
    compare live file hashes against this proposal's declared values and decline to run before
    executing, exactly as every prior bounded-run approval in this project has required; this
    function cannot and does not do that for them.
    (2) `rl_kernel_so`/`forcing_npz`/`model_source`/`implicit_rule_params`/
    `implicit_passive_reward_norm`/`implicit_snapshots` exist to let synthetic tests inject
    stand-ins -- they are NOT a general-purpose "hash some other file instead" mechanism. In any
    real (non-test) invocation, each must point at the exact file `rollout_fn`'s own environment
    construction will actually load for the given `split`/`R`; pointing it at a different,
    merely-similar file would record a hash for something the run never touched, a false
    provenance claim this function has no way to detect on its own."""
    import numpy as np
    if validation_window_fn is None:
        validation_window_fn = validation_window
    if sfx_fn is None:
        sfx_fn = split_sfx
    if rl_kernel_so is None:
        rl_kernel_so = os.path.join(HERE, "kernels", "rl", "build", "libSF_rl.so")
    if forcing_npz is None:
        forcing_npz = os.path.join(HERE, "forecast_series.npz")
    if model_source is None:
        model_source = os.path.join(HERE, "models", "rl.ohq")
    # Codex 7 December 05:56 EST: StFrancisEnv.__init__ implicitly loads three further inputs,
    # for BOTH the baseline (ckpt=None) and selected-policy paths alike, that the manifest never
    # hashed before this fix -- declaring "every input" without them was too broad. R is always
    # 1.0 here (the rollout_fn call below), matching sf_env.py's own `tag = f"R{self.R:g}{sfx}"`.
    # Each is independently overridable (like rl_kernel_so/forcing_npz/model_source above) so
    # tests can inject stand-ins without importing the real `common` module.
    if implicit_rule_params is None or implicit_passive_reward_norm is None \
            or implicit_snapshots is None:
        sfx = sfx_fn(split)
        env_tag = f"R1{sfx}"
        if implicit_rule_params is None:
            implicit_rule_params = os.path.join(RES, f"rule_{env_tag}.json")
        if implicit_passive_reward_norm is None:
            implicit_passive_reward_norm = os.path.join(RES, f"passive{sfx}.json")
        if implicit_snapshots is None:
            implicit_snapshots = os.path.join(RES, f"snapshots_{env_tag}.npz")

    context = {"stage": "setup", "ckpt": ckpt}
    try:
        context["stage"] = "rollout"
        out, rec = rollout_fn(1.0, ckpt=ckpt, split=split, features=list(features), dev_only=True,
                               record=True)
        if "failed" not in out:
            raise RuntimeError(f"rollout for checkpoint {ckpt!r} returned no explicit 'failed' "
                                f"completion status -- refusing to assume success")
        if out["failed"]:
            raise RuntimeError(f"rollout for checkpoint {ckpt!r} reported failed=True (solver "
                                f"termination) -- refusing to summarize a failed run as if it "
                                f"were a valid five-compartment trace")

        context["stage"] = "record shape/alignment checks"
        if rec.shape[1] != len(record_columns):
            raise ValueError(f"recorded rows have {rec.shape[1]} columns but record_columns "
                              f"names {len(record_columns)} ({record_columns!r}) -- column "
                              f"width mismatch, refusing to label columns that may not line up")

        t_col = rec[:, 0]
        if len(t_col) and not bool(np.all(np.diff(t_col) >= -1e-9)):
            raise ValueError("recorded rows are not monotonically non-decreasing in time -- "
                              "cannot trust row alignment for a validation-leg filter")

        marks = three_way_marks_fn(split)
        val_lo, val_hi = validation_window_fn(split)
        context["validation_window"] = [val_lo, val_hi]
        # Which of the two interior marks is the train/validation boundary depends on whether
        # the split's test window precedes or follows training (common.dev_window_and_internal_
        # mark picks marks[-1] for "before" splits like ho2020_3way, marks[0] for "after" splits
        # like train_3way) -- rather than hardcode one index, require that AT LEAST one of the
        # two marks agrees with VALIDATION_WINDOWS's own lower bound, whichever split is in use.
        if not any(abs(m - val_lo) <= 1e-6 for m in marks):
            raise ValueError(f"neither of three_way_marks's boundaries {marks} matches "
                              f"VALIDATION_WINDOWS's own lower bound ({val_lo}) for split "
                              f"{split!r} -- the two sources of 'where validation starts' disagree")

        context["stage"] = "validation-leg filtering"
        # Codex's 6 December 11:54/17:57 EST review: rollout() records POST-step, so a row's
        # timestamp is the END of the interval its dAge/dExcess increment covers, not the start.
        # The set of rows "belonging to validation" is therefore the intervals ENDING in
        # (val_lo, val_hi] -- strictly after val_lo (the row ending exactly at val_lo belongs to
        # the period before validation) through and including val_hi (the row ending exactly at
        # val_hi is validation's own last interval) -- matching the cumulative mark-subtraction
        # convention used elsewhere (_job()/split_three_windows()) exactly. The previous
        # [val_lo, val_hi) convention silently included the former and excluded the latter.
        mask = (t_col > val_lo + 1e-9) & (t_col <= val_hi + 1e-9)
        val_rows = rec[mask]
        # Preserve the boundary sample this convention now deliberately excludes, explicitly,
        # rather than letting it silently disappear the way the old convention's missing-val_hi
        # row did (Codex 17:57 EST: never again leave an available boundary row unrecorded, and
        # never infer an unavailable one from a nearby trend as if it had been measured).
        pre_window_mask = (t_col >= val_lo - 1e-9) & (t_col <= val_lo + 1e-9)
        pre_window_rows = rec[pre_window_mask]
        pre_window_boundary_row = (
            {col: float(pre_window_rows[0, i]) for i, col in enumerate(record_columns)}
            if len(pre_window_rows) else None)
        if len(val_rows) == 0:
            raise ValueError("no recorded rows fall in the validation leg -- check t_split/rec alignment")
        if not bool(np.all(np.isfinite(val_rows))):
            raise ValueError("recorded validation-leg rows contain non-finite values -- refusing "
                              "to summarize a corrupted/truncated record")

        context["stage"] = "timestep/count/completeness checks"
        terminal_t = float(val_rows[-1, 0])
        context["terminal_sample_time"] = terminal_t
        if len(val_rows) >= 2:
            diffs = np.diff(val_rows[:, 0])
            nominal_dt = float(np.median(diffs))
            if nominal_dt <= 0 or not np.all(np.abs(diffs - nominal_dt) <= max(1e-9, 0.05 * nominal_dt)):
                raise ValueError(f"validation-leg record has irregular timesteps relative to its "
                                  f"own observed median step ({nominal_dt}) -- refusing to "
                                  f"summarize a record with inconsistent/gapped sampling")
            expected_rows = (val_hi - val_lo) / nominal_dt
            if abs(len(val_rows) - expected_rows) > 1.0 + 1e-6:
                raise ValueError(f"validation-leg record has {len(val_rows)} rows but the window "
                                  f"[{val_lo}, {val_hi}) at its own observed step ({nominal_dt}) "
                                  f"implies ~{expected_rows:.3f} -- possible truncation or "
                                  f"duplication")
        else:
            nominal_dt = 1.0 / 24.0
        reached_window_end = terminal_t >= val_hi - 2.0 * nominal_dt
        if not reached_window_end:
            raise ValueError(f"validation-leg record terminates at t={terminal_t} but the bound "
                              f"window ends at {val_hi} (observed step {nominal_dt}) -- this is "
                              f"an incomplete trace and is rejected rather than summarized")

        context["stage"] = "provenance/hashing"
        summary = {col: {"min": float(val_rows[:, i].min()), "max": float(val_rows[:, i].max()),
                          "mean": float(val_rows[:, i].mean()), "terminal": float(val_rows[-1, i])}
                   for i, col in enumerate(record_columns)}
        # Codex 6 December 23:56 EST ("matched hourly zero-residual baseline"): ckpt=None is a
        # legitimate call (rollout() takes zero action with no model loaded) distinct from a
        # checkpoint path that happens not to exist on disk. Without this guard, f"{ckpt}.meta
        # .json" would have built the nonsense literal path "None.meta.json" and probed the
        # filesystem for it -- never crashing, but never meaningfully "not applicable" either.
        sidecar_path = f"{ckpt}.meta.json" if ckpt else None
        sidecar_present = bool(sidecar_path) and os.path.exists(sidecar_path)
        manifest = {"checkpoint": ckpt, "checkpoint_sha256": _hash_if_present(ckpt),
                    "checkpoint_sidecar": ({
                        "path": sidecar_path, "sha256": _hash_if_present(sidecar_path),
                        "config": json.load(open(sidecar_path)) if sidecar_present else None,
                    } if ckpt else None),
                    "feature_order_verified": out.get("feature_order_verified"),
                    "validation_window": [val_lo, val_hi],
                    "validation_window_convention": "(val_lo, val_hi] on interval-end timestamps "
                        "-- excludes the row whose interval ends at val_lo, includes the row "
                        "whose interval ends at val_hi, matching cumulative mark subtraction",
                    "pre_window_boundary_row": pre_window_boundary_row,
                    "terminal_sample_time": terminal_t,
                    "reached_window_end": reached_window_end,
                    "observed_nominal_dt": nominal_dt,
                    "validation_leg_row_count": int(len(val_rows)), "summary": summary,
                    "record_units": record_units,
                    "rl_kernel_sha256": _require_hash(rl_kernel_so, "rl kernel"),
                    "forcing_sha256": _require_hash(forcing_npz, "forcing series"),
                    "model_source_sha256": _require_hash(model_source, "model source"),
                    "engine_resources_sha256": _engine_resources_sha256(),
                    "implicit_env_inputs_sha256": {
                        "rule_params_canonical": _require_hash(
                            implicit_rule_params, "implicit canonical rule params (StFrancisEnv)"),
                        "passive_reward_normalization": _require_hash(
                            implicit_passive_reward_norm, "implicit passive reward-normalization "
                            "reference (StFrancisEnv) -- affects the recorded reward only, not "
                            "any recorded trace column"),
                        "snapshots": _require_hash(
                            implicit_snapshots, "implicit reset-state snapshots (StFrancisEnv) "
                            "-- the actual physical initial state for both traced paths, used "
                            "even when an explicit reset start is given"),
                    },
                    "provenance": _provenance_block()}
    except Exception as exc:
        _write_failure_record(out_dir, "run2_five_compartment_trace", context["stage"], exc, context)
        raise
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "run2_five_compartment_trace.json")
    _write_new_json(out_path, manifest)
    _write_new_npy(os.path.join(out_dir, "run2_validation_leg_record.npy"), val_rows)
    return manifest, out_path


def _write_new_json(path, payload):
    """Refuses to overwrite an existing diagnostic output (Codex 17:44 EST review item 1 /
    the standing no-overwrite rule), regardless of whether the directory came from
    `_default_out_dir` or was passed explicitly. Uses exclusive creation (`"x"`, i.e. O_EXCL) so
    the existence check and the create happen as one atomic syscall -- a prior check-then-`open
    ("w")` pattern left a race window between two concurrent invocations (Codex 23:41 EST review
    item 6)."""
    with open(path, "x") as f:
        json.dump(payload, f, indent=1)


def _write_new_npy(path, array):
    """Same exclusive-creation fix as `_write_new_json` (Codex 23:41 EST review item 6):
    `np.save` writes onto an already-opened exclusive handle rather than an internal `open("wb")`
    after a separate existence check."""
    import numpy as np
    with open(path, "xb") as f:
        np.save(f, array)


def _reserve_output_dir(base):
    """Atomically reserve a new, never-before-existing directory, starting from `base` and
    trying `base_2`, `base_3`, ... if that exact name is already taken (e.g. two invocations on
    the same calendar day). `os.mkdir` is atomic and raises `FileExistsError` on an existing
    path, so this is race-safe even for two processes started at the same instant -- unlike the
    prior `os.makedirs(base, exist_ok=True)`, which Codex's 17:44 EST review correctly flagged:
    it silently returns an *existing* directory, so a second same-day run would write its
    evidence into the same files as the first (`exist_ok=True` plus fixed filenames plus
    `open('w')`/`np.save` overwrites same-day evidence, contradicting this project's standing
    no-overwrite rule and this script's own prior "new output namespace" claim -- that claim
    was false as written; it is correct now because of this function, not because it was
    previously true)."""
    candidate, n = base, 1
    while True:
        try:
            os.mkdir(candidate)
            return candidate
        except FileExistsError:
            n += 1
            candidate = f"{base}_{n}"


def _default_out_dir(base_dir=RES):
    base = os.path.join(base_dir, "gate_b_diagnostic_manifest_" + datetime.date.today().isoformat())
    return _reserve_output_dir(base)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", choices=["1", "2", "both"], default=None,
                     help="Which bounded run to execute. Omitting this prints usage and exits "
                          "without touching any kernel.")
    ap.add_argument("--confirm-real-run", action="store_true",
                     help="Removes this script's own default no-op safety so --run can actually "
                          "execute the real compiled kernel(s). This flag is a technical guard "
                          "ONLY -- it is NOT itself the explicit, separate run authorization the "
                          "manifest proposal requires from the user/reviewer. Obtain that "
                          "authorization first; passing this flag does not substitute for it "
                          "and is never implied by this script merely existing or being imported.")
    ap.add_argument("--ckpt", default=os.path.join(
        RES, "pilot_ppo_sf_R1_ho2020_3way_seed1_2026-12-02_u0060.pt"),
        help="Checkpoint to trace with Run 2. Pass the literal string 'none' (or an empty "
             "string) to trace the zero-residual baseline instead (no model loaded, rollout() "
             "takes zero action) -- Codex's 6 December 23:56 EST matched-comparator proposal.")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    if a.run is None or not a.confirm_real_run:
        ap.print_help()
        if a.run is not None and not a.confirm_real_run:
            print("\nRefusing to run: pass --confirm-real-run to execute the real kernel(s) "
                  "(after separately obtaining run authorization -- see that flag's help text).")
        return
    from common import run_full, rel, combine_J
    from evaluate_sf import rollout, RECORD_COLUMNS, RECORD_UNITS
    from common import three_way_marks
    out_dir = a.out_dir or _default_out_dir()
    ckpt = None if a.ckpt in (None, "", "none", "None") else a.ckpt
    if a.run in ("1", "both"):
        _, p1 = run1_native_param_identity(run_full, rel, combine_J, out_dir)
        print(f"Run 1 written: {p1}")
    if a.run in ("2", "both"):
        _, p2 = run2_five_compartment_trace(rollout, RECORD_COLUMNS, three_way_marks, out_dir,
                                             ckpt, record_units=RECORD_UNITS)
        print(f"Run 2 written: {p2}")


if __name__ == "__main__":
    main()
