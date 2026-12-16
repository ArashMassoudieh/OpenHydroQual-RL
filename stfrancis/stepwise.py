"""
Forward stepwise selection of PPO observation features.

Round k trains, for every feature not yet selected, PPO with the selected features plus
that one (n_seeds seeds), scores the final policy of each run on the training window of
the split, and adds the feature with the best mean score. The held-out test year is never
simulated, scored, or reported during the search (see score_run()/reference(), both
dev_only=True) -- only train/validation inform any choice. A case stops when its best score
has not improved by at least `--min-gain` for `--patience` rounds in a row, or when the pool
is exhausted. Finished runs are kept (results/stepwise/...), so a restarted search resumes.

The reference before any feature is the tuned rule applied hourly (= zero correction).

python stepwise.py --cases 0 1 --split ho2020
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
OUT = os.path.join(HERE, "results", "stepwise")
# candidate pool: the 16 observation values less three near-duplicates (results/feature_corr.npy):
# u_rule is a monotone function of ihat, eng tracks agg (rank corr 0.98), cb tracks weir (0.95)
POOL = ["pond", "agg", "outflow", "weir", "rain_0_3h", "rain_3_12h", "rain_12_24h", "rain_1_3d",
        "rain_3_7d", "rain_past_24h", "ihat", "season"]
LOCK = threading.Lock()


def log(msg):
    with LOCK:
        line = f"{time.strftime('%F %T')} {msg}"
        print(line, flush=True)
        with open(os.path.join(OUT, "stepwise_log.txt"), "a") as f:
            f.write(line + "\n")


def run_dir(R, feats, seed, split, steps):
    """Revision-4 fix (item 6): split is part of the cache path -- without it, running
    selection under a new split (e.g. ho2020_3way) with the same (R, feature combo, seed) as a
    prior run under a different split (e.g. the legacy ho2020) would silently reuse that other
    split's cached result.json, which may not even have the fields the current split expects
    (e.g. "validation").

    2026-11-13 fix: `steps` is now part of the path too -- found directly, not by inspection,
    while timing a probe run. A quick, intentionally-undertrained probe (e.g. --steps 5000)
    and a later real search (--steps 1000000) for the SAME (R, features, seed, split) landed
    on the same directory; the real run's train_and_score() then found an existing
    result.json and returned it unchanged, silently reusing the undertrained probe's score
    as if it were the real one -- no warning, no step-count check, a different kind of
    identity collision than the split bug above but the same root cause (the cache key didn't
    include everything train_and_score()'s result actually depends on)."""
    return os.path.join(OUT, f"R{R}", split, f"steps{steps}", "+".join(feats), f"seed{seed}")


def _cached_result_matches_split(res, split):
    """Reject an incompatible cache rather than silently reusing it (item 6): a three-way
    split's result.json must have a "validation" key; a legacy split's must not (that key
    would only exist if the cache were from a different, three-way run)."""
    from common import VALIDATION_WINDOWS, SPLIT_DEFS
    if not os.path.exists(res):
        return False
    cached = json.load(open(res))
    expects_validation = VALIDATION_WINDOWS.get(SPLIT_DEFS[split]["sfx"]) is not None
    return ("validation" in cached) == expects_validation


def train_and_score(R, feats, seed, a):
    d = run_dir(R, feats, seed, a.split, a.steps)
    res = os.path.join(d, "result.json")
    if os.path.exists(res) and not _cached_result_matches_split(res, a.split):
        log(f"R{R} {'+'.join(feats)} seed {seed}: cached result.json schema doesn't match "
            f"split {a.split!r} -- ignoring stale cache and recomputing")
    elif os.path.exists(res):
        return json.load(open(res))
    os.makedirs(d, exist_ok=True)
    kw = json.dumps({"R": R, "split": a.split, "features": feats})
    cmd = [PY, "train_ppo.py", "--env", "stfrancis", "--env-kwargs", kw, "--total-steps", str(a.steps),
           "--num-envs", str(a.workers), "--rollout-steps", "720", "--epochs", "10", "--minibatch", "1024",
           "--lr", "3e-4", "--gamma", "0.995", "--lam", "0.95", "--normalize-rewards",
           "--bc-rule", "sf_env:zero_policy", "--bc-steps", "2000", "--bc-log-std", "-1.2",
           "--seed", str(seed), "--out", os.path.join(d, "policy.pt")]
    with open(os.path.join(d, "train_log.txt"), "w") as f:
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        log(f"R{R} {'+'.join(feats)} seed {seed}: training failed (see {d}/train_log.txt)")
        return None
    with open(os.path.join(d, "eval_log.txt"), "w") as f:
        p = subprocess.run([PY, os.path.abspath(__file__), "--score", d, "--R", str(R), "--split", a.split,
                            "--features", ",".join(feats)], cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    return json.load(open(res)) if os.path.exists(res) else None


def _dev_roles(r, pas, split):
    """Splits a dev_only=True result into {"train": {...}} or, for three-way splits,
    {"train": {...}, "validation": {...}} -- never pooled into one blob (revision-4 fix,
    item 3). Uses the internal mark dev_only already records within its single run.

    Uses common.rel() rather than plain division (build-preparation checkpoint, 2026-11-05
    18:02): a zero passive reference must not silently produce NaN/Inf."""
    from common import VALIDATION_WINDOWS, SPLIT_DEFS, dev_window_and_internal_mark, rel
    sfx = SPLIT_DEFS[split]["sfx"]
    if VALIDATION_WINDOWS.get(sfx) is None:
        ex, ag = rel(r["Excess"], pas["Excess"]), rel(r["Age_Load"], pas["Age_Load"])
        return {"train": {"Excess_rel": ex, "Age_rel": ag}}   # _with_J() adds "J" uniformly
    _, _, mark = dev_window_and_internal_mark(split)
    train_r, val_r = r["marks"][mark], {k: r[k] - r["marks"][mark][k] for k in ("Excess", "Age_Load")}
    train_p, val_p = pas["marks"][mark], {k: pas[k] - pas["marks"][mark][k] for k in ("Excess", "Age_Load")}
    return {
        "train": {"Excess_rel": rel(train_r["Excess"], train_p["Excess"]),
                   "Age_rel": rel(train_r["Age_Load"], train_p["Age_Load"])},
        "validation": {"Excess_rel": rel(val_r["Excess"], val_p["Excess"]),
                        "Age_rel": rel(val_r["Age_Load"], val_p["Age_Load"])},
    }


def _with_J(roles, R):
    from common import combine_J
    for v in roles.values():
        v["J"] = combine_J(v["Excess_rel"], v["Age_rel"], R)
    return roles


def score_run(d, R, split, feats):
    """Development-only rollout of the final policy. dev_only=True means rollout()/_job()
    never compute or expose a test-window value at all. Revision-4 fix (item 3): train and
    validation are scored SEPARATELY when the split has a validation window, not pooled into
    one field called "train" -- result.json has both "train" and "validation" for three-way
    splits, "train" only for legacy two-way splits (which have no validation concept at all)."""
    sys.path.insert(0, HERE)
    sys.path.insert(0, ROOT)
    import torch
    from evaluate_sf import rollout, _job
    torch.set_num_threads(1)
    r = rollout(R, os.path.join(d, "policy.pt"), split=split, features=feats, dev_only=True)
    pas = _job((R, "passive", None, split), dev_only=True)
    out = {"features": feats, "failed": r["failed"], **_with_J(_dev_roles(r, pas, split), R)}
    json.dump(out, open(os.path.join(d, "result.json"), "w"), indent=1)
    print(out)


def reference(R, split):
    """The tuned rule applied hourly (zero correction), development-only (see score_run) --
    also split into train/validation separately for three-way splits."""
    f = os.path.join(OUT, f"R{R}_{split}", "reference.json")   # revision-4 fix (item 6): split in path
    if os.path.exists(f):
        return json.load(open(f))
    sys.path.insert(0, HERE)
    sys.path.insert(0, ROOT)
    from evaluate_sf import _job
    r = _job((R, "ppo", None, split), dev_only=True)
    p = _job((R, "passive", None, split), dev_only=True)
    out = _with_J(_dev_roles(r, p, split), R)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    json.dump(out, open(f, "w"), indent=1)
    return out


def update_selection_state(state, feature, train_j, min_gain, patience):
    """The exact bookkeeping decision search() makes each round, extracted so it can be tested
    directly against the archived sequence that exposed the original bug (round 8 best,
    rounds 9-10 worse, old code kept all 10). `state` has keys selected, frozen_selected, best,
    stale -- mutated in place and also returned. Returns (state, stop: bool).

    Revision 2 (per the 23:57 review): `frozen_selected` (renamed from `best_selected` for an
    unambiguous key, distinct from `selected`'s full trace) now tracks the true running argmin
    of train_j -- it updates on ANY improvement, however small, even one below `min_gain`.
    `min_gain`/`patience` control ONLY the stopping decision (stale-round counting), not whether
    a genuine new minimum gets recorded -- the prior version conflated these, so a real
    improvement below the 1% threshold would have been dropped from `frozen_selected` even
    though it was a genuine new best. Guards against `state["best"] == 0` (division by zero if
    the reference J is ever exactly 0): treated as "any finite train_j is an improvement."""
    state["selected"] = state["selected"] + [feature]
    prev_best = state["best"]
    is_new_min = train_j < prev_best
    if prev_best == 0:
        gain = 1.0 if is_new_min else 0.0   # no improvement possible below 0; don't fake a gain
    else:
        gain = 1 - train_j / prev_best
    if is_new_min:
        state["best"] = train_j
        state["frozen_selected"] = list(state["selected"])
    if gain >= min_gain:
        state["stale"] = 0
        return state, False
    state["stale"] += 1
    return state, state["stale"] >= patience


def search(R, a, pool):
    """Fixed per the supervisor's review: two real bugs in the prior version, not just a
    reporting ambiguity. (1) `selected` grew by one feature every round regardless of whether
    that round's best candidate actually improved on the running best `best` -- so trailing
    rounds that made training J *worse* still ended up in the returned/frozen feature set
    (independently confirmed against the archived log: round 8 minimized train_J at 0.04108,
    rounds 9-10 made it worse, yet all 10 were in the old "selected" list). Fixed by tracking
    `best_selected`, the prefix as of the last round that actually improved `best`, and
    returning that instead of the full round-by-round trace. (2) every candidate's test_J was
    computed and written into the search's own visible output (summary.json, the log) on every
    round -- new exposure during THIS search, not just the old archived run's prior exposure,
    which the task's own rule (never expose test-year scores during selection) forbids
    regardless of what was exposed before. Fixed by stripping test_J from the table/summary/log
    this function produces; the underlying per-candidate result.json still contains it (written
    by score_run(), which needs both windows from one rollout) for later post-hoc evaluation
    once the feature set is actually frozen -- that narrower, lower-visibility residual is
    disclosed here rather than claimed fixed when it isn't fully eliminated."""
    from common import VALIDATION_WINDOWS, SPLIT_DEFS
    sel_key = "validation" if VALIDATION_WINDOWS.get(SPLIT_DEFS[a.split]["sfx"]) else "train"
    ref = reference(R, a.split)
    state = {"selected": [], "frozen_selected": [], "best": ref[sel_key]["J"], "stale": 0}
    rounds = []
    log(f"R{R}: reference (tuned rule, hourly) {sel_key} J {ref[sel_key]['J']:.5f}  "
        f"[test J withheld from this log by design -- see result.json per candidate if needed later]")
    while len(state["selected"]) < len(POOL):
        cands = [f for f in POOL if f not in state["selected"]]
        jobs = {(f, s): pool.submit(train_and_score, R, state["selected"] + [f], s, a)
                 for f in cands for s in a.seeds}
        table = []
        for f in cands:
            rs = [jobs[(f, s)].result() for s in a.seeds]
            rs = [r for r in rs if r and not r["failed"]]
            if not rs:
                continue
            table.append({"feature": f, "sel_J": float(np.mean([r[sel_key]["J"] for r in rs])),
                          "sel_J_seeds": [r[sel_key]["J"] for r in rs]})   # test_J deliberately not collected here
        if not table:
            log(f"R{R}: stopping, every remaining candidate failed for every seed this round "
                f"-- freezing frozen_selected={state['frozen_selected']}")
            break
        table.sort(key=lambda t: t["sel_J"])
        b = table[0]
        selected_before = list(state["selected"])
        prev_best = state["best"]
        state, stop = update_selection_state(state, b["feature"], b["sel_J"], a.min_gain, a.patience)
        gain = (1.0 if b["sel_J"] < prev_best else 0.0) if prev_best == 0 else 1 - b["sel_J"] / prev_best
        rounds.append({"round": len(state["selected"]), "selected_before": selected_before, "candidates": table,
                       "added": b["feature"], "gain_vs_previous_best": gain})
        log(f"R{R} round {len(state['selected'])}: add {b['feature']:14s} {sel_key} J {b['sel_J']:.5f} "
            f"(seeds {', '.join(f'{x:.4f}' for x in b['sel_J_seeds'])})  gain {gain * 100:+.1f}%")
        json.dump({"R": R, "split": a.split, "sel_key": sel_key, "reference": {sel_key: ref[sel_key]},
                   "selected": state["selected"], "frozen_selected": state["frozen_selected"], "rounds": rounds},
                  open(os.path.join(OUT, f"R{R}_{a.split}", "summary.json"), "w"), indent=1)
        if stop:
            log(f"R{R}: stopping, no gain >= {a.min_gain * 100:.0f}% for {a.patience} rounds; "
                f"freezing frozen_selected={state['frozen_selected']} (not the full trace {state['selected']})")
            break
    return state["frozen_selected"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--split", default="ho2020")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--workers", type=int, default=4, help="rollout workers per training run")
    ap.add_argument("--parallel", type=int, default=4, help="training runs at a time")
    ap.add_argument("--min-gain", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--score", default="")
    ap.add_argument("--R", type=float, default=0)
    ap.add_argument("--features", default="")
    a = ap.parse_args()
    if a.score:
        score_run(a.score, int(a.R), a.split, a.features.split(","))
        return
    os.makedirs(OUT, exist_ok=True)
    log(f"stepwise selection: cases {a.cases}, split {a.split}, {a.steps} steps x seeds {a.seeds}, pool {POOL}")
    with ThreadPoolExecutor(a.parallel) as pool, ThreadPoolExecutor(len(a.cases)) as drivers:
        futs = {R: drivers.submit(search, R, a, pool) for R in a.cases}
        for R, f in futs.items():
            log(f"R{R}: selected {f.result()}")


if __name__ == "__main__":
    main()
