"""
Gate D pre-registration (EXPERIMENT_PROTOCOL_FROZEN.md item 1): "re-run the identical config at
a finer solver time step and quantify how much J moves."

Precision note, corrected per Codex's 24 November 23:10 follow-up (the 14:11 review's original
"only reporting frequency" framing is WRONG, not just imprecise -- reconciled here, not
restated): the `dt` varied here is the PYTHON-LEVEL call interval at which common.run_full()'s
loop calls Kernel.run_to(t). Reading the actual compiled solver source
(codegen/runtime/ohq_massbalance.h's MassBalanceSolver::step(), confirmed to be the exact header
compiled into libSF_rule.so) shows `run_to(t)` calls `setStop(t)`, and every internal adaptive
step is then clamped so it never overshoots that stop: `if (stopTime_ - t_ > 1e-30 && t_ + dta >
stopTime_) dta = stopTime_ - t_;`. So a smaller Python-level interval forces MORE externally-
imposed clamp points, each of which CAN force an applied step smaller than the solver's own
adaptive logic would otherwise take. This is a source-confirmed mechanism capable of changing
the solver's trajectory -- it is NOT proof that this mechanism caused this script's particular
Excess change, and NOT proof that any one dt value is closer to a converged answer; it is the
confirmed channel through which varying dt COULD do so. See GATE_BC_READINESS_SUBMISSION.md §4
for the full discussion, kept in sync with this docstring.

Also note, per the same follow-up: the passive reference (`passive["Excess"]`,
`passive["Age_Load"]`) is read ONCE from an existing file and held FIXED across all three dt
values below -- it is not recomputed at each dt. So the reported `J` sensitivity is the
sensitivity of Excess/Age_Load (the numerators) against a fixed denominator, not a fully
dt-self-consistent normalized objective where the passive reference moves too. Stated
explicitly so this isn't read as more than it is.

Exact reproduction:
    cd /mnt/3rd900/Projects/OpenHydroQual-RL/stfrancis
    source /mnt/3rd900/Projects/ohq_rl_env/bin/activate
    python3 gate_d_convergence_check.py

Inputs (hashed below so this is traceable to an exact kernel/config, not just a filename):
    kernels/rule/build/libSF_rule.so   (same hash as STFRANCIS_KERNEL_BUILD_MANIFEST.md's record)
    results/rule_R1_ho2020_3way.json   (canonical CMA-ES-tuned rule params, ho2020_3way, R=1)
    results/passive_ho2020_3way.json   (passive reference, same split, held fixed -- see above)

Also hashed: this script itself, common.py (run_full()'s own source), kernel.py (the ctypes
wrapper) -- per Codex's ask to record dirty source hashes, not just data-file hashes, since
none of these are committed. Engine/RL repo HEAD commits and dirty-status are recorded too,
even though both are dirty -- a timestamp and the repo state at run time, not a claim of a
clean, versioned build.

Period: SPLITS[SPLIT_DEFS["ho2020_3way"]["sfx"]] -- the training-only sub-window of the
ho2020_3way split (2021-01-01 to 2023-01-01), the same window tune_rule.py's CMA-ES itself
scored against. Initialization: run_full()'s own default spin-up from the model's k.t_start.
Passive normalization: J = Excess/passive["Excess"] + R*Age_Load/passive["Age_Load"], same
formula as tune_rule.py's score(), R=1.
"""
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SPLITS, SPLIT_DEFS, run_full  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ENGINE_REPO = os.environ.get("OHQ_ENGINE_REPO", "/mnt/3rd900/Projects/OpenHydroQual")


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def git_state(repo):
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"],
                           capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", repo, "status", "--short"],
                                 capture_output=True, text=True).stdout.strip())
    return {"head": head, "dirty": dirty}


def main():
    split = "ho2020_3way"
    sfx = SPLIT_DEFS[split]["sfx"]
    t0, t1 = SPLITS[sfx]
    kernel_path = os.path.join(HERE, "kernels", "rule", "build", "libSF_rule.so")
    params_path = os.path.join(HERE, "results", f"rule_R1_{split}.json")
    passive_path = os.path.join(HERE, "results", f"passive_{split}.json")
    params = json.load(open(params_path))["params"]
    ref = json.load(open(passive_path))

    def score(res, R=1.0):
        return res["Excess"] / ref["Excess"] + R * res["Age_Load"] / ref["Age_Load"]

    script_path = os.path.abspath(__file__)
    common_path = os.path.join(HERE, "common.py")
    kernel_wrapper_path = os.path.join(HERE, "kernel.py")
    provenance = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "kernel_path": kernel_path, "kernel_sha256": sha256(kernel_path),
        "params_path": params_path, "params_sha256": sha256(params_path),
        "passive_path": passive_path, "passive_sha256": sha256(passive_path),
        "passive_held_fixed_across_all_dt": True,
        "script_path": script_path, "script_sha256": sha256(script_path),
        "common_py_sha256": sha256(common_path),
        "kernel_py_wrapper_sha256": sha256(kernel_wrapper_path),
        "rl_repo_git": git_state(REPO),
        "engine_repo_git": git_state(ENGINE_REPO),
        "params": params, "passive_ref": ref,
        "split": split, "window": [t0, t1],
    }

    runs = []
    for dt in [1 / 24, 1 / 48, 1 / 96]:
        t_wall = time.time()
        res = run_full("rule", params, dt=dt, t0=t0, t1=t1)
        runs.append({"dt_days": dt, "calls_per_day": 1 / dt, "J": score(res),
                     "Excess": res["Excess"], "Age_Load": res["Age_Load"], "ok": res["ok"],
                     "wall_seconds": time.time() - t_wall})
        print(f"dt={dt:.6f} ({1/dt:.0f}/day)  J={runs[-1]['J']:.10f}  "
              f"Excess={runs[-1]['Excess']:.6f}  Age_Load={runs[-1]['Age_Load']:.6f}  "
              f"ok={runs[-1]['ok']}  ({runs[-1]['wall_seconds']:.1f}s)", flush=True)

    # Determinism check: repeat the dt=1/48 run once more -- if "rule" kind is genuinely
    # deterministic (no Python-side policy/randomness in this path), a repeat must be bit-exact.
    # This compares TWO dt=1/48 runs against each other (determinism), NOT dt=1/24 vs dt=1/48
    # (convergence) -- Codex's 24 November 23:10 follow-up caught the prior version's key name
    # ("dt_1_24_vs_1_48_bit_exact_repeat") mislabeling exactly this distinction. Fixed here; the
    # old mislabeled archived JSON is preserved untouched, not silently rewritten -- see the
    # verification report's matching checkpoint for where it was moved.
    repeat = run_full("rule", params, dt=1 / 48, t0=t0, t1=t1)
    runs.append({"dt_days": 1 / 48, "calls_per_day": 48, "J": score(repeat),
                 "Excess": repeat["Excess"], "Age_Load": repeat["Age_Load"], "ok": repeat["ok"],
                 "repeat_of_run_index": 1})
    bit_exact = bool(repeat["Excess"] == runs[1]["Excess"] and repeat["Age_Load"] == runs[1]["Age_Load"])
    print(f"dt=1/48 repeat: bit-exact match to first dt=1/48 run: {bit_exact}", flush=True)

    out = {"provenance": provenance, "runs": runs, "dt_1_48_repeat_bit_exact": bit_exact}
    out_path = os.path.join(HERE, "results", "gate_d_timestep_convergence_ho2020_3way_R1.json")
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"written: {out_path}")


if __name__ == "__main__":
    main()
