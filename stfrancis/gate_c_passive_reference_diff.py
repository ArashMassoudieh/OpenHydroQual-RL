"""
Direct side-by-side diff of the two passive-reference call conventions this project has used
for the ho2020_3way validation window -- the diagnostic proposed, never run, in
progress_report_2026-11-30/main.tex Part 6.15 (item 1) and re-described with a corrected
mechanism hypothesis in Parts 6.16-6.18. Run on Behzad's explicit "go for it" authorization,
2026-12-15. Dev-only: touches only the ho2020_3way train+validation window (2021-2023), never
the sealed 2020 test year. No training, no Phase 2, nothing committed.

Convention A ("direct one-year call"): gate_b_diagnostic_manifest.fresh_validation_passive_
reference()'s own method -- common.run_full("passive", t0=val_start, t1=val_end). One forced
solver stop, at val_start.

Convention B ("cumulative two-year, then subtract"): the production path every dev_only=True
three-way-split passive reference actually uses (evaluate_sf._job -> common.run_full("passive",
t0=dev_start, t1=dev_end, t_marks=[internal_mark])), then stepwise._dev_roles()'s own
subtraction: validation = whole_dev_window - marks[internal_mark]. Two forced solver stops, at
dev_start and at internal_mark (== val_start for ho2020_3way).

Both conventions are run with record=True so the two validation-leg trajectories can be diffed
row-by-row at matching timestamps, not just compared by final integral -- this is what actually
tests Part 6.16's corrected hypothesis (a forced-stop-schedule difference changing the adaptive
solver's accepted trajectory), rather than re-measuring the same final-integral gap a different
way.

2026-12-15 ~12:25 EST, Codex-assigned corrections applied to source only (no rerun -- the
original 2026-12-15 run's JSON is preserved untouched, per standing instruction not to rerun
this diagnostic to recover missing evidence without approval):
- The row-by-row grid is now REQUIRED to match exactly (same row count, identical timestamps) --
  previously silently truncated to min(len(A), len(B)), which could mask a real alignment bug
  rather than reveal one. A mismatch now raises instead of being quietly worked around.
- "BIT-IDENTICAL" was conflating a tolerance check (1e-12) with true bit-for-bit equality; the
  manifest and printed output now say "no column differs by more than 1e-12" instead.
- The prior comment claiming "both runs report Excess=0 on this validation year" was wrong --
  that zero applies to every CONTROLLED run (rule/orifice/PPO) on 2023, not to the passive
  reference itself, whose own Excess is the nonzero ~346 being diffed here (this exact
  passive-vs-controlled distinction was flagged by the supervisor on 2026-12-02). Removed, along
  with the unused rel()/combine_J() import that comment was built around -- this script never
  computes a J, only the raw passive Excess/Age_Load components.
- Raw trajectory arrays (rec_A, rec_B) are now saved alongside the JSON manifest (not just
  summary statistics), using exclusive ('xb') creation like the JSON, so a future explicitly
  approved rerun leaves evidence the supervisor can independently load and check row-level
  claims against, rather than only the final integrals.
- Open question, NOT resolved by this source-only pass: the 2026-12-15 run recorded 8737 rows
  for both conventions' validation leg, one more than the 8736 rows of the unrelated
  2026-12-07 matched-baseline diagnostic's own validation leg (different script, same nominal
  window). The original run's stdout was not fully captured and no raw array was saved, so the
  terminal-row timestamps that would explain this cannot be determined from existing evidence.

2026-12-15 ~18:28 EST, second round of Codex-assigned corrections, again source-only (this
script has still not been rerun since its original 2026-12-15 execution; the ~12:25 EST JSON at
results/gate_c_passive_reference_diff_2026-12-15.json is untouched):
- The ~12:25 EST pass added fail-closed checks but no behavioral tests -- it was verified only
  by `py_compile`, which the review correctly pointed out is a syntax check, not evidence the
  checks actually catch what they claim to. The comparison logic is now factored out into a
  standalone, dependency-free function, `compare_trajectories()`, that takes plain numpy arrays
  and raises no kernel/solver dependency at all -- so it can be (and now is, in
  tests/stfrancis/test_gate_c_passive_reference_diff.py) exercised with synthetic arrays:
  mismatched row counts, mismatched column counts, empty arrays, non-finite values, mismatched
  timestamps, duplicate/non-monotone/overshoot timestamps, and both sides of the tolerance
  boundary. None of this requires a new solver run.
- Column output was previously unlabeled past "col 0 = t"; `compare_trajectories()` now accepts
  (and `run_diagnostic()` below supplies, when it actually runs) real column labels, and reports
  per-column max-diff and the first-exceeding-tolerance row by label, not raw index.
- Endpoint/cadence diagnostics (first/last timestamp, dt min/max/mean for each input) are now
  computed and included in the manifest for both conventions' trajectories -- previously only
  the row count was reported, which is not enough to independently judge a mismatched-row-count
  question like the open 8736-vs-8737 one.
- The window convention is now stated explicitly (see `WINDOW_CONVENTION` below) and cites
  existing, independently-confirmed evidence rather than asserting it from this script's own
  prose: the 2026-12-07 matched-baseline diagnostic's own validation leg
  (results/gate_b_matched_baseline_2026-12-07/{baseline,selected_policy}/
  run2_validation_leg_record.npy, read directly for this correction, not rerun) uses the same
  (val_lo, val_hi] interval-end convention, over the same nominal window [44927.0, 45291.0), and
  records exactly 8736 rows with clean, non-overshooting endpoints (first_t=44927.041666666664,
  last_t=45291.0, dt uniform at 1/24 to float64 precision in both its baseline and
  selected_policy legs). 364 days / (1/24 day) = 8736 exactly. This is cited as existing
  evidence that 8736 is what the shared convention predicts for this window -- not as a rerun of
  this script, and not as a claim that the two scripts' recording paths are identical code (they
  are not: that one uses StFrancisEnv's own rollout(), this one calls common.run_full()
  directly). The one extra row this script itself recorded on 2026-12-15 (8737, on both
  conventions) remains unexplained by this source-only pass, exactly as before.
- The prior version's output-collision check ran AFTER both `run_full()` calls had already
  executed -- so by the time a collision was detected, the (possibly lengthy) solver work was
  already done, contradicting the "refusing to run at all" framing used to describe it.
  `run_diagnostic()` now reserves the output directory, atomically, BEFORE either solver call
  (`_reserve_output_dir`, same pattern as `gate_b_diagnostic_manifest._reserve_output_dir`). On a
  same-day collision it allocates a new, never-before-existing numbered directory rather than
  refusing and instructing the operator to move or remove the existing one -- archived evidence
  is never touched, named, or suggested for removal by this script.
- Write order was JSON-manifest-then-raw-arrays, so a manifest claiming `raw_arrays_saved: True`
  could in principle be published even if a later raw-array write then failed. Reversed: both
  raw arrays are written (each via exclusive creation) before the JSON manifest is written at
  all, so the manifest is only ever published once the raw evidence it describes already exists
  on disk.
- No new solver run was performed to "recover" the missing 2026-12-15 raw-array evidence; the
  original JSON at results/gate_c_passive_reference_diff_2026-12-15.json remains untouched.
"""
import hashlib
import json
import os
import sys
from datetime import date

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import run_full, dev_window_and_internal_mark, VALIDATION_WINDOWS, SPLIT_DEFS, KERNELS, SERIES  # noqa: E402


WINDOW_CONVENTION = (
    "(val_lo, val_hi] on interval-end timestamps: the recorded row whose solver interval ends "
    "exactly at val_lo is NOT counted (it belongs to the pre-validation spin-up/training leg), "
    "and the row whose interval ends exactly at val_hi IS counted. This matches the "
    "independently-confirmed convention documented in the 2026-12-07 matched-baseline diagnostic "
    "(results/gate_b_matched_baseline_2026-12-07/*/run2_five_compartment_trace.json, field "
    "'validation_window_convention'), whose own validation leg records exactly 8736 rows at "
    "dt=1/24 over this same nominal window [44927.0, 45291.0) -- 364 days / (1/24 day) = 8736 "
    "exactly, with clean non-overshooting endpoints. That reference is cited here as existing "
    "evidence for what row count this shared convention predicts, not as a rerun of this script "
    "(this script's own recording path, common.run_full(), is different code from that "
    "diagnostic's StFrancisEnv.rollout()). This script's own 2026-12-15 run recorded 8737 rows "
    "for both conventions -- one more than predicted -- and that remains unexplained pending "
    "either a new authorized rerun (which now preserves raw arrays) or recovered terminal-"
    "timestamp evidence from that run (none was saved then)."
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _reserve_output_dir(base):
    """Atomically reserve a new, never-before-existing directory, starting from `base` and
    trying `base_2`, `base_3`, ... if that exact name is already taken. `os.mkdir` is atomic and
    raises `FileExistsError` on an existing path, so this never overwrites, moves, or deletes an
    existing (possibly archived-evidence) directory -- it simply allocates the next free name.
    Same pattern as gate_b_diagnostic_manifest._reserve_output_dir."""
    candidate, n = base, 1
    while True:
        try:
            os.mkdir(candidate)
            return candidate
        except FileExistsError:
            n += 1
            candidate = f"{base}_{n}"


def _default_out_base_dir(out_root=None):
    out_root = out_root if out_root is not None else os.path.join(HERE, "results")
    return os.path.join(out_root, "gate_c_passive_reference_diff_" + date.today().isoformat())


def _write_new_json(path, payload):
    """Exclusive creation ('x') -- refuses to overwrite an existing file; existence-check and
    create happen as one atomic syscall, not a race-prone check-then-open."""
    with open(path, "x") as f:
        json.dump(payload, f, indent=1)


def _write_new_npy(path, array):
    """Same exclusive-creation guarantee as `_write_new_json`, for a raw array."""
    with open(path, "xb") as f:
        np.save(f, array)


def _default_column_labels(n_cols):
    """Generic placeholder labels, used only when the caller doesn't supply real ones (e.g. in
    synthetic tests, which must stay solver-free). `run_diagnostic` below supplies the passive
    kernel's actual `output_names` -- read via a throwaway `Kernel(...).initialize()` call purely
    for metadata introspection, not a timestepped run, not evidence -- when it actually executes."""
    return ["t"] + [f"col{i}" for i in range(1, n_cols)]


def compare_trajectories(rec_A, rec_B_val, column_labels=None, tol=1e-12,
                          window=None, window_convention=None):
    """Pure, dependency-free, synthetically-testable row-by-row comparison of two recorded
    trajectory arrays. Takes plain numpy arrays -- no kernel/solver access here at all, which is
    exactly what lets this be exercised with synthetic arrays in
    tests/stfrancis/test_gate_c_passive_reference_diff.py without any new solver run.

    Fails closed (raises ValueError), never silently truncates or ignores a problem, on:
    - either array being empty (zero rows) or not 2-D,
    - a column-count mismatch between the two arrays, or against `column_labels` if supplied,
    - a non-finite (NaN/inf) value anywhere in either array,
    - a non-strictly-increasing timestamp column in either array (catches duplicate, out-of-
      order, AND overshoot rows -- any of which would make a row-for-row diff meaningless),
    - a row-count mismatch between the two arrays (no truncation to the shorter grid),
    - timestamps that fail to match exactly row-for-row once lengths agree (a grid-ALIGNMENT
      check, independent of the VALUE-tolerance check below).

    Returns a diagnostics dict: the window/convention passed through for the caller's manifest,
    column labels, per-input endpoint+cadence summary, the tolerance used, per-column max
    absolute difference, and the first row (if any) whose non-time columns exceed `tol` -- a
    tolerance check, never reported as bit-for-bit equality.
    """
    rec_A = np.asarray(rec_A)
    rec_B_val = np.asarray(rec_B_val)

    if rec_A.ndim != 2 or rec_B_val.ndim != 2:
        raise ValueError(f"expected 2-D recorded arrays; got shapes {rec_A.shape} and {rec_B_val.shape}")
    if rec_A.shape[0] == 0 or rec_B_val.shape[0] == 0:
        raise ValueError(f"empty recorded array (A rows={rec_A.shape[0]}, B rows={rec_B_val.shape[0]}) "
                          f"-- refusing to diff against an empty trajectory")
    if rec_A.shape[1] != rec_B_val.shape[1]:
        raise ValueError(f"column-count mismatch: A has {rec_A.shape[1]} columns, "
                          f"B has {rec_B_val.shape[1]} columns")

    n_cols = rec_A.shape[1]
    if column_labels is None:
        column_labels = _default_column_labels(n_cols)
    if len(column_labels) != n_cols:
        raise ValueError(f"column_labels has {len(column_labels)} entries but the recorded "
                          f"arrays have {n_cols} columns")

    if not np.all(np.isfinite(rec_A)) or not np.all(np.isfinite(rec_B_val)):
        raise ValueError("non-finite (NaN/inf) value in a recorded trajectory -- refusing to diff")

    t_A, t_B = rec_A[:, 0], rec_B_val[:, 0]
    for label, t in (("A", t_A), ("B", t_B)):
        dt = np.diff(t)
        if dt.size and np.any(dt <= 0.0):
            bad = int(np.argmax(dt <= 0.0))
            raise ValueError(
                f"timestamp column in recorded array {label} is not strictly increasing at row "
                f"{bad}->{bad + 1} (t={t[bad]!r} -> t={t[bad + 1]!r}, dt={dt[bad]!r}) -- this "
                f"indicates a duplicate, out-of-order, or overshoot row and must be understood "
                f"before any row-by-row diff is meaningful.")

    if rec_A.shape[0] != rec_B_val.shape[0]:
        raise ValueError(
            f"convention A and B produced different row counts (A={rec_A.shape[0]}, "
            f"B={rec_B_val.shape[0]}) -- refusing to truncate to the shorter grid and compare a "
            f"mismatched alignment; this must be understood (terminal timestamps, duplicate/"
            f"overshoot rows) before any row-by-row diff is meaningful.")

    n = rec_A.shape[0]
    t_diff = np.abs(t_A - t_B)
    if t_diff.max() > 0.0:
        raise ValueError(
            f"convention A and B timestamps are not identical row-for-row "
            f"(max |t_A - t_B| = {t_diff.max():.3e}) -- refusing to diff misaligned rows.")

    def _endpoints(t):
        dt = np.diff(t)
        return {
            "n_rows": int(t.shape[0]), "first_t": float(t[0]), "last_t": float(t[-1]),
            "dt_min": float(dt.min()) if dt.size else None,
            "dt_max": float(dt.max()) if dt.size else None,
            "dt_mean": float(dt.mean()) if dt.size else None,
        }

    abs_diff = np.abs(rec_A - rec_B_val)
    max_abs_diff_per_col = abs_diff.max(axis=0)
    first_differing_row = None
    for i in range(n):
        row = abs_diff[i].copy()
        row[0] = 0.0  # column 0 is time, already asserted exactly equal above
        if np.any(row > tol):
            first_differing_row = i
            break

    return {
        "window": window,
        "window_convention": window_convention,
        "column_labels": list(column_labels),
        "endpoints_A": _endpoints(t_A),
        "endpoints_B": _endpoints(t_B),
        "tolerance": tol,
        "max_abs_diff_per_column": dict(zip(column_labels, max_abs_diff_per_col.tolist())),
        "first_row_exceeding_tolerance_index": first_differing_row,
        "first_row_exceeding_tolerance_t": (float(t_A[first_differing_row])
                                             if first_differing_row is not None else None),
    }


def run_diagnostic(run_full_fn, split, out_base_dir, tol=1e-12, column_labels=None,
                    input_hashes=None):
    """Runs both passive-reference call conventions via the injected `run_full_fn` (production
    code passes `common.run_full`; tests inject a synthetic stub so no real solver is invoked),
    diffs their validation-leg trajectories with `compare_trajectories`, and -- only if that
    succeeds -- writes the raw arrays and then the JSON manifest. `out_base_dir` is the
    directory name to reserve (atomically, before either solver call); see `_reserve_output_dir`.
    Returns (manifest, out_dir)."""
    sfx = SPLIT_DEFS[split]["sfx"]
    val_start, val_end = VALIDATION_WINDOWS[sfx]
    dev_start, dev_end, internal_mark = dev_window_and_internal_mark(split)
    assert abs(internal_mark - val_start) < 1e-9, "internal_mark must equal val_start for ho2020_3way"
    assert abs(dev_end - val_end) < 1e-9, "dev_end must equal val_end for ho2020_3way"

    out_dir = _reserve_output_dir(out_base_dir)
    out_path = os.path.join(out_dir, "manifest.json")
    rec_A_path = os.path.join(out_dir, "rec_A.npy")
    rec_B_val_path = os.path.join(out_dir, "rec_B_validation_leg.npy")

    res_A, rec_A = run_full_fn("passive", t0=val_start, t1=val_end, record=True)
    assert res_A["ok"], "convention A run did not complete"

    res_B, rec_B = run_full_fn("passive", t0=dev_start, t1=dev_end, t_marks=[internal_mark], record=True)
    assert res_B["ok"], "convention B run did not complete"
    train_B = res_B["marks"][internal_mark]
    val_B = {k: res_B[k] - train_B[k] for k in ("Excess", "Age_Load")}

    mask_B_val = rec_B[:, 0] > internal_mark + 1e-9
    rec_B_val = rec_B[mask_B_val]

    diagnostics = compare_trajectories(rec_A, rec_B_val, column_labels=column_labels, tol=tol,
                                        window=[val_start, val_end], window_convention=WINDOW_CONVENTION)

    d_excess = res_A["Excess"] - val_B["Excess"]
    d_age = res_A["Age_Load"] - val_B["Age_Load"]

    manifest = {
        "question": "does convention A (direct one-year run_full call) and convention B "
                     "(cumulative two-year dev-window call, then mark-subtraction) produce the "
                     "same validation-leg passive trajectory and integrals, or does the extra "
                     "forced solver stop in B's stop schedule change the accepted trajectory",
        "split": split,
        "dev_window": [dev_start, dev_end], "internal_mark": internal_mark,
        "input_hashes": input_hashes or {},
        "convention_A": {"Excess": res_A["Excess"], "Age_Load": res_A["Age_Load"],
                          "stops": [val_start], "rows": int(rec_A.shape[0])},
        "convention_B": {"Excess": val_B["Excess"], "Age_Load": val_B["Age_Load"],
                          "whole_dev_window": {"Excess": res_B["Excess"], "Age_Load": res_B["Age_Load"]},
                          "train_leg": train_B,
                          "stops": [dev_start, internal_mark], "rows": int(rec_B_val.shape[0])},
        "delta_A_minus_B": {"Excess": d_excess, "Age_Load": d_age},
        **diagnostics,
        "raw_arrays_saved": True,
    }

    # Raw arrays FIRST, success manifest LAST: a manifest declaring `raw_arrays_saved: True`
    # must not be published before those writes have actually succeeded. Each write is still
    # independently exclusive, so a partial failure leaves whatever already succeeded on disk and
    # never reaches the manifest write.
    _write_new_npy(rec_A_path, rec_A)
    _write_new_npy(rec_B_val_path, rec_B_val)
    _write_new_json(out_path, manifest)

    return manifest, out_dir


def main():
    split = "ho2020_3way"

    inputs = {
        "passive_kernel_so": KERNELS["passive"],
        "forcing_series": SERIES,
    }
    input_hashes = {name: sha256(path) for name, path in inputs.items()}

    # Metadata-only kernel instantiation to read real output column names -- NOT a timestepped
    # run, not evidence, just introspection of what common.run_full's k.outputs() will contain.
    from kernel import Kernel
    _k = Kernel(KERNELS["passive"])
    _k.initialize()
    column_labels = ["t"] + list(_k.output_names)
    del _k

    print(f"split={split!r}  input hashes: {input_hashes}")
    print(f"window convention: {WINDOW_CONVENTION}")

    manifest, out_dir = run_diagnostic(run_full, split, _default_out_base_dir(),
                                        column_labels=column_labels, input_hashes=input_hashes)

    print(f"\n--- Final validation-leg integrals ---")
    print(f"A (direct one-year):           Excess={manifest['convention_A']['Excess']!r}  "
          f"Age_Load={manifest['convention_A']['Age_Load']!r}")
    print(f"B (cumulative, subtracted):    Excess={manifest['convention_B']['Excess']!r}  "
          f"Age_Load={manifest['convention_B']['Age_Load']!r}")
    print(f"A - B:                         dExcess={manifest['delta_A_minus_B']['Excess']!r}  "
          f"dAge_Load={manifest['delta_A_minus_B']['Age_Load']!r}")

    print(f"\n--- Row-by-row trajectory diff over the validation window ---")
    print(f"rows: A={manifest['convention_A']['rows']}  B(validation leg)={manifest['convention_B']['rows']}")
    print(f"endpoints A: {manifest['endpoints_A']}")
    print(f"endpoints B: {manifest['endpoints_B']}")
    tol = manifest["tolerance"]
    print(f"max |A - B| per output column: {manifest['max_abs_diff_per_column']}")
    if manifest["first_row_exceeding_tolerance_index"] is None:
        print(f"No column differs by more than the {tol:.0e} tolerance at any recorded row "
              f"in the validation window (this is a tolerance check, not a claim of exact "
              f"bit-for-bit equality).")
    else:
        i, t_at = manifest["first_row_exceeding_tolerance_index"], manifest["first_row_exceeding_tolerance_t"]
        print(f"A and B first exceed the {tol:.0e} tolerance at row {i} (t={t_at}).")

    print(f"\nWritten under: {out_dir}")


if __name__ == "__main__":
    main()
