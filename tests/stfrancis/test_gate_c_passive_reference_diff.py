"""Synthetic/behavioral tests for stfrancis/gate_c_passive_reference_diff.py, added in response
to the 2026-12-15 18:28 EST supervisor review, which correctly pointed out that the ~12:25 EST
source-only pass had only been verified by `py_compile` -- a syntax check, not evidence that its
fail-closed array-comparison logic actually catches what it claims to. No real kernel/solver is
invoked anywhere in this file: `compare_trajectories()` is a pure numpy function tested directly
with synthetic arrays, and `run_diagnostic()` is tested with an injected stub `run_full_fn` (the
same dependency-injection pattern test_gate_b_diagnostic_manifest.py uses for run_full/rollout).

Confirms: compare_trajectories fails closed (raises ValueError, never truncates/ignores) on
mismatched row counts, mismatched column counts, empty arrays, non-finite values, mismatched
timestamps, and non-monotone/duplicate/overshoot timestamps in either input; it reports (rather
than raises on) a value difference within tolerance, and correctly flags the first row whose
non-time columns exceed tolerance when one exists; its endpoint/cadence diagnostics are computed
correctly for a known synthetic grid. Confirms run_diagnostic reserves its output directory
atomically BEFORE either solver call (not after, as the prior version did), never overwrites or
deletes an existing same-day directory, and only writes the JSON manifest after both raw-array
writes have already succeeded -- a failure before or during those writes leaves no manifest."""
import json
import os
import sys

import numpy as np
import pytest

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)

import gate_c_passive_reference_diff as gcprd  # noqa: E402


def _grid(n, t0=0.0, dt=1 / 24, n_cols=3, fill=1.0):
    t = t0 + dt * np.arange(n)
    rest = np.full((n, n_cols - 1), fill)
    return np.column_stack([t, rest])


# --------------------------------------------------------------------- compare_trajectories

def test_rejects_empty_array():
    A = _grid(0)
    B = _grid(3)
    with pytest.raises(ValueError, match="empty"):
        gcprd.compare_trajectories(A, B)


def test_rejects_mismatched_row_counts():
    A = _grid(10)
    B = _grid(11)
    with pytest.raises(ValueError, match="row count"):
        gcprd.compare_trajectories(A, B)


def test_rejects_mismatched_column_counts():
    A = _grid(5, n_cols=3)
    B = _grid(5, n_cols=4)
    with pytest.raises(ValueError, match="column-count mismatch"):
        gcprd.compare_trajectories(A, B)


def test_rejects_column_labels_of_wrong_length():
    A = _grid(5, n_cols=3)
    B = _grid(5, n_cols=3)
    with pytest.raises(ValueError, match="column_labels"):
        gcprd.compare_trajectories(A, B, column_labels=["t", "only_one_more"])


def test_rejects_nonfinite_value_in_A():
    A = _grid(5)
    A[2, 1] = np.nan
    B = _grid(5)
    with pytest.raises(ValueError, match="non-finite"):
        gcprd.compare_trajectories(A, B)


def test_rejects_nonfinite_value_in_B():
    A = _grid(5)
    B = _grid(5)
    B[3, 2] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        gcprd.compare_trajectories(A, B)


def test_rejects_duplicate_timestamp_in_A():
    A = _grid(5)
    A[2, 0] = A[1, 0]  # duplicate row -- dt == 0 at that step
    B = _grid(5)
    with pytest.raises(ValueError, match="not strictly increasing"):
        gcprd.compare_trajectories(A, B)


def test_rejects_nonmonotone_timestamp_in_B():
    A = _grid(5)
    B = _grid(5)
    B[3, 0] = B[1, 0]  # goes backwards -- out-of-order row
    with pytest.raises(ValueError, match="not strictly increasing"):
        gcprd.compare_trajectories(A, B)


def test_rejects_overshoot_timestamp_row():
    """An 'overshoot' row -- one that jumps past where the next regular-cadence row should be,
    then the following row lands back on the regular cadence -- produces a non-monotone-looking
    dt sequence (a too-large step immediately followed by a too-small or negative one) and must
    be caught the same way as any other irregular timestamp, not silently diffed."""
    A = _grid(5)
    B = _grid(5)
    B[2, 0] = B[1, 0] + 1e-3  # tiny overshoot step
    B[3, 0] = B[2, 0] - 1e-6  # next row snaps back below the overshoot -> dt goes negative here
    with pytest.raises(ValueError, match="not strictly increasing"):
        gcprd.compare_trajectories(A, B)


def test_rejects_timestamp_grid_mismatch_same_length():
    A = _grid(5, t0=0.0)
    B = _grid(5, t0=0.01)  # same length, same cadence, offset start -- never aligns
    with pytest.raises(ValueError, match="not identical row-for-row"):
        gcprd.compare_trajectories(A, B)


def test_tolerance_boundary_exact_does_not_flag():
    # tol and fill are both exact powers of two so "diff == tol" holds bit-for-bit, not just
    # up to float rounding -- this isolates the strict-vs-non-strict boundary itself, which a
    # tol like 1e-9 cannot guarantee once added to a non-power-of-two value.
    tol = 2.0 ** -20
    A = _grid(5, n_cols=2, fill=0.0)
    B = A.copy()
    B[2, 1] = tol  # diff at this row is exactly tol, not exceeding it
    result = gcprd.compare_trajectories(A, B, tol=tol)
    assert result["first_row_exceeding_tolerance_index"] is None


def test_tolerance_exceeded_is_detected_and_located():
    tol = 1e-9
    A = _grid(6, n_cols=2, fill=1.0)
    B = A.copy()
    B[4, 1] = A[4, 1] + 10 * tol
    result = gcprd.compare_trajectories(A, B, tol=tol)
    assert result["first_row_exceeding_tolerance_index"] == 4
    assert result["first_row_exceeding_tolerance_t"] == pytest.approx(A[4, 0])


def test_time_column_differences_never_counted_against_tolerance():
    """Column 0 (time) is already asserted exactly equal upstream; the per-row tolerance check
    must not re-flag it even though it's included in max_abs_diff_per_column's indexing."""
    A = _grid(5, n_cols=2)
    B = A.copy()
    result = gcprd.compare_trajectories(A, B, tol=1e-15)
    assert result["first_row_exceeding_tolerance_index"] is None


def test_endpoints_and_cadence_reported_correctly():
    A = _grid(25, t0=100.0, dt=1 / 24, n_cols=2)
    B = A.copy()
    result = gcprd.compare_trajectories(A, B, column_labels=["t", "x"])
    eA = result["endpoints_A"]
    assert eA["n_rows"] == 25
    assert eA["first_t"] == pytest.approx(100.0)
    assert eA["last_t"] == pytest.approx(100.0 + 24 * (1 / 24))
    assert eA["dt_min"] == pytest.approx(1 / 24)
    assert eA["dt_max"] == pytest.approx(1 / 24)
    assert result["column_labels"] == ["t", "x"]
    assert set(result["max_abs_diff_per_column"]) == {"t", "x"}


def test_default_column_labels_used_when_not_supplied():
    A = _grid(5, n_cols=3)
    B = _grid(5, n_cols=3)
    result = gcprd.compare_trajectories(A, B)
    assert result["column_labels"] == ["t", "col1", "col2"]


# --------------------------------------------------------------------- run_diagnostic


def _stub_run_full_factory(n_val_rows=20, n_extra_row=0, excess_A=346.0, excess_B=346.0,
                            dt=1 / 24):
    """Builds a synthetic run_full_fn that mimics common.run_full's calling convention well
    enough for run_diagnostic, without touching any real kernel. Convention A's call (t0=val_
    start, t1=val_end, no t_marks) gets a plain record of length n_val_rows (+ n_extra_row, to
    let a test induce the very row-count mismatch this function is meant to catch). Convention
    B's call (t0=dev_start, t1=dev_end, t_marks=[internal_mark]) gets a record covering BOTH a
    training leg (same length as the validation leg, for simplicity) and the validation leg, so
    that masking by `t > internal_mark` recovers exactly the validation-leg rows."""
    def stub(kind, params=None, policy=None, dt=dt, record=False, t0=None, t1=None,
             t_mark=None, t_marks=None):
        assert kind == "passive"
        if not t_marks:  # convention A
            n = n_val_rows + n_extra_row
            t = t0 + dt * (np.arange(n) + 1)
            rec = np.column_stack([t, np.full(n, 1.0)])
            res = {"ok": True, "Excess": excess_A, "Age_Load": 400.0}
            return res, rec
        # convention B: training leg [t0, internal_mark], then validation leg (internal_mark, t1]
        internal_mark = t_marks[0]
        n_train = n_val_rows
        t_train = t0 + dt * (np.arange(n_train) + 1)
        t_val = internal_mark + dt * (np.arange(n_val_rows) + 1)
        t_all = np.concatenate([t_train, t_val])
        rec = np.column_stack([t_all, np.full(t_all.shape[0], 1.0)])
        res = {"ok": True, "Excess": excess_B * 2, "Age_Load": 800.0,
               "marks": {internal_mark: {"Excess": excess_B, "Age_Load": 400.0}}}
        return res, rec
    return stub


def test_run_diagnostic_writes_manifest_and_raw_arrays(tmp_path):
    stub = _stub_run_full_factory()
    manifest, out_dir = gcprd.run_diagnostic(stub, "ho2020_3way", str(tmp_path / "base"))
    assert os.path.isdir(out_dir)
    assert os.path.exists(os.path.join(out_dir, "manifest.json"))
    assert os.path.exists(os.path.join(out_dir, "rec_A.npy"))
    assert os.path.exists(os.path.join(out_dir, "rec_B_validation_leg.npy"))
    with open(os.path.join(out_dir, "manifest.json")) as f:
        on_disk = json.load(f)
    assert on_disk["raw_arrays_saved"] is True
    assert on_disk == manifest


def test_run_diagnostic_reserves_output_dir_before_any_solver_call(tmp_path):
    base = str(tmp_path / "base")
    seen_dir_exists_at_first_call = []

    def tracking_stub(kind, **kwargs):
        seen_dir_exists_at_first_call.append(os.path.isdir(base))
        return _stub_run_full_factory()(kind, **kwargs)

    gcprd.run_diagnostic(tracking_stub, "ho2020_3way", base)
    assert seen_dir_exists_at_first_call[0] is True


def test_run_diagnostic_never_overwrites_existing_same_day_dir(tmp_path):
    base = str(tmp_path / "base")
    os.mkdir(base)
    sentinel = os.path.join(base, "do_not_touch.txt")
    with open(sentinel, "w") as f:
        f.write("archived evidence")

    stub = _stub_run_full_factory()
    manifest, out_dir = gcprd.run_diagnostic(stub, "ho2020_3way", base)

    assert out_dir != base
    assert out_dir == base + "_2"
    # the pre-existing directory and its contents must be untouched, never moved or removed
    assert os.path.exists(sentinel)
    with open(sentinel) as f:
        assert f.read() == "archived evidence"


def test_run_diagnostic_raises_and_writes_nothing_on_row_count_mismatch(tmp_path):
    base = str(tmp_path / "base")
    stub = _stub_run_full_factory(n_val_rows=20, n_extra_row=1)  # A gets one extra row vs B
    with pytest.raises(ValueError, match="row count"):
        gcprd.run_diagnostic(stub, "ho2020_3way", base)
    # the directory was reserved (as it must be, before the solver calls), but no manifest or
    # raw array should exist once the comparison itself fails
    assert os.path.isdir(base)
    assert os.listdir(base) == []


def test_run_diagnostic_manifest_not_written_if_a_raw_write_fails(tmp_path, monkeypatch):
    base = str(tmp_path / "base")
    stub = _stub_run_full_factory()

    real_write_new_npy = gcprd._write_new_npy
    calls = {"n": 0}

    def flaky_write_new_npy(path, array):
        calls["n"] += 1
        if calls["n"] == 2:  # fail on the second raw-array write (rec_B_val)
            raise OSError("simulated disk failure")
        return real_write_new_npy(path, array)

    monkeypatch.setattr(gcprd, "_write_new_npy", flaky_write_new_npy)

    with pytest.raises(OSError, match="simulated disk failure"):
        gcprd.run_diagnostic(stub, "ho2020_3way", base)

    out_dir = base  # first (only) reservation
    assert os.path.exists(os.path.join(out_dir, "rec_A.npy"))  # first write succeeded
    assert not os.path.exists(os.path.join(out_dir, "rec_B_validation_leg.npy"))
    assert not os.path.exists(os.path.join(out_dir, "manifest.json"))  # never published


def test_run_diagnostic_passes_through_column_labels(tmp_path):
    base = str(tmp_path / "base")
    stub = _stub_run_full_factory()
    manifest, _ = gcprd.run_diagnostic(stub, "ho2020_3way", base, column_labels=["t", "Excess_like"])
    assert manifest["column_labels"] == ["t", "Excess_like"]


def test_reserve_output_dir_allocates_sequential_names_without_deleting(tmp_path):
    base = str(tmp_path / "day")
    d1 = gcprd._reserve_output_dir(base)
    d2 = gcprd._reserve_output_dir(base)
    d3 = gcprd._reserve_output_dir(base)
    assert [d1, d2, d3] == [base, base + "_2", base + "_3"]
    assert all(os.path.isdir(d) for d in (d1, d2, d3))
