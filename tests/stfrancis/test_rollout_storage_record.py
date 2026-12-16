"""Codex's 2 Dec ~23:39 EST / 3 Dec 05:39 EST review: rollout()'s record=True branch only
ever captured one of common.OUT_NAMES's five storage compartments ("pond"), so no existing
diagnostic could rule out water being retained in the other four (eng, native, cb, agg) instead
of actually being managed better. This is instrumentation preparation only -- it adds recording
capacity and tests it against FakeKernel's synthetic, fixed outputs; it does not run the real
kernel, does not alter dynamics/reward/actions, and does not execute the real selected-checkpoint
diagnostic (that remains a separate, explicitly proposed, not-yet-authorized bounded re-run).

FakeKernel.outputs() (conftest.py) returns np.arange(len(output_names)) + 1.0, constant at every
call regardless of t/opening. Given OUT_NAMES's fixed insertion order (pond, eng, native, cb, agg,
outflow, weir, valve), that is pond=1.0, eng=2.0, native=3.0, cb=4.0, agg=5.0, outflow=6.0,
weir=7.0, valve=8.0 -- independently recomputed here, not assumed, so a column swap/off-by-one
in evaluate_sf.rollout()'s record row is caught directly, not inferred from physically plausible
output."""
import os
import sys

import numpy as np
import pytest

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)

from common import T_START, T_2021, T_SPLIT, T_END  # noqa: E402

EXPECTED_OUTPUT_VALUE = {"pond": 1.0, "eng": 2.0, "native": 3.0, "cb": 4.0, "agg": 5.0,
                         "outflow": 6.0, "weir": 7.0, "valve": 8.0}


def _assert_output_order_assumption_holds():
    """Guards the module docstring's claim against OUT_NAMES ever being reordered without
    updating this test -- if it fails, EXPECTED_OUTPUT_VALUE (and the column checks below) are
    stale, not the production code."""
    import common
    from conftest import FakeKernel
    k = FakeKernel("passive")
    ix = common.out_index(k)
    o = k.outputs()
    for key, expected in EXPECTED_OUTPUT_VALUE.items():
        assert o[ix[key]] == expected, f"{key}: expected {expected}, FakeKernel/OUT_NAMES give {o[ix[key]]}"


def test_output_order_assumption():
    _assert_output_order_assumption_holds()


@pytest.fixture
def fake_kernel(monkeypatch):
    import sf_env
    from conftest import FakeKernel
    monkeypatch.setattr(sf_env, "Kernel", FakeKernel)
    return FakeKernel


def test_record_columns_constant_matches_actual_row_width(fake_kernel):
    """Structural sentinel: evaluate_sf.RECORD_COLUMNS must have exactly as many names as
    rollout(record=True) actually returns per row -- catches a future edit that adds/removes a
    recorded field without updating the documented layout."""
    import evaluate_sf
    out, rec = evaluate_sf.rollout(1.0, ckpt=None, split="ho2020", dev_only=True, record=True)
    assert rec.ndim == 2 and rec.shape[0] > 0, "expected at least one recorded row"
    assert rec.shape[1] == len(evaluate_sf.RECORD_COLUMNS), (
        f"row width {rec.shape[1]} != len(RECORD_COLUMNS)={len(evaluate_sf.RECORD_COLUMNS)}")
    assert set(evaluate_sf.RECORD_UNITS) == set(evaluate_sf.RECORD_COLUMNS), \
        "RECORD_UNITS must document exactly the columns RECORD_COLUMNS names, no more, no fewer"


def test_pond_column_unchanged_at_index_6_for_backward_compatibility(fake_kernel):
    """make_paper.py:67-68 indexes rec[:, 6] for "pond" positionally. This must never move --
    confirms the pre-existing columns (0-8) are untouched by the 3 Dec extension."""
    import evaluate_sf
    assert evaluate_sf.RECORD_COLUMNS[:9] == [
        "t", "opening", "u_rule", "outflow", "weir", "valve", "pond", "dExcess", "dAge"]
    out, rec = evaluate_sf.rollout(1.0, ckpt=None, split="ho2020", dev_only=True, record=True)
    assert np.all(rec[:, 6] == EXPECTED_OUTPUT_VALUE["pond"])


def test_four_new_storage_columns_hold_the_correctly_named_compartment_not_a_swap(fake_kernel):
    """The actual regression this instrumentation exists to make possible: eng/native/cb/agg
    must each read from THEIR OWN env.ix entry, not from each other's or from an unrelated flow
    term -- a column swap would silently corrupt any future five-compartment diagnostic."""
    import evaluate_sf
    out, rec = evaluate_sf.rollout(1.0, ckpt=None, split="ho2020", dev_only=True, record=True)
    for name in ("eng", "native", "cb", "agg"):
        col = evaluate_sf.RECORD_COLUMNS.index(name)
        assert np.all(rec[:, col] == EXPECTED_OUTPUT_VALUE[name]), (
            f"column {col} ({name}): expected constant {EXPECTED_OUTPUT_VALUE[name]}, "
            f"got {np.unique(rec[:, col])}")
    # And none of the four accidentally duplicates pond's or each other's value, which a
    # same-value fixture could not otherwise catch (FakeKernel's values are all distinct by
    # construction, so an accidental duplicate column index would show up here as an equal pair).
    vals = [EXPECTED_OUTPUT_VALUE[n] for n in ("pond", "eng", "native", "cb", "agg")]
    assert len(set(vals)) == 5


def test_record_time_column_matches_every_t_actually_simulated(monkeypatch):
    """Time-alignment sentinel: rec[:, 0] must equal exactly the sequence of t values run_to()
    was actually called with, in the same order -- not a resampled/offset/reversed series."""
    import conftest as conftest_mod

    class SentinelKernel(conftest_mod.FakeKernel):
        seen_times = []

        def run_to(self, t):
            SentinelKernel.seen_times.append(float(t))
            return super().run_to(t)

    SentinelKernel.seen_times = []
    import sf_env
    monkeypatch.setattr(sf_env, "Kernel", SentinelKernel)
    import evaluate_sf
    out, rec = evaluate_sf.rollout(1.0, ckpt=None, split="ho2020", dev_only=True, record=True)
    assert rec[:, 0].tolist() == SentinelKernel.seen_times, \
        "recorded t column diverges from the actual run_to() call sequence"


def test_record_terminal_row_is_the_last_actually_simulated_step(monkeypatch):
    """Terminal-value sentinel: the LAST row of the record must correspond to the LAST step
    actually simulated (not e.g. a stale/duplicated row from an earlier mark), confirmed against
    the sentinel's own call count, not inferred from the value alone."""
    import conftest as conftest_mod

    class SentinelKernel(conftest_mod.FakeKernel):
        seen_times = []

        def run_to(self, t):
            SentinelKernel.seen_times.append(float(t))
            return super().run_to(t)

    SentinelKernel.seen_times = []
    import sf_env
    monkeypatch.setattr(sf_env, "Kernel", SentinelKernel)
    import evaluate_sf
    out, rec = evaluate_sf.rollout(1.0, ckpt=None, split="train", dev_only=True, record=True)
    assert rec[-1, 0] == SentinelKernel.seen_times[-1]
    assert rec.shape[0] == len(SentinelKernel.seen_times)


def test_record_true_still_never_simulates_the_sealed_test_calendar_range(monkeypatch):
    """Adding the four new columns must not weaken the existing dev_only guarantee (Gate C
    items 2/3): record=True must never cause a t inside the sealed test window to be simulated.
    Mirrors test_dev_only_suppression.py's sentinel exactly, with record=True added."""
    import conftest as conftest_mod

    class SentinelKernel(conftest_mod.FakeKernel):
        seen_times = []

        def run_to(self, t):
            SentinelKernel.seen_times.append(float(t))
            return super().run_to(t)

    SentinelKernel.seen_times = []
    import sf_env
    monkeypatch.setattr(sf_env, "Kernel", SentinelKernel)
    import evaluate_sf
    out, rec = evaluate_sf.rollout(1.0, ckpt=None, split="ho2020", dev_only=True, record=True)
    bad = [t for t in SentinelKernel.seen_times if T_START <= t < T_2021]
    assert bad == [], f"record=True simulated {len(bad)} timestamps inside the sealed test window"
    # split="ho2020" has test="before": the dev run covers [T_2021, T_END], i.e. the recorded
    # rows start AT T_2021, not before it -- the exclusion zone is [T_START, T_2021), checked above.
    assert np.all(rec[:, 0] >= T_2021)


def test_record_true_on_three_way_split_also_never_touches_sealed_test(monkeypatch):
    """Same guarantee on a three-way split (test window differs from the plain ho2020/train
    splits), since the diagnostic manifest proposal targets ho2020_3way specifically. ho2020_3way
    has test="before" (test year 2020 precedes train/validation, test_validation_window_wiring.py
    confirms): the sealed window is [T_START, T_2021), and dev_only's covered span is
    [T_2021, T_END] with T_SPLIT only the INTERNAL train/validation boundary inside that span,
    not its end -- so rows legitimately continue past T_SPLIT; the sealed check is against
    T_2021, not T_SPLIT (confirmed against three_way_marks/dev_window_and_internal_mark directly,
    not assumed from the two-way "train" case's different exclusion zone)."""
    import common
    assert common.three_way_marks("ho2020_3way") == (T_2021, T_SPLIT)
    import conftest as conftest_mod

    class SentinelKernel(conftest_mod.FakeKernel):
        seen_times = []

        def run_to(self, t):
            SentinelKernel.seen_times.append(float(t))
            return super().run_to(t)

    SentinelKernel.seen_times = []
    import sf_env
    monkeypatch.setattr(sf_env, "Kernel", SentinelKernel)
    import evaluate_sf
    out, rec = evaluate_sf.rollout(1.0, ckpt=None, split="ho2020_3way", dev_only=True, record=True)
    bad = [t for t in SentinelKernel.seen_times if T_START <= t < T_2021]
    assert bad == [], f"record=True on ho2020_3way simulated {len(bad)} timestamps inside sealed 2020"
    assert np.all(rec[:, 0] >= T_2021)
    assert "marks" in out and set(out["marks"]) == {T_SPLIT}
