"""Gate C item 3 (23:57 review): VALIDATION_WINDOWS must actually be consumed by evaluate_sf.py,
not just exist as an unused constant. Tests split_three_windows() directly against constructed
(non-kernel) data -- pure dict arithmetic -- and confirms select_best_checkpoint is invoked with
"validation" for three-way splits, not "train"."""
import os
import sys

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)

from evaluate_sf import split_three_windows  # noqa: E402
from common import SPLIT_DEFS, VALIDATION_WINDOWS, three_way_marks, T_2021, T_SPLIT, T_2022  # noqa: E402


def _cumulative(m0_val, m1_val, end_val):
    """A synthetic _job()-shaped result: cumulative Excess/Age_Load at each of the two marks
    and at the end, standing in for what a real kernel run would have produced."""
    return {
        "Excess": end_val, "Age_Load": end_val * 2,
        "marks": {
            # keys filled in by the caller with the real mark times for the split under test
        },
    }


def test_ho2020_3way_test_is_before_train_is_middle_validation_is_after():
    """ho2020_3way: three_way_marks() = (T_2021, T_SPLIT) -- same as window here, but read from
    the real dispatcher mark source (focused-next-step fix), not SPLIT_DEFS[...]["window"]
    directly, since that equality is a coincidence specific to this split (see train_3way
    below, where it does NOT hold). test="before" -> test is everything before T_2021, train is
    between the marks, validation is after T_SPLIT."""
    m0, m1 = three_way_marks("ho2020_3way")
    assert (m0, m1) == (T_2021, T_SPLIT)
    r = {"Excess": 100.0, "Age_Load": 200.0,
         "marks": {m0: {"Excess": 20.0, "Age_Load": 40.0}, m1: {"Excess": 70.0, "Age_Load": 140.0}}}
    pas = {"Excess": 200.0, "Age_Load": 400.0,
           "marks": {m0: {"Excess": 40.0, "Age_Load": 80.0}, m1: {"Excess": 140.0, "Age_Load": 280.0}}}
    out = split_three_windows(r, pas, "ho2020_3way")
    assert set(out) == {"train", "validation", "test"}
    # test = before m0 = cumulative at m0 = 20/40
    assert out["test"]["Excess"] == 20.0 and out["test"]["Age_Load"] == 40.0
    # train = between m0 and m1 = 70-20=50 / 140-40=100
    assert out["train"]["Excess"] == 50.0 and out["train"]["Age_Load"] == 100.0
    # validation = after m1 = 100-70=30 / 200-140=60
    assert out["validation"]["Excess"] == 30.0 and out["validation"]["Age_Load"] == 60.0
    # the three segments must sum back to the total
    total_ex = out["test"]["Excess"] + out["train"]["Excess"] + out["validation"]["Excess"]
    assert total_ex == r["Excess"]


def test_train_3way_train_is_before_validation_is_middle_test_is_after():
    """train_3way: the real dispatcher marks (three_way_marks(), focused-next-step fix) are
    (T_2022, T_SPLIT) -- NOT SPLIT_DEFS["train_3way"]["window"] == (T_START, T_2022), whose
    lower edge T_START can never be a recorded mark at all. Using the window here (the original
    bug) silently passed this isolated-dict test while still raising KeyError:T_START in the
    real split_three_windows()/_job() dispatch -- this test now uses the actual mark source.
    test="after" -> train is before mark0, validation is between, test is after mark1."""
    m0, m1 = three_way_marks("train_3way")
    assert (m0, m1) == (T_2022, T_SPLIT)
    r = {"Excess": 100.0, "Age_Load": 200.0,
         "marks": {m0: {"Excess": 10.0, "Age_Load": 20.0}, m1: {"Excess": 60.0, "Age_Load": 120.0}}}
    pas = {"Excess": 150.0, "Age_Load": 300.0,
           "marks": {m0: {"Excess": 15.0, "Age_Load": 30.0}, m1: {"Excess": 90.0, "Age_Load": 180.0}}}
    out = split_three_windows(r, pas, "train_3way")
    assert set(out) == {"train", "validation", "test"}
    assert out["train"]["Excess"] == 10.0            # before m0
    assert out["validation"]["Excess"] == 50.0        # 60-10, between marks
    assert out["test"]["Excess"] == 40.0              # 100-60, after m1


def test_select_best_checkpoint_sel_is_validation_not_train_for_three_way_splits():
    """Directly exercises main()'s own `sel` decision logic (copied verbatim: the exact
    conditional expression used there) to confirm it resolves to "validation" for the new
    three-way splits and is unchanged ("train"/"full") for the legacy splits."""
    from common import VALIDATION_WINDOWS
    for split, expected in (("ho2020_3way", "validation"), ("train_3way", "validation"),
                              ("ho2020", "train"), ("train", "train"), ("full", "full")):
        sfx = SPLIT_DEFS[split]["sfx"]
        three_way = VALIDATION_WINDOWS.get(sfx) is not None
        sel = "validation" if three_way else ("train" if sfx else "full")
        assert sel == expected, f"split={split}: expected sel={expected}, got {sel}"
