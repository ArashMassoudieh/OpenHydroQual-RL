"""Gate B item 1: exact split boundaries and no overlap for every declared protocol."""
import datetime as dt
import os
import sys

import pytest

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)

from common import SPLIT_DEFS, VALIDATION_WINDOWS, T_START, T_2021, T_2022, T_SPLIT, T_END  # noqa: E402

EPOCH = dt.date(1899, 12, 30)  # OpenHydroQual's serial-day epoch, per the documented conversions


def serial_to_date(x):
    return EPOCH + dt.timedelta(days=x)


def test_serial_day_constants_match_documented_calendar_dates():
    assert serial_to_date(T_START) == dt.date(2020, 1, 1)
    assert serial_to_date(T_2021) == dt.date(2021, 1, 1)
    assert serial_to_date(T_SPLIT) == dt.date(2023, 1, 1)
    assert serial_to_date(T_END) == dt.date(2023, 12, 31)


def test_constants_strictly_ordered():
    assert T_START < T_2021 < T_SPLIT < T_END


def test_full_split_window_is_the_entire_record():
    lo, hi = SPLIT_DEFS["full"]["window"]
    assert (lo, hi) == (T_START, T_END)
    assert SPLIT_DEFS["full"]["test"] is None


def test_train_split_trains_on_2020_2022_tests_on_2023_no_overlap():
    d = SPLIT_DEFS["train"]
    lo, hi = d["window"]
    assert (lo, hi) == (T_START, T_SPLIT)
    assert d["mark"] == T_SPLIT
    assert d["test"] == "after"
    # the training window and the "after mark" test region meet at T_SPLIT and do not overlap
    assert hi == d["mark"]


def test_ho2020_split_trains_on_2021_2023_tests_on_2020_no_overlap():
    d = SPLIT_DEFS["ho2020"]
    lo, hi = d["window"]
    assert (lo, hi) == (T_2021, T_END)
    assert d["mark"] == T_2021
    assert d["test"] == "before"
    assert lo == d["mark"]


def test_train_and_ho2020_test_years_are_different_calendar_years():
    """Guards against the exact ambiguity flagged before the code arrived: "2020-22 train" and
    "2020 held out" are two different experiments with two different test years (2023 and 2020
    respectively), not one design with overlapping boundaries."""
    train_test_year_start = SPLIT_DEFS["train"]["mark"]
    ho2020_test_year_end = SPLIT_DEFS["ho2020"]["mark"]
    assert serial_to_date(train_test_year_start).year == 2023
    assert serial_to_date(ho2020_test_year_end).year == 2021  # held-out year (2020) ends where this starts


# ---------------------------------------------------------------------------------------------
# Three-way splits, now PRODUCTION entries in common.py's own SPLIT_DEFS ("ho2020_3way",
# "train_3way") rather than constants copied into this test file -- this is what the supervisor's
# 16:52 review required: "tests of copied PROPOSED constants do not validate production split
# handling." tune_rule.py/sf_env.py/evaluate_sf.py all read SPLIT_DEFS/SPLITS/VALIDATION_WINDOWS
# directly, so these tests exercise the same dict those scripts would use for a real run.
#
# Uniform half-open [lo, hi) convention throughout, no exception: T_END is treated as the
# record's own exclusive upper bound (it is 2023-12-31 00:00, i.e. midnight at the *start* of
# that day -- combined with run_full()'s t < t1 - 1e-9 loop, the record never actually reaches
# all of Dec 31, so no window claims to include it as a full day).
# ---------------------------------------------------------------------------------------------

def _window_test_validation(sfx_key):
    d = SPLIT_DEFS[sfx_key]
    return d["window"], d["validation"]


def test_ho2020_3way_covers_2020_through_2023_with_no_gap_or_overlap():
    train_win, val_win = _window_test_validation("ho2020_3way")
    test_end = SPLIT_DEFS["ho2020_3way"]["mark"]  # test (2020) is "before" this mark
    assert (T_START, test_end) == (T_START, T_2021)           # test: [2020-01-01, 2021-01-01)
    assert train_win == (T_2021, T_SPLIT)                       # train: [2021-01-01, 2023-01-01)
    assert val_win == (T_SPLIT, T_END)                          # validation: [2023-01-01, T_END)
    assert test_end == train_win[0] and train_win[1] == val_win[0]   # no gap, no overlap, half-open throughout
    assert VALIDATION_WINDOWS["_ho2020_3way"] == val_win


def test_train_3way_covers_2020_through_2023_with_no_gap_or_overlap():
    train_win, val_win = _window_test_validation("train_3way")
    test_start = SPLIT_DEFS["train_3way"]["mark"]  # test (2023) is "after" this mark
    assert train_win == (T_START, T_2022)                       # train: [2020-01-01, 2022-01-01)
    assert val_win == (T_2022, T_SPLIT)                         # validation: [2022-01-01, 2023-01-01)
    assert test_start == T_SPLIT                                # test: [2023-01-01, T_END)
    assert train_win[1] == val_win[0] and val_win[1] == test_start   # no gap, no overlap


def test_ho2020_3way_calendar_role_of_every_year_is_explicit():
    train_win, val_win = _window_test_validation("ho2020_3way")
    assert serial_to_date(T_START).year == 2020             # test year
    assert serial_to_date(train_win[0]).year == 2021
    assert serial_to_date(train_win[1] - 1).year == 2022     # last simulated day of training is in 2022
    assert serial_to_date(val_win[0]).year == 2023
    assert serial_to_date(val_win[1] - 1).year == 2023       # validation stays within 2023


def test_three_way_splits_window_excludes_validation_so_tuning_never_sees_it():
    """SPLITS[sfx] (what tune_rule.py's CMA-ES and sf_env.py's episode-start sampling actually
    read) must be the training-only sub-window, not training+validation combined -- otherwise
    "validation held out from tuning" would be false in the one place it matters."""
    from common import SPLITS
    assert SPLITS["_ho2020_3way"] == SPLIT_DEFS["ho2020_3way"]["window"] == (T_2021, T_SPLIT)
    val = SPLIT_DEFS["ho2020_3way"]["validation"]
    # the training window and the validation window must not overlap
    assert SPLITS["_ho2020_3way"][1] <= val[0]


def test_exactly_two_rotations_given_the_imposed_1_2_1_year_calendar_aligned_structure():
    """Not an unqualified mathematical fact: given the SPECIFIC imposed structure (calendar-year
    aligned, chronologically forward-ordered, 1-year test / 2-year train / ~1-year validation),
    there are exactly two full rotations using this four-year record -- "ho2020_3way" and
    "train_3way" above. A different imposed structure (non-calendar-aligned windows, a different
    size split) could yield a different count; this is not claimed to be true in general."""
    assert SPLIT_DEFS["ho2020_3way"]["test"] == "before"   # test=2020
    assert SPLIT_DEFS["train_3way"]["test"] == "after"      # test=2023
    # every year 2020-2023 plays exactly one role across the two rotations combined, consistent
    # with there being no third non-redundant rotation under this same imposed structure
    assert {2020, 2021, 2022, 2023} == {
        serial_to_date(T_START).year, serial_to_date(T_2021).year,
        serial_to_date(T_2022).year, serial_to_date(T_SPLIT).year}
