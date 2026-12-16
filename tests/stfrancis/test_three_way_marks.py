"""Gate C revision-4 review item 2: SPLIT_DEFS[split]["window"] is NOT a valid source of marks
for train_3way (its window's lower edge is T_START, the record's own global start, which can
never be recorded as a reached mark). three_way_marks()/dev_window_and_internal_mark() are the
corrected, explicit replacements -- tested directly against both splits."""
import os
import sys

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)

from common import (three_way_marks, dev_window_and_internal_mark,  # noqa: E402
                     T_START, T_2021, T_2022, T_SPLIT, T_END)


def test_ho2020_3way_marks_are_T2021_and_TSPLIT():
    assert three_way_marks("ho2020_3way") == (T_2021, T_SPLIT)


def test_train_3way_marks_are_T2022_and_TSPLIT_not_TSTART():
    """The actual bug: window=(T_START, T_2022) must NOT yield T_START as a mark."""
    marks = three_way_marks("train_3way")
    assert T_START not in marks, "T_START can never be a reached mark -- this was the real bug"
    assert marks == (T_2022, T_SPLIT)


def test_two_way_splits_reject_three_way_marks():
    import pytest
    for split in ("full", "train", "ho2020"):
        with pytest.raises(ValueError):
            three_way_marks(split)


def test_ho2020_3way_dev_window_excludes_test_and_marks_train_validation_boundary():
    """test="before": dev window = [T_2021, T_END) (train+validation), internal mark = T_SPLIT
    (where train ends and validation begins)."""
    dev_start, dev_end, internal = dev_window_and_internal_mark("ho2020_3way")
    assert (dev_start, dev_end, internal) == (T_2021, T_END, T_SPLIT)
    assert dev_start > T_START   # the sealed test year (2020) is excluded


def test_train_3way_dev_window_excludes_test_and_marks_train_validation_boundary():
    """test="after": dev window = [T_START, T_SPLIT) (train+validation), internal mark = T_2022."""
    dev_start, dev_end, internal = dev_window_and_internal_mark("train_3way")
    assert (dev_start, dev_end, internal) == (T_START, T_SPLIT, T_2022)
    assert dev_end < T_END   # the sealed test year (2023) is excluded


def test_internal_mark_is_strictly_inside_the_dev_window():
    for split in ("ho2020_3way", "train_3way"):
        lo, hi, mark = dev_window_and_internal_mark(split)
        assert lo < mark < hi
