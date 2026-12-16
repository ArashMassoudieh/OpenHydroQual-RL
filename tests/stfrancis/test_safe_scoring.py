"""Build-preparation checkpoint (2026-11-05 18:02): the real test run emitted zero-denominator
NaN/Inf RuntimeWarnings from score normalization (a zero passive reference dividing a candidate's
raw value). Fixed by common.rel() (explicit 0.0-vs-inf definition at den==0, never silent NaN)
and common.combine_J() (R==0 structurally excludes Age_rel's contribution, since 0*inf/0*nan is
NaN under IEEE 754 -- a plain `R*age_rel` would silently poison J even when the term is supposed
to be inactive). combine_J() raises rather than returning a non-finite score."""
import math
import os
import sys

import pytest

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)

from common import rel, combine_J  # noqa: E402


def test_rel_zero_over_zero_is_zero_not_nan():
    assert rel(0.0, 0.0) == 0.0


def test_rel_nonzero_over_zero_is_explicit_infinity_not_nan():
    assert rel(5.0, 0.0) == float("inf")


def test_rel_normal_division_unaffected():
    assert rel(3.0, 2.0) == 1.5


def test_combine_J_r_zero_ignores_an_infinite_age_rel():
    """The actual bug: 0.0 * float("inf") == nan in IEEE 754, so R==0 must structurally skip
    Age_rel's contribution rather than relying on multiplication by zero to suppress it."""
    J = combine_J(0.4, float("inf"), 0.0)
    assert J == 0.4
    assert math.isfinite(J)


def test_combine_J_r_zero_ignores_a_nan_age_rel():
    J = combine_J(0.4, float("nan"), 0.0)
    assert J == 0.4


def test_combine_J_normal_case():
    assert combine_J(0.5, 2.0, 1.0) == 2.5


def test_combine_J_raises_on_nonfinite_result_when_the_term_is_actually_active():
    with pytest.raises(ValueError, match="non-finite"):
        combine_J(0.4, float("inf"), 1.0)   # R != 0: Age_rel's inf genuinely poisons J


def test_combine_J_raises_if_excess_rel_itself_is_nonfinite():
    """Excess_rel is never weighted away (weight is always 1), so it can never be swallowed by
    an R==0 guard the way Age_rel can."""
    with pytest.raises(ValueError, match="non-finite"):
        combine_J(float("inf"), 0.0, 0.0)
