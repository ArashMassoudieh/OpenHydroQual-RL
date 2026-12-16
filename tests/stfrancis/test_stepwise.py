"""Regression tests for stepwise.py's update_selection_state(), revision 2 (per the 23:57
review): frozen_selected (renamed from best_selected) must track the true running argmin of
train_J, independent of whether min_gain was cleared -- min_gain/patience control stopping only.
Covers the archived-sequence regression plus the explicitly requested edge cases: a <1%
improvement, no improving candidate at all, and a zero reference J."""
import os
import sys

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)

from stepwise import update_selection_state  # noqa: E402

ARCHIVED_SEQUENCE = [
    ("agg", 0.12556), ("rain_12_24h", 0.09801), ("rain_1_3d", 0.10432), ("ihat", 0.07626),
    ("pond", 0.06478), ("rain_past_24h", 0.05691), ("rain_3_7d", 0.04970), ("rain_3_12h", 0.04108),
    ("rain_0_3h", 0.05296), ("outflow", 0.09381),
]
REFERENCE_TRAIN_J = 0.13115535485153615


def _state(best=REFERENCE_TRAIN_J):
    return {"selected": [], "frozen_selected": [], "best": best, "stale": 0}


def test_fixed_bookkeeping_recovers_the_eight_feature_prefix_not_all_ten():
    state = _state()
    for feature, train_j in ARCHIVED_SEQUENCE:
        state, stop = update_selection_state(state, feature, train_j, min_gain=0.01, patience=2)
        if stop:
            break
    assert state["frozen_selected"] == ["agg", "rain_12_24h", "rain_1_3d", "ihat", "pond",
                                          "rain_past_24h", "rain_3_7d", "rain_3_12h"]
    assert len(state["frozen_selected"]) == 8
    assert len(state["selected"]) == 10   # full trace still grows through the regressing rounds


def test_stopping_fires_after_patience_consecutive_non_improving_rounds():
    state = _state()
    stops = []
    for feature, train_j in ARCHIVED_SEQUENCE:
        state, stop = update_selection_state(state, feature, train_j, min_gain=0.01, patience=2)
        stops.append(stop)
    assert stops == [False] * 8 + [False, True]


def test_a_single_bad_round_does_not_stop_the_search_immediately():
    state = _state()
    for feature, train_j in ARCHIVED_SEQUENCE[:3]:
        state, stop = update_selection_state(state, feature, train_j, min_gain=0.01, patience=2)
    assert stop is False
    assert state["stale"] == 1


def test_improvement_below_min_gain_still_updates_frozen_selected():
    """The core revision-2 fix: min_gain/patience control STOPPING only. A genuine improvement
    (train_j < best) below the min_gain threshold must still become the new frozen_selected --
    the prior version would have left frozen_selected stale here, incorrectly."""
    state = _state(best=0.10)
    state, stop = update_selection_state(state, "featA", 0.0995, min_gain=0.05, patience=5)
    # gain = 1 - 0.0995/0.10 = 0.5%, well below the 5% min_gain -- but 0.0995 < 0.10 is a real improvement
    assert stop is False          # patience not exhausted
    assert state["stale"] == 1    # this round didn't clear min_gain, so it does count as "stale"
    assert state["best"] == 0.0995
    assert state["frozen_selected"] == ["featA"]   # still recorded as the new best, despite small gain


def test_no_improving_candidate_ever_leaves_frozen_selected_empty():
    """If round 1 itself is worse than the reference, frozen_selected must stay empty -- not
    contain a feature that never actually improved on anything."""
    state = _state(best=0.05)
    state, stop = update_selection_state(state, "featA", 0.08, min_gain=0.01, patience=1)
    assert state["frozen_selected"] == []
    assert state["best"] == 0.05   # unchanged, since 0.08 is not an improvement
    assert stop is True            # patience=1, one non-improving round is already enough


def test_zero_reference_j_does_not_divide_by_zero():
    """A reference J of exactly 0 (a hypothetical perfect baseline) must not crash; any finite
    train_j there is treated as not an improvement (can't do better than 0 in this metric)."""
    state = _state(best=0.0)
    state, stop = update_selection_state(state, "featA", 0.01, min_gain=0.01, patience=1)
    assert state["best"] == 0.0
    assert state["frozen_selected"] == []
    assert stop is True


def test_empty_or_all_failed_candidate_pool_is_search_level_not_this_functions_concern():
    """search() itself guards the "every candidate failed this round" case (an empty `table`)
    before ever calling update_selection_state -- documented here so the split of
    responsibility is explicit: this function assumes it is always called with a real
    (feature, train_j) pair; search()'s own `if not table: break` (see stepwise.py) is what
    handles the degenerate zero-candidates case."""
    import inspect
    from stepwise import search
    assert "if not table" in inspect.getsource(search), (
        "search() must guard the empty-candidate-table case before calling update_selection_state")
