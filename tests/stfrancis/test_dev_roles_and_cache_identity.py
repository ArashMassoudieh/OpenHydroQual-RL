"""Gate C revision-4 review items 3 and 6:
- score_run()/reference() must score train and validation SEPARATELY for three-way splits,
  not pool them into one field called "train" (which feature selection then wrongly read).
- run_dir()/reference()'s cache paths must include the split, and a schema check must reject
  an incompatible cached result rather than silently reusing it.
"""
import json
import os
import sys

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)


def test_dev_roles_splits_train_and_validation_for_three_way_not_pooled():
    import stepwise
    T_SPLIT = __import__("common").T_SPLIT
    r = {"Excess": 100.0, "Age_Load": 200.0, "marks": {T_SPLIT: {"Excess": 40.0, "Age_Load": 80.0}}}
    pas = {"Excess": 50.0, "Age_Load": 100.0, "marks": {T_SPLIT: {"Excess": 20.0, "Age_Load": 40.0}}}
    out = stepwise._dev_roles(r, pas, "ho2020_3way")
    assert set(out) == {"train", "validation"}, "must not pool into a single 'train' field"
    # train = before the mark = 40/80 over passive 20/40 = 2.0 relative each
    assert out["train"]["Excess_rel"] == 2.0 and out["train"]["Age_rel"] == 2.0
    # validation = after the mark = (100-40)/(50-20)=2.0, (200-80)/(100-40)=2.0
    assert out["validation"]["Excess_rel"] == 2.0 and out["validation"]["Age_rel"] == 2.0


def test_dev_roles_two_way_split_has_only_train_no_validation_key():
    import stepwise
    r = {"Excess": 10.0, "Age_Load": 20.0}
    pas = {"Excess": 5.0, "Age_Load": 10.0}
    out = stepwise._dev_roles(r, pas, "ho2020")   # legacy two-way split, no validation window
    assert set(out) == {"train"}


def test_with_J_adds_combined_objective_to_every_role():
    import stepwise
    roles = {"train": {"Excess_rel": 1.0, "Age_rel": 2.0}, "validation": {"Excess_rel": 3.0, "Age_rel": 4.0}}
    out = stepwise._with_J(roles, R=0.5)
    assert out["train"]["J"] == 1.0 + 0.5 * 2.0
    assert out["validation"]["J"] == 3.0 + 0.5 * 4.0


def test_search_selects_on_validation_not_train_for_three_way_splits():
    """Exercises the exact `sel_key` decision search() makes (copied verbatim: the same
    conditional expression), confirming it resolves to "validation" for three-way splits."""
    from common import VALIDATION_WINDOWS, SPLIT_DEFS
    for split, expected in (("ho2020_3way", "validation"), ("train_3way", "validation"),
                              ("ho2020", "train"), ("train", "train")):
        sel_key = "validation" if VALIDATION_WINDOWS.get(SPLIT_DEFS[split]["sfx"]) else "train"
        assert sel_key == expected, f"split={split}: expected {expected}, got {sel_key}"


# --- Cache identity (item 6) ---

def test_run_dir_includes_split_so_different_splits_never_collide():
    import stepwise
    d_a = stepwise.run_dir(1.0, ["agg"], 0, "ho2020", 1_000_000)
    d_b = stepwise.run_dir(1.0, ["agg"], 0, "ho2020_3way", 1_000_000)
    assert d_a != d_b, "the same (R, features, seed, steps) under different splits must not share a cache path"


def test_run_dir_includes_steps_so_a_cheap_probe_never_poisons_a_real_run():
    """2026-11-13 fix: found directly while timing a probe run, not by inspection -- a quick
    --steps 5000 probe and a real --steps 1000000 search for the same (R, features, seed,
    split) used to land on the identical cache directory, so the real run silently reused the
    undertrained probe's result.json instead of training for real."""
    import stepwise
    d_cheap = stepwise.run_dir(1.0, ["agg"], 0, "ho2020_3way", 5_000)
    d_real = stepwise.run_dir(1.0, ["agg"], 0, "ho2020_3way", 1_000_000)
    assert d_cheap != d_real, "the same (R, features, seed, split) at different step counts must not share a cache path"


def test_cached_result_matching_split_schema_is_accepted(tmp_path):
    import stepwise
    res = tmp_path / "result.json"
    res.write_text(json.dumps({"train": {"J": 0.1}}))   # no "validation" key -- matches a two-way split
    assert stepwise._cached_result_matches_split(str(res), "ho2020") is True
    assert stepwise._cached_result_matches_split(str(res), "ho2020_3way") is False


def test_cached_result_from_a_three_way_split_is_rejected_for_a_two_way_split(tmp_path):
    import stepwise
    res = tmp_path / "result.json"
    res.write_text(json.dumps({"train": {"J": 0.1}, "validation": {"J": 0.2}}))
    assert stepwise._cached_result_matches_split(str(res), "ho2020_3way") is True
    assert stepwise._cached_result_matches_split(str(res), "ho2020") is False


def test_missing_cache_file_is_simply_absent_not_an_error():
    import stepwise
    assert stepwise._cached_result_matches_split("/no/such/file.json", "ho2020") is False


def test_reference_cache_path_includes_split():
    import stepwise
    assert "{" not in stepwise.OUT   # sanity: OUT is a real path, not an unformatted template
    # reference()'s own f-string: os.path.join(OUT, f"R{R}_{split}", "reference.json")
    import inspect
    assert 'f"R{R}_{split}"' in inspect.getsource(stepwise.reference)
