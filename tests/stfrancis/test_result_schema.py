"""Gate B item 9: result-schema validation for every generated JSON. Validates the actual
archived files (real files, not fixtures) against the schema their producers
(tune_rule.py, evaluate_sf.py) are expected to write, per stfrancis/README.md and direct
reading of those scripts."""
import glob
import json
import os

import pytest

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    "stfrancis", "results")


def _load(pattern):
    paths = sorted(glob.glob(os.path.join(RES, pattern)))
    if not paths:
        pytest.skip(f"no archived files matching {pattern} under {RES}")
    return [(p, json.load(open(p))) for p in paths]


@pytest.mark.parametrize("pattern", ["passive.json", "passive_train.json", "passive_ho2020.json"])
def test_passive_json_schema(pattern):
    for path, d in _load(pattern):
        assert set(d) == {"Excess", "Age_Load"}, path
        assert isinstance(d["Excess"], (int, float)) and d["Excess"] >= 0, path
        assert isinstance(d["Age_Load"], (int, float)) and d["Age_Load"] >= 0, path


@pytest.mark.parametrize("pattern", ["rule_R0*.json", "rule_R1*.json"])
def test_rule_json_schema(pattern):
    for path, d in _load(pattern):
        assert {"params", "J", "Excess", "Age_Load", "R", "Excess_rel", "Age_rel", "minutes"} <= set(d), path
        assert set(d["params"]) == {"S", "I0", "tau_k"}, path
        for k in ("S", "I0", "tau_k"):
            assert d["params"][k] > 0, (path, k)
        assert d["J"] >= 0, path


@pytest.mark.parametrize("pattern", ["orifice_R0*.json", "orifice_R1*.json"])
def test_orifice_json_schema(pattern):
    for path, d in _load(pattern):
        assert {"opening", "J", "Excess", "Age_Load", "sweep", "R", "Excess_rel", "Age_rel",
                "minutes"} <= set(d), path
        assert 0.0 <= d["opening"], path
        assert isinstance(d["sweep"], list) and len(d["sweep"]) > 0, path
        for row in d["sweep"]:
            assert len(row) == 2, path  # [opening, J]


@pytest.mark.parametrize("pattern", ["eval_R0*.json", "eval_R1*.json"])
def test_eval_json_schema(pattern):
    for path, d in _load(pattern):
        assert isinstance(d, list) and len(d) >= 1, path
        for row in d:
            assert "policy" in row, path
            assert "failed" in row, path
            if not row["failed"]:
                for window in ("train", "test") if "train" in row or "test" in row else ():
                    w = row[window]
                    assert {"J", "Excess", "Age_Load"} <= set(w), (path, window)


def test_rule_json_r_field_matches_filename_r():
    """The R recorded inside the JSON must match the R encoded in its own filename -- a cheap
    but real cross-check against silent mix-ups."""
    for path, d in _load("rule_R0*.json"):
        assert d["R"] == 0.0, path
    for path, d in _load("rule_R1*.json"):
        assert d["R"] == 1.0, path
