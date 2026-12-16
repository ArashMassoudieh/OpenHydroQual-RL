"""Gate C revision-4 review item 1: rollout() (and _job() kind="ppo", which routes through it)
must record BOTH marks for a three-way split, not one -- the prior version returned only
out["mark"] (singular), so main()'s split_three_windows() calling _job() for "rule (hourly)"/
"ppo:<ckpt>" would KeyError on r["marks"][m0]. Reproduces the exact failure mode directly, with
FakeKernel so no real kernel is needed. Uses a temporary results directory with minimal
synthetic fixtures (not the real, Dropbox-synced stfrancis/results/) since no archived rule/
passive/snapshot files exist yet for the brand-new three-way splits."""
import json
import os
import sys

import numpy as np
import pytest

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)

from common import T_START, T_2021, T_SPLIT  # noqa: E402


@pytest.fixture
def fake_results_dir(tmp_path, monkeypatch):
    """Minimal synthetic rule/passive/snapshot fixtures for "ho2020_3way", R=1 -- written to a
    tmp directory, never to the real results/ (which is symlinked to Dropbox). Patches both
    sf_env.RES and evaluate_sf.RES so StFrancisEnv/rollout() read from here."""
    res = tmp_path / "results"
    res.mkdir()
    (res / "rule_R1_ho2020_3way.json").write_text(json.dumps(
        {"params": {"S": 500.0, "I0": 0.005, "tau_k": 2.0}}))
    (res / "passive_ho2020_3way.json").write_text(json.dumps({"Excess": 100.0, "Age_Load": 200.0}))
    # Two snapshot points (T_START and T_2021), not one -- a single-point snapshot array makes
    # reset() snap EVERY requested start to that one point regardless of what was asked for
    # (env.reset()'s nearest-available-snapshot logic), which silently breaks the full
    # (non-dev_only) test below by relocating its T_START request to T_2021.
    np.savez(res / "snapshots_R1_ho2020_3way.npz",
             t=np.array([T_START, T_2021]), storage=np.zeros((2, 1)), mass=np.zeros((2, 1)),
             limited=np.zeros((2, 1), dtype=np.int32), limit_factor=np.ones((2, 1)))
    import sf_env
    import evaluate_sf
    monkeypatch.setattr(sf_env, "RES", str(res))
    monkeypatch.setattr(evaluate_sf, "RES", str(res))
    return res


def test_job_ppo_kind_on_three_way_split_produces_both_marks_not_keyerror(monkeypatch, fake_results_dir):
    import conftest as conftest_mod
    import sf_env
    import common
    monkeypatch.setattr(sf_env, "Kernel", conftest_mod.FakeKernel)
    monkeypatch.setattr(common, "Kernel", conftest_mod.FakeKernel)   # "passive" kind uses run_full()
    import evaluate_sf
    r = evaluate_sf._job((1.0, "ppo", None, "ho2020_3way"))   # full (non-dev_only) mode
    assert "marks" in r, "three-way 'ppo'-kind result must have a marks dict, not just one mark"
    assert set(r["marks"]) == {T_2021, T_SPLIT}, f"expected both marks, got {set(r['marks'])}"
    for m in (T_2021, T_SPLIT):
        assert set(r["marks"][m]) == {"Excess", "Age_Load"}


def test_split_three_windows_does_not_raise_on_a_real_rollout_result(monkeypatch, fake_results_dir):
    """The actual integration the review pointed at: main() calls split_three_windows() on
    _job()'s "ppo"-kind output directly -- confirm that combination doesn't KeyError."""
    import conftest as conftest_mod
    import sf_env
    import common
    monkeypatch.setattr(sf_env, "Kernel", conftest_mod.FakeKernel)
    monkeypatch.setattr(common, "Kernel", conftest_mod.FakeKernel)   # "passive" kind uses run_full()
    import evaluate_sf
    r = evaluate_sf._job((1.0, "ppo", None, "ho2020_3way"))
    pas = evaluate_sf._job((1.0, "passive", None, "ho2020_3way"))
    out = evaluate_sf.split_three_windows(r, pas, "ho2020_3way")   # must not raise
    assert set(out) == {"train", "validation", "test"}


def test_dev_only_rollout_on_three_way_split_records_the_internal_mark(monkeypatch, fake_results_dir):
    """dev_only=True on a three-way split must still distinguish train from validation within
    the single dev-only run (item 3's foundation) -- confirmed here at the rollout() level."""
    import conftest as conftest_mod
    import sf_env
    import common
    monkeypatch.setattr(sf_env, "Kernel", conftest_mod.FakeKernel)
    monkeypatch.setattr(common, "Kernel", conftest_mod.FakeKernel)   # "passive" kind uses run_full()
    import evaluate_sf
    out = evaluate_sf.rollout(1.0, ckpt=None, split="ho2020_3way", dev_only=True)
    assert "marks" in out
    assert set(out["marks"]) == {T_SPLIT}, "ho2020_3way's dev-only internal mark is T_SPLIT"
