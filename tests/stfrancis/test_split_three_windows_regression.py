"""Supervisor focused-next-step review (2026-11-05 12:02): split_three_windows() read
SPLIT_DEFS[split]["window"] instead of three_way_marks(split) -- the same tuple only by
coincidence for ho2020_3way, not for train_3way (whose window's lower edge, T_START, is never a
recorded mark). Reproduced directly against the real production marks: constructing a train_3way
result keyed by three_way_marks("train_3way") == (44562.0, 44927.0) and calling
split_three_windows() raised KeyError: 43831.0 (T_START, SPLIT_DEFS["train_3way"]["window"][0]).

These tests use the ACTUAL dispatcher marks (three_way_marks(), not a hand-rolled copy of the
old wrong expression) for BOTH rotations, and exercise the real run_eval(mode="final") CLI
dispatch end-to-end -- not split_three_windows() in isolation -- since the bug was only visible
through that full path."""
import json
import os
import sys

import numpy as np
import pytest

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)

from common import three_way_marks, T_START, T_SPLIT  # noqa: E402


def _fixture(tmp_path, monkeypatch, split, R=1.0):
    """Builds minimal rule/orifice/passive/snapshot fixtures for `split`, with snapshot points
    at exactly the real dispatcher marks (three_way_marks(split)) plus T_START -- not at
    SPLIT_DEFS[split]["window"]'s boundaries, which is precisely the distinction this bug hinged
    on. Patches sf_env/common/evaluate_sf's RES and Kernel so the real _job()/rollout()/
    run_eval() dispatch runs against FakeKernel, no compiled kernel needed."""
    sfx = {"ho2020_3way": "_ho2020_3way", "train_3way": "_train_3way"}[split]
    res = tmp_path / "results"
    res.mkdir()
    tag = f"R{R:g}{sfx}"
    (res / f"rule_{tag}.json").write_text(json.dumps({"params": {"S": 500.0, "I0": 0.005, "tau_k": 2.0}}))
    (res / f"orifice_{tag}.json").write_text(json.dumps({"opening": 0.3}))
    (res / f"passive{sfx}.json").write_text(json.dumps({"Excess": 100.0, "Age_Load": 200.0}))
    m0, m1 = three_way_marks(split)
    np.savez(res / f"snapshots_{tag}.npz",
             t=np.array([T_START, m0, m1]), storage=np.zeros((3, 1)), mass=np.zeros((3, 1)),
             limited=np.zeros((3, 1), dtype=np.int32), limit_factor=np.ones((3, 1)))
    import sf_env
    import evaluate_sf
    import common
    import conftest as conftest_mod
    monkeypatch.setattr(sf_env, "RES", str(res))
    monkeypatch.setattr(evaluate_sf, "RES", str(res))
    monkeypatch.setattr(sf_env, "Kernel", conftest_mod.FakeKernel)
    monkeypatch.setattr(common, "Kernel", conftest_mod.FakeKernel)
    return res


@pytest.mark.parametrize("split", ["ho2020_3way", "train_3way"])
def test_job_ppo_result_keyed_by_real_dispatcher_marks_not_window(tmp_path, monkeypatch, split):
    """r["marks"] must be keyed by three_way_marks(split), confirmed against the real _job()
    dispatch -- the exact mismatch the supervisor's KeyError reproduction hinged on."""
    _fixture(tmp_path, monkeypatch, split)
    import evaluate_sf
    r = evaluate_sf._job((1.0, "ppo", None, split))
    assert set(r["marks"]) == set(three_way_marks(split))


@pytest.mark.parametrize("split", ["ho2020_3way", "train_3way"])
def test_split_three_windows_does_not_raise_using_real_dispatcher_marks(tmp_path, monkeypatch, split):
    """The actual regression: split_three_windows() must consume three_way_marks(split), not
    SPLIT_DEFS[split]["window"] -- train_3way's window lower edge (T_START=43831.0) is never a
    key in r["marks"] and must never be looked up."""
    _fixture(tmp_path, monkeypatch, split)
    import evaluate_sf
    r = evaluate_sf._job((1.0, "ppo", None, split))
    pas = evaluate_sf._job((1.0, "passive", None, split))
    out = evaluate_sf.split_three_windows(r, pas, split)   # must not KeyError
    assert set(out) == {"train", "validation", "test"}


@pytest.mark.parametrize("split", ["ho2020_3way", "train_3way"])
def test_run_eval_final_mode_succeeds_end_to_end_for_both_rotations(tmp_path, monkeypatch, split):
    """End-to-end regression through the real CLI dispatch (run_eval(mode="final")), which is
    the actual path that was broken for train_3way -- not split_three_windows() called in
    isolation. A single frozen checkpoint, FakeKernel, real multiprocessing.Pool."""
    res = _fixture(tmp_path, monkeypatch, split)
    import torch
    from train_ppo import ActorCritic
    import sf_env as sf_env_mod
    obs_dim = sf_env_mod.StFrancisEnv(R=1.0, split=split).observation_space.shape[0]
    ckpt = tmp_path / "ckpt.pt"
    torch.save(ActorCritic(obs_dim, 1, 64).state_dict(), ckpt)
    import evaluate_sf
    table = evaluate_sf.run_eval(1.0, str(ckpt), split, "final", workers=1)
    for row in table:
        assert "test" in row, f"final mode must report test for {row['policy']}"
