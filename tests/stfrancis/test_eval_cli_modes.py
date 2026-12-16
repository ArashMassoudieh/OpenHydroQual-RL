"""Gate C revision-4 review item 4: main() used to run/print the test window for EVERY
candidate checkpoint, before any validation-based selection happened. Fixed by splitting
evaluate_sf.run_eval() (the function main() now just calls) into mode="dev" (every job runs
dev_only=True -- the test window is never simulated, computed, or reported, for any number of
candidate checkpoints) and mode="final" (requires --ckpts to resolve to EXACTLY one already-
frozen checkpoint; only this mode computes/reports test). These tests call run_eval() itself --
the real dispatch -- not a reimplementation of its branching, against FakeKernel fixtures."""
import json
import os
import sys

import numpy as np
import pytest

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)

from common import T_START, T_SPLIT  # noqa: E402


@pytest.fixture
def two_way_fixture(tmp_path, monkeypatch):
    """split="ho2020" (test="before", two-way: train vs. the held-out 2020 year). Minimal
    synthetic rule/orifice/passive fixtures so run_eval() can build its reference jobs without
    the real (Dropbox-synced) results/."""
    res = tmp_path / "results"
    res.mkdir()
    (res / "rule_R1_ho2020.json").write_text(json.dumps({"params": {"S": 500.0, "I0": 0.005, "tau_k": 2.0}}))
    (res / "orifice_R1_ho2020.json").write_text(json.dumps({"opening": 0.3}))
    (res / "passive_ho2020.json").write_text(json.dumps({"Excess": 100.0, "Age_Load": 200.0}))
    np.savez(res / "snapshots_R1_ho2020.npz",
             t=np.array([T_START, T_SPLIT]), storage=np.zeros((2, 1)), mass=np.zeros((2, 1)),
             limited=np.zeros((2, 1), dtype=np.int32), limit_factor=np.ones((2, 1)))
    import sf_env
    import evaluate_sf
    import conftest as conftest_mod
    monkeypatch.setattr(sf_env, "RES", str(res))
    monkeypatch.setattr(evaluate_sf, "RES", str(res))
    monkeypatch.setattr(sf_env, "Kernel", conftest_mod.FakeKernel)
    import common
    monkeypatch.setattr(common, "Kernel", conftest_mod.FakeKernel)
    # Two policy checkpoints: run_eval()'s own "ppo:<ckpt>" rows (train_ppo.ActorCritic takes
    # no real training -- a randomly-initialized net loads/runs fine against FakeKernel).
    import torch
    from train_ppo import ActorCritic
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    import sf_env as _sf_env_mod
    obs_dim = _sf_env_mod.StFrancisEnv(R=1.0, split="ho2020").observation_space.shape[0]
    for name in ("a.pt", "b.pt"):
        net = ActorCritic(obs_dim, 1, 64)
        torch.save(net.state_dict(), ckpt_dir / name)
    return str(ckpt_dir / "*.pt")


def test_dev_mode_with_multiple_checkpoints_never_reports_test(two_way_fixture):
    import evaluate_sf
    table = evaluate_sf.run_eval(1.0, two_way_fixture, "ho2020", "dev", workers=1)
    assert len(table) == 6, "passive, rule (native), rule (hourly), orifice, ppo:a.pt, ppo:b.pt"
    for row in table:
        assert "test" not in row, f"dev mode reported a test-window value for {row['policy']}"
        assert "train" in row


def test_final_mode_rejects_a_glob_matching_more_than_one_checkpoint(two_way_fixture):
    import evaluate_sf
    with pytest.raises(ValueError, match="exactly one"):
        evaluate_sf.run_eval(1.0, two_way_fixture, "ho2020", "final", workers=1)


def test_final_mode_rejects_a_glob_matching_zero_checkpoints(two_way_fixture):
    import evaluate_sf
    empty_glob = two_way_fixture.replace("*.pt", "nonexistent*.pt")
    with pytest.raises(ValueError, match="exactly one"):
        evaluate_sf.run_eval(1.0, empty_glob, "ho2020", "final", workers=1)


def test_final_mode_with_exactly_one_frozen_checkpoint_reports_test(two_way_fixture):
    import evaluate_sf
    single = two_way_fixture.replace("*.pt", "a.pt")
    table = evaluate_sf.run_eval(1.0, single, "ho2020", "final", workers=1)
    assert len(table) == 5, "passive, rule (native), rule (hourly), orifice, ppo:a.pt"
    for row in table:
        assert "test" in row, f"final mode must report test for every reference row too, missing for {row['policy']}"


def test_invalid_mode_rejected():
    import evaluate_sf
    with pytest.raises(ValueError):
        evaluate_sf.run_eval(1.0, "", "ho2020", "exploratory", workers=1)


# --- Supervisor focused-next-step review (2026-11-05 12:02): run_eval() had no features
# parameter/CLI despite mandatory reselection meaning a frozen checkpoint will generally use a
# reduced feature set, not all 16. ---

@pytest.fixture
def reduced_feature_checkpoint(two_way_fixture):
    """A checkpoint trained with a reduced feature set (3 features, not the default 16) --
    mirrors a real post-reselection checkpoint. two_way_fixture's a.pt/b.pt use the full 16;
    this is a THIRD checkpoint at a smaller, explicit dimension."""
    import sf_env
    import torch
    from train_ppo import ActorCritic
    feats = ["pond", "agg", "ihat"]
    obs_dim = sf_env.StFrancisEnv(R=1.0, split="ho2020", features=feats).observation_space.shape[0]
    ckpt_dir = os.path.dirname(two_way_fixture)
    path = os.path.join(ckpt_dir, "reduced.pt")
    torch.save(ActorCritic(obs_dim, 1, 64).state_dict(), path)
    return path, feats


def test_run_eval_with_matching_features_loads_a_reduced_feature_checkpoint(reduced_feature_checkpoint):
    import evaluate_sf
    path, feats = reduced_feature_checkpoint
    table = evaluate_sf.run_eval(1.0, path, "ho2020", "final", workers=1, features=feats)
    assert any(row["policy"] == "ppo:reduced.pt" for row in table)


def test_run_eval_with_mismatched_features_raises_before_simulation(reduced_feature_checkpoint):
    """Evaluating the reduced-feature checkpoint with the default (all-16) feature set must
    raise a clear, explicit error identifying the mismatch -- not a bare torch RuntimeError
    buried after env/kernel setup, and not a silent wrong-dimension success."""
    import evaluate_sf
    path, _feats = reduced_feature_checkpoint
    with pytest.raises(ValueError, match="observation features"):
        evaluate_sf.run_eval(1.0, path, "ho2020", "final", workers=1, features=None)
