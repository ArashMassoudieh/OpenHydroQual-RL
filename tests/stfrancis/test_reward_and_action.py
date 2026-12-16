"""Gate B items 2, 3, 5: reward telescoping, solver-failure behavior, deterministic action
clipping and zero-residual == rule. Uses the FakeKernel synthetic double (see conftest.py) --
these tests verify sf_env.py's own wiring, not the physical model."""
import os
import sys

import numpy as np
import pytest

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)
from sf_env import FAILURE_PENALTY  # noqa: E402  -- the real constant, not a hardcoded literal


def test_zero_action_reproduces_rule_exactly(fake_kernel_env):
    env = fake_kernel_env(R=1.0, episode_days=5, split="full")
    env.reset(seed=0)
    u_rule = env.u_rule
    assert env.opening(0.0) == pytest.approx(u_rule, abs=0.0)  # exact, not approximate


def test_action_clips_into_valid_opening_range(fake_kernel_env):
    env = fake_kernel_env(R=1.0, episode_days=5, split="full")
    env.reset(seed=0)
    for a in (-1e6, -1.0, 1.0, 1e6):
        u = env.opening(a)
        assert 0.0 <= u <= env.u_max


def test_reward_equals_negative_weighted_objective_increment(fake_kernel_env):
    """Reward telescoping (Gate B item 2): the reward returned by each step() call must equal
    -reward_scale * (w . dI) exactly, where dI is the kernel's own integral increment -- and
    summed over an episode, the total reward must equal -reward_scale * (w . (I_end - I_start))
    to numerical tolerance (undiscounted episode reward == negative physical objective
    increment)."""
    env = fake_kernel_env(R=1.0, episode_days=5, split="full")
    obs, _ = env.reset(seed=0)
    I_start = env.I.copy()
    total_reward = 0.0
    n = 20
    rng = np.random.default_rng(0)
    for _ in range(n):
        a = rng.uniform(-1, 1, size=1).astype(np.float32)
        I_before = env.I.copy()
        obs, reward, term, trunc, info = env.step(a)
        assert not term
        dI_expected = env.I - I_before
        expected_reward = -env.reward_scale * float(env.w @ dI_expected)
        assert reward == pytest.approx(expected_reward, rel=1e-10, abs=1e-12)
        total_reward += reward
    I_end = env.I.copy()
    expected_total = -env.reward_scale * float(env.w @ (I_end - I_start))
    assert total_reward == pytest.approx(expected_total, rel=1e-9)


def test_solver_failure_terminates_with_large_penalty_not_a_time_limit(fake_kernel_env):
    """Gate B item 3: on solver failure, step() must report terminated=True (not truncated),
    a fixed penalty, and solver_failed=True in info."""
    env = fake_kernel_env(R=1.0, episode_days=30, split="full")
    env.reset(seed=0)
    env.k._fail_at = 1  # fail on the very first run_to() call
    obs, reward, term, trunc, info = env.step(np.zeros(1, dtype=np.float32))
    assert term is True
    assert trunc is False
    assert reward == FAILURE_PENALTY
    assert info.get("solver_failed") is True
    assert np.all(obs == 0.0)


# NOTE: an earlier version of this file asserted "-10.0 dwarfs FakeKernel's own typical per-step
# reward" -- the supervisor correctly rejected this: a magnitude comparison against *average*
# reward does not prove failure can't be profitable, since a sufficiently bad continuation could
# in principle accumulate worse than -10 over enough steps. That assertion was removed. The
# actual adversarial proof -- that the always-available zero-residual action dominates failure,
# which is the claim that matters for RL training incentives -- is in
# test_kernel_dependent.py::test_continuing_with_the_rule_always_dominates_deliberate_failure.
