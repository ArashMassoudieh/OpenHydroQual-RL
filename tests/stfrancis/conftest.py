"""Shared fixtures for stfrancis/ tests. No compiled St. Francis kernel exists on this
machine (see OHQ_RL_ARTIFACT_MANIFEST.md) -- FakeKernel is a synthetic double that satisfies
kernel.Kernel's interface with deterministic, arbitrary (not physically meaningful) dynamics,
so that sf_env.py's own wiring (reward formula, action clipping, failure handling, feature
validation) can be tested without the real .so. It does not test, and must never be cited as
testing, the physical model itself.
"""
import os
import sys

import numpy as np
import pytest

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)

from common import OUT_NAMES, T_START, T_END  # noqa: E402


class FakeKernel:
    """Deterministic double for kernel.Kernel. Dynamics are arbitrary but fixed and known,
    so tests can independently recompute the expected result of any env operation."""

    def __init__(self, path):
        self.output_names = list(OUT_NAMES.values())
        self.objectives = ["Excess", "Age_Load"]
        self.params = ["Opening"]
        self.t_start, self.t_end = T_START, T_END
        # The real passive model (passive.ohq) is a free-draining underdrain with no governing
        # "Opening" parameter at all -- run_full("passive", ...) never calls set_parameters(),
        # so it never overrides this default (unlike "rule"/"rl", which always do before the
        # first run_to()). Defaulting to 0.0 made every FakeKernel-based "passive" baseline's
        # Excess deterministically exactly 0.0 (0*dt*2.0), which silently produced inf/nan J
        # scores for every other controller normalized against it (the 2026-11-05 18:02
        # build-preparation checkpoint's finding) -- not a real-system property, purely this
        # fixture's artifact. 1.0 only moved the zero to the OTHER term instead (Age_Load's
        # (1-opening)*dt*1.0 term is then exactly zero) -- 0.5 is the only constant where
        # neither FakeKernel objective term is structurally zero.
        self._opening = 0.5 if "passive" in str(path) else 0.0
        self.integral = np.zeros(2)
        self.t = self.t_start
        self._fail_at = None   # set to an int to make run_to() report failure on that call
        self._calls = 0

    def initialize(self, t0=None, dt0=0.01):
        self.t = self.t_start if t0 is None else float(t0)
        self.integral = np.zeros(2)

    def import_state(self, t, state):
        self.t = float(t)

    def set_parameters(self, values):
        if "Opening" in values:
            self._opening = float(values["Opening"])

    def run_to(self, t):
        self._calls += 1
        dt = float(t) - self.t
        self.t = float(t)
        # Known, deterministic increments as a function of the commanded opening and dt.
        # Coefficients are calibrated (not arbitrary) so that a=0 "follow the rule" costs a
        # realistic, small fraction of the passive reference per hour, matching the real
        # system's observed per-step reward magnitude (results/logs_ho2020/train_R1.txt:
        # reward/step ~ -0.0033 to ~0.0000) -- an earlier arbitrary choice (1000, 500) made the
        # zero-residual action cost MORE than the -10.0 failure penalty over a short episode,
        # which was an artifact of bad fixture calibration, not a real finding; do not revert to
        # arbitrary coefficients without re-checking this against real per-step magnitudes.
        self.integral[0] += self._opening * dt * 2.0
        self.integral[1] += (1.0 - self._opening) * dt * 1.0
        if self._fail_at is not None and self._calls >= self._fail_at:
            return False
        return True

    def outputs(self):
        return np.arange(len(self.output_names), dtype=np.float64) + 1.0

    def objective_integrals(self):
        """Mirrors the real kernel.Kernel's method exactly -- needed by common.run_full(),
        which some controller kinds ("passive", "rule_native", "orifice") route through
        instead of sf_env.StFrancisEnv."""
        return dict(zip(self.objectives, self.integral.copy()))


@pytest.fixture
def fake_kernel_env(monkeypatch):
    """Builds a real StFrancisEnv (real rule/passive/snapshot JSON+npz files, which do exist)
    with sf_env.Kernel monkeypatched to FakeKernel (which does not touch any .so)."""
    import sf_env
    monkeypatch.setattr(sf_env, "Kernel", FakeKernel)

    def make(**kw):
        return sf_env.StFrancisEnv(**kw)
    return make
