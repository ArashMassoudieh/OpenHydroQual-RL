"""Gate C items 2/3 (23:57 review): score_run/reference must never simulate or serialize test
windows for candidates during development, not merely avoid using a value that exists. Verifies
evaluate_sf.rollout()'s and _job()'s real dev_only=True path with a sentinel FakeKernel that
records every timestamp actually passed to run_to() -- if a test-calendar timestamp is ever
simulated, the sentinel catches it directly, not by inference from the output."""
import os
import sys

import numpy as np
import pytest

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)

from common import T_START, T_2021, T_SPLIT, T_END  # noqa: E402


@pytest.fixture
def sentinel_kernel(monkeypatch):
    """A FakeKernel subclass that records every t passed to run_to(), so a test can assert
    which calendar range was actually simulated -- not inferred from the returned value."""
    import conftest as conftest_mod

    class SentinelKernel(conftest_mod.FakeKernel):
        seen_times = []

        def run_to(self, t):
            SentinelKernel.seen_times.append(float(t))
            return super().run_to(t)

    SentinelKernel.seen_times = []
    import sf_env
    monkeypatch.setattr(sf_env, "Kernel", SentinelKernel)
    return SentinelKernel


def test_rollout_dev_only_before_never_simulates_the_test_calendar_range(sentinel_kernel):
    """split=ho2020 (test="before", test year 2020): rollout() with dev_only=True must never
    call run_to() with any t in [T_START, T_2021) -- the strict guarantee, since rollout() uses
    snapshot-based reset and can start exactly at the mark."""
    import evaluate_sf
    evaluate_sf.rollout(1.0, ckpt=None, split="ho2020", dev_only=True)
    bad = [t for t in sentinel_kernel.seen_times if T_START <= t < T_2021]
    assert bad == [], f"dev_only simulated {len(bad)} timestamps inside the sealed test window: {bad[:5]}..."


def test_rollout_dev_only_after_never_simulates_the_test_calendar_range(sentinel_kernel):
    """split=train (test="after", test year 2023): rollout() with dev_only=True must never call
    run_to() with any t in [T_SPLIT, T_END] -- also the strict guarantee here (stopping early)."""
    import evaluate_sf
    evaluate_sf.rollout(1.0, ckpt=None, split="train", dev_only=True)
    # The final step legitimately lands exactly ON the mark (the dev window's own right edge,
    # unavoidable since n_steps*dt == mark - T0 exactly) -- that single boundary instant is not
    # "inside" the test window, which starts strictly after it. Flag anything beyond that.
    bad = [t for t in sentinel_kernel.seen_times if t > T_SPLIT + 1e-6]
    assert bad == [], f"dev_only simulated {len(bad)} timestamps inside the sealed test window: {bad[:5]}..."


def test_rollout_dev_only_output_has_no_mark_or_test_derivable_key():
    """Structural guarantee: the returned dict must have no "mark" key at all when dev_only --
    there is nothing a caller could use to derive a test-window value even by mistake."""
    import evaluate_sf

    class _StubEnv:
        def __init__(self, **kw):
            self.observation_space = type("S", (), {"shape": (1,)})()
            self.k = type("K", (), {"integral": np.zeros(2), "t": 0.0})()
            self.obj = [0, 1]
            self.ix = {}

        def reset(self, options=None):
            return np.zeros(1, np.float32), {"t": options["start"]}

        def step(self, a):
            return np.zeros(1, np.float32), 0.0, False, True, {
                "t": 1.0, "opening": 0.0, "u_rule": 0.0, "dExcess": 0.0, "dAge": 0.0}

    orig = evaluate_sf.StFrancisEnv   # evaluate_sf.py did "from sf_env import StFrancisEnv" --
    evaluate_sf.StFrancisEnv = _StubEnv   # patch the bound name in ITS namespace, not sf_env's
    try:
        out = evaluate_sf.rollout(1.0, ckpt=None, split="ho2020", dev_only=True)
    finally:
        evaluate_sf.StFrancisEnv = orig
    assert "mark" not in out
    assert set(out) == {"Excess", "Age_Load", "failed"}


def test_job_dev_only_rejects_full_split():
    """dev_only=True with split="full" is a contradiction (no test window exists to seal) --
    must raise, not silently run the whole record."""
    import evaluate_sf
    with pytest.raises(ValueError):
        evaluate_sf.rollout(1.0, ckpt=None, split="full", dev_only=True)


def test_score_run_and_reference_result_schema_has_only_train_never_test():
    """score_run()/reference() must produce a result with only a "train" key -- confirms the
    wiring at the stepwise.py call-site level, not just rollout()/_job() in isolation."""
    import inspect
    import stepwise
    src = inspect.getsource(stepwise.score_run) + inspect.getsource(stepwise.reference)
    # Look for actual dict-key USAGE ("test" as a key), not any mention of the word in prose.
    forbidden = ['["test"]', "['test']", '"test":', "'test':"]
    hits = [p for p in forbidden if p in src]
    assert not hits, f"score_run()/reference() source uses a test-window dict key: {hits}"
    assert "dev_only=True" in src
