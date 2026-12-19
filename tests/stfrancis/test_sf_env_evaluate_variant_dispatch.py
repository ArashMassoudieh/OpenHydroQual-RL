"""Quarter-footprint PPO-pilot authorization (Arash, 2026-12-19): before this, only
tune_rule.py had --variant plumbing (test_run_full_variant_dispatch.py) -- sf_env.py,
snapshots.py and evaluate_sf.py all hardcoded KERNELS["rl"]/results/, which would have
silently trained and evaluated against the HALF-footprint kernel even when asked for
"quarter" (or, worse, raised a confusing file-not-found once results_quarter/'s differently
-shaped files were substituted). This file is the synthetic regression coverage for the
variant parameter added to StFrancisEnv, snapshots.py and evaluate_sf.py's rollout()/_job()/
run_eval(), using FakeKernel/tmp_path so no real kernel or real results*/ data is needed.
"""
import json
import os
import sys

import numpy as np
import pytest

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)

import common  # noqa: E402
import evaluate_sf  # noqa: E402
import sf_env  # noqa: E402
from conftest import FakeKernel  # noqa: E402


class _PathRecordingKernel:
    """Same pattern as test_run_full_variant_dispatch.py's own recording double: records the
    .so path it was constructed with, delegates everything else to FakeKernel so env
    construction/reset/step still work without a real kernel."""

    last_path = None

    def __init__(self, path):
        type(self).last_path = path
        self._delegate = FakeKernel(path)

    def __getattr__(self, name):
        return getattr(self._delegate, name)


@pytest.fixture
def recording_kernel(monkeypatch):
    monkeypatch.setattr(sf_env, "Kernel", _PathRecordingKernel)
    _PathRecordingKernel.last_path = None
    return _PathRecordingKernel


def _write_env_fixtures(res_dir, tag, sfx):
    os.makedirs(res_dir, exist_ok=True)
    json.dump({"params": {"S": 300.0, "I0": 5e-6, "tau_k": 2.0}},
              open(os.path.join(res_dir, f"rule_{tag}.json"), "w"))
    json.dump({"Excess": 10.0, "Age_Load": 20.0},
              open(os.path.join(res_dir, f"passive{sfx}.json"), "w"))
    t = np.array([common.T_START, common.T_START + 1.0])
    np.savez(os.path.join(res_dir, f"snapshots_{tag}.npz"),
              t=t, storage=np.zeros((2, 1)), mass=np.zeros((2, 1)),
              limited=np.zeros((2, 1)), limit_factor=np.zeros((2, 1)))


def test_default_variant_reads_results_and_half_kernel(tmp_path, monkeypatch, recording_kernel):
    monkeypatch.setattr(sf_env, "HERE", str(tmp_path))
    monkeypatch.setattr(sf_env, "RES", str(tmp_path / "results"))
    _write_env_fixtures(str(tmp_path / "results"), "R0", "")
    env = sf_env.StFrancisEnv(R=0.0, split="full")
    assert env.variant == "half"
    assert recording_kernel.last_path == common.KERNELS["rl"]


def test_quarter_variant_reads_results_quarter_and_quarter_kernel(tmp_path, monkeypatch, recording_kernel):
    monkeypatch.setattr(sf_env, "HERE", str(tmp_path))
    monkeypatch.setattr(sf_env, "RES", str(tmp_path / "results"))
    _write_env_fixtures(str(tmp_path / "results_quarter"), "R0", "")
    env = sf_env.StFrancisEnv(R=0.0, split="full", variant="quarter")
    assert env.variant == "quarter"
    assert recording_kernel.last_path == common.KERNELS_QUARTER["rl"]
    assert recording_kernel.last_path != common.KERNELS["rl"]


def test_quarter_variant_never_falls_back_to_results(tmp_path, monkeypatch, recording_kernel):
    """Only results_quarter/ exists; if variant dispatch silently read results/ instead this
    would raise FileNotFoundError on the (absent) results/ files -- it must not."""
    monkeypatch.setattr(sf_env, "HERE", str(tmp_path))
    monkeypatch.setattr(sf_env, "RES", str(tmp_path / "results"))  # deliberately never created
    _write_env_fixtures(str(tmp_path / "results_quarter"), "R0", "")
    sf_env.StFrancisEnv(R=0.0, split="full", variant="quarter")  # must not raise


@pytest.mark.parametrize("bad_variant", ["Half", "quater", "", None, 0])
def test_invalid_variant_rejected_before_touching_any_file(tmp_path, monkeypatch, recording_kernel, bad_variant):
    monkeypatch.setattr(sf_env, "HERE", str(tmp_path))
    monkeypatch.setattr(sf_env, "RES", str(tmp_path / "results"))
    with pytest.raises(ValueError):
        sf_env.StFrancisEnv(R=0.0, split="full", variant=bad_variant)
    assert recording_kernel.last_path is None, "must fail before ever constructing a Kernel"


def test_evaluate_sf_rollout_threads_variant_into_env(tmp_path, monkeypatch, recording_kernel):
    """rollout() is evaluate_sf.py's own StFrancisEnv builder (used by _job()/run_eval() for
    every "ppo" job row) -- confirms it actually passes `variant` through rather than silently
    defaulting to "half" regardless of what the caller asked for. dev_only=True + split="ho2020"
    (test="before") keeps the simulated window to one year (364 days), matching
    test_eval_cli_modes.py's own convention, instead of the whole 1460-day record."""
    monkeypatch.setattr(sf_env, "HERE", str(tmp_path))
    monkeypatch.setattr(sf_env, "RES", str(tmp_path / "results"))
    _write_env_fixtures(str(tmp_path / "results_quarter"), "R0_ho2020", "_ho2020")
    out = evaluate_sf.rollout(0.0, split="ho2020", variant="quarter", dev_only=True)
    assert recording_kernel.last_path == common.KERNELS_QUARTER["rl"]
    assert "Excess" in out


def test_run_eval_reads_rule_and_orifice_from_results_quarter(tmp_path, monkeypatch, recording_kernel):
    """run_eval() itself (not rollout()) reads rule_{tag}.json/orifice_{tag}.json by path to
    build the "rule (native)"/"orifice" reference rows -- this must also respect --variant,
    not just the StFrancisEnv-based "ppo" rows. Mirrors test_eval_cli_modes.py's two_way_fixture
    (split="ho2020"), pointed at results_quarter/ instead of results/."""
    monkeypatch.setattr(evaluate_sf, "HERE", str(tmp_path))
    monkeypatch.setattr(evaluate_sf, "RES", str(tmp_path / "results"))
    monkeypatch.setattr(sf_env, "HERE", str(tmp_path))
    monkeypatch.setattr(sf_env, "RES", str(tmp_path / "results"))
    monkeypatch.setattr(common, "Kernel", recording_kernel)
    res_q = str(tmp_path / "results_quarter")
    _write_env_fixtures(res_q, "R0_ho2020", "_ho2020")
    json.dump({"opening": 0.01, "J": 0.0, "Excess": 0.0, "Age_Load": 0.0},
              open(os.path.join(res_q, "orifice_R0_ho2020.json"), "w"))
    table = evaluate_sf.run_eval(0.0, "", "ho2020", "dev", workers=1, variant="quarter")
    assert len(table) == 4  # passive, rule (native), rule (hourly), orifice -- no ckpt glob given
    for row in table:
        assert "test" not in row, f"dev mode reported a test-window value for {row['policy']}"
