"""Quarter-footprint provenance review (2026-12-17 14:25 EST): common.run_full()'s variant
dispatch had no test coverage at all before the five-restart quarter retune, and its actual
behavior was worse than untested -- any variant string other than the literal "half" silently
fell through to KERNELS_QUARTER (`KERNELS if variant == "half" else KERNELS_QUARTER`), so a
typo like variant="Half" or variant="quater" would have silently built the wrong footprint's
kernel instead of failing loudly. Fixed in common.py (explicit `if variant not in ("half",
"quarter"): raise ValueError`); this file is the synthetic regression coverage for that fix and
for the two already-correct paths, using FakeKernel so no real kernel is needed."""
import json
import os
import sys

import pytest

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)

import common  # noqa: E402
import tune_rule  # noqa: E402


class _PathRecordingKernel:
    """Stands in for kernel.Kernel, recording only the .so path it was constructed with --
    enough to prove which of KERNELS/KERNELS_QUARTER common.run_full() actually selected,
    without needing either real kernel library to exist on disk."""

    last_path = None

    def __init__(self, path):
        type(self).last_path = path
        from conftest import FakeKernel
        self._delegate = FakeKernel(path)

    def __getattr__(self, name):
        return getattr(self._delegate, name)


@pytest.fixture
def recording_kernel(monkeypatch):
    monkeypatch.setattr(common, "Kernel", _PathRecordingKernel)
    _PathRecordingKernel.last_path = None
    return _PathRecordingKernel


@pytest.fixture
def isolated_tune_rule_globals(monkeypatch):
    """main() does `global SPLIT, VARIANT, RES` and reassigns all three directly -- calling it
    in a test would otherwise leak quarter-variant/results_quarter state into every later test
    in this process. Seed monkeypatch's undo record with the pre-test value of each so it is
    restored at teardown no matter what main() sets it to meanwhile."""
    monkeypatch.setattr(tune_rule, "SPLIT", tune_rule.SPLIT)
    monkeypatch.setattr(tune_rule, "VARIANT", tune_rule.VARIANT)
    monkeypatch.setattr(tune_rule, "RES", tune_rule.RES)


def test_default_variant_is_half_and_matches_explicit_half(recording_kernel):
    """Default must stay "half" so every pre-existing call site (none of which passes
    `variant=`) is byte-for-byte unaffected by adding quarter support."""
    common.run_full("passive", t0=common.T_START, t1=common.T_2021)
    default_path = recording_kernel.last_path
    common.run_full("passive", t0=common.T_START, t1=common.T_2021, variant="half")
    explicit_path = recording_kernel.last_path
    assert default_path == explicit_path == common.KERNELS["passive"]


def test_quarter_variant_selects_quarter_kernel_namespace(recording_kernel):
    common.run_full("passive", t0=common.T_START, t1=common.T_2021, variant="quarter")
    assert recording_kernel.last_path == common.KERNELS_QUARTER["passive"]
    assert recording_kernel.last_path != common.KERNELS["passive"]


@pytest.mark.parametrize("kind", ["rule", "rl", "passive"])
def test_quarter_variant_selects_quarter_kernel_for_every_kind(recording_kernel, kind):
    common.run_full(kind, t0=common.T_START, t1=common.T_2021, variant="quarter")
    assert recording_kernel.last_path == common.KERNELS_QUARTER[kind]


@pytest.mark.parametrize("bad_variant", ["Half", "quater", "quarter ", "", "full", None, 0])
def test_invalid_variant_is_rejected_not_silently_mapped_to_quarter(recording_kernel, bad_variant):
    """Before the fix, every one of these fell through the ternary's `else` branch straight to
    KERNELS_QUARTER -- the exact silent-misdispatch bug the provenance review flagged."""
    with pytest.raises(ValueError):
        common.run_full("passive", t0=common.T_START, t1=common.T_2021, variant=bad_variant)
    assert recording_kernel.last_path is None, "must fail before ever constructing a Kernel"


def test_tune_rule_cli_quarter_variant_writes_to_results_quarter_not_results(
    tmp_path, monkeypatch, recording_kernel, isolated_tune_rule_globals
):
    """tune_rule.py main()'s own output-namespace redirect (RES = results_quarter when
    --variant quarter): the part of "quarter selects quarter ... output namespace" the
    run_full-level tests above can't see, since RES is set in main(), not run_full(). Runs the
    real main() with `what="passive"` (cheap: returns right after one run_full() call and a
    json.dump, no CMA-ES/Pool) against a tmp HERE so it never touches the real results*/ dirs."""
    monkeypatch.setattr(tune_rule, "HERE", str(tmp_path))
    monkeypatch.setattr(common, "Kernel", recording_kernel)
    monkeypatch.setattr("sys.argv", ["tune_rule.py", "passive", "--variant", "quarter"])
    tune_rule.main()
    assert (tmp_path / "results_quarter" / "passive.json").exists()
    assert not (tmp_path / "results" / "passive.json").exists()
    assert recording_kernel.last_path == common.KERNELS_QUARTER["passive"]


def test_tune_rule_cli_default_variant_writes_to_results_not_results_quarter(
    tmp_path, monkeypatch, recording_kernel, isolated_tune_rule_globals
):
    """main() only reassigns the module-level RES when --variant quarter (by design: the
    half-variant path must stay byte-for-byte the existing behavior) -- so unlike the quarter
    test above, HERE alone doesn't redirect RES here. Monkeypatch RES directly too, to a tmp
    location, so this test can observe "default stays out of results_quarter" without ever
    touching the real (Dropbox-synced) stfrancis/results/."""
    monkeypatch.setattr(tune_rule, "HERE", str(tmp_path))
    monkeypatch.setattr(tune_rule, "RES", str(tmp_path / "results"))
    monkeypatch.setattr(common, "Kernel", recording_kernel)
    monkeypatch.setattr("sys.argv", ["tune_rule.py", "passive"])
    tune_rule.main()
    assert (tmp_path / "results" / "passive.json").exists()
    assert not (tmp_path / "results_quarter").exists()
    assert recording_kernel.last_path == common.KERNELS["passive"]


class _SyncPool:
    """Stands in for multiprocessing.Pool so pool.map(f, xs) runs synchronously, in-process.
    The reference-loading tests below stub _eval_rule/_eval_orifice directly (no solver/CMA-ES
    call happens at all), so a real Pool would only add process-spawn overhead for nothing."""

    def __init__(self, *_a, **_k):
        pass

    def map(self, f, xs):
        return [f(x) for x in xs]


@pytest.fixture
def sync_pool(monkeypatch):
    monkeypatch.setattr(tune_rule, "Pool", _SyncPool)


def _write_passive_ref(res_dir, excess, age_load):
    os.makedirs(res_dir, exist_ok=True)
    json.dump({"Excess": excess, "Age_Load": age_load}, open(os.path.join(res_dir, "passive.json"), "w"))


def test_rule_quarter_variant_scores_against_the_quarter_passive_reference(
    tmp_path, monkeypatch, sync_pool, isolated_tune_rule_globals
):
    """Reference-loading coverage requested 2026-12-17 20:31 EST: the passive-mode tests above
    prove --variant quarter *writes* passive.json to results_quarter/, but nothing yet proved
    rule/orifice tuning *reads it back* for scoring rather than silently falling back to
    results/'s own reference. _eval_rule is stubbed to a fixed result (no solver/CMA-ES work at
    all) so the only thing under test is passive_ref()'s file resolution reaching score()."""
    monkeypatch.setattr(tune_rule, "HERE", str(tmp_path))
    _write_passive_ref(str(tmp_path / "results"), excess=100.0, age_load=200.0)
    _write_passive_ref(str(tmp_path / "results_quarter"), excess=10.0, age_load=20.0)
    monkeypatch.setattr(tune_rule, "_eval_rule", lambda p: {"ok": True, "Excess": 50.0, "Age_Load": 40.0})

    monkeypatch.setattr("sys.argv", ["tune_rule.py", "rule", "--variant", "quarter", "--gens", "1"])
    tune_rule.main()
    out = json.load(open(tmp_path / "results_quarter" / "rule_R0.json"))
    assert out["Excess_rel"] == pytest.approx(50.0 / 10.0)
    assert out["Age_rel"] == pytest.approx(40.0 / 20.0)


def test_rule_default_variant_scores_against_the_half_passive_reference(
    tmp_path, monkeypatch, sync_pool, isolated_tune_rule_globals
):
    """Companion to the quarter case above: the default ("half") path must keep scoring against
    results/passive.json, not results_quarter/'s, confirming the two namespaces are kept apart
    on the read side exactly as they already are on the write side."""
    monkeypatch.setattr(tune_rule, "HERE", str(tmp_path))
    # main() only reassigns RES when --variant quarter (by design), so the default-variant path
    # needs RES pinned to tmp_path here too -- otherwise it would fall through to whatever RES
    # already is, which could be the real (Dropbox-synced) stfrancis/results/.
    monkeypatch.setattr(tune_rule, "RES", str(tmp_path / "results"))
    _write_passive_ref(str(tmp_path / "results"), excess=100.0, age_load=200.0)
    _write_passive_ref(str(tmp_path / "results_quarter"), excess=10.0, age_load=20.0)
    monkeypatch.setattr(tune_rule, "_eval_rule", lambda p: {"ok": True, "Excess": 50.0, "Age_Load": 40.0})

    monkeypatch.setattr("sys.argv", ["tune_rule.py", "rule", "--gens", "1"])
    tune_rule.main()
    out = json.load(open(tmp_path / "results" / "rule_R0.json"))
    assert out["Excess_rel"] == pytest.approx(50.0 / 100.0)
    assert out["Age_rel"] == pytest.approx(40.0 / 200.0)


def test_orifice_quarter_variant_scores_against_the_quarter_passive_reference(
    tmp_path, monkeypatch, sync_pool, isolated_tune_rule_globals
):
    monkeypatch.setattr(tune_rule, "HERE", str(tmp_path))
    _write_passive_ref(str(tmp_path / "results"), excess=100.0, age_load=200.0)
    _write_passive_ref(str(tmp_path / "results_quarter"), excess=10.0, age_load=20.0)
    monkeypatch.setattr(tune_rule, "_eval_orifice", lambda u: {"ok": True, "Excess": 50.0, "Age_Load": 40.0})

    monkeypatch.setattr("sys.argv", ["tune_rule.py", "orifice", "--variant", "quarter"])
    tune_rule.main()
    out = json.load(open(tmp_path / "results_quarter" / "orifice_R0.json"))
    assert out["Excess_rel"] == pytest.approx(50.0 / 10.0)
    assert out["Age_rel"] == pytest.approx(40.0 / 20.0)


def test_orifice_default_variant_scores_against_the_half_passive_reference(
    tmp_path, monkeypatch, sync_pool, isolated_tune_rule_globals
):
    monkeypatch.setattr(tune_rule, "HERE", str(tmp_path))
    monkeypatch.setattr(tune_rule, "RES", str(tmp_path / "results"))
    _write_passive_ref(str(tmp_path / "results"), excess=100.0, age_load=200.0)
    _write_passive_ref(str(tmp_path / "results_quarter"), excess=10.0, age_load=20.0)
    monkeypatch.setattr(tune_rule, "_eval_orifice", lambda u: {"ok": True, "Excess": 50.0, "Age_Load": 40.0})

    monkeypatch.setattr("sys.argv", ["tune_rule.py", "orifice"])
    tune_rule.main()
    out = json.load(open(tmp_path / "results" / "orifice_R0.json"))
    assert out["Excess_rel"] == pytest.approx(50.0 / 100.0)
    assert out["Age_rel"] == pytest.approx(40.0 / 200.0)
