"""Synthetic tests for stfrancis/gate_b_diagnostic_manifest.py. No real kernel is invoked --
every run_full/rollout dependency is injected as a stub per the module's own design (its run1/
run2 helpers take these as parameters precisely so they can be tested this way). Confirms: the
script's entry point refuses to touch anything without an explicit confirm flag; Run 1 uses the
validation window (not the training-window passive.json) and the correct per-label param file
and reads the archived comparison J fresh from its own source file; Run 2 filters to the
validation leg using three_way_marks cross-checked against VALIDATION_WINDOWS, not a guessed
row count; both runs fail closed on a reported solver failure, a non-finite value, or a MISSING
completion-status key; the output directory and each write helper are genuinely race-safe
(exclusive creation, not check-then-open); runtime provenance (kernels including passive,
forcing, model source, engine resource definitions, checkpoint sidecar, git commit/dirty status)
is captured, with required inputs raising on absence and only the checkpoint sidecar treated as
legitimately nullable; and a failed attempt still leaves a `<run>_FAILED.json` diagnostic record
rather than crashing with nothing on disk.
"""
import json
import os
import sys

import numpy as np
import pytest

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)

import gate_b_diagnostic_manifest as gbdm  # noqa: E402


def _write_rule_json(tmp_path, fname, params, j_value=None):
    payload = {"params": params}
    if j_value is not None:
        payload["J"] = j_value
    (tmp_path / fname).write_text(json.dumps(payload))


def _write_pilot_eval_json(tmp_path, fname="pilot_eval_R1_ho2020_3way_dev_2026-12-02.json",
                            native_validation_J=0.5):
    rows = [{"policy": "passive", "validation": {"J": 2.0}},
            {"policy": "rule (native)", "validation": {"J": native_validation_J}}]
    (tmp_path / fname).write_text(json.dumps(rows))
    return str(tmp_path / fname)


def _implicit_env_kwargs(tmp_path, suffix=""):
    """Codex 7 December 05:56 EST: run2_five_compartment_trace now also hashes three inputs
    StFrancisEnv loads implicitly (canonical rule params, passive reward-normalization
    reference, reset-state snapshots). Explicit overrides, pointing at tiny stand-in files, keep
    these tests synthetic -- without them, the function's own default would import the real
    `common` module and hash whatever real project files happen to sit in `results/`."""
    rule = tmp_path / f"implicit_rule{suffix}.json"
    passive = tmp_path / f"implicit_passive{suffix}.json"
    snap = tmp_path / f"implicit_snapshots{suffix}.npz"
    rule.write_text("{}")
    passive.write_text("{}")
    snap.write_bytes(b"")
    return {"implicit_rule_params": str(rule), "implicit_passive_reward_norm": str(passive),
            "implicit_snapshots": str(snap)}


@pytest.fixture
def res_dir(tmp_path):
    _write_rule_json(tmp_path, "rule_R1_ho2020_3way.json", {"S": 1.0, "I0": 2.0, "tau_k": 3.0})
    _write_rule_json(tmp_path, "rule_R1_ho2020_3way_seed1.json", {"S": 1.1, "I0": 2.1, "tau_k": 3.1})
    _write_pilot_eval_json(tmp_path)
    return tmp_path


def test_load_rule_params_reads_correct_file_per_label(res_dir):
    params, path, digest = gbdm.load_rule_params("canonical", res_dir=str(res_dir))
    assert params == {"S": 1.0, "I0": 2.0, "tau_k": 3.0}
    assert path.endswith("rule_R1_ho2020_3way.json")
    assert digest == gbdm.sha256(path)

    params2, path2, _ = gbdm.load_rule_params("seed1", res_dir=str(res_dir))
    assert params2 == {"S": 1.1, "I0": 2.1, "tau_k": 3.1}
    assert path2.endswith("rule_R1_ho2020_3way_seed1.json")
    assert path2 != path


def test_load_rule_params_rejects_unknown_label(res_dir):
    with pytest.raises(KeyError):
        gbdm.load_rule_params("seed2", res_dir=str(res_dir))


def test_validation_window_matches_common_module():
    from common import VALIDATION_WINDOWS
    assert gbdm.validation_window("ho2020_3way") == VALIDATION_WINDOWS["_ho2020_3way"]


def test_load_archived_native_rule_validation_J_reads_fresh_from_its_own_source(tmp_path):
    """Must not be a rounded literal baked into the script -- full precision, from the file,
    with that file's own hash bound alongside it."""
    path = _write_pilot_eval_json(tmp_path, native_validation_J=0.123456789012345)
    J, got_path, digest = gbdm.load_archived_native_rule_validation_J(path)
    assert J == 0.123456789012345
    assert got_path == path
    assert digest == gbdm.sha256(path)


def test_fresh_validation_passive_reference_uses_validation_bounds_not_cached_file():
    """Must call run_full("passive", t0=<validation start>, t1=<validation end>) itself --
    never read passive_ho2020_3way.json (that file is the training-window reference, not
    validation; see the module docstring's correction)."""
    calls = []

    def fake_run_full(kind, t0=None, t1=None, params=None):
        calls.append((kind, t0, t1))
        return {"Excess": 11.0, "Age_Load": 22.0, "ok": True}

    out = gbdm.fresh_validation_passive_reference(fake_run_full, 100.0, 200.0)
    assert calls == [("passive", 100.0, 200.0)]
    assert out == {"Excess": 11.0, "Age_Load": 22.0, "window": [100.0, 200.0]}


def test_fresh_validation_passive_reference_fails_closed_when_not_ok():
    def fake_run_full(kind, t0=None, t1=None, params=None):
        return {"Excess": 11.0, "Age_Load": 22.0, "ok": False}

    with pytest.raises(RuntimeError, match="ok=False"):
        gbdm.fresh_validation_passive_reference(fake_run_full, 100.0, 200.0)


def test_fresh_validation_passive_reference_fails_closed_when_nonfinite():
    def fake_run_full(kind, t0=None, t1=None, params=None):
        return {"Excess": float("nan"), "Age_Load": 22.0, "ok": True}

    with pytest.raises(RuntimeError, match="non-finite"):
        gbdm.fresh_validation_passive_reference(fake_run_full, 100.0, 200.0)


def test_fresh_validation_passive_reference_fails_closed_when_ok_key_missing():
    """Codex 23:41 EST review item 7: a MISSING completion-status key must not default to
    success -- an unlabeled run is unverified, not passing."""
    def fake_run_full(kind, t0=None, t1=None, params=None):
        return {"Excess": 11.0, "Age_Load": 22.0}   # no "ok" key at all

    with pytest.raises(RuntimeError, match="no explicit completion"):
        gbdm.fresh_validation_passive_reference(fake_run_full, 100.0, 200.0)


def test_run1_computes_j_via_injected_rel_and_combine_j(res_dir, tmp_path):
    """Confirms Run 1 does not do ad hoc arithmetic -- it must call the injected rel/combine_J
    exactly as common.py defines them (tested here with simple stand-ins whose behavior is
    independently checked against common.rel/common.combine_J's own contract). Kernel/forcing/
    engine-resource/provenance hashing uses this repo's own real files (defaults are not
    overridden), since those are required inputs this script resolves on its own, not synthetic
    fixtures -- see test_run1_captures_passive_kernel_and_engine_resource_and_provenance_hashes
    for direct assertions on that provenance."""
    run_full_calls = []

    def fake_run_full(kind, t0=None, t1=None, params=None):
        run_full_calls.append((kind, t0, t1, params))
        if kind == "passive":
            return {"Excess": 10.0, "Age_Load": 20.0, "ok": True}
        # distinguish canonical vs seed1 by their S value so the test can check both paths ran
        return {"Excess": params["S"], "Age_Load": params["S"] * 2, "ok": True}

    def fake_rel(num, den):
        return num / den

    def fake_combine_j(excess_rel, age_rel, R):
        return excess_rel + R * age_rel

    manifest, out_path = gbdm.run1_native_param_identity(
        fake_run_full, fake_rel, fake_combine_j, str(tmp_path / "out"), res_dir=str(res_dir), R=1.0)

    assert manifest["results"]["canonical"]["Excess"] == 1.0   # S from the canonical file
    assert manifest["results"]["seed1"]["Excess"] == 1.1       # S from the seed1 file
    assert manifest["results"]["canonical"]["J"] == pytest.approx(1.0 / 10.0 + 1.0 * (2.0 / 20.0))
    assert manifest["validation_window"] == list(gbdm.validation_window())
    assert manifest["archived_J"] == 0.5   # from res_dir's fixture pilot_eval file
    assert manifest["archived_J_source"]["path"].endswith("pilot_eval_R1_ho2020_3way_dev_2026-12-02.json")
    assert manifest["delta_vs_archived"]["canonical"] == pytest.approx(manifest["results"]["canonical"]["J"] - 0.5)
    assert os.path.exists(out_path)
    assert json.load(open(out_path)) == manifest
    # passive must be fetched once via the validation window, not read from a cached file
    passive_calls = [c for c in run_full_calls if c[0] == "passive"]
    assert len(passive_calls) == 1
    assert passive_calls[0][1:3] == tuple(gbdm.validation_window())


def test_run1_declares_its_own_out_of_scope_items(res_dir, tmp_path):
    def fake_run_full(kind, t0=None, t1=None, params=None):
        return {"Excess": 1.0, "Age_Load": 1.0, "ok": True}

    manifest, _ = gbdm.run1_native_param_identity(
        fake_run_full, lambda n, d: n / d, lambda e, a, R: e + R * a, str(tmp_path / "out"), res_dir=str(res_dir))
    assert any("seed{2,3,4}" in s for s in manifest["out_of_scope"])
    assert any("2020 test window" in s for s in manifest["out_of_scope"])


def test_run1_captures_passive_kernel_and_engine_resource_and_provenance_hashes(res_dir, tmp_path):
    """Codex 23:41 EST review item 8: hashes previously omitted the passive kernel, the engine
    resource-type definitions, and git commit/dirty status of both repositories."""
    def fake_run_full(kind, t0=None, t1=None, params=None):
        return {"Excess": 1.0, "Age_Load": 1.0, "ok": True}

    manifest, _ = gbdm.run1_native_param_identity(
        fake_run_full, lambda n, d: n / d, lambda e, a, R: e + R * a, str(tmp_path / "out"), res_dir=str(res_dir))

    assert manifest["kernel_sha256"]["passive"] == gbdm.sha256(
        os.path.join(gbdm.HERE, "kernels", "passive", "build", "libSF_passive.so"))
    assert set(manifest["engine_resources_sha256"]) == {"Pond_Plugin", "Sewer_system", "unsaturated_soil"}
    assert all(isinstance(v, str) and len(v) == 64 for v in manifest["engine_resources_sha256"].values())
    assert manifest["provenance"]["rl_repo"]["path"] == gbdm.RL_REPO
    assert manifest["provenance"]["engine_repo"]["path"] == gbdm.ENGINE_REPO
    # both repos are real git checkouts in this environment -- commit must resolve, not degrade
    assert manifest["provenance"]["rl_repo"]["commit"] is not None
    assert manifest["provenance"]["engine_repo"]["commit"] is not None


def test_run1_fails_closed_when_rule_run_reports_not_ok(res_dir, tmp_path):
    def fake_run_full(kind, t0=None, t1=None, params=None):
        if kind == "passive":
            return {"Excess": 1.0, "Age_Load": 1.0, "ok": True}
        return {"Excess": 1.0, "Age_Load": 1.0, "ok": False}

    with pytest.raises(RuntimeError, match="ok=False"):
        gbdm.run1_native_param_identity(
            fake_run_full, lambda n, d: n / d, lambda e, a, R: e + R * a,
            str(tmp_path / "out"), res_dir=str(res_dir))


def test_run1_fails_closed_when_rule_run_is_nonfinite(res_dir, tmp_path):
    def fake_run_full(kind, t0=None, t1=None, params=None):
        if kind == "passive":
            return {"Excess": 1.0, "Age_Load": 1.0, "ok": True}
        return {"Excess": float("inf"), "Age_Load": 1.0, "ok": True}

    with pytest.raises(RuntimeError, match="non-finite"):
        gbdm.run1_native_param_identity(
            fake_run_full, lambda n, d: n / d, lambda e, a, R: e + R * a,
            str(tmp_path / "out"), res_dir=str(res_dir))


def test_run1_fails_closed_when_ok_key_is_missing_entirely(res_dir, tmp_path):
    """Codex 23:41 EST review item 7: distinct from reporting ok=False -- simply omitting the
    key must also be rejected, not default to success."""
    def fake_run_full(kind, t0=None, t1=None, params=None):
        if kind == "passive":
            return {"Excess": 1.0, "Age_Load": 1.0, "ok": True}
        return {"Excess": 1.0, "Age_Load": 1.0}   # no "ok" key

    with pytest.raises(RuntimeError, match="no explicit completion"):
        gbdm.run1_native_param_identity(
            fake_run_full, lambda n, d: n / d, lambda e, a, R: e + R * a,
            str(tmp_path / "out"), res_dir=str(res_dir))


def test_run1_writes_failure_record_on_failure_without_overwriting(res_dir, tmp_path):
    """Codex 23:41 EST review item 8: a failed attempt must still leave a diagnostic artifact,
    and a second failed attempt into the same directory must not overwrite the first one's
    failure record."""
    def fake_run_full(kind, t0=None, t1=None, params=None):
        if kind == "passive":
            return {"Excess": 1.0, "Age_Load": 1.0, "ok": True}
        return {"Excess": 1.0, "Age_Load": 1.0, "ok": False}

    out_dir = str(tmp_path / "out")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="ok=False"):
            gbdm.run1_native_param_identity(
                fake_run_full, lambda n, d: n / d, lambda e, a, R: e + R * a,
                out_dir, res_dir=str(res_dir))

    first = json.load(open(os.path.join(out_dir, "run1_native_param_identity_FAILED.json")))
    second = json.load(open(os.path.join(out_dir, "run1_native_param_identity_FAILED_2.json")))
    assert first["error_type"] == second["error_type"] == "RuntimeError"
    assert "ok=False" in first["error_message"]
    assert first["stage"].startswith("rule run")
    assert not os.path.exists(os.path.join(out_dir, "run1_native_param_identity.json"))


def test_run1_refuses_to_overwrite_existing_output(res_dir, tmp_path):
    def fake_run_full(kind, t0=None, t1=None, params=None):
        return {"Excess": 1.0, "Age_Load": 1.0, "ok": True}

    out_dir = str(tmp_path / "out")
    gbdm.run1_native_param_identity(
        fake_run_full, lambda n, d: n / d, lambda e, a, R: e + R * a, out_dir, res_dir=str(res_dir))
    with pytest.raises(FileExistsError):
        gbdm.run1_native_param_identity(
            fake_run_full, lambda n, d: n / d, lambda e, a, R: e + R * a, out_dir, res_dir=str(res_dir))


def test_default_out_dir_allocation_is_unique_across_two_real_calls(tmp_path):
    """Regression for Codex's 17:44 EST item 1: must exercise the actual default-allocation
    function itself (not merely two distinct caller-supplied out_dir fixtures) to prove two
    same-day invocations don't collide."""
    dir_a = gbdm._default_out_dir(base_dir=str(tmp_path))
    dir_b = gbdm._default_out_dir(base_dir=str(tmp_path))
    assert dir_a != dir_b
    assert os.path.isdir(dir_a) and os.path.isdir(dir_b)


def test_reserve_output_dir_is_atomic_and_refuses_an_existing_target(tmp_path):
    base = str(tmp_path / "evidence")
    first = gbdm._reserve_output_dir(base)
    assert first == base
    second = gbdm._reserve_output_dir(base)
    assert second != base and os.path.isdir(second)


def test_run1_new_output_namespace_does_not_collide_across_calls(res_dir, tmp_path):
    def fake_run_full(kind, t0=None, t1=None, params=None):
        return {"Excess": 1.0, "Age_Load": 1.0, "ok": True}

    out_dir_a = str(tmp_path / "attempt_a")
    out_dir_b = str(tmp_path / "attempt_b")
    _, path_a = gbdm.run1_native_param_identity(
        fake_run_full, lambda n, d: n / d, lambda e, a, R: e + R * a, out_dir_a, res_dir=str(res_dir))
    _, path_b = gbdm.run1_native_param_identity(
        fake_run_full, lambda n, d: n / d, lambda e, a, R: e + R * a, out_dir_b, res_dir=str(res_dir))
    assert path_a != path_b
    assert os.path.exists(path_a) and os.path.exists(path_b)


def test_write_new_json_uses_exclusive_creation_and_rejects_a_second_call(tmp_path):
    """Codex 23:41 EST review item 6: the prior check-existence-then-open('w') pattern left a
    race window between two concurrent invocations; exclusive creation ('x') makes the check
    and the create one atomic syscall. Exercises the real write helper directly, not only
    through a full run1/run2 call."""
    path = str(tmp_path / "evidence.json")
    gbdm._write_new_json(path, {"a": 1})
    assert json.load(open(path)) == {"a": 1}
    with pytest.raises(FileExistsError):
        gbdm._write_new_json(path, {"a": 2})
    assert json.load(open(path)) == {"a": 1}   # untouched by the rejected second call


def test_write_new_npy_uses_exclusive_creation_and_rejects_a_second_call(tmp_path):
    path = str(tmp_path / "evidence.npy")
    gbdm._write_new_npy(path, np.array([1.0, 2.0]))
    assert np.array_equal(np.load(path), np.array([1.0, 2.0]))
    with pytest.raises(FileExistsError):
        gbdm._write_new_npy(path, np.array([9.0]))
    assert np.array_equal(np.load(path), np.array([1.0, 2.0]))   # untouched


def test_require_hash_raises_for_a_missing_required_file(tmp_path):
    """Codex 23:41 EST review item 8: a required input must fail closed on absence, not record
    null as if the identity were simply not applicable."""
    with pytest.raises(FileNotFoundError, match="required input"):
        gbdm._require_hash(str(tmp_path / "nope.so"), "some required kernel")


def test_hash_if_present_returns_none_for_a_missing_optional_file(tmp_path):
    """The complementary, legitimately-nullable case (e.g. a pre-sidecar checkpoint) -- same
    missing-file situation, different, deliberately permissive handling."""
    assert gbdm._hash_if_present(str(tmp_path / "nope.json")) is None
    real = tmp_path / "present.json"
    real.write_text("{}")
    assert gbdm._hash_if_present(str(real)) == gbdm.sha256(str(real))


def test_git_provenance_degrades_gracefully_for_a_non_repo_path(tmp_path):
    """Git provenance is best-effort environment metadata, not a correctness-critical input --
    it must record a note and None fields rather than raising."""
    out = gbdm._git_provenance(str(tmp_path), "not-a-repo")
    assert out["commit"] is None
    assert out["dirty_files"] is None
    assert "note" in out


def test_run2_filters_to_validation_leg_using_three_way_marks(tmp_path):
    columns = ["t", "a", "b"]
    all_rows = np.array([[0.0, 1.0, 2.0], [5.0, 3.0, 4.0], [10.0, 5.0, 6.0], [15.0, 7.0, 8.0],
                          [20.0, 9.0, 10.0]])

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {"feature_order_verified": True, "failed": False}, all_rows

    def fake_three_way_marks(split):
        return (0.0, 10.0)   # validation leg starts at t=10.0

    def fake_validation_window(split):
        return (10.0, 20.0)

    manifest, out_path = gbdm.run2_five_compartment_trace(
        fake_rollout, columns, fake_three_way_marks, str(tmp_path), ckpt="/nonexistent.pt",
        validation_window_fn=fake_validation_window, **_implicit_env_kwargs(tmp_path))

    # (val_lo, val_hi] on interval-end timestamps: excludes t=10.0 (its interval ends AT val_lo,
    # belonging to the period before validation), includes t=20.0 (its interval ends AT val_hi,
    # validation's own last interval) -- Codex 6 December 11:54/17:57 EST.
    assert manifest["validation_leg_row_count"] == 2   # rows at t=15.0 and t=20.0
    assert manifest["summary"]["a"]["min"] == 7.0
    assert manifest["summary"]["a"]["max"] == 9.0
    assert manifest["summary"]["a"]["terminal"] == 9.0   # last row, t=20.0
    assert manifest["feature_order_verified"] is True
    assert manifest["checkpoint_sha256"] is None   # file genuinely doesn't exist
    assert manifest["checkpoint_sidecar"] == {
        "path": "/nonexistent.pt.meta.json", "sha256": None, "config": None}
    assert manifest["validation_window"] == [10.0, 20.0]
    assert manifest["terminal_sample_time"] == 20.0
    assert manifest["reached_window_end"] is True
    # the excluded t=10.0 row is preserved explicitly, not silently dropped
    assert manifest["pre_window_boundary_row"] == {"t": 10.0, "a": 5.0, "b": 6.0}
    assert os.path.exists(out_path)
    assert os.path.exists(os.path.join(str(tmp_path), "run2_validation_leg_record.npy"))


def test_run2_preserves_both_boundary_samples_with_corrected_interval_end_convention(tmp_path):
    """Codex 6 December 11:54/17:57 EST: a row's timestamp is the END of the interval its
    dAge/dExcess increment covers (rollout() records POST-step), so the validation leg is the
    set of intervals ending in (val_lo, val_hi], not [val_lo, val_hi) -- the previous convention
    silently included the interval ending at val_lo (which belongs to training) and silently
    excluded the interval ending at val_hi (validation's own last interval, never captured by
    any mark either). This asserts both corrected boundaries directly, with no real kernel."""
    columns = ["t", "dAge"]
    all_rows = np.array([[9.0, 100.0], [10.0, 1.0], [15.0, 2.0], [20.0, 3.0]])

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {"failed": False}, all_rows

    manifest, _ = gbdm.run2_five_compartment_trace(
        fake_rollout, columns, lambda split: (0.0, 10.0), str(tmp_path), ckpt="/nonexistent.pt",
        validation_window_fn=lambda split: (10.0, 20.0), **_implicit_env_kwargs(tmp_path))

    # t=10.0 (dAge=1.0, the interval ending exactly at val_lo) is excluded from the window sum
    # but preserved explicitly as context, not dropped.
    assert manifest["pre_window_boundary_row"] == {"t": 10.0, "dAge": 1.0}
    # t=20.0 (dAge=3.0, the interval ending exactly at val_hi) IS included -- validation's own
    # last interval, the row the old convention used to silently miss.
    assert manifest["validation_leg_row_count"] == 2   # t=15.0 and t=20.0
    assert manifest["summary"]["dAge"]["terminal"] == 3.0
    assert manifest["terminal_sample_time"] == 20.0
    assert manifest["validation_window_convention"].startswith("(val_lo, val_hi]")


def test_run2_pre_window_boundary_row_is_none_when_no_row_ends_exactly_at_val_lo(tmp_path):
    columns = ["t", "a"]
    all_rows = np.array([[11.0, 1.0], [16.0, 2.0]])

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {"failed": False}, all_rows

    manifest, _ = gbdm.run2_five_compartment_trace(
        fake_rollout, columns, lambda split: (0.0, 10.0), str(tmp_path), ckpt="/nonexistent.pt",
        validation_window_fn=lambda split: (10.0, 20.0), **_implicit_env_kwargs(tmp_path))

    assert manifest["pre_window_boundary_row"] is None


def test_run2_captures_checkpoint_sidecar_when_present_as_a_nullable_not_required_field(tmp_path):
    """Codex 23:41 EST review item 8: the checkpoint sidecar mirrors evaluate_sf's own
    established "no sidecar = unverified, not an error" convention -- it's read and bound when
    present, and absence (tested above) is never a failure."""
    columns = ["t", "a"]
    all_rows = np.array([[10.0, 1.0], [15.0, 2.0]])
    ckpt_path = str(tmp_path / "fake.pt")
    open(ckpt_path, "w").close()
    sidecar_path = ckpt_path + ".meta.json"
    with open(sidecar_path, "w") as f:
        json.dump({"env": "stfrancis", "env_kwargs": {"R": 1}}, f)

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {"failed": False}, all_rows

    # window end at t=15.0 (not 20.0) so the single post-t=10.0 row (t=15.0, now the window's own
    # last interval under the corrected (val_lo, val_hi] convention) reaches the window end.
    manifest, _ = gbdm.run2_five_compartment_trace(
        fake_rollout, columns, lambda split: (0.0, 10.0), str(tmp_path), ckpt=ckpt_path,
        validation_window_fn=lambda split: (10.0, 15.0), **_implicit_env_kwargs(tmp_path))

    assert manifest["checkpoint_sha256"] == gbdm.sha256(ckpt_path)
    assert manifest["checkpoint_sidecar"]["sha256"] == gbdm.sha256(sidecar_path)
    assert manifest["checkpoint_sidecar"]["config"] == {"env": "stfrancis", "env_kwargs": {"R": 1}}


def test_run2_accepts_ckpt_none_for_the_zero_residual_baseline(tmp_path):
    """Codex 6 December 23:56 EST: ckpt=None is a legitimate call for the matched hourly
    zero-residual baseline (rollout() takes zero action with no model loaded), distinct from a
    checkpoint path that merely happens not to exist on disk. Before the fix, sidecar_path was
    built as the literal string "None.meta.json" and probed on disk -- never crashing, but never
    correctly "not applicable" either. This exercises the dispatch end to end with a fake
    rollout, confirming nothing downstream (sidecar lookup, hashing) treats None specially in a
    way that would raise or silently fabricate a path."""
    columns = ["t", "a"]
    all_rows = np.array([[10.0, 1.0], [15.0, 2.0]])

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        assert ckpt is None   # the zero-residual dispatch must receive None, not a sentinel path
        return {"failed": False}, all_rows   # no feature_order_verified key -- not applicable

    manifest, _ = gbdm.run2_five_compartment_trace(
        fake_rollout, columns, lambda split: (0.0, 10.0), str(tmp_path), ckpt=None,
        validation_window_fn=lambda split: (10.0, 15.0), **_implicit_env_kwargs(tmp_path))

    assert manifest["checkpoint"] is None
    assert manifest["checkpoint_sha256"] is None
    assert manifest["checkpoint_sidecar"] is None   # not applicable, not a failed lookup
    assert manifest["feature_order_verified"] is None   # not applicable, not "unverified"


def test_run2_hashes_the_implicit_env_inputs_stfrancisenv_loads_for_both_paths(tmp_path):
    """Codex 7 December 05:56 EST: StFrancisEnv.__init__ implicitly loads canonical rule params,
    a passive reward-normalization reference, and reset-state snapshots -- for BOTH the
    zero-residual baseline and any real checkpoint. These were never hashed before this fix,
    making the proposal's "hashes every input" claim too broad. Confirms all three are now
    captured, keyed, and reflect the actual override paths, not a placeholder."""
    columns = ["t", "a"]
    all_rows = np.array([[10.0, 1.0], [15.0, 2.0]])

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {"failed": False}, all_rows

    kwargs = _implicit_env_kwargs(tmp_path, suffix="_x")
    manifest, _ = gbdm.run2_five_compartment_trace(
        fake_rollout, columns, lambda split: (0.0, 10.0), str(tmp_path), ckpt=None,
        validation_window_fn=lambda split: (10.0, 15.0), **kwargs)

    implicit = manifest["implicit_env_inputs_sha256"]
    assert implicit["rule_params_canonical"] == gbdm.sha256(kwargs["implicit_rule_params"])
    assert implicit["passive_reward_normalization"] == gbdm.sha256(
        kwargs["implicit_passive_reward_norm"])
    assert implicit["snapshots"] == gbdm.sha256(kwargs["implicit_snapshots"])


def test_run2_derives_implicit_env_input_paths_from_split_when_not_overridden(monkeypatch, tmp_path):
    """Without explicit overrides, the three implicit inputs must be located via the injected
    sfx_fn (not a real `common` import), using sf_env.py's own R=1/tag convention
    (f"rule_R1{sfx}.json", f"passive{sfx}.json", f"snapshots_R1{sfx}.npz"), resolved under RES."""
    columns = ["t", "a"]
    all_rows = np.array([[10.0, 1.0], [15.0, 2.0]])
    rule = tmp_path / "rule_R1_myfix.json"
    passive = tmp_path / "passive_myfix.json"
    snap = tmp_path / "snapshots_R1_myfix.npz"
    rule.write_text("{}")
    passive.write_text("{}")
    snap.write_bytes(b"")
    rl_so, forcing, model = tmp_path / "rl.so", tmp_path / "f.npz", tmp_path / "m.ohq"
    rl_so.write_bytes(b"")
    forcing.write_bytes(b"")
    model.write_bytes(b"")
    monkeypatch.setattr(gbdm, "RES", str(tmp_path))

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {"failed": False}, all_rows

    manifest, _ = gbdm.run2_five_compartment_trace(
        fake_rollout, columns, lambda split: (0.0, 10.0), str(tmp_path), ckpt=None,
        validation_window_fn=lambda split: (10.0, 15.0), sfx_fn=lambda split: "_myfix",
        rl_kernel_so=str(rl_so), forcing_npz=str(forcing), model_source=str(model))
    implicit = manifest["implicit_env_inputs_sha256"]
    assert implicit["rule_params_canonical"] == gbdm.sha256(str(rule))
    assert implicit["passive_reward_normalization"] == gbdm.sha256(str(passive))
    assert implicit["snapshots"] == gbdm.sha256(str(snap))


def test_run2_rejects_mismatched_validation_boundary_sources(tmp_path):
    all_rows = np.array([[0.0, 1.0], [10.0, 2.0]])

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {"failed": False}, all_rows

    with pytest.raises(ValueError, match="disagree"):
        gbdm.run2_five_compartment_trace(
            fake_rollout, ["t", "a"], lambda split: (0.0, 10.0), str(tmp_path),
            ckpt="/nonexistent.pt", validation_window_fn=lambda split: (999.0, 1999.0))


def test_run2_fails_closed_on_reported_solver_failure(tmp_path):
    all_rows = np.array([[10.0, 1.0]])

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {"failed": True}, all_rows

    with pytest.raises(RuntimeError, match="failed=True"):
        gbdm.run2_five_compartment_trace(
            fake_rollout, ["t", "a"], lambda split: (0.0, 10.0), str(tmp_path),
            ckpt="/nonexistent.pt", validation_window_fn=lambda split: (10.0, 20.0))


def test_run2_fails_closed_when_failed_key_is_missing_entirely(tmp_path):
    """Codex 23:41 EST review item 7: omitting 'failed' entirely must not default to success."""
    all_rows = np.array([[10.0, 1.0]])

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {}, all_rows   # no "failed" key at all

    with pytest.raises(RuntimeError, match="no explicit 'failed'"):
        gbdm.run2_five_compartment_trace(
            fake_rollout, ["t", "a"], lambda split: (0.0, 10.0), str(tmp_path),
            ckpt="/nonexistent.pt", validation_window_fn=lambda split: (10.0, 20.0))


def test_run2_rejects_nonfinite_validation_rows(tmp_path):
    # the nan must be in a row actually INSIDE the corrected (val_lo, val_hi] window (t=15.0,
    # not t=10.0=val_lo, which is now preserved separately as pre_window_boundary_row and no
    # longer summarized as part of the validation leg at all).
    all_rows = np.array([[10.0, 1.0], [15.0, float("nan")]])

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {"failed": False}, all_rows

    with pytest.raises(ValueError, match="non-finite"):
        gbdm.run2_five_compartment_trace(
            fake_rollout, ["t", "a"], lambda split: (0.0, 10.0), str(tmp_path),
            ckpt="/nonexistent.pt", validation_window_fn=lambda split: (10.0, 20.0))


def test_run2_rejects_non_monotonic_record(tmp_path):
    all_rows = np.array([[10.0, 1.0], [15.0, 2.0], [12.0, 3.0]])   # 12.0 after 15.0 -- out of order

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {"failed": False}, all_rows

    with pytest.raises(ValueError, match="monotonic"):
        gbdm.run2_five_compartment_trace(
            fake_rollout, ["t", "a"], lambda split: (0.0, 10.0), str(tmp_path),
            ckpt="/nonexistent.pt", validation_window_fn=lambda split: (10.0, 20.0))


def test_run2_rejects_mismatched_column_width(tmp_path):
    """Codex 23:41 EST review item 7 ('validate ... column width'): record_columns must name
    exactly as many columns as the recorded rows actually have."""
    all_rows = np.array([[10.0, 1.0, 2.0], [15.0, 3.0, 4.0]])   # 3 columns

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {"failed": False}, all_rows

    with pytest.raises(ValueError, match="column width"):
        gbdm.run2_five_compartment_trace(
            fake_rollout, ["t", "a"], lambda split: (0.0, 10.0), str(tmp_path),   # names only 2
            ckpt="/nonexistent.pt", validation_window_fn=lambda split: (10.0, 20.0))


def test_run2_rejects_irregular_timestep_gaps(tmp_path):
    """Codex 23:41 EST review item 7 ('validate expected timestep ... gaps'): a record whose
    spacing is irregular relative to its own observed median step must be rejected, not
    silently summarized as if it were a clean, uniformly-sampled trace."""
    # steps of 5, 5, then a gap of 40 -- clearly irregular relative to the 5.0 median step
    all_rows = np.array([[10.0, 1.0], [15.0, 2.0], [20.0, 3.0], [60.0, 4.0]])

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {"failed": False}, all_rows

    with pytest.raises(ValueError, match="irregular timesteps"):
        gbdm.run2_five_compartment_trace(
            fake_rollout, ["t", "a"], lambda split: (0.0, 10.0), str(tmp_path),
            ckpt="/nonexistent.pt", validation_window_fn=lambda split: (10.0, 1000.0))


def test_run2_rejects_row_count_inconsistent_with_observed_step(tmp_path):
    """Codex 23:41 EST review item 7 ('validate expected ... count'): uniform spacing alone
    isn't enough -- a record with the right step but the wrong number of rows for the bound
    window (e.g. a duplicated or dropped row at the boundary) must also be rejected."""
    # uniform step of 5.0 throughout, but the window below spans 10->200 (38 expected rows);
    # this record only has 4 -- inconsistent regardless of its own internal regularity.
    all_rows = np.array([[10.0, 1.0], [15.0, 2.0], [20.0, 3.0], [25.0, 4.0]])

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {"failed": False}, all_rows

    with pytest.raises(ValueError, match="possible truncation"):
        gbdm.run2_five_compartment_trace(
            fake_rollout, ["t", "a"], lambda split: (0.0, 10.0), str(tmp_path),
            ckpt="/nonexistent.pt", validation_window_fn=lambda split: (10.0, 200.0))


def test_run2_upper_bound_excludes_rows_strictly_past_window_end(tmp_path):
    columns = ["t", "a"]
    all_rows = np.array([[10.0, 1.0], [15.0, 2.0], [20.0, 3.0], [25.0, 4.0]])

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {"failed": False}, all_rows

    manifest, _ = gbdm.run2_five_compartment_trace(
        fake_rollout, columns, lambda split: (0.0, 10.0), str(tmp_path), ckpt="/nonexistent.pt",
        validation_window_fn=lambda split: (10.0, 20.0), **_implicit_env_kwargs(tmp_path))
    # (10.0, 20.0] excludes t=10.0 (preserved separately as pre_window_boundary_row) and
    # everything strictly past t=20.0, but INCLUDES t=20.0 itself -- the row whose interval ends
    # exactly at the window's own end, which the old [val_lo, val_hi) convention used to miss.
    assert manifest["validation_leg_row_count"] == 2   # t=15.0 and t=20.0
    assert manifest["terminal_sample_time"] == 20.0
    assert manifest["pre_window_boundary_row"] == {"t": 10.0, "a": 1.0}
    # reached_window_end is relative to this record's OWN observed step (5.0, not a fixed
    # real-world hourly unit): 20.0 is within 2*5.0=10.0 of (in fact exactly at) the 20.0 bound.
    assert manifest["reached_window_end"] is True


def test_run2_rejects_incomplete_record_that_does_not_reach_window_end(tmp_path):
    """Codex 23:41 EST review item 7: previously a record that didn't reach the bound window's
    end was still summarized as an ordinary (if flagged) result; it must now be rejected. A
    single-row validation leg has no internal gap/count signal to go on (that's covered by
    test_run2_rejects_row_count_inconsistent_with_observed_step for multi-row records), so this
    is the case that exercises the reached-window-end check on its own. The one row is at
    t=15.0, not t=10.0=val_lo -- the corrected (val_lo, val_hi] convention excludes a row
    ending exactly at val_lo entirely, so a leg containing only that row would raise the
    separate empty-validation-leg error instead of this one."""
    all_rows = np.array([[15.0, 1.0]])

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {"failed": False}, all_rows

    with pytest.raises(ValueError, match="incomplete trace"):
        gbdm.run2_five_compartment_trace(
            fake_rollout, ["t", "a"], lambda split: (0.0, 10.0), str(tmp_path),
            ckpt="/nonexistent.pt", validation_window_fn=lambda split: (10.0, 1000.0))


def test_run2_raises_if_validation_leg_is_empty(tmp_path):
    columns = ["t", "a"]
    all_rows = np.array([[0.0, 1.0], [5.0, 2.0]])

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {"failed": False}, all_rows

    def fake_three_way_marks(split):
        return (0.0, 100.0)   # nothing reaches t=100

    with pytest.raises(ValueError, match="validation leg"):
        gbdm.run2_five_compartment_trace(fake_rollout, columns, fake_three_way_marks,
                                          str(tmp_path), ckpt="/nonexistent.pt",
                                          validation_window_fn=lambda split: (100.0, 200.0))


def test_run2_writes_failure_record_on_failure_without_overwriting(tmp_path):
    all_rows = np.array([[10.0, 1.0]])

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {"failed": True}, all_rows

    out_dir = str(tmp_path / "out")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="failed=True"):
            gbdm.run2_five_compartment_trace(
                fake_rollout, ["t", "a"], lambda split: (0.0, 10.0), out_dir,
                ckpt="/nonexistent.pt", validation_window_fn=lambda split: (10.0, 20.0))

    first = json.load(open(os.path.join(out_dir, "run2_five_compartment_trace_FAILED.json")))
    second = json.load(open(os.path.join(out_dir, "run2_five_compartment_trace_FAILED_2.json")))
    assert first["error_type"] == second["error_type"] == "RuntimeError"
    assert "failed=True" in first["error_message"]
    assert first["context"]["ckpt"] == "/nonexistent.pt"
    assert not os.path.exists(os.path.join(out_dir, "run2_five_compartment_trace.json"))


def test_run2_refuses_to_overwrite_existing_output(tmp_path):
    all_rows = np.array([[10.0, 1.0], [15.0, 2.0]])

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        return {"failed": False}, all_rows

    # window end at t=15.0 (not 20.0): under the corrected (val_lo, val_hi] convention, t=10.0
    # is excluded, so the window must end where the one remaining row (t=15.0) actually reaches.
    kwargs = dict(validation_window_fn=lambda split: (10.0, 15.0))
    gbdm.run2_five_compartment_trace(fake_rollout, ["t", "a"], lambda split: (0.0, 10.0),
                                      str(tmp_path), ckpt="/nonexistent.pt", **kwargs)
    with pytest.raises(FileExistsError):
        gbdm.run2_five_compartment_trace(fake_rollout, ["t", "a"], lambda split: (0.0, 10.0),
                                          str(tmp_path), ckpt="/nonexistent.pt", **kwargs)


def test_main_with_no_run_flag_touches_nothing(capsys):
    """The bare entry point (no --run) must return before importing common/evaluate_sf (the
    import happens after the --run/--confirm-real-run guard in main()'s source), so it can
    never reach a real kernel."""
    gbdm.main([])
    out = capsys.readouterr().out
    assert "usage" in out.lower()


def test_main_with_run_but_no_confirm_flag_refuses(capsys):
    gbdm.main(["--run", "both"])
    out = capsys.readouterr().out
    assert "Refusing to run" in out
    assert "--confirm-real-run" in out


def test_confirm_real_run_help_text_does_not_claim_to_be_authorization_itself(capsys):
    """Codex's 17:44 EST review item 5: the flag is a technical guard, not the separate run
    authorization itself; its help text must say so, not claim passing it IS that authorization."""
    with pytest.raises(SystemExit):
        gbdm.main(["--help"])
    out = " ".join(capsys.readouterr().out.split())   # collapse argparse's own line-wrapping
    assert "NOT itself the explicit, separate run authorization" in out
    assert "IS the explicit, separate run authorization" not in out


def test_main_accepts_confirm_flag_without_argparse_error(monkeypatch, tmp_path):
    """--run and --confirm-real-run together must parse and reach the real-work branch (which
    this test intercepts by monkeypatching common/evaluate_sf's names main() imports, so no
    real kernel runs)."""
    import types
    fake_common = types.SimpleNamespace(
        run_full=lambda *a, **k: {"Excess": 1.0, "Age_Load": 1.0, "ok": True},
        rel=lambda n, d: n / d, combine_J=lambda e, a, R: e + R * a,
        three_way_marks=lambda split: (0.0, 1.0),
        SPLIT_DEFS={"ho2020_3way": {"sfx": "_fake"}})
    fake_evaluate_sf = types.SimpleNamespace(
        rollout=lambda *a, **k: ({"feature_order_verified": True, "failed": False},
                                  np.array([[1.005, 42.0]])),
        RECORD_COLUMNS=["t", "x"], RECORD_UNITS={"t": "day", "x": "unit"})
    monkeypatch.setitem(sys.modules, "common", fake_common)
    monkeypatch.setitem(sys.modules, "evaluate_sf", fake_evaluate_sf)
    # window very close to the single recorded row so the single-sample fallback dt (1/24)
    # still counts it as having "reached the window end." The row sits strictly inside
    # (val_lo, val_hi], not at val_lo itself -- under the corrected interval-end convention
    # (Codex 6 December 11:54/17:57 EST) a row exactly at val_lo is excluded, not included.
    monkeypatch.setattr(gbdm, "validation_window", lambda split="ho2020_3way": (1.0, 1.01))
    # Codex 7 December 05:56 EST: the implicit-env-input hashes now derived from SPLIT_DEFS's
    # "_fake" sfx above resolve under gbdm.RES -- pointed at tmp_path, with matching stand-in
    # files, so this stays a synthetic test rather than reading real project files.
    monkeypatch.setattr(gbdm, "RES", str(tmp_path))
    (tmp_path / "rule_R1_fake.json").write_text("{}")
    (tmp_path / "passive_fake.json").write_text("{}")
    (tmp_path / "snapshots_R1_fake.npz").write_bytes(b"")
    gbdm.main(["--run", "2", "--confirm-real-run", "--ckpt", "/nonexistent.pt",
               "--out-dir", str(tmp_path / "out")])
    assert os.path.exists(os.path.join(str(tmp_path / "out"), "run2_five_compartment_trace.json"))


def test_main_translates_ckpt_none_string_to_the_zero_residual_baseline(monkeypatch, tmp_path):
    """Codex 6 December 23:56 EST matched-comparator proposal: the CLI's --ckpt takes the
    literal string 'none' to request the zero-residual baseline, translated to a real None
    before reaching run2_five_compartment_trace -- not passed through as the four-character
    string "none", which would be treated as a (nonexistent) checkpoint path instead."""
    import types
    received = {}

    def fake_rollout(R, ckpt=None, split=None, features=None, dev_only=False, record=False):
        received["ckpt"] = ckpt
        return {"failed": False}, np.array([[1.005, 42.0]])

    fake_common = types.SimpleNamespace(
        run_full=lambda *a, **k: {"Excess": 1.0, "Age_Load": 1.0, "ok": True},
        rel=lambda n, d: n / d, combine_J=lambda e, a, R: e + R * a,
        three_way_marks=lambda split: (0.0, 1.0),
        SPLIT_DEFS={"ho2020_3way": {"sfx": "_fake"}})
    fake_evaluate_sf = types.SimpleNamespace(
        rollout=fake_rollout, RECORD_COLUMNS=["t", "x"], RECORD_UNITS={"t": "day", "x": "unit"})
    monkeypatch.setitem(sys.modules, "common", fake_common)
    monkeypatch.setitem(sys.modules, "evaluate_sf", fake_evaluate_sf)
    monkeypatch.setattr(gbdm, "validation_window", lambda split="ho2020_3way": (1.0, 1.01))
    monkeypatch.setattr(gbdm, "RES", str(tmp_path))
    (tmp_path / "rule_R1_fake.json").write_text("{}")
    (tmp_path / "passive_fake.json").write_text("{}")
    (tmp_path / "snapshots_R1_fake.npz").write_bytes(b"")
    out_dir = tmp_path / "out"
    gbdm.main(["--run", "2", "--confirm-real-run", "--ckpt", "none", "--out-dir", str(out_dir)])
    assert received["ckpt"] is None
    manifest = json.load(open(os.path.join(str(out_dir), "run2_five_compartment_trace.json")))
    assert manifest["checkpoint"] is None
    assert manifest["checkpoint_sidecar"] is None
