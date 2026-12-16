"""Gate B parity-evidence harness (Codex's 27 November 11:08 ask): the evidence writer/parser
logic (ohq_console_parity.py) is implemented and tested here against synthetic fixtures --
no real console binary, kernel, build, or simulation anywhere in this file. Covers the cases
named explicitly: a passing comparison, a failed comparison, a missing objective, a
non-finite value, and a missing binary -- the last one asserted to report "skipped", never
"verified" (a skipped/missing-binary run must not be mistaken for a pass)."""
import os
import sys

import pytest

SF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "stfrancis")
sys.path.insert(0, SF)

from ohq_console_parity import (  # noqa: E402
    build_evidence, compiled_objectives, parse_objective_output, relative_differences,
    transform_rl_model,
)


# --- parse_objective_output ---

def test_parse_objective_output_happy_path():
    stdout = "some preamble\nObjective function 'Excess': 11.4811\nObjective function 'Age_Load': 44.971\n"
    out = parse_objective_output(stdout, {"Excess", "Age_Load"})
    assert out == {"Excess": 11.4811, "Age_Load": 44.971}


def test_parse_objective_output_missing_objective_raises():
    stdout = "Objective function 'Excess': 11.4811\n"
    with pytest.raises(ValueError, match="missing objective"):
        parse_objective_output(stdout, {"Excess", "Age_Load"})


def test_parse_objective_output_nonfinite_value_raises():
    stdout = "Objective function 'Excess': nan\nObjective function 'Age_Load': 44.971\n"
    with pytest.raises(ValueError, match="non-finite"):
        parse_objective_output(stdout, {"Excess", "Age_Load"})


def test_parse_objective_output_infinite_value_raises():
    stdout = "Objective function 'Excess': inf\nObjective function 'Age_Load': 44.971\n"
    with pytest.raises(ValueError, match="non-finite"):
        parse_objective_output(stdout, {"Excess", "Age_Load"})


# --- relative_differences --- Codex's 27 November 17:11 review found three real bugs here:
# a silently-skipped missing compiled key (so an empty/partial compiled dict could yield a
# "complete" comparison with fewer entries than required), a signed ratio (a negative compiled
# value could produce a negative "relative difference" that trivially clears a positive
# tolerance), and no rejection of physically-invalid negative objective values. All three
# covered below, not just the originally-passing case.

def test_relative_differences_normal_case():
    out = relative_differences({"Excess": 11.0, "Age_Load": 44.0}, {"Excess": 11.05, "Age_Load": 44.1},
                                required=("Excess", "Age_Load"))
    assert out["Excess"] == pytest.approx(0.004524, abs=1e-5)
    assert out["Age_Load"] == pytest.approx(0.002268, abs=1e-5)


def test_relative_differences_zero_denominator_raises():
    with pytest.raises(ValueError, match="zero denominator"):
        relative_differences({"Excess": 1.0}, {"Excess": 0.0}, required=("Excess",))


def test_relative_differences_empty_compiled_raises_not_vacuously_passes():
    """The actual bug found: an empty compiled dict used to produce an empty (trivially
    "all pass") result instead of a clear failure -- zero comparisons is not a passing
    comparison."""
    with pytest.raises(ValueError, match="compiled side missing"):
        relative_differences({"Excess": 11.0, "Age_Load": 44.0}, {}, required=("Excess", "Age_Load"))


def test_relative_differences_partial_compiled_raises():
    with pytest.raises(ValueError, match="compiled side missing"):
        relative_differences({"Excess": 11.0, "Age_Load": 44.0}, {"Excess": 11.05},
                              required=("Excess", "Age_Load"))


def test_relative_differences_missing_from_interpreted_side_raises():
    with pytest.raises(ValueError, match="interpreted side missing"):
        relative_differences({"Excess": 11.0}, {"Excess": 11.05, "Age_Load": 44.1},
                              required=("Excess", "Age_Load"))


def test_relative_differences_negative_compiled_value_raises_not_silently_signed():
    """The actual bug found: a negative compiled value could produce a negative "relative
    difference" (since only the numerator was abs()'d), which trivially satisfies `diff <
    tolerance` regardless of true disagreement magnitude. Negative Excess/Age_Load is itself
    physically invalid (both are non-negative integrals), so this must raise, not compute a
    falsely-small or sign-flipped ratio."""
    with pytest.raises(ValueError, match="negative value"):
        relative_differences({"Excess": 11.0}, {"Excess": -11.0}, required=("Excess",))


def test_relative_differences_negative_interpreted_value_raises():
    with pytest.raises(ValueError, match="negative value"):
        relative_differences({"Excess": -5.0}, {"Excess": 11.0}, required=("Excess",))


# --- transform_rl_model ---

def test_transform_rl_model_applies_all_three_substitutions():
    raw = ("x=/home/arash/Dropbox/St. Francis RTC paper/y\n"
           "setvalue; object=system, quantity=simulation_end_time, value=45291\n"
           "name=Opening,prior_distribution=normal,value=0\n")
    out = transform_rl_model(raw, "/backup/St. Francis RTC paper")
    assert "/backup/St. Francis RTC paper/y" in out
    assert "value=43861" in out
    assert "name=Opening,prior_distribution=normal,value=0.4" in out
    assert "/home/arash/Dropbox" not in out


# --- build_evidence: the missing-binary case, explicitly not "verified" ---

def test_build_evidence_missing_binary_is_skipped_not_verified(tmp_path):
    model = tmp_path / "rl.ohq"
    model.write_text("model contents")
    record = build_evidence(
        console_path=str(tmp_path / "no_such_console_binary"),
        model_path_unmodified=str(model),
        kernel_path=str(tmp_path / "no_such_kernel.so"),
        resources=str(tmp_path) + "/",
        workdir=str(tmp_path / "work"),
        backup_st_francis="/backup/St. Francis RTC paper",
        patch_sha256="deadbeef",
        engine_commit="abc123",
        forcing_hashes={},
    )
    assert record["status"] == "skipped_missing_binary"
    assert record["status"] != "verified"
    assert "console binary not found" in record["skip_reason"]


# --- build_evidence: full orchestration against synthetic fakes, no real binary/kernel ---

class _FakeProc:
    def __init__(self, returncode, stdout, stderr=""):
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


def _fixture_paths(tmp_path):
    model = tmp_path / "rl.ohq"
    model.write_text("/home/arash/Dropbox/St. Francis RTC paper/data\n"
                      "setvalue; object=system, quantity=simulation_end_time, value=45291\n"
                      "name=Opening,prior_distribution=normal,value=0\n")
    kernel = tmp_path / "libSF_rl.so"
    kernel.write_bytes(b"not a real kernel, just needs to exist for hashing")
    console = tmp_path / "OpenHydroQual-Console"
    console.write_bytes(b"not a real binary, just needs to exist")
    return str(model), str(kernel), str(console)


def test_build_evidence_verified_with_synthetic_fakes(tmp_path):
    model, kernel, console = _fixture_paths(tmp_path)

    def fake_run(console_path, model_path, workdir, resources, timeout=300):
        stdout = "Objective function 'Excess': 11.0\nObjective function 'Age_Load': 44.0\n"
        return [console_path, model_path], _FakeProc(0, stdout)

    def fake_compiled(kernel_path, opening, days, dt=1 / 24):
        return {"Excess": 11.05, "Age_Load": 44.1}

    record = build_evidence(
        console_path=console, model_path_unmodified=model, kernel_path=kernel,
        resources=str(tmp_path) + "/", workdir=str(tmp_path / "work"),
        backup_st_francis="/backup/St. Francis RTC paper", patch_sha256="deadbeef",
        engine_commit="abc123", forcing_hashes={"Humidity": "aaa"},
        _run_interpreter=fake_run, _compiled_objectives=fake_compiled,
    )
    assert record["status"] == "verified"
    assert record["interpreted"] == {"Excess": 11.0, "Age_Load": 44.0}
    assert record["compiled"] == {"Excess": 11.05, "Age_Load": 44.1}
    assert record["within_tolerance"] == {"Excess": True, "Age_Load": True}
    assert record["provenance"]["forcing_inputs_sha256"] == {"Humidity": "aaa"}
    assert record["provenance"]["transformed_model_sha256"]  # computed, not left out


# --- real-kernel-shaped values -- caught 2 December 2026 on the first actual (non-FakeKernel)
# build/run: compiled_objectives() returned numpy.float64 from the kernel's integral array,
# and numpy.float64 < tolerance produces numpy.bool_, which json.dump cannot serialize (unlike
# numpy.float64, which happens to subclass float and serializes fine -- only the bool broke).
# Every other test in this file uses plain-float fixtures and could not have caught this.

def test_compiled_objectives_returns_native_floats_not_numpy_scalars(monkeypatch):
    import numpy as np
    import kernel as kernel_mod

    class FakeNumpyKernel:
        def __init__(self, kernel_path):
            self.objectives = ["Excess", "Age_Load"]
            self.integral = np.array([11.0, 44.0])
            self._t = 0.0

        def initialize(self):
            self.t_start = 0.0

        def set_parameters(self, params):
            pass

        def time(self):
            return self._t

        def run_to(self, t):
            self._t = t

    monkeypatch.setattr(kernel_mod, "Kernel", FakeNumpyKernel)
    out = compiled_objectives("fake/path.so", opening=0.4, days=1, dt=1.0)
    assert out == {"Excess": 11.0, "Age_Load": 44.0}
    for value in out.values():
        assert type(value) is float, f"expected native float, got {type(value)}"


def test_build_evidence_record_is_json_serializable_with_numpy_like_compiled_values(tmp_path):
    import json

    import numpy as np

    model, kernel, console = _fixture_paths(tmp_path)

    def fake_run(console_path, model_path, workdir, resources, timeout=300):
        stdout = "Objective function 'Excess': 11.0\nObjective function 'Age_Load': 44.0\n"
        return [console_path, model_path], _FakeProc(0, stdout)

    def fake_compiled(kernel_path, opening, days, dt=1 / 24):
        # Deliberately returns numpy.float64, reproducing the real compiled_objectives()
        # contract that broke json.dump before the fix -- this test must be run against a
        # build_evidence() that tolerates numpy input even if compiled_objectives() itself
        # is now fixed at the source, since relative_differences()/within_tolerance must not
        # silently re-introduce the same failure for any other numpy-returning caller.
        return {"Excess": np.float64(11.05), "Age_Load": np.float64(44.1)}

    record = build_evidence(
        console_path=console, model_path_unmodified=model, kernel_path=kernel,
        resources=str(tmp_path) + "/", workdir=str(tmp_path / "work"),
        backup_st_francis="/backup/St. Francis RTC paper", patch_sha256="deadbeef",
        engine_commit="abc123", forcing_hashes={"Humidity": "aaa"},
        _run_interpreter=fake_run, _compiled_objectives=fake_compiled,
    )
    assert record["status"] == "verified"
    json.dumps(record)  # must not raise TypeError on a numpy.bool_ anywhere in the tree
    for value in record["within_tolerance"].values():
        assert type(value) is bool, f"expected native bool, got {type(value)}"
    assert type(record["comparison_passed"]) is bool


def test_build_evidence_failed_when_console_returncode_nonzero(tmp_path):
    model, kernel, console = _fixture_paths(tmp_path)

    def fake_run(console_path, model_path, workdir, resources, timeout=300):
        return [console_path, model_path], _FakeProc(1, "", "boom")

    record = build_evidence(
        console_path=console, model_path_unmodified=model, kernel_path=kernel,
        resources=str(tmp_path) + "/", workdir=str(tmp_path / "work"),
        backup_st_francis="/backup/St. Francis RTC paper", patch_sha256="deadbeef",
        engine_commit="abc123", forcing_hashes={}, _run_interpreter=fake_run,
    )
    assert record["status"] == "failed"
    assert record["status"] != "verified"


def test_build_evidence_failed_when_objective_missing_from_fake_output(tmp_path):
    model, kernel, console = _fixture_paths(tmp_path)

    def fake_run(console_path, model_path, workdir, resources, timeout=300):
        return [console_path, model_path], _FakeProc(0, "Objective function 'Excess': 11.0\n")

    record = build_evidence(
        console_path=console, model_path_unmodified=model, kernel_path=kernel,
        resources=str(tmp_path) + "/", workdir=str(tmp_path / "work"),
        backup_st_francis="/backup/St. Francis RTC paper", patch_sha256="deadbeef",
        engine_commit="abc123", forcing_hashes={}, _run_interpreter=fake_run,
    )
    assert record["status"] == "failed"
    assert "missing objective" in record["failure_reason"]


def test_build_evidence_failed_when_nonfinite_in_fake_output(tmp_path):
    model, kernel, console = _fixture_paths(tmp_path)

    def fake_run(console_path, model_path, workdir, resources, timeout=300):
        stdout = "Objective function 'Excess': nan\nObjective function 'Age_Load': 44.0\n"
        return [console_path, model_path], _FakeProc(0, stdout)

    record = build_evidence(
        console_path=console, model_path_unmodified=model, kernel_path=kernel,
        resources=str(tmp_path) + "/", workdir=str(tmp_path / "work"),
        backup_st_francis="/backup/St. Francis RTC paper", patch_sha256="deadbeef",
        engine_commit="abc123", forcing_hashes={}, _run_interpreter=fake_run,
    )
    assert record["status"] == "failed"
    assert "non-finite" in record["failure_reason"]


def test_build_evidence_failed_when_beyond_tolerance_not_silently_verified(tmp_path):
    """The actual false-verification bug Codex found: status used to be unconditionally
    "verified" after a successful comparison, even when within_tolerance contained False.
    A real disagreement (50% here, nowhere near the 2% default tolerance) must report
    status="failed", not "verified" with a buried False in within_tolerance."""
    model, kernel, console = _fixture_paths(tmp_path)

    def fake_run(console_path, model_path, workdir, resources, timeout=300):
        stdout = "Objective function 'Excess': 11.0\nObjective function 'Age_Load': 44.0\n"
        return [console_path, model_path], _FakeProc(0, stdout)

    def fake_compiled(kernel_path, opening, days, dt=1 / 24):
        return {"Excess": 22.0, "Age_Load": 44.0}   # Excess is 50% off

    record = build_evidence(
        console_path=console, model_path_unmodified=model, kernel_path=kernel,
        resources=str(tmp_path) + "/", workdir=str(tmp_path / "work"),
        backup_st_francis="/backup/St. Francis RTC paper", patch_sha256="deadbeef",
        engine_commit="abc123", forcing_hashes={},
        _run_interpreter=fake_run, _compiled_objectives=fake_compiled,
    )
    assert record["status"] == "failed"
    assert record["within_tolerance"] == {"Excess": False, "Age_Load": True}
    assert "Excess" in record["failure_reason"]


def test_build_evidence_failed_when_compiled_side_empty(tmp_path):
    """Propagates the relative_differences fix through the full orchestration: an empty
    compiled dict must fail, not vacuously "verify" with zero comparisons."""
    model, kernel, console = _fixture_paths(tmp_path)

    def fake_run(console_path, model_path, workdir, resources, timeout=300):
        stdout = "Objective function 'Excess': 11.0\nObjective function 'Age_Load': 44.0\n"
        return [console_path, model_path], _FakeProc(0, stdout)

    def fake_compiled(kernel_path, opening, days, dt=1 / 24):
        return {}

    record = build_evidence(
        console_path=console, model_path_unmodified=model, kernel_path=kernel,
        resources=str(tmp_path) + "/", workdir=str(tmp_path / "work"),
        backup_st_francis="/backup/St. Francis RTC paper", patch_sha256="deadbeef",
        engine_commit="abc123", forcing_hashes={},
        _run_interpreter=fake_run, _compiled_objectives=fake_compiled,
    )
    assert record["status"] == "failed"
    assert record["status"] != "verified"


def test_build_evidence_failed_when_compiled_value_negative(tmp_path):
    model, kernel, console = _fixture_paths(tmp_path)

    def fake_run(console_path, model_path, workdir, resources, timeout=300):
        stdout = "Objective function 'Excess': 11.0\nObjective function 'Age_Load': 44.0\n"
        return [console_path, model_path], _FakeProc(0, stdout)

    def fake_compiled(kernel_path, opening, days, dt=1 / 24):
        return {"Excess": -11.0, "Age_Load": 44.0}

    record = build_evidence(
        console_path=console, model_path_unmodified=model, kernel_path=kernel,
        resources=str(tmp_path) + "/", workdir=str(tmp_path / "work"),
        backup_st_francis="/backup/St. Francis RTC paper", patch_sha256="deadbeef",
        engine_commit="abc123", forcing_hashes={},
        _run_interpreter=fake_run, _compiled_objectives=fake_compiled,
    )
    assert record["status"] == "failed"
    assert "negative" in record["failure_reason"]


def test_build_evidence_failed_not_crashed_on_interpreter_timeout(tmp_path):
    """Codex's point: an exception from the interpreter call (timeout, launch failure) used to
    propagate uncaught, crashing before any evidence was written at all. Must instead produce
    a "failed" record with the exception retained as diagnostics."""
    import subprocess
    model, kernel, console = _fixture_paths(tmp_path)

    def fake_run_timeout(console_path, model_path, workdir, resources, timeout=300):
        raise subprocess.TimeoutExpired(cmd=[console_path], timeout=timeout)

    record = build_evidence(
        console_path=console, model_path_unmodified=model, kernel_path=kernel,
        resources=str(tmp_path) + "/", workdir=str(tmp_path / "work"),
        backup_st_francis="/backup/St. Francis RTC paper", patch_sha256="deadbeef",
        engine_commit="abc123", forcing_hashes={}, _run_interpreter=fake_run_timeout,
    )
    assert record["status"] == "failed"
    assert "timeout" in record["failure_reason"].lower()
    assert "provenance" in record   # evidence was still written, not lost to a crash


def test_build_evidence_failed_not_crashed_on_compiled_side_exception(tmp_path):
    model, kernel, console = _fixture_paths(tmp_path)

    def fake_run(console_path, model_path, workdir, resources, timeout=300):
        stdout = "Objective function 'Excess': 11.0\nObjective function 'Age_Load': 44.0\n"
        return [console_path, model_path], _FakeProc(0, stdout)

    def fake_compiled_raises(kernel_path, opening, days, dt=1 / 24):
        raise RuntimeError("kernel ABI mismatch")

    record = build_evidence(
        console_path=console, model_path_unmodified=model, kernel_path=kernel,
        resources=str(tmp_path) + "/", workdir=str(tmp_path / "work"),
        backup_st_francis="/backup/St. Francis RTC paper", patch_sha256="deadbeef",
        engine_commit="abc123", forcing_hashes={},
        _run_interpreter=fake_run, _compiled_objectives=fake_compiled_raises,
    )
    assert record["status"] == "failed"
    assert "kernel ABI mismatch" in record["failure_reason"]


# --- gate_b_parity_evidence.py's own two new helpers: hash_directory, worktree_location_metadata
# (renamed from verify_binary_commit per Codex's 27 November 23:08 review: a worktree HEAD match
# is location/source metadata only, not build verification) ---

from gate_b_parity_evidence import hash_directory, worktree_location_metadata  # noqa: E402


def test_hash_directory_deterministic_and_change_sensitive(tmp_path):
    (tmp_path / "a.txt").write_text("hello")
    (tmp_path / "b.txt").write_text("world")
    h1 = hash_directory(str(tmp_path))
    h2 = hash_directory(str(tmp_path))
    assert h1 == h2 and h1 is not None
    (tmp_path / "b.txt").write_text("CHANGED")
    assert hash_directory(str(tmp_path)) != h1


def test_hash_directory_missing_path_returns_none(tmp_path):
    assert hash_directory(str(tmp_path / "does_not_exist")) is None


def test_worktree_location_metadata_missing_binary_not_checked(tmp_path):
    result = worktree_location_metadata(str(tmp_path / "no_such_binary"), "deadbeef")
    assert result["checked"] is False


def test_worktree_location_metadata_no_git_repo_not_checked(tmp_path):
    binary = tmp_path / "some_binary"
    binary.write_bytes(b"x")
    result = worktree_location_metadata(str(binary), "deadbeef")
    assert result["checked"] is False
    assert "no matching engine repository" in result["reason"]


def test_worktree_location_metadata_real_repo_detects_mismatch():
    """Exercises the real git-detection path against the actual engine repo (read-only -- git
    rev-parse only, no mutation) -- must be a path under OpenHydroQual specifically (the one
    repo with both aquifolium/ and codegen/ alongside .git), not the RL repo. The declared
    commit is deliberately wrong, so this must report checked=True, matches=False, not
    silently pass."""
    engine = os.environ.get("OHQ_ENGINE_REPO", "/mnt/3rd900/Projects/OpenHydroQual")
    binary = os.path.join(engine, "aquifolium", "src", "System.cpp")
    result = worktree_location_metadata(binary, "0000000000000000000000000000000000000000")
    assert result["checked"] is True
    assert result["matches"] is False


def test_worktree_location_metadata_stray_dot_git_without_engine_markers_not_trusted(tmp_path):
    """The actual bug this fix addresses: a `.git` directory alone (e.g. /tmp's own, unrelated
    to this project) must not be trusted as the engine repo just because it's the nearest one
    found walking up -- requires aquifolium/ and codegen/ alongside it too."""
    (tmp_path / ".git").mkdir()   # a real .git-looking directory, but no engine markers
    binary = tmp_path / "some_binary"
    binary.write_bytes(b"x")
    result = worktree_location_metadata(str(binary), "deadbeef")
    assert result["checked"] is False


# --- 27 November 23:08 EST review: exception_diagnostics, load_build_manifest,
# verify_build_provenance, and build_evidence()'s comparison_passed/build_provenance fields ---

import json
import subprocess

from ohq_console_parity import (  # noqa: E402
    exception_diagnostics, load_build_manifest, verify_build_provenance, sha256,
)


def test_exception_diagnostics_plain_exception_has_repr_and_type():
    diag = exception_diagnostics(ValueError("boom"))
    assert diag["exception_type"] == "ValueError"
    assert "boom" in diag["exception_repr"]
    assert "cmd" not in diag and "timeout" not in diag


def test_exception_diagnostics_timeout_expired_extracts_cmd_and_partial_output():
    exc = subprocess.TimeoutExpired(cmd=["console", "--run"], timeout=30,
                                     output=b"partial stdout here", stderr=b"partial stderr here")
    diag = exception_diagnostics(exc)
    assert diag["cmd"] == ["console", "--run"]
    assert diag["timeout"] == 30
    assert diag["partial_stdout"] == "partial stdout here"
    assert diag["partial_stderr"] == "partial stderr here"


def test_load_build_manifest_missing_file_returns_none(tmp_path):
    assert load_build_manifest(str(tmp_path / "no_manifest.json")) is None


def test_load_build_manifest_present_file_parsed(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"binary_sha256": "abc", "patch_sha256": "def"}))
    assert load_build_manifest(str(manifest_path)) == {"binary_sha256": "abc", "patch_sha256": "def"}


def test_verify_build_provenance_no_manifest_path_given(tmp_path):
    binary = tmp_path / "console"
    binary.write_bytes(b"x")
    result = verify_build_provenance(str(binary), None, "patchhash", "enginecommit")
    assert result["status"] == "no_manifest"


def test_verify_build_provenance_manifest_file_missing(tmp_path):
    binary = tmp_path / "console"
    binary.write_bytes(b"x")
    result = verify_build_provenance(str(binary), str(tmp_path / "absent_manifest.json"),
                                      "patchhash", "enginecommit")
    assert result["status"] == "no_manifest"


def test_verify_build_provenance_binary_hash_mismatched(tmp_path):
    binary = tmp_path / "console"
    binary.write_bytes(b"current content")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "binary_sha256": "not-the-real-hash", "patch_sha256": "patchhash",
        "engine_commit": "enginecommit",
    }))
    result = verify_build_provenance(str(binary), str(manifest_path), "patchhash", "enginecommit")
    assert result["status"] == "mismatched"
    assert result["binary_matches"] is False


def test_verify_build_provenance_patch_hash_mismatched(tmp_path):
    binary = tmp_path / "console"
    binary.write_bytes(b"current content")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "binary_sha256": sha256(str(binary)), "patch_sha256": "wrong-patch-hash",
        "engine_commit": "enginecommit",
    }))
    result = verify_build_provenance(str(binary), str(manifest_path), "patchhash", "enginecommit")
    assert result["status"] == "mismatched"
    assert result["patch_matches"] is False


def test_verify_build_provenance_engine_commit_mismatched(tmp_path):
    """The actual bug Codex's 28 November 05:15 review found: two matching hashes (binary,
    patch) were previously treated as full provenance, even if the manifest's engine commit
    was for an entirely different build. A manifest copied from a different engine checkout
    could carry the right binary/patch hash (e.g. an identical patch applied at a different
    commit) and still falsely "verify" without this check."""
    binary = tmp_path / "console"
    binary.write_bytes(b"current content")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "binary_sha256": sha256(str(binary)), "patch_sha256": "patchhash",
        "engine_commit": "the-wrong-commit",
    }))
    result = verify_build_provenance(str(binary), str(manifest_path), "patchhash", "enginecommit")
    assert result["status"] == "mismatched"
    assert result["binary_matches"] is True
    assert result["patch_matches"] is True
    assert result["engine_commit_matches"] is False


def test_verify_build_provenance_all_three_match_verified(tmp_path):
    binary = tmp_path / "console"
    binary.write_bytes(b"current content")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "binary_sha256": sha256(str(binary)), "patch_sha256": "patchhash",
        "engine_commit": "enginecommit",
    }))
    result = verify_build_provenance(str(binary), str(manifest_path), "patchhash", "enginecommit")
    assert result["status"] == "verified"
    assert result["manifest_sha256"] == sha256(str(manifest_path))


def test_verify_build_provenance_malformed_json_not_crashed(tmp_path):
    binary = tmp_path / "console"
    binary.write_bytes(b"x")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{ not valid json ]")
    result = verify_build_provenance(str(binary), str(manifest_path), "patchhash", "enginecommit")
    assert result["status"] == "malformed_manifest"
    assert result["manifest_sha256"] == sha256(str(manifest_path))


def test_verify_build_provenance_missing_schema_field_not_silently_verified(tmp_path):
    """A manifest missing engine_commit entirely (e.g. an old-format manifest) must not be
    treated as if the check passed or as a plain hash mismatch -- it's a schema problem,
    reported as such, not silently defaulted to pass or confused with "mismatched"."""
    binary = tmp_path / "console"
    binary.write_bytes(b"current content")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "binary_sha256": sha256(str(binary)), "patch_sha256": "patchhash",
    }))
    result = verify_build_provenance(str(binary), str(manifest_path), "patchhash", "enginecommit")
    assert result["status"] == "invalid_manifest_schema"
    assert result["missing_fields"] == ["engine_commit"]


@pytest.mark.parametrize("bad_json", ["null", "42", '["binary_sha256", "patch_sha256", "engine_commit"]'])
def test_verify_build_provenance_non_object_manifest_not_crashed(tmp_path, bad_json):
    """Codex's 28 November 11:19 review: valid JSON that isn't a JSON object used to crash --
    `f not in manifest` raises TypeError for null/a number, and a list containing the required
    field names as plain elements (not keys) used to pass the old membership check and then
    crash on manifest["binary_sha256"]. All three must be reported as a schema problem, never
    an uncaught exception."""
    binary = tmp_path / "console"
    binary.write_bytes(b"x")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(bad_json)
    result = verify_build_provenance(str(binary), str(manifest_path), "patchhash", "enginecommit")
    assert result["status"] == "invalid_manifest_schema"


def test_verify_build_provenance_field_present_but_wrong_type_not_silently_accepted(tmp_path):
    """A field that exists but isn't a usable identity string (here, a number instead of a
    hash string) must be treated the same as a missing field, not passed through to a
    comparison that would just compare a string to a number and call it a plain mismatch."""
    binary = tmp_path / "console"
    binary.write_bytes(b"current content")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "binary_sha256": 12345, "patch_sha256": "patchhash", "engine_commit": "enginecommit",
    }))
    result = verify_build_provenance(str(binary), str(manifest_path), "patchhash", "enginecommit")
    assert result["status"] == "invalid_manifest_schema"
    assert result["missing_fields"] == ["binary_sha256"]


def test_verify_build_provenance_field_present_but_empty_string_not_silently_accepted(tmp_path):
    binary = tmp_path / "console"
    binary.write_bytes(b"current content")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "binary_sha256": sha256(str(binary)), "patch_sha256": "", "engine_commit": "enginecommit",
    }))
    result = verify_build_provenance(str(binary), str(manifest_path), "patchhash", "enginecommit")
    assert result["status"] == "invalid_manifest_schema"
    assert result["missing_fields"] == ["patch_sha256"]


def test_verify_build_provenance_manifest_path_is_a_directory_not_crashed(tmp_path):
    """Codex's 28 November 11:19 review: manifest_sha256 = sha256(manifest_path) used to run
    BEFORE the try/except, so a directory given as manifest_path (os.path.exists is True for
    directories, and open()ing one raises IsADirectoryError) crashed uncaught instead of being
    reported as "malformed_manifest"."""
    binary = tmp_path / "console"
    binary.write_bytes(b"x")
    manifest_dir = tmp_path / "manifest_is_a_dir.json"
    manifest_dir.mkdir()
    result = verify_build_provenance(str(binary), str(manifest_dir), "patchhash", "enginecommit")
    assert result["status"] == "malformed_manifest"


def test_verify_build_provenance_manifest_unreadable_not_crashed(tmp_path):
    binary = tmp_path / "console"
    binary.write_bytes(b"x")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "binary_sha256": sha256(str(binary)), "patch_sha256": "patchhash",
        "engine_commit": "enginecommit",
    }))
    manifest_path.chmod(0o000)
    try:
        if os.access(str(manifest_path), os.R_OK):
            pytest.skip("running as a user that can read a 0o000 file (e.g. root); cannot exercise this case")
        result = verify_build_provenance(str(binary), str(manifest_path), "patchhash", "enginecommit")
        assert result["status"] == "malformed_manifest"
    finally:
        manifest_path.chmod(0o644)


def test_build_evidence_verified_record_has_separate_comparison_passed_and_build_provenance(tmp_path):
    """The two fields must never be conflated: a verified comparison with no manifest path given
    must still report comparison_passed=True while build_provenance stays "no_manifest_path_given"
    -- a passing numeric comparison does not imply confirmed build provenance."""
    model, kernel, console = _fixture_paths(tmp_path)

    def fake_run(console_path, model_path, workdir, resources, timeout=300):
        stdout = "Objective function 'Excess': 10.0\nObjective function 'Age_Load': 5.0\n"
        return [console_path, model_path], _FakeProc(0, stdout)

    def fake_compiled(kernel_path, opening, days, dt=1 / 24):
        return {"Excess": 10.0, "Age_Load": 5.0}

    record = build_evidence(
        console_path=console, model_path_unmodified=model, kernel_path=kernel,
        resources=str(tmp_path) + "/", workdir=str(tmp_path / "work"),
        backup_st_francis="/backup/St. Francis RTC paper", patch_sha256="deadbeef",
        engine_commit="abc123", forcing_hashes={},
        _run_interpreter=fake_run, _compiled_objectives=fake_compiled,
    )
    assert record["status"] == "verified"
    assert record["comparison_passed"] is True
    assert record["build_provenance"]["status"] == "no_manifest_path_given"


def test_build_evidence_failed_record_still_has_comparison_passed_false_and_build_provenance(tmp_path):
    model, kernel, console = _fixture_paths(tmp_path)

    def fake_run(console_path, model_path, workdir, resources, timeout=300):
        stdout = "Objective function 'Excess': 10.0\nObjective function 'Age_Load': 5.0\n"
        return [console_path, model_path], _FakeProc(0, stdout)

    def fake_compiled(kernel_path, opening, days, dt=1 / 24):
        return {"Excess": 999.0, "Age_Load": 5.0}

    record = build_evidence(
        console_path=console, model_path_unmodified=model, kernel_path=kernel,
        resources=str(tmp_path) + "/", workdir=str(tmp_path / "work"),
        backup_st_francis="/backup/St. Francis RTC paper", patch_sha256="deadbeef",
        engine_commit="abc123", forcing_hashes={},
        _run_interpreter=fake_run, _compiled_objectives=fake_compiled,
    )
    assert record["status"] == "failed"
    assert record["comparison_passed"] is False
    assert "build_provenance" in record


def test_build_evidence_wires_build_manifest_path_through_to_build_provenance(tmp_path):
    model, kernel, console = _fixture_paths(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "binary_sha256": sha256(console), "patch_sha256": "deadbeef",
        "engine_commit": "abc123",
    }))

    def fake_run(console_path, model_path, workdir, resources, timeout=300):
        stdout = "Objective function 'Excess': 10.0\nObjective function 'Age_Load': 5.0\n"
        return [console_path, model_path], _FakeProc(0, stdout)

    def fake_compiled(kernel_path, opening, days, dt=1 / 24):
        return {"Excess": 10.0, "Age_Load": 5.0}

    record = build_evidence(
        console_path=console, model_path_unmodified=model, kernel_path=kernel,
        resources=str(tmp_path) + "/", workdir=str(tmp_path / "work"),
        backup_st_francis="/backup/St. Francis RTC paper", patch_sha256="deadbeef",
        engine_commit="abc123", forcing_hashes={}, build_manifest_path=str(manifest_path),
        _run_interpreter=fake_run, _compiled_objectives=fake_compiled,
    )
    assert record["build_provenance"]["status"] == "verified"


def test_build_evidence_build_manifest_wrong_engine_commit_not_verified(tmp_path):
    """Exercises build_evidence's own wiring of the engine-commit check, not just
    verify_build_provenance in isolation: a manifest recorded under a different engine commit
    than the one build_evidence declares must not be reported as verified provenance, even
    though the comparison itself (interpreted vs compiled) still passes independently."""
    model, kernel, console = _fixture_paths(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "binary_sha256": sha256(console), "patch_sha256": "deadbeef",
        "engine_commit": "some-other-commit",
    }))

    def fake_run(console_path, model_path, workdir, resources, timeout=300):
        stdout = "Objective function 'Excess': 10.0\nObjective function 'Age_Load': 5.0\n"
        return [console_path, model_path], _FakeProc(0, stdout)

    def fake_compiled(kernel_path, opening, days, dt=1 / 24):
        return {"Excess": 10.0, "Age_Load": 5.0}

    record = build_evidence(
        console_path=console, model_path_unmodified=model, kernel_path=kernel,
        resources=str(tmp_path) + "/", workdir=str(tmp_path / "work"),
        backup_st_francis="/backup/St. Francis RTC paper", patch_sha256="deadbeef",
        engine_commit="abc123", forcing_hashes={}, build_manifest_path=str(manifest_path),
        _run_interpreter=fake_run, _compiled_objectives=fake_compiled,
    )
    assert record["comparison_passed"] is True
    assert record["build_provenance"]["status"] == "mismatched"
    assert record["build_provenance"]["engine_commit_matches"] is False


def test_build_evidence_skipped_missing_binary_still_has_comparison_passed_and_build_provenance(tmp_path):
    model, kernel, _console = _fixture_paths(tmp_path)
    record = build_evidence(
        console_path=str(tmp_path / "no_such_binary"),
        model_path_unmodified=model, kernel_path=kernel,
        resources=str(tmp_path) + "/", workdir=str(tmp_path / "work"),
        backup_st_francis="/backup/St. Francis RTC paper", patch_sha256="deadbeef",
        engine_commit="abc123", forcing_hashes={},
    )
    assert record["status"] == "skipped_missing_binary"
    assert record["comparison_passed"] is False
    assert "build_provenance" in record
