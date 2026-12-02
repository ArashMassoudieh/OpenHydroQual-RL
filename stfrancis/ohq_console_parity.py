"""
Shared logic for the interpreted-vs-compiled parity comparison (Gate B), used by both
tests/stfrancis/test_kernel_dependent.py's test_thirty_day_parity_interpreted_vs_compiled_
kernel and the standalone evidence-capture entry point gate_b_parity_evidence.py -- one
parsing/comparison implementation so the two never diverge (Codex's 27 November 11:08 ask).

Nothing in this module launches the real solver, runs a subprocess, or touches a kernel at
import time. Every function that does real work (run_interpreter, compiled_objectives,
build_evidence) only acts when called explicitly with real paths; build_evidence's own
injectable _run_interpreter/_compiled_objectives parameters let tests exercise its full
orchestration logic against synthetic fakes without a real binary or kernel.

Revised per Codex's 27 November 17:11 review, which found real false-verification paths in
the first version -- fixed here, not just acknowledged:
  1. status could be "verified" even with a within_tolerance entry False.
  2. relative_differences silently skipped a name missing from the compiled side, so an
     EMPTY compiled dict could yield "verified" with zero actual comparisons (vacuously true).
  3. the ratio used abs() on the numerator only, not the whole expression -- a negative
     compiled value (physically invalid for Excess/Age_Load, which are both non-negative
     integrals) could produce a negative "relative difference" that satisfies `diff < tolerance`
     trivially, regardless of the true magnitude of disagreement.
  4. an exception from the interpreter subprocess call (timeout, launch failure) or from the
     compiled-kernel call would propagate uncaught, crashing before any evidence was written.

Revised again per Codex's 27 November 23:08 review:
  5. A caught exception's repr() alone can omit genuinely captured diagnostics -- a
     subprocess.TimeoutExpired carries its own .cmd/.timeout/.stdout/.stderr, which repr()
     doesn't render usefully. _exception_diagnostics() extracts them explicitly.
  6. "Which git commit is the binary's containing directory at right now" is NOT evidence of
     what state the binary was actually BUILT from -- a worktree's HEAD can move after a build
     without anyone rebuilding, leaving a stale binary. build_evidence() now reports
     "comparison_passed" and "build_provenance" as two separate, never-conflated fields;
     verify_build_provenance() checks a retained, build-time-written manifest (binary hash +
     patch hash recorded at the moment of the actual build) instead of inferring anything from
     a worktree's current location.

Revised again per Codex's 28 November 05:15 review: verify_build_provenance() previously
compared only binary and patch hashes against the manifest -- a manifest recording the wrong
engine commit (e.g. copied from a different build) would still "verify" as long as the binary
and patch hashes happened to match. Fixed:
  7. expected_engine_commit is now a required parameter and part of the match -- "verified"
     requires binary, patch, AND engine commit to all agree with the manifest, not two of
     three. A required-field schema check ("invalid_manifest_schema") and malformed-JSON
     handling ("malformed_manifest") are now explicit statuses rather than letting a bad
     manifest raise uncaught or silently skip a missing field. The manifest FILE's own sha256
     is now included in every result where the file was successfully read, for traceability.

Revised again per Codex's 28 November 11:19 review, which found two more real defects in the
27 November 05:15 fix:
  8. Valid JSON that is the wrong SHAPE (a JSON null/number/list instead of an object) used to
     reach `f not in manifest` (raising TypeError for null/number) or `manifest["binary_sha256"]`
     (raising TypeError for a list) -- an uncaught crash, not a reported status. Fixed: the
     manifest's type is checked explicitly (`isinstance(manifest, dict)`) before any field
     lookup, and each required field's value must itself be a non-empty string -- a present-
     but-wrong-typed or empty-string field is reported via "invalid_manifest_schema" exactly
     like a missing one, never silently accepted or allowed to crash downstream.
  9. The manifest file's own sha256 was computed BEFORE the surrounding try/except, so an
     unreadable path (permission error) or a directory given as manifest_path (os.path.exists
     is True for directories; open()ing one raises IsADirectoryError) could still crash
     uncaught. Fixed: hashing the manifest file is now inside the same protected block as
     parsing it, so any read failure is reported as "malformed_manifest" instead of raising.
"""
import hashlib
import json
import math
import os


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def parse_objective_output(stdout, required):
    """Parses "Objective function '<name>': <value>" lines from console stdout. Raises
    ValueError naming exactly what's wrong -- a missing required objective, or a non-finite
    value -- rather than a bare assert a caller could silently swallow."""
    found = {}
    for line in stdout.splitlines():
        if line.startswith("Objective function '"):
            name = line.split("'")[1]
            value = float(line.rsplit(":", 1)[1])
            if not math.isfinite(value):
                raise ValueError(f"objective {name!r} is non-finite ({value!r}) in console output")
            found[name] = value
    missing = set(required) - set(found)
    if missing:
        raise ValueError(f"missing objective(s) {sorted(missing)} in console output: {stdout!r}")
    return found


def relative_differences(a, b, required):
    """{name: |a[name]-b[name]| / |b[name]|} for every name in `required`. Requires BOTH `a`
    and `b` to contain every name in `required` -- a missing or extra-skipped key is a
    ValueError, not a silently shorter result (an empty or partial comparison must never look
    like a complete, passing one). Requires every value (in both a and b) to be finite and
    non-negative -- Excess/Age_Load are both non-negative integrals by construction, so a
    negative value is itself invalid input, not just a denominator-sign quirk to route around.
    """
    required = set(required)
    missing_a = required - set(a)
    missing_b = required - set(b)
    if missing_a:
        raise ValueError(f"interpreted side missing required objective(s): {sorted(missing_a)}")
    if missing_b:
        raise ValueError(f"compiled side missing required objective(s): {sorted(missing_b)}")
    out = {}
    for name in sorted(required):
        av, bv = a[name], b[name]
        if not (math.isfinite(av) and math.isfinite(bv)):
            raise ValueError(f"non-finite value for {name!r}: a={av!r} b={bv!r}")
        if av < 0 or bv < 0:
            raise ValueError(f"negative value for {name!r} (physically invalid for an "
                              f"Excess/Age_Load integral): a={av!r} b={bv!r}")
        if bv == 0:
            raise ValueError(f"zero denominator for {name!r}: a={av!r} b={bv!r}")
        diff = abs(abs(av - bv) / bv)   # abs() of the whole ratio, not just the numerator
        if not math.isfinite(diff):
            raise ValueError(f"non-finite relative difference for {name!r}: a={av!r} b={bv!r}")
        out[name] = diff
    return out


def exception_diagnostics(e):
    """Extracts whatever diagnostics a caught exception actually carries -- command, timeout,
    partial stdout/stderr -- rather than relying on repr(e) alone. A subprocess.TimeoutExpired
    specifically carries .cmd/.timeout/.stdout/.stderr (populated when captured before the
    timeout fired), none of which repr() renders in a readable, retainable way."""
    out = {"exception_repr": repr(e), "exception_type": type(e).__name__}
    for attr, key in (("cmd", "cmd"), ("timeout", "timeout")):
        val = getattr(e, attr, None)
        if val is not None:
            out[key] = val
    for attr, key in (("stdout", "partial_stdout"), ("stderr", "partial_stderr")):
        val = getattr(e, attr, None)
        if val is not None:
            out[key] = val if isinstance(val, str) else val.decode(errors="replace")
    return out


def load_build_manifest(manifest_path):
    """A retained build manifest -- written AT BUILD TIME (not yet, since no build has been
    authorized), recording {"binary_sha256", "patch_sha256", ...} for the specific binary that
    build produced. Returns None if manifest_path is falsy (no path given) or no manifest
    exists there -- never raises on a missing/absent path, so callers can pass None freely."""
    if not manifest_path or not os.path.exists(manifest_path):
        return None
    return json.load(open(manifest_path))


REQUIRED_MANIFEST_FIELDS = ("binary_sha256", "patch_sha256", "engine_commit")


def verify_build_provenance(console_path, manifest_path, expected_patch_sha256,
                             expected_engine_commit):
    """The actual provenance check, per Codex's 27 November 23:08 correction -- NOT "what
    commit is the binary's containing directory at right now" (a worktree's HEAD can move
    after a build without anyone rebuilding, leaving a stale binary that no longer reflects
    its own directory). This checks a manifest written at build time against the binary's
    CURRENT hash, which can't go stale the same way.

    Per Codex's 28 November 05:15 correction: two matching hashes (binary, patch) are NOT
    "verified engine provenance" by themselves -- a manifest could be copied from a build of a
    different engine commit entirely and still match on those two alone. `expected_engine_commit`
    is therefore a required argument and part of the match, not optional.

    Always returns a dict with an explicit "status":
    - "no_manifest" -- no manifest_path given, or nothing exists there (genuinely unverified,
      not assumed fine);
    - "malformed_manifest" -- the path can't be read and parsed as a JSON object at all:
      invalid JSON, a permission error, or the path being a directory rather than a file;
    - "invalid_manifest_schema" -- successfully parsed JSON, but it is not a JSON object, or
      one or more of REQUIRED_MANIFEST_FIELDS is missing, non-string, or an empty string --
      a manifest schema violation, not treated as a pass-by-default and never allowed to
      reach a field lookup that could raise;
    - "mismatched" -- binary, patch, or engine-commit identity disagrees with what the
      manifest recorded (or the binary no longer exists);
    - "verified" -- binary hash, patch hash, AND engine commit all agree with the manifest.

    Every result where the manifest file was actually read successfully also carries
    "manifest_sha256" -- the hash of the manifest file itself, retained for traceability (e.g.
    to confirm later which exact manifest content a "verified" result was checked against)."""
    if not manifest_path or not os.path.exists(manifest_path):
        return {"status": "no_manifest", "manifest_path": manifest_path}

    try:
        manifest_sha256 = sha256(manifest_path)
    except OSError as e:
        return {"status": "malformed_manifest", "manifest_path": manifest_path, "reason": repr(e)}

    try:
        manifest = load_build_manifest(manifest_path)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as e:
        return {"status": "malformed_manifest", "manifest_path": manifest_path,
                "manifest_sha256": manifest_sha256, "reason": repr(e)}

    if not isinstance(manifest, dict):
        return {"status": "invalid_manifest_schema", "manifest": manifest,
                "manifest_sha256": manifest_sha256,
                "missing_fields": list(REQUIRED_MANIFEST_FIELDS),
                "reason": f"manifest must be a JSON object, got {type(manifest).__name__}"}

    missing_fields = [f for f in REQUIRED_MANIFEST_FIELDS
                       if not isinstance(manifest.get(f), str) or not manifest.get(f)]
    if missing_fields:
        return {"status": "invalid_manifest_schema", "manifest": manifest,
                "manifest_sha256": manifest_sha256, "missing_fields": missing_fields}

    if not os.path.exists(console_path):
        return {"status": "mismatched", "reason": "binary does not exist",
                "manifest": manifest, "manifest_sha256": manifest_sha256}

    actual_binary_sha256 = sha256(console_path)
    binary_matches = actual_binary_sha256 == manifest["binary_sha256"]
    patch_matches = expected_patch_sha256 == manifest["patch_sha256"]
    engine_commit_matches = expected_engine_commit == manifest["engine_commit"]
    if binary_matches and patch_matches and engine_commit_matches:
        return {"status": "verified", "manifest": manifest, "manifest_sha256": manifest_sha256}
    return {"status": "mismatched", "manifest": manifest, "manifest_sha256": manifest_sha256,
            "actual_binary_sha256": actual_binary_sha256,
            "binary_matches": binary_matches, "patch_matches": patch_matches,
            "engine_commit_matches": engine_commit_matches}


def transform_rl_model(raw_text, backup_st_francis):
    """The exact text substitution the parity test applies to models/rl.ohq -- extracted so
    both the test and the evidence script transform it identically, never two copies that
    could silently diverge. Same three literal substitutions as the test, unparameterized by
    design: this is one fixed scenario (30-day window, opening=0.4), not a general tool."""
    text = raw_text.replace("/home/arash/Dropbox/St. Francis RTC paper", backup_st_francis)
    text = text.replace("setvalue; object=system, quantity=simulation_end_time, value=45291",
                         "setvalue; object=system, quantity=simulation_end_time, value=43861")
    text = text.replace("name=Opening,prior_distribution=normal,value=0",
                         "name=Opening,prior_distribution=normal,value=0.4")
    return text


def run_interpreter(console_path, model_path, workdir, resources, timeout=300):
    """Runs the console tool against model_path. Raises FileNotFoundError up front with a
    clear message if console_path doesn't exist, rather than a subprocess failing obscurely."""
    import subprocess
    if not os.path.exists(console_path):
        raise FileNotFoundError(f"console binary not found: {console_path}")
    cmd = [console_path, model_path, "-w", workdir, "-r", resources, "-q", "--skip-verify"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return cmd, proc


def compiled_objectives(kernel_path, opening, days, dt=1 / 24):
    """Runs the compiled .so kernel for `days` days at a fixed `opening`. Returns native
    Python floats, not numpy.float64 -- k.integral is a numpy array, and a numpy.float64
    flowing into relative_differences()'s `<` comparison produces numpy.bool_, which (unlike
    numpy.float64) json.dump cannot serialize. Every test exercises this via FakeKernel
    (plain Python floats), so this never surfaced until a real kernel run (2 December 2026)."""
    from kernel import Kernel
    k = Kernel(kernel_path)
    k.initialize()
    k.set_parameters({"Opening": opening})
    t1 = k.t_start + days
    while k.time() < t1 - 1e-9:
        k.run_to(min(k.time() + dt, t1))
    return {name: float(v) for name, v in zip(k.objectives, k.integral)}


def build_evidence(console_path, model_path_unmodified, kernel_path, resources, workdir,
                    backup_st_francis, patch_sha256, engine_commit, forcing_hashes,
                    required=("Excess", "Age_Load"), tolerance=0.02,
                    resources_sha256=None, resources_path=None, build_manifest_path=None,
                    _run_interpreter=run_interpreter, _compiled_objectives=compiled_objectives):
    """The full orchestration: builds the evidence record with an explicit `status` field --
    "skipped_missing_binary" (never confused with "verified"), "failed" (anything short of a
    complete, in-tolerance comparison on every required objective), or "verified" (every
    required objective present on both sides, finite, non-negative, and within tolerance --
    all of it, not some of it).

    `comparison_passed` (bool, always present -- False for any status short of "verified",
    including "skipped_missing_binary" where no comparison ran at all) and `build_provenance`
    (always present, from verify_build_provenance against build_manifest_path) are deliberately
    SEPARATE fields -- per Codex's 27 November 23:08
    correction, `status="verified"` must never be read as also implying the binary's build
    provenance was confirmed. A caller wanting both must check both fields explicitly.

    `_run_interpreter`/`_compiled_objectives` are injectable so tests can exercise this whole
    function against synthetic fakes, never a real binary or kernel, while still testing the
    real logic. Any exception from either call is caught and recorded as a "failed" status,
    with exception_diagnostics() retaining whatever the exception actually carried (command,
    timeout, partial stdout/stderr) rather than a bare repr() -- never left to crash before any
    evidence is written."""
    provenance = {
        "engine_commit": engine_commit,
        "patch_sha256": patch_sha256,
        "unmodified_model_sha256": sha256(model_path_unmodified),
        "kernel_sha256": sha256(kernel_path) if os.path.exists(kernel_path) else None,
        "console_binary_path": console_path,
        "console_binary_sha256": sha256(console_path) if os.path.exists(console_path) else None,
        "forcing_inputs_sha256": dict(forcing_hashes),
        "resources_path": resources_path if resources_path is not None else resources,
        "resources_sha256": resources_sha256,
    }
    build_provenance = (verify_build_provenance(console_path, build_manifest_path, patch_sha256,
                                                 engine_commit)
                         if build_manifest_path else {"status": "no_manifest_path_given"})
    if not os.path.exists(console_path):
        return {"status": "skipped_missing_binary", "comparison_passed": False,
                "skip_reason": f"console binary not found: {console_path}",
                "provenance": provenance, "build_provenance": build_provenance}

    raw_text = open(model_path_unmodified).read()
    transformed = transform_rl_model(raw_text, backup_st_francis)
    provenance["transformed_model_sha256"] = hashlib.sha256(transformed.encode()).hexdigest()

    os.makedirs(workdir, exist_ok=True)
    model_path = os.path.join(workdir, "rl_30day_open.ohq")
    with open(model_path, "w") as f:
        f.write(transformed)
    run_workdir = os.path.join(workdir, "run")

    try:
        cmd, proc = _run_interpreter(console_path, model_path, run_workdir, resources)
    except Exception as e:
        return {"status": "failed", "comparison_passed": False,
                "failure_reason": f"interpreter launch/timeout failure: {e!r}",
                "diagnostics": exception_diagnostics(e),
                "provenance": provenance, "build_provenance": build_provenance}

    record = {"command": cmd, "returncode": proc.returncode, "stdout": proc.stdout,
              "stderr": proc.stderr, "provenance": provenance, "build_provenance": build_provenance}
    if proc.returncode != 0:
        record["status"] = "failed"
        record["comparison_passed"] = False
        record["failure_reason"] = "console run failed"
        return record

    try:
        interpreted = parse_objective_output(proc.stdout, required)
    except ValueError as e:
        record["status"] = "failed"
        record["comparison_passed"] = False
        record["failure_reason"] = str(e)
        return record

    try:
        compiled = _compiled_objectives(kernel_path, 0.4, 30.0)
    except Exception as e:
        record["status"] = "failed"
        record["comparison_passed"] = False
        record["failure_reason"] = f"compiled-side failure: {e!r}"
        record["diagnostics"] = exception_diagnostics(e)
        return record

    try:
        rel_diff = relative_differences(interpreted, compiled, required)
    except ValueError as e:
        record["status"] = "failed"
        record["comparison_passed"] = False
        record["failure_reason"] = str(e)
        return record

    # bool(...), not a bare `v < tolerance`: a numpy.float64 `v` (e.g. from a real kernel's
    # integral array, not this file's plain-float fixtures) produces numpy.bool_, which --
    # unlike numpy.float64 -- json.dump cannot serialize. Caught 2 December 2026 on the first
    # real (non-FakeKernel) build/run.
    within_tolerance = {k: bool(v < tolerance) for k, v in rel_diff.items()}
    record.update({
        "interpreted": interpreted,
        "compiled": {k: compiled[k] for k in required},
        "rel_diff": rel_diff,
        "tolerance": tolerance,
        "within_tolerance": within_tolerance,
    })
    comparison_passed = bool(all(within_tolerance.values()))
    record["comparison_passed"] = comparison_passed
    if not comparison_passed:
        failing = sorted(k for k, ok in within_tolerance.items() if not ok)
        record["status"] = "failed"
        record["failure_reason"] = f"outside tolerance ({tolerance}): {failing}"
        return record

    record["status"] = "verified"
    return record
