"""
Gate B parity evidence capture -- the structured artifact the plain test cannot leave behind
on a passing run (Codex's 27 November 05:11 review: the test only prints anything inside
assert messages, which never render on success). Writes results/gate_b_parity_evidence_rl_
30day.json with full provenance and the actual compared values, using the same parsing/
comparison logic as tests/stfrancis/test_kernel_dependent.py's parity test (ohq_console_
parity.py), not a second, divergent implementation.

Importing this module runs nothing -- see ohq_console_parity.py's own guarantee. Only running
it as a script (`python3 gate_b_parity_evidence.py`) invokes the real console tool and kernel,
and only once OHQ_PARITY_CONSOLE points at a real binary (unset or missing -> the output
records status="skipped_missing_binary", never silently reported as verified).

Per Codex's 27 November 17:11 review: ENGINE_COMMIT_PINNED/PATCH_SHA256 below are declared
identities, not verification of what the binary was actually built from -- main() does a
best-effort check of the actual git worktree containing console_path against the declared
commit (worktree_location_metadata(), below), recording whether that check was even possible
and what it found, rather than silently trusting the constant. Exits nonzero on anything short
of "verified" (CLI contract Codex asked for), and refuses to overwrite an existing evidence file
unless OHQ_PARITY_EVIDENCE_FORCE=1 is set, so a human runs this deliberately rather than it
silently clobbering a prior result.

Per Codex's 27 November 23:08 review: a worktree's HEAD is NOT evidence of how the binary at
console_path was actually built -- the worktree can move to a different commit after the build
without rebuilding, leaving a stale binary that still "matches" a freshly-checked-out HEAD. That
check (renamed worktree_location_metadata() below, was verify_binary_commit()) is kept and
reported under that honest name -- location/source metadata only -- and is explicitly NOT a
substitute for build_provenance, which build_evidence() now populates separately from a build-
time manifest (see ohq_console_parity.py's verify_build_provenance()/load_build_manifest()). The
two are stored under different keys and must never be read as confirming each other.

Per Codex's 27 November 23:08 review: the output path is also configurable via
OHQ_PARITY_EVIDENCE_OUT (an explicit full path), not just the fixed default filename +
OHQ_PARITY_EVIDENCE_FORCE=1 overwrite escape hatch -- lets a human retain more than one run's
evidence side by side instead of always overwriting the same file in place.

Per the frozen build plan (GATE_B_PARITY_BUILD_PLAN.md), the real build this script would run
against has not happened -- no build/run authorization has been given. This script is Gate B
test/harness preparation, explicitly not that authorization.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ohq_console_parity import build_evidence, sha256  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.environ.get("OHQ_ENGINE_REPO", "/mnt/3rd900/Projects/OpenHydroQual")
BACKUP_ST_FRANCIS = os.environ.get(
    "OHQ_STFRANCIS_BACKUP",
    "/mnt/3rd900/Projects/Dropbox-offline-backup-2026-11-04/St. Francis RTC paper",
)
ENGINE_COMMIT_PINNED = "fc6f53290d932e944a7807e056be7811e845e447"  # declared -- see worktree_location_metadata()
PATCH_SHA256 = "f27906b79b09070aa38bd072698cb76e351f7a00238c654bb1644ff312e92fed"

FORCING_FILES = {
    "Humidity": f"{BACKUP_ST_FRANCIS}/Residence Time Runs 2026/data/Humidity/Humidity 2020_2023.txt",
    "Temperature": f"{BACKUP_ST_FRANCIS}/Residence Time Runs 2026/data/Temperature/Temperature 2020_2023.txt",
    "Solar_Radiation": f"{BACKUP_ST_FRANCIS}/Residence Time Runs 2026/data/Solar_Radiation/Solar_Radiation 2020_2023.txt",
    "Wind_speed": f"{BACKUP_ST_FRANCIS}/Residence Time Runs 2026/data/Wind speed/Wind speed 2020_2023.txt",
    "Precipitation": f"{BACKUP_ST_FRANCIS}/Residence Time Runs 2026/data/Precipitation/Precipitation 2020_2023.txt",
}


def hash_directory(path):
    """A composite hash over every regular file under `path` (sorted, relative paths + content
    hashes) -- detects any change anywhere in the tree, not just a single representative file.
    Returns None if the directory doesn't exist."""
    import hashlib
    if not os.path.isdir(path):
        return None
    manifest = []
    for root, _dirs, files in os.walk(path):
        for name in files:
            full = os.path.join(root, name)
            rel = os.path.relpath(full, path)
            try:
                manifest.append(f"{rel}:{sha256(full)}")
            except OSError:
                continue
    manifest.sort()
    return hashlib.sha256("\n".join(manifest).encode()).hexdigest()


def worktree_location_metadata(console_path, declared_commit):
    """Location/source metadata only -- NOT build verification (Codex's 27 November 23:08
    correction: a worktree's HEAD can move to a different commit after the binary was built,
    without rebuilding, so a "matches" result here does not confirm what the binary at
    console_path actually contains; see build_evidence()'s separate build_provenance field,
    backed by a build-time manifest, for that). This only answers: is console_path sitting
    inside a git worktree of *this specific engine repo*, and does that worktree's HEAD
    currently equal declared_commit? Returns a dict always present in provenance --
    "checked": False when the binary doesn't exist or no matching repo is found
    (declared_commit is then explicitly unverified, not silently assumed correct), "checked":
    True with "matches" otherwise.

    A plain `.git` presence is not enough to trust -- caught by this function's own test
    (test_worktree_location_metadata_stray_dot_git_without_engine_markers_not_trusted): this machine happens to have a stray
    `.git` directory directly under `/tmp`, which would otherwise make any binary built in a
    scratch tmp directory falsely "match" an unrelated repo. Requires the candidate directory
    to also contain `aquifolium/` and `codegen/` -- both real, distinctive subdirectories of
    this specific engine checkout -- before trusting it as the build's actual worktree."""
    if not os.path.exists(console_path):
        return {"checked": False, "reason": "binary does not exist"}
    d = os.path.dirname(os.path.abspath(console_path))
    for _ in range(10):
        if (os.path.exists(os.path.join(d, ".git"))
                and os.path.isdir(os.path.join(d, "aquifolium"))
                and os.path.isdir(os.path.join(d, "codegen"))):
            try:
                head = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"],
                                       capture_output=True, text=True, timeout=10).stdout.strip()
            except Exception as e:
                return {"checked": False, "reason": f"git rev-parse failed: {e!r}"}
            return {"checked": True, "worktree": d, "actual_head": head,
                    "declared_commit": declared_commit, "matches": head == declared_commit}
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return {"checked": False, "reason": "no matching engine repository found containing the binary"}


def main():
    console_path = os.environ.get("OHQ_PARITY_CONSOLE") or os.path.join(
        ENGINE, "terminal", "TOpenHydroQual", "build-2026-11-10-parity", "OpenHydroQual-Console")
    out_path = os.environ.get("OHQ_PARITY_EVIDENCE_OUT") or os.path.join(
        HERE, "results", "gate_b_parity_evidence_rl_30day.json")
    if os.path.exists(out_path) and os.environ.get("OHQ_PARITY_EVIDENCE_FORCE") != "1":
        print(f"refusing to overwrite existing evidence file: {out_path}\n"
              f"(set OHQ_PARITY_EVIDENCE_OUT=/some/other/path.json to write elsewhere instead, "
              f"or OHQ_PARITY_EVIDENCE_FORCE=1 to replace this one deliberately)")
        sys.exit(1)

    forcing_hashes = {name: (sha256(path) if os.path.exists(path) else None)
                       for name, path in FORCING_FILES.items()}
    resources_path = os.path.join(ENGINE, "resources") + "/"
    resources_hash = hash_directory(resources_path)
    location_metadata = worktree_location_metadata(console_path, ENGINE_COMMIT_PINNED)
    manifest_path = os.environ.get("OHQ_PARITY_BUILD_MANIFEST")

    workdir = tempfile.mkdtemp(prefix="ohq_parity_evidence_")
    try:
        record = build_evidence(
            console_path=console_path,
            model_path_unmodified=os.path.join(HERE, "models", "rl.ohq"),
            kernel_path=os.path.join(HERE, "kernels", "rl", "build", "libSF_rl.so"),
            resources=resources_path,
            workdir=workdir,
            backup_st_francis=BACKUP_ST_FRANCIS,
            patch_sha256=PATCH_SHA256,
            engine_commit=ENGINE_COMMIT_PINNED,
            forcing_hashes=forcing_hashes,
            resources_sha256=resources_hash,
            resources_path=resources_path,
            build_manifest_path=manifest_path,
        )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    record.setdefault("provenance", {})["worktree_location_metadata"] = location_metadata
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(record, open(out_path, "w"), indent=1)
    print(f"status: {record['status']}  comparison_passed: {record.get('comparison_passed')}")
    print(f"build_provenance: {record.get('build_provenance', {}).get('status')}")
    print(f"written: {out_path}")
    if record["status"] != "verified":
        print(f"not verified -- {record.get('skip_reason') or record.get('failure_reason')}")
        sys.exit(1)


if __name__ == "__main__":
    main()
