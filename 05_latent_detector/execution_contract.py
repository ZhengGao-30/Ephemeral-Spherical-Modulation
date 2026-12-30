"""Fail-closed publication, runtime, and attempt-evidence contract.

This module is deliberately standard-library-only until ``runtime_fingerprint``
imports the frozen numerical dependencies.  Both the PBS wrapper and local
negative tests use these exact functions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys


ATTEMPT_IDS = {"smoke": "smoke-primary", "formal": "formal-primary"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _safe_relative(name: str) -> PurePosixPath:
    candidate = PurePosixPath(name)
    if (not name or "\\" in name or candidate.is_absolute()
            or any(part in ("", ".", "..") for part in candidate.parts)):
        raise ValueError(f"unsafe bundle-relative path: {name!r}")
    return candidate


def source_records(root: Path) -> list[dict]:
    root = root.resolve()
    checksum_path = root / "source.sha256"
    lines = checksum_path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError("source.sha256 is empty")
    records, names = [], set()
    for line in lines:
        try:
            digest, name = line.split("  ", 1)
        except ValueError as error:
            raise ValueError(f"malformed checksum line: {line!r}") from error
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError(f"invalid lowercase SHA-256: {digest!r}")
        relative = _safe_relative(name)
        if name in names:
            raise ValueError(f"duplicate source path: {name}")
        names.add(name)
        path = root.joinpath(*relative.parts)
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing, non-file, or symlinked source: {name}")
        actual = _sha256(path)
        if actual != digest:
            raise ValueError(f"source hash mismatch for {name}: expected {digest}, got {actual}")
        records.append({"bundle_path": name, "size": path.stat().st_size, "sha256": digest})

    actual_names = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"symlinks are forbidden in a bundle: {path}")
        if path.is_file():
            actual_names.add(path.relative_to(root).as_posix())
    expected_names = names | {"source.sha256"}
    if actual_names != expected_names:
        raise ValueError(
            "bundle inventory mismatch: "
            f"unexpected={sorted(actual_names - expected_names)}, "
            f"missing={sorted(expected_names - actual_names)}")
    return records


def verify_bundle(root: Path, expected_digest: str) -> str:
    if len(expected_digest) != 64 or any(c not in "0123456789abcdef" for c in expected_digest):
        raise ValueError("expected digest must be 64 lowercase hex characters")
    records = source_records(root)
    actual = hashlib.sha256(
        json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if actual != expected_digest:
        raise ValueError(f"full bundle digest mismatch: expected={expected_digest}, calculated={actual}")
    return actual


def publish_bundle(incoming: Path, final: Path, digest: str) -> Path:
    """Verify and publish once.  The retained lock prevents compliant races/retries."""
    incoming, final = incoming.resolve(), final.resolve()
    if not incoming.is_absolute() or not final.is_absolute():
        raise ValueError("publication paths must be absolute")
    if final.name != digest[:16]:
        raise ValueError("final bundle directory must equal the digest prefix")
    if incoming.parent != final.parent.parent:
        raise ValueError("incoming bundle must be directly under the remote experiment root")
    if not incoming.name.startswith(f".incoming-{digest[:16]}-"):
        raise ValueError("incoming directory name is not bound to the digest")
    verify_bundle(incoming, digest)
    lock = final.with_name(final.name + ".publish-lock")
    os.mkdir(lock)  # atomic and intentionally retained; a second publisher fails here
    if final.exists():
        raise FileExistsError(f"refusing to replace published bundle: {final}")
    os.replace(incoming, final)
    for path in sorted(final.rglob("*"), key=lambda value: len(value.parts), reverse=True):
        mode = path.stat().st_mode
        path.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    final.chmod(final.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    verify_bundle(final, digest)
    return final


def reserve_attempt(run_root: Path, digest: str, mode: str) -> Path:
    if mode not in ATTEMPT_IDS:
        raise ValueError("mode must be smoke or formal")
    run_root = run_root.resolve()
    if not run_root.is_absolute():
        raise ValueError("run root must be absolute")
    parent = run_root / digest[:16]
    parent.mkdir(parents=True, exist_ok=True)
    attempt = parent / ATTEMPT_IDS[mode]
    attempt.mkdir()  # fixed name + exist_ok=False is the first-attempt lock
    return attempt


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def runtime_fingerprint(protocol_path: Path) -> dict:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    expected = protocol["execution"]["remote_runtime"]
    actual_python = Path(sys.executable).resolve()
    expected_python = Path(expected["python_executable"]).resolve()
    if actual_python != expected_python:
        raise ValueError(f"unexpected Python executable: {actual_python}")
    expected_prefix = expected["python_major_minor"]
    actual_prefix = f"{sys.version_info.major}.{sys.version_info.minor}"
    if actual_prefix != expected_prefix:
        raise ValueError(f"unexpected Python major.minor: {actual_prefix}")

    import Crypto
    import numpy
    import scipy
    import torch

    modules = {"pycryptodome": Crypto, "numpy": numpy, "scipy": scipy, "torch": torch}
    versions = {
        "pycryptodome": getattr(Crypto, "__version__", None),
        "numpy": numpy.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
    }
    if versions != expected["versions"]:
        raise ValueError(f"runtime version mismatch: expected={expected['versions']}, actual={versions}")
    origins = {name: str(Path(module.__file__).resolve()) for name, module in modules.items()}
    shared_root = Path(expected["shared_dependencies"]).resolve()
    environment_root = Path(expected["python_environment_root"]).resolve()
    if not _within(Path(origins["pycryptodome"]), shared_root):
        raise ValueError("PyCryptodome did not load from the frozen shared dependency root")
    for name in ("numpy", "scipy", "torch"):
        if not _within(Path(origins[name]), environment_root):
            raise ValueError(f"{name} did not load from the frozen Python environment")
    return {
        "schema": "esm-detector-runtime-v1",
        "python_executable": str(actual_python),
        "python_version": sys.version,
        "python_prefix": str(Path(sys.prefix).resolve()),
        "versions": versions,
        "origins": origins,
        "shared_dependencies": str(shared_root),
        "thread_environment": {
            name: os.environ.get(name) for name in (
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE")
        },
    }


def compare_runtime_fingerprints(first: dict, second: dict) -> None:
    if first != second:
        raise ValueError("runtime fingerprint differs between smoke and formal")


def _evidence_files(attempt_root: Path) -> list[dict]:
    paths = [attempt_root / "runtime-fingerprint.json", attempt_root / "scientific-gate.json"]
    paths.extend(sorted((attempt_root / "result").rglob("*")))
    files = []
    for path in paths:
        if path.is_symlink():
            raise ValueError(f"symlinked evidence is forbidden: {path}")
        if path.is_file():
            files.append({
                "path": path.relative_to(attempt_root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            })
    if not (attempt_root / "result" / "result.json").is_file():
        raise ValueError("result/result.json is missing")
    return sorted(files, key=lambda row: row["path"])


def _validate_result_sources(result: dict, source_root: Path, mode: str) -> None:
    expected = {row["bundle_path"]: row["sha256"] for row in source_records(source_root)}
    if result.get("status") != "complete" or result.get("mode") != mode:
        raise ValueError("result status/mode mismatch")
    source = result["source"]
    comparisons = {
        "run_detector.py": source["run_detector_sha256"],
        "detector.py": source["detector_sha256"],
        "protocol.json": source["protocol_sha256"],
        "deps/modulation.py": source["canonical_modulation"]["sha256"],
        "deps/riemann_fit.py": source["appendix_f"]["fit"]["sha256"],
        "deps/ica_pilot.py": source["appendix_f"]["score"]["sha256"],
    }
    for name, actual in comparisons.items():
        if expected.get(name) != actual:
            raise ValueError(f"result source provenance mismatch for {name}")


def _scientific_gate(result: dict, mode: str) -> dict:
    observed = result["analysis"]["interpretability_gate"]
    passed = bool(observed["all_positive_controls_passed"])
    if mode == "smoke":
        interpretation = "not_enforced_smoke"
        attempt_status = "complete"
    elif passed:
        interpretation = "passed"
        attempt_status = "complete"
    else:
        interpretation = "failed_positive_control"
        attempt_status = "complete_uninterpretable"
    return {
        "schema": "esm-detector-scientific-gate-v1",
        "mode": mode,
        "computational_status": "complete",
        "interpretability_status": interpretation,
        "attempt_status": attempt_status,
        "observed": observed,
    }


def finalize_attempt(attempt_root: Path, source_root: Path, digest: str, mode: str,
                     pbs_job_id: str | None = None) -> dict:
    attempt_root, source_root = attempt_root.resolve(), source_root.resolve()
    verify_bundle(source_root, digest)  # post-run TOCTOU check
    result = json.loads((attempt_root / "result" / "result.json").read_text(encoding="utf-8"))
    _validate_result_sources(result, source_root, mode)
    fingerprint_path = attempt_root / "runtime-fingerprint.json"
    fingerprint = json.loads(fingerprint_path.read_text(encoding="utf-8"))
    gate = _scientific_gate(result, mode)
    _write_json_atomic(attempt_root / "scientific-gate.json", gate)
    record = {
        "status": gate["attempt_status"],
        "mode": mode,
        "attempt_id": ATTEMPT_IDS[mode],
        "bundle_sha256": digest,
        "source_snapshot_sha256": digest,
        "runtime_fingerprint_sha256": hashlib.sha256(
            json.dumps(fingerprint, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "pbs_jobid": pbs_job_id,
        "files": _evidence_files(attempt_root),
    }
    _write_json_atomic(attempt_root / "attempt-manifest.json", record)
    return record


def verify_smoke_evidence(smoke_root: Path, digest: str, current_fingerprint: dict) -> dict:
    smoke_root = smoke_root.resolve()
    if smoke_root.name != ATTEMPT_IDS["smoke"] or smoke_root.parent.name != digest[:16]:
        raise ValueError("smoke evidence is not at the canonical digest/attempt path")
    source_root = smoke_root / "source"
    verify_bundle(source_root, digest)
    manifest = json.loads((smoke_root / "attempt-manifest.json").read_text(encoding="utf-8"))
    required = {
        "status": "complete", "mode": "smoke", "attempt_id": ATTEMPT_IDS["smoke"],
        "bundle_sha256": digest, "source_snapshot_sha256": digest,
    }
    for name, expected in required.items():
        if manifest.get(name) != expected:
            raise ValueError(f"smoke manifest mismatch for {name}")
    records = manifest.get("files")
    if not isinstance(records, list) or not records:
        raise ValueError("smoke manifest has no evidence inventory")
    names = [row.get("path") for row in records]
    if len(names) != len(set(names)):
        raise ValueError("duplicate smoke evidence path")
    expected_names = {row["path"] for row in _evidence_files(smoke_root)}
    if set(names) != expected_names:
        raise ValueError("smoke evidence inventory differs from manifest")
    for row in records:
        relative = _safe_relative(row["path"])
        path = smoke_root.joinpath(*relative.parts)
        if path.stat().st_size != row["bytes"] or _sha256(path) != row["sha256"]:
            raise ValueError(f"smoke evidence hash mismatch: {row['path']}")
    result = json.loads((smoke_root / "result" / "result.json").read_text(encoding="utf-8"))
    _validate_result_sources(result, source_root, "smoke")
    recorded_fingerprint = json.loads(
        (smoke_root / "runtime-fingerprint.json").read_text(encoding="utf-8"))
    compare_runtime_fingerprints(recorded_fingerprint, current_fingerprint)
    fingerprint_digest = hashlib.sha256(
        json.dumps(recorded_fingerprint, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if manifest.get("runtime_fingerprint_sha256") != fingerprint_digest:
        raise ValueError("smoke runtime fingerprint digest mismatch")
    gate = json.loads((smoke_root / "scientific-gate.json").read_text(encoding="utf-8"))
    if gate.get("attempt_status") != "complete" or gate.get("mode") != "smoke":
        raise ValueError("smoke scientific gate is malformed")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    verify = subparsers.add_parser("verify-bundle")
    verify.add_argument("--root", type=Path, required=True)
    verify.add_argument("--digest", required=True)
    publish = subparsers.add_parser("publish")
    publish.add_argument("--incoming", type=Path, required=True)
    publish.add_argument("--final", type=Path, required=True)
    publish.add_argument("--digest", required=True)
    reserve = subparsers.add_parser("reserve-attempt")
    reserve.add_argument("--run-root", type=Path, required=True)
    reserve.add_argument("--digest", required=True)
    reserve.add_argument("--mode", choices=tuple(ATTEMPT_IDS), required=True)
    fingerprint = subparsers.add_parser("fingerprint")
    fingerprint.add_argument("--protocol", type=Path, required=True)
    fingerprint.add_argument("--output", type=Path, required=True)
    smoke = subparsers.add_parser("verify-smoke")
    smoke.add_argument("--root", type=Path, required=True)
    smoke.add_argument("--digest", required=True)
    smoke.add_argument("--fingerprint", type=Path, required=True)
    finalize = subparsers.add_parser("finalize")
    finalize.add_argument("--attempt-root", type=Path, required=True)
    finalize.add_argument("--source-root", type=Path, required=True)
    finalize.add_argument("--digest", required=True)
    finalize.add_argument("--mode", choices=tuple(ATTEMPT_IDS), required=True)
    args = parser.parse_args(argv)

    if args.command == "verify-bundle":
        print(verify_bundle(args.root, args.digest))
    elif args.command == "publish":
        print(publish_bundle(args.incoming, args.final, args.digest))
    elif args.command == "reserve-attempt":
        print(reserve_attempt(args.run_root, args.digest, args.mode))
    elif args.command == "fingerprint":
        value = runtime_fingerprint(args.protocol)
        _write_json_atomic(args.output, value)
        print(json.dumps(value, indent=2))
    elif args.command == "verify-smoke":
        value = json.loads(args.fingerprint.read_text(encoding="utf-8"))
        print(json.dumps(verify_smoke_evidence(args.root, args.digest, value), indent=2))
    elif args.command == "finalize":
        record = finalize_attempt(
            args.attempt_root, args.source_root, args.digest, args.mode,
            os.environ.get("PBS_JOBID"))
        print(json.dumps(record, indent=2))
        if record["status"] == "complete_uninterpretable":
            return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
