"""Create an immutable, content-addressed detector bundle; never submit it."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil


SOURCE = Path(__file__).resolve().parent
REPOSITORY = SOURCE.parents[1]
LOCAL_FILES = (
    "detector.py", "run_detector.py", "execution_contract.py", "protocol.json", "README.md",
    "katana_detector.pbs", "stage_bundle.py", "tests/test_detector.py",
)
if (SOURCE / "deps").is_dir():
    DEPENDENCIES = {
        "deps/modulation.py": SOURCE / "deps" / "modulation.py",
        "deps/riemann_fit.py": SOURCE / "deps" / "riemann_fit.py",
        "deps/ica_pilot.py": SOURCE / "deps" / "ica_pilot.py",
        "deps/synthetic_pilot.py": SOURCE / "deps" / "synthetic_pilot.py",
    }
else:
    DEPENDENCIES = {
        "deps/modulation.py": REPOSITORY / "experiments" / "revision" / "modulation.py",
        "deps/riemann_fit.py": REPOSITORY / "experiments" / "riemann_fit.py",
        "deps/ica_pilot.py": REPOSITORY / "experiments" / "ica_pilot.py",
        "deps/synthetic_pilot.py": REPOSITORY / "experiments" / "synthetic_pilot.py",
    }


def _record(bundle_path: str, source_path: Path) -> dict:
    content = source_path.read_bytes()
    return {
        "bundle_path": bundle_path,
        "source_path": str(source_path.resolve()),
        "size": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def describe_bundle() -> tuple[list[dict], str]:
    records = [_record(name, SOURCE / name) for name in LOCAL_FILES]
    records.extend(_record(name, path) for name, path in DEPENDENCIES.items())
    content_records = [
        {"bundle_path": record["bundle_path"], "size": record["size"],
         "sha256": record["sha256"]}
        for record in records
    ]
    digest = hashlib.sha256(
        json.dumps(content_records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return records, digest


def manifest(records: list[dict], digest: str) -> dict:
    protocol = json.loads((SOURCE / "protocol.json").read_text(encoding="utf-8"))
    learned = protocol["appendix_f_learned_detector"]
    generic = int(protocol["execution"]["expected_esm_images"])
    learned_descriptors = int(protocol["execution"]["expected_appendix_f_esm_images"])
    return {
        "run_id": "finite-detector-" + digest[:16],
        "code_sha256": digest,
        "source_files": records,
        "bundle": str((SOURCE / "staged" / digest[:16]).resolve()),
        "backend": "katana-pbs-cpu",
        "remote_root": "/path/to/scratch/esm-iclr2027-reviewer-response-detector-20260918",
        "resources": {"ncpus": 4, "mem_gb": 12, "ngpus": 0, "wall_minutes": 120},
        "formal_budget": {
            "cross_key_keys": int(protocol["sampling"]["key_count"]),
            "cross_key_images_per_arm": generic,
            "cross_key_total_image_feature_rows": 3 * generic,
            "appendix_f_keys": len(learned["key_indices"]),
            "appendix_f_train_images_per_key": int(learned["train_images_per_key"]),
            "appendix_f_test_images_per_arm_key": int(learned["test_images_per_arm_key"]),
            "appendix_f_generated_descriptors": learned_descriptors,
            "appendix_f_fits": 2 * len(learned["key_indices"]),
        },
        "smoke_budget": {
            "cross_key_keys": 4, "cross_key_images_per_key": 2,
            "appendix_f_keys": 2, "appendix_f_train_images_per_key": 4,
            "appendix_f_test_images_per_arm_key": 2, "appendix_f_fit_iterations": 2,
        },
        "output_policy": "fresh attempt directory and fresh result directory; no overwrite",
        "required_submission_environment": [
            "WM_BUNDLE_DIGEST", "WM_MODE=smoke|formal"
        ],
        "digest_definition": "SHA-256 of canonical JSON records containing only bundle-relative path, byte size, and file SHA-256; source_path is provenance only and excluded",
        "retry_policy": "one fixed smoke-primary and formal-primary attempt per digest; failure requires a revised, restaged, and independently reviewed digest",
        "review_status": "pending independent logic and systems review",
        "cpu_test_status": "pending",
        "submission": "not_submitted",
    }


def stage(dry_run: bool = False) -> dict:
    records, digest = describe_bundle()
    result = manifest(records, digest)
    if dry_run:
        return result
    destination = SOURCE / "staged" / digest[:16]
    run_directory = SOURCE / "runs" / ("finite-detector-" + digest[:16])
    if destination.exists() or run_directory.exists():
        raise FileExistsError(f"refusing to overwrite staged bundle/run record {digest[:16]}")
    destination.mkdir(parents=True)
    run_directory.mkdir(parents=True)
    for record in records:
        target = destination / record["bundle_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(record["source_path"]), target)
    checksum_lines = "".join(
        record["sha256"] + "  " + record["bundle_path"] + "\n" for record in records)
    (destination / "source.sha256").write_bytes(checksum_lines.encode("utf-8"))
    (run_directory / "manifest.json").write_bytes(
        (json.dumps(result, indent=2) + "\n").encode("utf-8"))
    (run_directory / "review.md").write_bytes((
        "# Independent review record\n\n"
        f"- Exact digest: `{digest}`\n"
        "- Logic/scientific review: pending.\n"
        "- Systems/reproducibility review: pending.\n"
        "- Local unit tests and formal/smoke dry-runs: pending evidence.\n"
        "- Remote submission: not authorized by staging.\n"
    ).encode("utf-8"))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(stage(args.dry_run), indent=2))


if __name__ == "__main__":
    main()
