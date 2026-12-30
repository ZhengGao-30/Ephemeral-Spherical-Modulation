"""Freeze a small content-addressed Katana regeneration bundle, without submitting."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
NAMES = tuple(sorted(("run_regeneration.py", "run_revision.py", "modulation.py", "integrity.py",
                     "protocol.json", "parent_protocol.json", "metric_assets_pin.json", "verify_result.py",
                     "analyze.py", "test_regeneration.py", "stage_bundle.py", "katana_regeneration.pbs", "README.md")))


def stage(dry_run=False):
    files = [{"bundle_path": name, "size": (ROOT / name).stat().st_size,
              "sha256": hashlib.sha256((ROOT / name).read_bytes()).hexdigest()} for name in NAMES]
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    bundle_id = digest[:16]
    manifest = {"run_id": "regeneration-" + bundle_id, "bundle_id": bundle_id, "code_sha256": digest,
                "bundle": str(ROOT / "staged" / bundle_id), "source_files": files,
                "remote_root": "/path/to/scratch/esm-iclr2027-reviewer-response-regeneration-20260920",
                "resources": {"ncpus": 2, "memory_gb": 12, "gpus": 1, "gpu_model": None,
                              "exclude_gpu_rp6000": "Installed torch lacks sm120 kernels", "minutes": 30},
                "smoke": {"key": 10, "prompt": 20, "records": 4, "requires_raw_verification": True},
                "formal": {"keys": list(range(8)), "prompts": [0, 4, 8, 12], "records_per_shard": 16,
                           "requires_same_digest_verified_smoke": True},
                "logic_review": "pending", "systems_review": "pending", "cpu_test_status": "pending",
                "submission": "not_submitted"}
    if dry_run:
        return manifest
    bundle, run = Path(manifest["bundle"]), ROOT / "runs" / manifest["run_id"]
    if bundle.exists() or run.exists():
        raise FileExistsError("Refusing to overwrite frozen source or run")
    bundle.mkdir(parents=True)
    run.mkdir(parents=True)
    for name in NAMES:
        shutil.copy2(ROOT / name, bundle / name)
    (bundle / "source.sha256").write_bytes("".join(f"{r['sha256']}  {r['bundle_path']}\n" for r in files).encode())
    (run / "manifest.json").write_bytes((json.dumps(manifest, indent=2)+"\n").encode())
    (run / "review.md").write_text(f"# Independent reviews\n\n- code-sha256: {digest}\n- logic: pending\n- systems: pending\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    print(json.dumps(stage(parser.parse_args().dry_run), indent=2))
