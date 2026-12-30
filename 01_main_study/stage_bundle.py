"""Freeze a small immutable PBS runtime bundle; never submits remotely."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).resolve().parent


def main():
    names = ["run_revision.py", "modulation.py", "protocol.json", "katana_revision.pbs", "stage_bundle.py"]
    names += [p.relative_to(SOURCE).as_posix() for p in sorted((SOURCE / "vendor").glob("*")) if p.is_file()]
    records = [{"path": "experiments/revision/" + n, "bundle_path": n,
                "size": (SOURCE / n).stat().st_size,
                "sha256": hashlib.sha256((SOURCE / n).read_bytes()).hexdigest()} for n in names]
    digest = hashlib.sha256(json.dumps(records, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    bundle = ROOT / "artifacts/revision-bundles" / digest[:16]
    manifest_dir = ROOT / "experiments/runs" / ("revision-" + digest[:16])
    if bundle.exists() or manifest_dir.exists():
        raise FileExistsError("Run already staged: " + digest[:16])
    bundle.mkdir(parents=True)
    manifest_dir.mkdir(parents=True)
    for name in names:
        target = bundle / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SOURCE / name, target)
    # POSIX sha256sum treats CR in CRLF as part of the filename. Write bytes so
    # Windows newline translation cannot corrupt this Linux transport manifest.
    (bundle / "source.sha256").write_bytes("".join(r["sha256"] + "  " + r["bundle_path"] + "\n" for r in records).encode("utf-8"))
    manifest = {"run_id": "revision-" + digest[:16], "code_sha256": digest,
                "source_files": records, "bundle": str(bundle), "backend": "katana-pbs",
                "resources": {"ncpus": 2, "mem_gb": 12, "ngpus": 1, "gpu_model": None, "wall_minutes": 30},
                "review_status": "pending", "cpu_test_status": "pending",
                "source_scope": "Runtime/config/PBS/vendor source freeze; analysis and model preparation separately versioned.",
                "submission": "not submitted"}
    (manifest_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    review = ROOT / "experiments/reviews" / (manifest["run_id"] + ".md")
    review.parent.mkdir(parents=True, exist_ok=True)
    review.write_text("# Runtime review\n\n- status: pending\n- code-sha256: " + digest +
                      "\n- logic-review: pending\n- systems-review: pending\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
