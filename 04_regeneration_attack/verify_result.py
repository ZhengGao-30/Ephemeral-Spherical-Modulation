"""Recompute payload and pixel metrics from completed raw regeneration artifacts."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

import integrity
import modulation
import run_revision as base
from run_regeneration import attack_seed, image_metrics, selected_cases

HERE = Path(__file__).resolve().parent


def verify_run(run, parent_root, expected_mode=None):
    run = Path(run)
    manifest = base.read_json(run / "manifest.json")
    results = base.read_json(run / "results.json")
    complete = base.read_json(run / "complete.json")
    integrity.validate_runtime(manifest.get("runtime"))
    mode, key = manifest["mode"], manifest["key"]
    protocol = base.read_json(HERE / "protocol.json")
    asset_pin = base.read_json(HERE / "metric_assets_pin.json")
    if (manifest["assets"]["package"] != asset_pin["packages"][0]
            or manifest["assets"]["squeezenet_sha256"] != asset_pin["squeezenet_sha256"]):
        raise ValueError("Result LPIPS asset identity mismatch")
    digest = integrity.bundle_digest()
    if (manifest["protocol"] != protocol or manifest["source_digest"] != digest
            or (expected_mode is not None and mode != expected_mode)
            or results["mode"] != mode or results["status"] != "complete"
            or complete["manifest_sha256"] != base.sha256_file(run / "manifest.json")
            or complete["results_sha256"] != base.sha256_file(run / "results.json")):
        raise ValueError("Run identity or completion mismatch")
    expected = {(k, p, m, s) for k, p in selected_cases(mode, key)
                for m in protocol["methods"] for s in protocol["strengths"]}
    records = results["records"]
    if len(records) != len(expected) or complete["records"] != len(expected) or results["expected_records"] != len(expected):
        raise ValueError("Incomplete row count")
    seen, parents = set(), {}
    for row in records:
        index = (row["key_index"], row["prompt_index"], row["method"], row["strength"])
        if index not in expected or index in seen:
            raise ValueError("Unknown or duplicate regeneration cell")
        seen.add(index)
        k, p, method, strength = index
        parent_key = index[:3]
        if parent_key not in parents:
            parents[parent_key] = integrity.parent_inputs(parent_root, mode, k, p, method, manifest["model"])
        descriptor, message, state, original_path, source, generation, parent_identity = parents[parent_key]
        if (row["case_id"] != descriptor["case_id"] or row["attack_seed"] != attack_seed(descriptor["case_id"], strength)
                or row["source_safety_flag"] != generation["safety_flag"]
                or row["parent_identity"] != parent_identity
                or row["source_checkpoint"] != source["files"]
                or row["original_sha256"] != generation["files"]["original.png"]
                or type(row["safety_flag"]) is not bool):
            raise ValueError("Row and predetermined parent differ")
        cell = run / row["case_id"] / method / str(strength)
        if base.read_json(cell / "record.json") != row:
            raise ValueError("Cell record differs from aggregate")
        attacked_path, recovered_path = cell / "attacked.png", cell / "recovered.npz"
        if row["source_safety_flag"]:
            if row["status"] != "source_erasure" or not row["safety_flag"] or attacked_path.exists() or recovered_path.exists():
                raise ValueError("Invalid source erasure artifacts")
        else:
            base.require_seconds(row["regeneration_seconds"])
            if base.sha256_file(attacked_path) != row["attacked_sha256"]:
                raise ValueError("Attacked image mismatch")
            with Image.open(attacked_path) as image:
                if image.mode != "RGB" or image.size != (512, 512):
                    raise ValueError("Attack image shape or mode mismatch")
                attacked = image.copy()
            if row["safety_flag"]:
                if row["status"] != "attack_erasure" or recovered_path.exists():
                    raise ValueError("Invalid attack erasure artifacts")
            else:
                if row["status"] != "decoded" or base.sha256_file(recovered_path) != row["recovered_sha256"]:
                    raise ValueError("Recovery artifact mismatch")
                base.require_seconds(row["inversion_seconds"])
                with np.load(recovered_path, allow_pickle=False) as data:
                    if set(data.files) != {"recovered"}:
                        raise ValueError("Unexpected recovered data")
                    recovered = data["recovered"]
                    base.require_latent(recovered)
                recomputed = base.evaluate_predictions(modulation.decode(method, recovered, state), message)
                with Image.open(original_path) as image:
                    quality = image_metrics(image.convert("RGB"), attacked)
                for metric, value in quality.items():
                    observed = row[metric]
                    if value is None or type(value) is bool:
                        if observed != value:
                            raise ValueError(f"Metric mismatch: {metric}")
                    elif not np.isfinite(observed) or not np.isclose(value, observed, rtol=1e-9, atol=1e-9):
                        raise ValueError(f"Metric mismatch: {metric}")
                if not isinstance(row["lpips"], (int, float)) or not np.isfinite(row["lpips"]) or not 0 <= row["lpips"] < 10:
                    raise ValueError("Invalid LPIPS value")
        if row["safety_flag"]:
            recomputed = base.erasure_metrics()
            if any(row[m] is not None for m in ("psnr_db", "ssim", "lpips")):
                raise ValueError("Erasure must not enter conditional quality")
        if any(row.get(metric) != value for metric, value in recomputed.items()):
            raise ValueError("Recomputed decoding differs")
    return {"status": "verified", "mode": mode, "key": key, "records": len(records),
            "source_digest": digest, "model": manifest["model"], "assets": manifest["assets"],
            "runtime": manifest["runtime"],
            "run": str(run.resolve()), "results_sha256": complete["results_sha256"],
            "lpips_verification": "Fixed network asset hashes and finite range checked; GPU evaluation stored by runner",
            "rows": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--parent-root", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    verification = verify_run(args.run, args.parent_root, args.mode)
    verification.pop("rows")
    base.write_json(args.output, verification)
    print(base.canonical_json(verification), flush=True)
