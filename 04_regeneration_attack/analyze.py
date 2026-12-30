"""Paired image-level estimates with crossed key/prompt bootstrap uncertainty."""
import argparse
from pathlib import Path

import numpy as np

import run_revision as base
from verify_result import verify_run


def interval(matrix, indices):
    matrix = np.asarray(matrix, dtype=float)
    valid = np.isfinite(matrix)
    if not valid.any():
        return {"mean": None, "ci95": None, "n": 0, "valid_bootstrap_draws": 0}
    samples = matrix[indices[0][:, :, None], indices[1][:, None, :]]
    finite = np.isfinite(samples)
    count = finite.sum(axis=(1, 2))
    sums = np.where(finite, samples, 0).sum(axis=(1, 2))
    draws = sums[count > 0] / count[count > 0]
    return {"mean": float(matrix[valid].mean()), "ci95": np.quantile(draws, [.025, .975]).tolist(),
            "n": int(valid.sum()), "valid_bootstrap_draws": len(draws)}


def summarize(rows):
    keys, prompts = list(range(8)), [0, 4, 8, 12]
    expected = {(k, p, m, s) for k in keys for p in prompts
                for m in ("half_normal", "esm") for s in (.1, .3)}
    indexed = {(r["key_index"], r["prompt_index"], r["method"], r["strength"]): r for r in rows}
    if len(indexed) != len(rows) or set(indexed) != expected:
        raise ValueError("Analysis requires all eight formal shards exactly once")
    rng = np.random.default_rng(2026092002)
    indices = (rng.integers(0, 8, (5000, 8)), rng.integers(0, 4, (5000, 4)))
    metrics = ("delivered_native_bit_accuracy", "delivered_native_exact", "psnr_db", "ssim", "lpips")
    output = []
    for strength in (.1, .3):
        matrices = {}
        for method in ("half_normal", "esm"):
            group = [indexed[k, p, method, strength] for k in keys for p in prompts]
            report = {"strength": strength, "method": method, "n": 32,
                      "source_erasures": sum(r["status"] == "source_erasure" for r in group),
                      "attack_erasures": sum(r["status"] == "attack_erasure" for r in group),
                      "safe_quality_pairs": sum(r["status"] == "decoded" for r in group),
                      "identical_pairs_infinite_psnr": sum(r.get("identical_pixels", False) for r in group)}
            for metric in metrics:
                matrix = np.array([r[metric] if r[metric] is not None else np.nan for r in group], float).reshape(8, 4)
                matrices[method, metric] = matrix
                report[metric] = interval(matrix, indices)
            output.append(report)
        contrast = {"strength": strength, "contrast": "esm minus half_normal",
                    "quality_scope": "Both arms must be safely delivered for a paired quality difference"}
        for metric in metrics:
            contrast[metric] = interval(matrices["esm", metric] - matrices["half_normal", metric], indices)
        output.append(contrast)
    return {"status": "complete", "paired_cases": 32, "bootstrap_draws": 5000,
            "bootstrap": "Independently resample all eight keys and four prompts, keeping methods/strengths paired",
            "scope": "Fixed SD1.5 blind img2img regeneration, two strengths; descriptive safe-image quality, not full WAVES",
            "results": output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs=8, required=True)
    parser.add_argument("--parent-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    verified = [verify_run(p, args.parent_root, "formal") for p in args.runs]
    if len({v["source_digest"] for v in verified}) != 1 or len({v["key"] for v in verified}) != 8:
        raise ValueError("Mixed source or duplicate key shards")
    result = summarize([row for v in verified for row in v["rows"]])
    result["source_digest"] = verified[0]["source_digest"]
    result["inputs"] = [{k: v[k] for k in ("key", "run", "results_sha256")} for v in verified]
    base.write_json(args.output, result)
