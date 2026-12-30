"""Fixed, key-blind img2img regeneration of previously generated paired images."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

import modulation
import run_revision as base
import integrity

HERE = Path(__file__).resolve().parent


def image_metrics(a, b):
    a, b = np.asarray(a, dtype=np.float64) / 255., np.asarray(b, dtype=np.float64) / 255.
    if a.shape != (512, 512, 3) or b.shape != a.shape:
        raise ValueError("Expected matched RGB images")
    mse = float(np.mean((a - b) ** 2))
    # Gaussian SSIM: 11x11 window, sigma1.5, population moments, valid crop.
    smooth = lambda x: gaussian_filter(x, sigma=(1.5, 1.5, 0), truncate=3.5)
    ma, mb = smooth(a), smooth(b)
    va, vb = smooth(a*a)-ma*ma, smooth(b*b)-mb*mb
    cov = smooth(a*b)-ma*mb
    ssim = ((2*ma*mb+.01**2)*(2*cov+.03**2) /
            ((ma*ma+mb*mb+.01**2)*(va+vb+.03**2)))
    return {"psnr_db": None if mse == 0 else -10 * math.log10(mse),
            "identical_pixels": mse == 0, "ssim": float(ssim[5:-5, 5:-5].mean())}


def selected_cases(mode, key_index):
    if mode == "smoke":
        if key_index != 10:
            raise ValueError("Smoke uses existing smoke key10")
        return [(10, 20)]
    if mode != "formal" or key_index not in range(8):
        raise ValueError("Formal shards use key0..7")
    return [(key_index, p) for p in (0, 4, 8, 12)]


def attack_seed(case_id, strength):
    # No secret or method dependence: matched arms share attack randomness.
    return int.from_bytes(hashlib.sha256(
        f"esm-regen/2026092001/{case_id}/{strength}".encode()).digest()[:8], "little") & ((1 << 63)-1)


def load_lpips(torch, assets):
    integrity.verify_assets(assets)
    import lpips
    if Path(lpips.__file__).resolve() != (Path(assets) / "deps/lpips/__init__.py").resolve():
        raise ValueError("Unexpected LPIPS import location")
    torch.hub.set_dir(str(Path(assets) / "torch/hub"))
    # Model files come from fixed official sources; disallow pickle object loading.
    original = torch.load
    def tensor_load(*args, **kwargs):
        kwargs["weights_only"] = True
        return original(*args, **kwargs)
    torch.load = tensor_load
    try:
        network = lpips.LPIPS(net="squeeze", version="0.1", verbose=False).eval().to("cuda")
    finally:
        torch.load = original
    return network


def run(args):
    protocol = base.read_json(HERE / "protocol.json")
    if protocol["strengths"] != [.1, .3] or protocol["methods"] != ["half_normal", "esm"]:
        raise ValueError("Unexpected fixed regeneration protocol")
    source_digest = integrity.bundle_digest()
    if source_digest != os.environ.get("WM_BUNDLE_DIGEST"):
        raise ValueError("Unexpected frozen source digest")
    selected_cases(args.mode, args.key)
    assets_info = integrity.verify_assets(args.assets)
    runtime_info = integrity.runtime_fingerprint()
    parent = base.read_json(HERE / "parent_protocol.json")
    model_info = base.verify_model(args.model_path, parent["models"]["sd15"])
    if args.mode == "formal":
        from verify_result import verify_run
        if args.smoke is None:
            raise ValueError("Formal requires a completed smoke under this frozen digest")
        smoke = verify_run(args.smoke, args.parent_root, expected_mode="smoke")
        if smoke["source_digest"] != source_digest or smoke["model"] != model_info or smoke["assets"] != assets_info:
            raise ValueError("Smoke model, metric assets or source changed")
        integrity.require_same_runtime(smoke["runtime"], runtime_info)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    source_files = {p.name: base.sha256_file(p) for p in HERE.iterdir()
                    if p.is_file() and p.suffix in (".py", ".json", ".pbs")}
    base.write_json(output / "manifest.json", {"protocol": protocol, "mode": args.mode,
                    "key": args.key, "source_files": source_files, "model": model_info,
                    "source_digest": source_digest, "assets": assets_info, "runtime": runtime_info,
                    "pbs_job_id": os.environ.get("PBS_JOBID")})
    backend = base.DiffusionBackend(args.model_path, model_settings=parent["models"]["sd15"])
    torch = backend.torch
    from diffusers import StableDiffusionImg2ImgPipeline
    attack = StableDiffusionImg2ImgPipeline(**backend.pipe.components)
    attack.set_progress_bar_config(disable=True)
    perceptual = load_lpips(torch, args.assets)
    for key_index, prompt_index in selected_cases(args.mode, args.key):
        for method in protocol["methods"]:
            desc, message, state, image_path, source_meta, generation, parent_identity = integrity.parent_inputs(
                args.parent_root, args.mode, key_index, prompt_index, method, model_info)
            with Image.open(image_path) as opened:
                original = opened.convert("RGB")
            for strength in protocol["strengths"]:
                cell = output / desc["case_id"] / method / str(strength)
                cell.mkdir(parents=True, exist_ok=False)
                record = {"case_id": desc["case_id"], "key_index": key_index,
                          "prompt_index": prompt_index, "method": method, "strength": strength,
                          "attack_seed": attack_seed(desc["case_id"], strength),
                          "source_safety_flag": generation["safety_flag"],
                          "original_sha256": generation["files"]["original.png"],
                          "parent_identity": parent_identity,
                          "source_checkpoint": source_meta["files"]}
                if generation["safety_flag"]:
                    record.update(base.erasure_metrics(), status="source_erasure", safety_flag=True,
                                  psnr_db=None, ssim=None, lpips=None)
                else:
                    attack.scheduler = backend.forward_scheduler.from_config(backend.scheduler_config)
                    generator = torch.Generator(device="cuda").manual_seed(record["attack_seed"])
                    started = time.perf_counter()
                    with torch.inference_mode():
                        result = attack(prompt="", image=original, strength=strength,
                                        num_inference_steps=50, guidance_scale=1.0, generator=generator)
                    torch.cuda.synchronize()
                    record["regeneration_seconds"] = time.perf_counter()-started
                    flags = result.nsfw_content_detected
                    if flags is None or len(flags) != 1 or not isinstance(flags[0], (bool, np.bool_)):
                        raise ValueError("Missing attack safety decision")
                    changed = result.images[0].convert("RGB")
                    changed.save(cell / "attacked.png")
                    record["safety_flag"] = bool(flags[0])
                    if flags[0]:
                        record.update(base.erasure_metrics(), status="attack_erasure",
                                      psnr_db=None, ssim=None, lpips=None)
                    else:
                        recovered, seconds = backend.invert(changed)
                        np.savez_compressed(cell / "recovered.npz", recovered=recovered)
                        predictions = modulation.decode(method, recovered, state)
                        record.update(base.evaluate_predictions(predictions, message),
                                      status="decoded", inversion_seconds=seconds,
                                      **image_metrics(original, changed))
                        to_tensor = lambda im: torch.from_numpy(np.asarray(im).copy()).permute(2,0,1).unsqueeze(0).to("cuda", dtype=torch.float32)/127.5-1
                        with torch.inference_mode():
                            record["lpips"] = float(perceptual(to_tensor(original), to_tensor(changed)).item())
                        if not np.isfinite(record["lpips"]) or not 0 <= record["lpips"] < 10:
                            raise ValueError("Invalid LPIPS output")
                    record["attacked_sha256"] = base.sha256_file(cell / "attacked.png")
                    if (cell / "recovered.npz").exists():
                        record["recovered_sha256"] = base.sha256_file(cell / "recovered.npz")
                base.write_json(cell / "record.json", record)
                rows.append(record)
                print(json.dumps({"progress": len(rows), "case": desc["case_id"],
                                  "method": method, "strength": strength}), flush=True)
    expected = len(selected_cases(args.mode, args.key)) * 4
    if len(rows) != expected:
        raise ValueError("Incomplete fixed shard")
    base.write_json(output / "results.json", {"status": "complete", "mode": args.mode,
                    "records": rows, "expected_records": expected, "environment": backend.environment})
    base.write_json(output / "complete.json", {"records": expected,
                    "manifest_sha256": base.sha256_file(output / "manifest.json"),
                    "results_sha256": base.sha256_file(output / "results.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--key", type=int, required=True)
    parser.add_argument("--parent-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", type=Path)
    run(parser.parse_args())
