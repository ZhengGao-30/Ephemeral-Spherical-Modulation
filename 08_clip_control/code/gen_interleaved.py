"""G8: interleaved ESM / Gaussian-A / Gaussian-B generation on SD2.1-base in ONE execution.

Same runtime as the main study (byte copy of run_revision.py as base_runtime.py, modulation.py),
same descriptors (main protocol, label sd21, test split, 8 keys x 16 prompts), fp16, 50 DPM steps,
CFG 7.5, safety checker. Arms per request, in a rotating order (request i starts at arm i mod 3):
  esm : modulation.encode("esm", ...)  -- bitwise identical to the main-run source latent (checked)
  gaussA : G = default_rng(amplitude_seed).standard_normal((128,128)) -- the draw whose block norms are ESM's radii
  gaussB : independent draw, default_rng(sha256("esm-rebuttal-20261108/G8/gaussian-B/<case>")).standard_normal
All arms use the request's generation_seed. Output directory must be fresh.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

import base_runtime as base
import modulation as mod

CODE = Path("/path/to/scratch/esm-rebuttal-20261108/code")
MAIN = Path("/path/to/scratch/esm-iclr2027-revision-20260917")
MAIN_RUNS = MAIN / "runs/4963f099f243b838"
PARENT = base.read_json(CODE / "parent_protocol.json")
ARMS = ("esm", "gaussA", "gaussB")


def seed_b(case_id):
    return int.from_bytes(hashlib.sha256(f"esm-rebuttal-20261108/G8/gaussian-B/{case_id}".encode()).digest()[:8], "little")


def main(a):
    cases = [(i // 16, i % 16) for i in range(a.start, a.start + a.count)]
    pin = PARENT["models"]["sd21"]
    model = base.verify_model(MAIN / "models/sd21", pin)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    backend = base.DiffusionBackend(MAIN / "models/sd21", MAIN / "models/sd15", pin, PARENT["models"]["sd15"])
    base.write_json(out / "manifest.json", {"protocol_version": "esm-rebuttal-20261108-g8-v1", "model": model,
                    "cases": cases, "arms": ARMS, "environment": backend.environment, "packages": base.package_versions()})
    h = (out / "records.jsonl").open("a")
    for i, (k, p) in enumerate(cases):
        desc, key, nonce, message = base.case_inputs(PARENT, "sd21", "test", k, p)
        cid = desc["case_id"]
        esm, _ = mod.encode("esm", message.copy(), key, nonce, desc["amplitude_seed"])
        ga = np.random.default_rng(desc["amplitude_seed"]).standard_normal((128, 128))
        gb = np.random.default_rng(seed_b(cid)).standard_normal((128, 128))
        shard = MAIN_RUNS / f"sd21-test-{((k * 16 + p) // 8) * 8}-8-a1" / "cases" / cid / "esm"
        with np.load(shard / "source/source.npz") as d:
            if not np.array_equal(d["original"], esm):
                raise ValueError("ESM latent differs from main run")
        assert np.allclose(np.linalg.norm(esm, axis=1), np.linalg.norm(ga, axis=1)), "A must supply ESM radii"
        latents = {"esm": esm, "gaussA": ga, "gaussB": gb}
        order = ARMS[(i + a.start) % 3:] + ARMS[:(i + a.start) % 3]
        for arm in order:
            image, flag, sec = backend.generate(latents[arm], desc["prompt"], desc["generation_seed"])
            d = out / cid
            d.mkdir(exist_ok=True)
            image.convert("RGB").save(d / f"{arm}.png")
            row = {"case_id": cid, "key_index": k, "prompt_index": p, "prompt": desc["prompt"], "arm": arm,
                   "position": order.index(arm), "safety_flag": bool(flag), "generation_seconds": sec,
                   "gpu": backend.environment["gpu"]}
            if arm == "esm":
                with Image.open(shard / "generation/original.png") as im:
                    old = np.asarray(im.convert("RGB"), dtype=np.int16)
                new = np.asarray(Image.open(d / "esm.png").convert("RGB"), dtype=np.int16)
                row.update(identical_to_main_run=bool(np.array_equal(old, new)),
                           max_abs_pixel_diff_vs_main=int(np.abs(old - new).max()),
                           mean_abs_pixel_diff_vs_main=float(np.abs(old - new).mean()))
            h.write(json.dumps(row) + "\n")
            h.flush()
            print(json.dumps({k2: row[k2] for k2 in ("case_id", "arm", "safety_flag")}), flush=True)
    h.close()
    base.write_json(out / "complete.json", {"status": "complete", "cases": len(cases)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=128)
    ap.add_argument("--output", required=True)
    main(ap.parse_args())
