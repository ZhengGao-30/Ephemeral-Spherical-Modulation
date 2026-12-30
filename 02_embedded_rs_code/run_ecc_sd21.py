"""Rebuttal 2026-11-08: the matched RS(128,64) x16 study (bundle 6588b60660ce7b55) on SD2.1-base.

Identical modulation, codec, backend, channels and input protocol (seed 2026092107) as the SD1.5
ECC study; the only changes are model label/weights sd21 (descriptors via case_inputs(..., "sd21", ...))
and removal of the digest/smoke admission gating. Output directory must be fresh.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from deps import base_runtime as base
import codec
import design
import modulation
from backend import EccBackend, quantized_input, same_half_bits

HERE = Path(__file__).resolve().parent
MAIN = Path("/path/to/scratch/esm-iclr2027-revision-20260917")


def main(args):
    integrity_ok = __import__("integrity").verify_dependencies()
    p = base.read_json(HERE / "input_protocol.json")
    parent = base.read_json(HERE / "parent_protocol.json")
    assert p["seed"] == 2026092107
    cases = [(i // 16, i % 16) for i in range(args.start, args.start + args.count)]
    pin = parent["models"]["sd21"]
    model = base.verify_model(MAIN / "models/sd21", pin)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    base.write_json(output / "manifest.json", {"protocol_version": "esm-rebuttal-20261108-ecc-sd21-v1",
                    "parent_bundle": "6588b60660ce7b55", "model": model, "cases": cases,
                    "packages": base.package_versions()})
    backend = EccBackend(MAIN / "models/sd21", MAIN / "models/sd15", pin, parent["models"]["sd15"])
    rows = []
    for k, q in cases:
        descriptor, key, nonce, message = base.case_inputs(p, "sd21", "test", k, q)
        for method in modulation.METHODS:
            stem = output / "cases" / descriptor["case_id"] / method
            stem.mkdir(parents=True)
            t = time.perf_counter()
            latent, state, coded = modulation.encode(method, message, key, nonce, descriptor["amplitude_seed"])
            enc = time.perf_counter() - t
            np.savez_compressed(stem / "source.npz", latent=latent, message=message, code_bits=coded)
            base.write_json(stem / "decoder-state.json", state)
            image, flag, gen_s = backend.generate(latent, descriptor["prompt"], descriptor["generation_seed"])
            if not same_half_bits(np.asarray(backend.last_generation_input), quantized_input(latent)):
                raise ValueError("generation tensor changed")
            flag = bool(flag)
            image = image.convert("RGB")
            image.save(stem / "original.png")
            with Image.open(stem / "original.png") as im:
                original = im.convert("RGB")
            for channel in design.CHANNELS:
                cell = stem / "channels" / channel
                cell.mkdir(parents=True)
                changed = base.transform(original, channel)
                changed.save(cell / "channel.png")
                prediction = None
                inv_s = None
                detail = {"status": "safety_erasure", "corrected_symbols": None}
                if not flag:
                    with Image.open(cell / "channel.png") as im:
                        recovered, inv_s = backend.invert(im.convert("RGB"))
                    np.savez_compressed(cell / "recovered.npz", recovered=recovered)
                    prediction, decoded = modulation.decode(method, recovered, state)
                    detail = {k2: decoded[k2] for k2 in ("status", "corrected_symbols")}
                    np.savez_compressed(cell / "demapped.npz", coded_bits=decoded["coded_bits"], scores=decoded["scores"])
                row = {"model": "sd21", "case_id": descriptor["case_id"], "key_index": k, "prompt_index": q,
                       "method": method, "channel": channel, "safety_flag": flag, "encoding_seconds": enc,
                       "generation_seconds": gen_s, "inversion_seconds": inv_s,
                       "decoder_status": detail["status"], "corrected_symbols": detail["corrected_symbols"],
                       **codec.metrics(prediction, message, flag)}
                rows.append(row)
                with (output / "records.jsonl").open("a") as h:
                    h.write(json.dumps(row, sort_keys=True) + "\n")
                print(json.dumps({"done": len(rows), "case": descriptor["case_id"], "method": method, "channel": channel}), flush=True)
    base.write_json(output / "complete.json", {"status": "complete", "records": len(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--output", required=True)
    main(ap.parse_args())
