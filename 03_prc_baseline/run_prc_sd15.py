"""Rebuttal 2026-11-08: PRC common arm (official PRC codec, bundle f8cce022a3541fa0) on SD1.5.

Same codec/encode/decode/metrics and common diffusion pipeline as the SD2.1 common arm; the only
changes are model sd15 (descriptors from the main protocol with label "sd15", so cells pair with the
saved SD1.5 main run) and removal of digest/smoke gating. Output directory must be fresh.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import base_runtime as base
import codec
import run_prc as experiment

HERE = Path(__file__).resolve().parent
MAIN = Path("/path/to/scratch/esm-iclr2027-revision-20260917")


def main(args):
    parent = base.read_json(HERE / "parent_protocol.json")
    cases = [tuple(map(int, c.split(","))) for c in args.cases.split(";")]
    pin = parent["models"]["sd15"]
    model = base.verify_model(MAIN / "models/sd15", pin)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    base.write_json(output / "manifest.json", {"protocol_version": "esm-rebuttal-20261108-prc-sd15-v1",
                    "parent_bundle": "f8cce022a3541fa0", "model": model, "cases": cases,
                    "prc_parameters": codec.parameters(), "packages": base.package_versions()})
    backend = base.DiffusionBackend(MAIN / "models/sd15", MAIN / "models/sd15", pin, pin)
    n = 0
    for k, q in cases:
        descriptor, key, nonce, message = base.case_inputs(parent, "sd15", "test", k, q)
        stem = output / "cases" / descriptor["case_id"] / "prc"
        stem.mkdir(parents=True)
        t = time.perf_counter()
        latent, state = experiment.encode("prc", descriptor, key, nonce, message)
        enc = time.perf_counter() - t
        np.savez_compressed(stem / "source.npz", latent=latent, message=message)
        base.write_json(stem / "decoder-state.json", state)
        image, flag, gen_s = backend.generate(latent, descriptor["prompt"], descriptor["generation_seed"])
        image = image.convert("RGB")
        image.save(stem / "original.png")
        for channel in experiment.CHANNELS:
            cell = stem / "channels" / channel
            cell.mkdir(parents=True)
            changed = base.transform(image, channel)
            changed.save(cell / "channel.png")
            prediction, inv_s, dec_s = None, None, None
            if not flag:
                recovered, inv_s = backend.invert(changed)
                np.savez_compressed(cell / "recovered.npz", recovered=recovered)
                t = time.perf_counter()
                prediction = experiment.decode("prc", recovered, state)
                dec_s = time.perf_counter() - t
            row = {"arm": "common-sd15", "model": "sd15", "case_id": descriptor["case_id"], "key_index": k,
                   "prompt_index": q, "method": "prc", "channel": channel, "safety_flag": bool(flag),
                   "encoding_seconds": enc, "generation_seconds": gen_s, "inversion_seconds": inv_s,
                   "decoding_seconds": dec_s, **codec.metrics(prediction, message, bool(flag))}
            with (output / "records.jsonl").open("a") as h:
                h.write(json.dumps(row, sort_keys=True) + "\n")
            n += 1
            print(json.dumps({"done": n, "case": descriptor["case_id"], "channel": channel, "exact": row["exact"]}), flush=True)
    base.write_json(output / "complete.json", {"status": "complete", "records": n})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--output", required=True)
    main(ap.parse_args())
