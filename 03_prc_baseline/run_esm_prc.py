"""Rebuttal 2026-11-08 (G7): official PRC codeword carried by ESM modulation, SD2.1-base, common pipeline.

Encoding: the PRC codeword is generated exactly as in the PRC common arm (codec.keys(key), prc.Encode inside
codec.randomness(amplitude_seed)), so for each descriptor it is the same codeword PRC used. Its +-1 signs are
placed on ESM's equal-magnitude blocks (row b scaled by ||G_b||/sqrt(128), G = ESM's Gaussian from the
amplitude seed) and rotated by ESM's per-image per-block Householder frames (modulation._factors(key, nonce)).
Decoding: inverse frames -> 16384 analog coordinates -> the official recover_posteriors(variance 1.5) ->
official prc.Decode. Nothing is tuned.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import base_runtime as base
import codec
import modulation as mod

HERE = Path(__file__).resolve().parent
MAIN = Path("/path/to/scratch/esm-iclr2027-revision-20260917")
CHANNELS = ("clean", "jpeg50", "jpeg30")


def prc_codeword(message, key, seed):
    prc, _ = codec.modules()
    encoding_key, _ = codec.keys(key)
    with codec.randomness(int(seed)):
        codeword = prc.Encode(encoding_key, message=message.astype(np.uint8))
    c = np.asarray(codeword, dtype=np.float64).reshape(-1)
    if c.shape != (16384,) or not np.isin(c, (-1.0, 1.0)).all():
        raise ValueError("unexpected PRC codeword format")
    return c


def encode(message, key, nonce, seed):
    signs = prc_codeword(message, key, seed).reshape(128, 128)
    g = np.random.default_rng(seed).standard_normal((128, 128))
    sphere = signs * np.linalg.norm(g, axis=1, keepdims=True) / np.sqrt(128)
    return mod._apply_factors(sphere, mod._factors(key, nonce))


def decode(recovered, key, nonce):
    prc, gaussian = codec.modules()
    _, decoding_key = codec.keys(key)
    analog = mod._apply_factors(np.asarray(recovered, np.float64), mod._factors(key, nonce), inverse=True).reshape(-1)
    post = torch.as_tensor(gaussian.recover_posteriors(torch.from_numpy(analog.copy()), variances=1.5), dtype=torch.float64)
    result = prc.Decode(decoding_key, post)
    return None if result is None else np.asarray(result).astype(bool)


def main(args):
    parent = base.read_json(HERE / "parent_protocol.json")
    cases = [tuple(map(int, c.split(","))) for c in args.cases.split(";")]
    pin = parent["models"]["sd21"]
    model = base.verify_model(MAIN / "models/sd21", pin)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    base.write_json(output / "manifest.json", {"protocol_version": "esm-rebuttal-20261108-esm-prc-v1", "model": model,
                    "cases": cases, "prc_parameters": codec.parameters(), "packages": base.package_versions()})
    # noiseless self-check on the first descriptor
    d0, k0, n0, m0 = base.case_inputs(parent, "sd21", "test", *cases[0])
    z0 = encode(m0, k0, n0, d0["amplitude_seed"])
    assert np.array_equal(decode(z0, k0, n0), m0), "noiseless ESM-PRC roundtrip failed"
    backend = base.DiffusionBackend(MAIN / "models/sd21", MAIN / "models/sd15", pin, parent["models"]["sd15"])
    n = 0
    for k, q in cases:
        desc, key, nonce, message = base.case_inputs(parent, "sd21", "test", k, q)
        stem = output / "cases" / desc["case_id"] / "esm_prc"
        stem.mkdir(parents=True)
        latent = encode(message, key, nonce, desc["amplitude_seed"])
        np.savez_compressed(stem / "source.npz", latent=latent, message=message)
        image, flag, gen_s = backend.generate(latent, desc["prompt"], desc["generation_seed"])
        image = image.convert("RGB")
        image.save(stem / "original.png")
        for ch in CHANNELS:
            cell = stem / "channels" / ch
            cell.mkdir(parents=True)
            changed = base.transform(image, ch)
            pred, inv_s, dec_s = None, None, None
            if not flag:
                y, inv_s = backend.invert(changed)
                np.savez_compressed(cell / "recovered.npz", recovered=y)
                t = time.perf_counter()
                pred = decode(y, key, nonce)
                dec_s = time.perf_counter() - t
            row = {"model": "sd21", "case_id": desc["case_id"], "key_index": k, "prompt_index": q, "method": "esm_prc",
                   "channel": ch, "safety_flag": bool(flag), "generation_seconds": gen_s, "inversion_seconds": inv_s,
                   "decoding_seconds": dec_s, **codec.metrics(pred, message, bool(flag))}
            with (output / "records.jsonl").open("a") as h:
                h.write(json.dumps(row, sort_keys=True) + "\n")
            n += 1
            print(json.dumps({"done": n, "case": desc["case_id"], "channel": ch, "exact": row["exact"]}), flush=True)
    base.write_json(output / "complete.json", {"status": "complete", "records": n})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--output", required=True)
    main(ap.parse_args())
