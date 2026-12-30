"""Correct-key/nonce re-decoding of every saved Y (2 backbones x 4 methods x 128 x 5 channels).

Stores, per (model, method): native/soft decisions, soft scores, per-copy hard bits,
messages, ESM/HN derotated analog latents, ESM block geometry (a_b, h_b) and a
check against the logged record.json (native exact and native bit accuracy).
Usage: python o_correct.py   (8 processes, one per model x method)
"""
import os
import time
from multiprocessing import Pool

import numpy as np
import common as C

OUT = C.WORK / "out" / "correct"


def job(args):
    model, method = args
    path = OUT / f"{model}-{method}.npz"
    if path.exists():
        return str(path), 0, 0
    ncop = 31 if method == "spherical_watermark" else 32
    n, nc = 128, len(C.CHANNELS)
    native = np.zeros((n, nc, 512), bool); softdec = np.zeros((n, nc, 512), bool)
    hard = np.zeros((n, nc, 512), bool); score = np.zeros((n, nc, 512), np.float32)
    copies = np.zeros((n, nc, ncop, 512), bool); msgs = np.zeros((n, 512), bool)
    keys = np.zeros(n, int); prompts = np.zeros(n, int)
    analog = np.zeros((n, nc, 16384), np.float32) if method in ("esm", "half_normal") else None
    geo_a = np.zeros((n, nc, 128)); geo_h = np.zeros((n, nc, 128))
    logged_exact = np.zeros((n, nc), bool); logged_ba = np.zeros((n, nc))
    mismatches = 0
    for i, (case_dir, k, p) in enumerate(C.cases(model)):
        x, msg, state = C.load_source(case_dir, method)
        key, nonce = bytes.fromhex(state["key_hex"]), bytes.fromhex(state["nonce_hex"])
        mat = C.frame_material(method, key, nonce)
        msgs[i], keys[i], prompts[i] = msg, k, p
        for c, ch in enumerate(C.CHANNELS):
            y = C.load_y(case_dir, method, ch)
            o = C.analyze(method, y, mat, full=True)
            native[i, c], softdec[i, c], score[i, c] = o["native"], o["softdec"], o["score"]
            hard[i, c] = o.get("hard", o["native"])
            copies[i, c] = o["copies"]
            if analog is not None:
                analog[i, c] = o["analog"] * np.tile(2.0 * msg - 1.0, 32)  # aligned: >0 means correct sign
            if method == "esm":
                xb, yb = x.reshape(128, 128), y.reshape(128, 128)
                u = xb / np.linalg.norm(xb, axis=1, keepdims=True)
                a = np.sum(u * yb, axis=1)
                geo_a[i, c] = a
                geo_h[i, c] = np.linalg.norm(yb - a[:, None] * u, axis=1)
            rec = C.load_record(case_dir, method, ch)
            logged_exact[i, c] = rec["native_exact"]; logged_ba[i, c] = rec["native_bit_accuracy"]
            mine_ba = np.mean(o["native"] == msg)
            if bool(np.all(o["native"] == msg)) != bool(rec["native_exact"]) or abs(mine_ba - rec["native_bit_accuracy"]) > 1e-12:
                mismatches += 1
    data = dict(native=native, softdec=softdec, hard=hard, score=score,
                copies=np.packbits(copies, axis=-1), ncop=ncop, msgs=msgs, keys=keys, prompts=prompts,
                logged_exact=logged_exact, logged_ba=logged_ba, mismatches=mismatches)
    if analog is not None:
        data["analog_aligned"] = analog
    if method == "esm":
        data["geo_a"], data["geo_h"] = geo_a, geo_h
    np.savez_compressed(path, **data)
    return str(path), mismatches, n * nc


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Pool(int(os.environ.get("NPROC", "8"))) as pool:
        for path, mm, total in pool.imap_unordered(job, [(m, me) for m in C.MODELS for me in C.METHODS]):
            print(f"[{time.time()-t0:7.1f}s] {path} mismatches_vs_logged={mm}/{total}", flush=True)
