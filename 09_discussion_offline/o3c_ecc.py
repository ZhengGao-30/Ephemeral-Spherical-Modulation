"""O3(c): validate the idealized error-pattern RS analysis on the embedded RS(128,64) x16 run
(SD1.5; esm_rs / rotated_half_normal_rs / half_normal_rs), and add a real soft-assisted
(GMD, errors-and-erasures) decoder on the same stored inversions.

For each cell: re-demap Y (bit-exact check vs stored demapped.npz), count byte (symbol)
errors of the 128-byte codeword -> idealized BD prediction (<=32 symbol errors), rerun the
actual hard RS decoder (check vs logged record), then real GMD: for f = 0..64 erase the f
least reliable bytes (reliability = min |soft score| over the byte's 8 bits), decode with
reedsolo erase_pos, and select among returned codewords the one with largest correlation
sum_i score_i (2c_i - 1) (no oracle). Also reports the idealized GMD criterion
exists f: 2 e_f + f <= 64.
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "ecc"))
import common as C  # noqa: E402
import modulation as M  # noqa: E402  (byte-identical to the ECC bundle's deps/base_modulation.py)
import codec  # noqa: E402

ARMS = ("half_normal_rs", "rotated_half_normal_rs", "esm_rs")
OUT = C.WORK / "out" / "ecc_validate"


def demap(arm, y, key, nonce):
    analog = y * M._control_mask(key, nonce) if arm == "half_normal_rs" else M._apply_factors(y, M._factors(key, nonce), inverse=True)
    scores = analog.reshape(16, 1024).sum(axis=0)
    return scores > 0, scores


def gmd(scores, coded, message):
    rs = codec.rs()
    received = bytearray(codec.pack(coded.astype(np.uint8), 1024))
    rel = np.abs(scores).reshape(128, 8).min(axis=1)
    order = list(np.argsort(rel, kind="stable"))
    cands = {}
    for f in range(0, 65):
        try:
            payload, cw, _ = rs.decode(bytes(received), erase_pos=[int(i) for i in order[:f]])
        except codec.reedsolo.ReedSolomonError:
            continue
        cw = bytes(cw)
        if len(cw) != 128:
            raise ValueError("unexpected codeword length")
        if cw not in cands:
            full = np.unpackbits(np.frombuffer(cw, dtype=np.uint8)).astype(np.float64)
            cands[cw] = (full, bytes(payload))
    if not cands:
        return False, False, 0
    best, best_corr = None, -np.inf
    for cw, (full, payload) in cands.items():
        corr = float(np.sum(scores * (2.0 * full - 1)))
        if corr > best_corr:
            best_corr, best = corr, payload
    truth = codec.pack(message.astype(np.uint8), 512)
    selected_ok = best == truth
    any_ok = any(p == truth for _, p in cands.values())
    return selected_ok, any_ok, len(cands)


def shard(start):
    rows = []
    d = C.ECC_RUN / f"formal-{start}-primary" / "cases"
    for case in sorted(d.iterdir()):
        k, p = C.parse_case(case.name)
        for arm in ARMS:
            a = case / arm
            src = np.load(a / "source.npz")
            message, code_bits = src["message"].astype(bool), src["code_bits"].astype(bool)
            st = json.loads((a / "decoder-state.json").read_text())
            key, nonce = bytes.fromhex(st["key_hex"]), bytes.fromhex(st["nonce_hex"])
            for ch in C.CHANNELS:
                cd = a / "channels" / ch
                rec = json.loads((cd / "record.json").read_text())
                if rec.get("safety_erasure"):
                    rows.append(dict(key=k, prompt=p, arm=arm, channel=ch, safety=True))
                    continue
                y = np.load(cd / "recovered.npz")["recovered"]
                coded, scores = demap(arm, y, key, nonce)
                dm = np.load(cd / "demapped.npz")
                demap_ok = bool(np.array_equal(coded, dm["coded_bits"])) and bool(np.allclose(scores, dm["scores"], rtol=0, atol=1e-9))
                sym_err = int(np.sum(np.packbits(coded) != np.packbits(code_bits)))
                bit_err = int(np.sum(coded != code_bits))
                pred, _ = codec.decode(coded)
                rerun_exact = pred is not None and bool(np.array_equal(pred, message))
                # idealized GMD criterion
                rel = np.abs(scores).reshape(128, 8).min(axis=1)
                byte_wrong = (np.packbits(coded) != np.packbits(code_bits))[np.argsort(rel, kind="stable")]
                e_after = byte_wrong.sum() - np.concatenate(([0], np.cumsum(byte_wrong)))  # e_f for f=0..128
                f = np.arange(129)
                ideal_gmd = bool(np.any((2 * e_after + f <= 64) & (f <= 64)))
                sel_ok, any_ok, ncand = gmd(scores, coded, message) if ch in ("jpeg50", "jpeg30", "resize256") else (None, None, None)
                rows.append(dict(key=k, prompt=p, arm=arm, channel=ch, safety=False, demap_ok=demap_ok,
                                 sym_err=sym_err, bit_err=bit_err, ideal_bd=sym_err <= 32,
                                 logged_exact=bool(rec["delivered_exact"]), logged_returned=bool(rec["decoder_returned"]),
                                 rerun_exact=rerun_exact, ideal_gmd=ideal_gmd,
                                 gmd_selected=sel_ok, gmd_any=any_ok, gmd_ncand=ncand))
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    allrows = []
    with Pool(int(os.environ.get("NPROC", "16"))) as pool:
        for rows in pool.imap_unordered(shard, range(0, 128, 4)):
            allrows += rows
            print(f"[{time.time()-t0:7.1f}s] {len(allrows)} rows", flush=True)
    (OUT / "ecc_validate_rows.json").write_text(json.dumps(allrows))
    print("done", time.time() - t0)
