"""O1(c): cost of one candidate decode (frame/mask regeneration + projection + scoring),
and of a partial ESM decode that regenerates only the first b blocks' frames.

Run with OMP/OPENBLAS threads fixed by the caller (the paper's Table 25 used 2 threads).
Partial decode: the ChaCha normal stream is row-major over blocks, so _normals(...,(b,8256))
equals the first b rows of the full draw; this is checked bit-exactly below.
"""
import json
import sys
import time

import numpy as np
import common as C
import modulation as M

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 30


def factors_partial(key, nonce, b, width=128):
    g = M._normals(key, nonce, b"mechanism/frame", (b, width * (width + 1) // 2))
    out, off = [], 0
    for j in range(width):
        m = width - j
        v = g[:, off:off + m].copy(); off += m
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        sign = np.where(v[:, 0] >= 0, 1., -1.)
        v[:, 0] += sign
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        out.append((v, -sign))
    return out


def med(f):
    ts = []
    for _ in range(REPS):
        t = time.perf_counter(); f(); ts.append(time.perf_counter() - t)
    return float(np.median(ts) * 1e3), float(np.percentile(ts, 10) * 1e3), float(np.percentile(ts, 90) * 1e3)


if __name__ == "__main__":
    case_dir, k, p = C.cases("sd15")[0]
    res = {"reps": REPS, "case": case_dir.name}
    for method in C.METHODS:
        _, msg, st = C.load_source(case_dir, method)
        key, nonce = bytes.fromhex(st["key_hex"]), bytes.fromhex(st["nonce_hex"])
        y = C.load_y(case_dir, method, "jpeg50")
        def full():
            mat = C.frame_material(method, key, nonce)
            o = C.analyze(method, y, mat)
            return int(np.sum(o["native"] == msg))
        res[f"{method}_full_ms"] = med(full)
        mat = C.frame_material(method, key, nonce)
        res[f"{method}_apply_only_ms"] = med(lambda: C.analyze(method, y, mat))
    # ESM partial decodes
    _, msg, st = C.load_source(case_dir, "esm")
    key, nonce = bytes.fromhex(st["key_hex"]), bytes.fromhex(st["nonce_hex"])
    y = C.load_y(case_dir, "esm", "jpeg50").reshape(128, 128)
    full_f = M._factors(key, nonce)
    for b in (4, 8, 16, 32):
        pf = factors_partial(key, nonce, b)
        assert all(np.array_equal(pv, fv[:b]) and np.array_equal(ps, fs[:b]) for (pv, ps), (fv, fs) in zip(pf, full_f))
        def part(b=b):
            f = factors_partial(key, nonce, b)
            a = M._apply_factors(y[:b], f, inverse=True)
            s = a.reshape(b // 4, 512).sum(axis=0)
            return int(np.sum((s > 0) == msg))
        res[f"esm_partial_{b}blocks_ms"] = med(part)
        res[f"esm_partial_{b}blocks_agree_example"] = part()
    print(json.dumps(res, indent=1))
    (C.WORK / "out" / "timing.json").write_text(json.dumps(res, indent=1))
