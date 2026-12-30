"""O1(a): empirical null under wrong nonces (ESM, HN, GS adapter) and wrong keys (SW adapter).

For every test image (2 backbones x 128) and every method, regenerate M wrong
nonces (keys for SW) deterministically, decode the saved recovered latent Y of
all 5 channels, and record:
  agree  = number of native decoded bits equal to the logged message (0..512)
  fpos   = number of bits whose aligned soft score (2m-1)*score is > 0
  zsym   = sum_j (2m_j-1) score_j / sqrt(sum_j score_j^2)   (~N(0,1) if symmetric)
Usage: python o1_null.py M  (runs all tasks with a multiprocessing pool)
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import common as C

M_WRONG = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
OUT = C.WORK / "out" / "o1_null"


def task(args):
    model, idx = args
    path = OUT / f"{model}-{idx:03d}.npz"
    if path.exists():
        return str(path), 0.0
    case_dir, k, p = C.cases(model)[idx]
    res = {}
    t0 = time.time()
    for method in C.METHODS:
        _, msg, state = C.load_source(case_dir, method)
        key = bytes.fromhex(state["key_hex"])
        nonce = bytes.fromhex(state["nonce_hex"])
        ys = [C.load_y(case_dir, method, ch) for ch in C.CHANNELS]
        s = 2.0 * msg - 1.0
        agree = np.zeros((M_WRONG, 5), np.uint16)
        fpos = np.zeros((M_WRONG, 5), np.uint16)
        zsym = np.zeros((M_WRONG, 5), np.float32)
        tmat = np.zeros(M_WRONG)
        for i in range(M_WRONG):
            label = f"esm-rebuttal-offline-20261108/wrong/{model}/k{k:02d}-p{p:03d}/{method}/{i}"
            if method == "spherical_watermark":
                wkey, wnonce = C.derived_bytes(label, 32), nonce
                if wkey == key:
                    raise RuntimeError("collision")
            else:
                wkey, wnonce = key, C.derived_bytes(label, 12)
                if wnonce == nonce:
                    raise RuntimeError("collision")
            t1 = time.perf_counter()
            mat = C.frame_material(method, wkey, wnonce)
            tmat[i] = time.perf_counter() - t1
            for c, y in enumerate(ys):
                o = C.analyze(method, y, mat)
                agree[i, c] = int(np.sum(o["native"] == msg))
                a = s * o["score"]
                fpos[i, c] = int(np.sum(a > 0))
                zsym[i, c] = a.sum() / np.sqrt(np.sum(o["score"] ** 2))
        res[f"{method}__agree"] = agree
        res[f"{method}__fpos"] = fpos
        res[f"{method}__zsym"] = zsym
        res[f"{method}__tmat"] = tmat
    np.savez_compressed(path, key_index=k, prompt_index=p, **res)
    return str(path), time.time() - t0


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [(m, i) for m in C.MODELS for i in range(128)]
    n = int(os.environ.get("NPROC", "8"))
    t0 = time.time()
    with Pool(n) as pool:
        for j, (path, dt) in enumerate(pool.imap_unordered(task, tasks)):
            print(f"[{time.time()-t0:8.1f}s] {j+1}/{len(tasks)} {path} {dt:.1f}s", flush=True)
    print("done", time.time() - t0)
