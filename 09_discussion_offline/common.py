"""Shared helpers for the offline (CPU-only) rebuttal re-decoding analyses.

Reads the paper's main run (bundle 4963f099f243b838) read-only. Decoding uses an
unmodified copy of that bundle's modulation.py (sha256 0f94c4e2...).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import modulation as M

RUN = Path("/path/to/scratch/esm-iclr2027-revision-20260917/runs/4963f099f243b838")
ECC_RUN = Path("/path/to/scratch/esm-iclr2027-ecc-20260921/runs/6588b60660ce7b55")
WORK = Path("/path/to/scratch/esm-rebuttal-offline-20261108")
MODELS = ("sd15", "sd21")
METHODS = ("esm", "half_normal", "gaussian_shading", "spherical_watermark")
CHANNELS = ("clean", "jpeg50", "jpeg30", "resize256", "crop410")


def parse_case(name):
    k, p = name.split("-")
    return int(k[1:]), int(p[1:])


def cases(model):
    """All 128 test cases as (case_dir, key_index, prompt_index), sorted by (key, prompt)."""
    out = []
    for start in range(0, 128, 8):
        d = RUN / f"{model}-test-{start}-8-a1" / "cases"
        for c in d.iterdir():
            k, p = parse_case(c.name)
            out.append((c, k, p))
    out.sort(key=lambda t: (t[1], t[2]))
    assert len(out) == 128 and [(k, p) for _, k, p in out] == [(k, p) for k in range(8) for p in range(16)]
    return out


def load_source(case_dir, method):
    d = case_dir / method / "source"
    src = np.load(d / "source.npz")
    state = json.loads((d / "decoder-state.json").read_text())
    return src["original"], src["message"].astype(bool), state


def load_y(case_dir, method, channel):
    return np.load(case_dir / method / "channels" / channel / "recovery" / "recovered.npz")["recovered"]


def load_record(case_dir, method, channel):
    return json.loads((case_dir / method / "channels" / channel / "result" / "record.json").read_text())


def derived_bytes(label, n):
    return hashlib.sha256(label.encode()).digest()[:n]


# ---------------------------------------------------------------- decoding
def frame_material(method, key, nonce):
    """Key/nonce-dependent material; regenerated once and reused across channels."""
    if method == "esm":
        return M._factors(key, nonce)
    if method == "half_normal":
        return M._control_mask(key, nonce)
    if method == "gaussian_shading":
        return M._gs_mask(key, nonce)
    if method == "spherical_watermark":
        M._spherical_signet.cache_clear()
        return M._spherical_signet(key)
    raise ValueError(method)


def analyze(method, z, material, message=None, full=False):
    """Exact re-implementation of modulation.decode, exposing internals.

    Returns native decisions (bool[512]), auxiliary-soft decisions, per-bit soft
    score (float[512]) and, if full, per-copy hard bits (C x 512) and, for ESM/HN,
    the derotated analog latent (16384).
    """
    z = np.asarray(z, dtype=np.float64)
    out = {}
    if method == "gaussian_shading":
        mask = material
        bits = np.bitwise_xor((z.reshape(4, 64, 64) > 0).astype(np.uint8), mask)
        hard = M._gs_sum(bits) > 16
        analog = z.reshape(4, 64, 64) * (1 - 2 * mask.astype(np.int16))
        score = M._gs_sum(analog)
        out.update(native=hard, softdec=score > 0, score=score)
        if full:
            out["copies"] = bits.reshape(2, 2, 4, 16, 4, 16).transpose(0, 2, 4, 1, 3, 5).reshape(32, 512).astype(bool)
    elif method == "spherical_watermark":
        positions, frame = material
        analog = (frame.T @ z).ravel()
        bits = analog > 0
        pad = bits[31 * 512:]
        unmixed = np.bitwise_xor(bits[:31 * 512].reshape(31, 512), pad[positions])
        hard = unmixed.sum(axis=0) > 15.5
        unmasked = analog[:31 * 512].reshape(31, 512) * (1 - 2 * pad[positions].astype(np.int16))
        score = unmasked.sum(axis=0)
        out.update(native=hard, softdec=score > 0, score=score)
        if full:
            out["copies"] = unmixed.astype(bool)
    else:
        if method == "half_normal":
            analog = z * material
        else:
            analog = M._apply_factors(z, material, inverse=True)
        repeats = analog.reshape(32, 512)
        score = repeats.sum(axis=0)
        out.update(native=score > 0, softdec=score > 0, score=score,
                   hard=(repeats > 0).sum(axis=0) > 16)
        if full:
            out["copies"] = repeats > 0
            out["analog"] = analog.ravel()
    return out


# ---------------------------------------------------------------- statistics
def crossed_weights(n_draws, seed, n_keys=8, n_prompts=16):
    """Crossed (pigeonhole) bootstrap weights over keys x prompts, shape (B, K*P), case order key-major."""
    rng = np.random.default_rng(seed)
    ck = np.stack([np.bincount(rng.integers(0, n_keys, n_keys), minlength=n_keys) for _ in range(n_draws)])
    cp = np.stack([np.bincount(rng.integers(0, n_prompts, n_prompts), minlength=n_prompts) for _ in range(n_draws)])
    return (ck[:, :, None] * cp[:, None, :]).reshape(n_draws, n_keys * n_prompts).astype(np.float64)


def boot_mean_ci(values, weights):
    """Point mean and 95% percentile interval of weighted means; values shape (128, ...)."""
    v = np.asarray(values, dtype=np.float64)
    flat = v.reshape(v.shape[0], -1)
    w = weights / weights.sum(axis=1, keepdims=True)
    draws = w @ flat
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    shape = v.shape[1:]
    return flat.mean(axis=0).reshape(shape), lo.reshape(shape), hi.reshape(shape)


def boot_ratio_ci(num, den, weights):
    num = np.asarray(num, float); den = np.asarray(den, float)
    point = num.sum() / den.sum()
    draws = (weights @ num) / (weights @ den)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)
