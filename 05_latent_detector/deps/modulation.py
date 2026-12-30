"""CPU-only, explicitly adapted 512-bit modulation for the revision study.

Public interface: encode(method, message, key, nonce, amplitude_seed),
decode(method, recovered, state). The state contains decoding key material,
never a message, an amplitude seed, or an original latent. Treat it as secret
outside this reproducibility study. See kb/revision-baseline-adapters.md for
source provenance, author-native decoding, and implementation departures.
"""
from functools import lru_cache
import hashlib
import hmac

import numpy as np
from Crypto.Cipher import ChaCha20
from scipy.special import ndtri

PAYLOAD_BITS = 512
LATENT_SHAPE = (128, 128)
METHODS = (
    "half_normal", "esm", "gaussian_shading", "spherical_watermark",
    "rotated_half_normal",
)
SCHEMA = "esm-revision-512-v1"
DOMAIN = b"ESM-revision-512-v1/"
DECODER_LABELS = {
    "half_normal": {"native": "raw coordinate sum", "hard": "strict majority", "soft": "raw coordinate sum"},
    "esm": {"native": "raw coordinate sum", "hard": "strict majority", "soft": "raw coordinate sum"},
    "rotated_half_normal": {"native": "raw coordinate sum", "hard": "strict majority", "soft": "raw coordinate sum"},
    "gaussian_shading": {"native": "author spatial/channel strict majority", "hard": "author spatial/channel strict majority", "soft": "auxiliary unmasked coordinate sum (adapted)"},
    "spherical_watermark": {"native": "author padding-XOR and 31-fold majority", "hard": "author padding-XOR and 31-fold majority", "soft": "auxiliary hard-padding unmix and coordinate sum (adapted)"},
}


def _validate_key_nonce(key, nonce):
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError("key must be bytes of length 32")
    if not isinstance(nonce, bytes) or len(nonce) != 12:
        raise ValueError("nonce must be bytes of length 12")


def _subkey(key, domain):
    return hmac.new(key, DOMAIN + domain, hashlib.sha256).digest()


def _stream(key, nonce, domain, count):
    _validate_key_nonce(key, nonce)
    return ChaCha20.new(key=_subkey(key, domain), nonce=nonce).encrypt(bytes(count))


def _normals(key, nonce, domain, shape):
    count = int(np.prod(shape))
    bits = np.frombuffer(_stream(key, nonce, domain, 8 * count), dtype="<u8")
    uniform = ((bits >> 12).astype(np.float64) + .5) * 2.**-52
    return ndtri(uniform).reshape(shape)


def _factors(key, nonce, blocks=128, width=128):
    # Copied/adapted from nonce_modulation.py; new domain separates this study.
    g = _normals(key, nonce, b"mechanism/frame", (blocks, width * (width + 1) // 2))
    result = []
    offset = 0
    for j in range(width):
        m = width - j
        v = g[:, offset:offset + m].copy()
        offset += m
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        sign = np.where(v[:, 0] >= 0, 1., -1.)
        v[:, 0] += sign
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        result.append((v, -sign))
    return result


def _apply_factors(x, factors, inverse=False):
    y = np.array(x, dtype=np.float64, copy=True)
    indices = range(len(factors)) if inverse else reversed(range(len(factors)))
    for j in indices:
        v, scale = factors[j]
        suffix = y[:, j:]
        suffix -= 2 * np.sum(suffix * v, axis=1, keepdims=True) * v
        suffix *= scale[:, None]
    return y


def _control_mask(key, nonce):
    raw = np.frombuffer(_stream(key, nonce, b"mechanism/sign-mask", 16384), dtype=np.uint8)
    return (2 * (raw.astype(np.int16) & 1) - 1).reshape(LATENT_SHAPE)


def _gs_mask(key, nonce):
    # Official stream encrypts packbits(message); unpackbits(zero encryption)
    # is exactly its XOR mask, including NumPy's default big-endian bit order.
    raw = _stream(key, nonce, b"gaussian-shading/chacha", 2048)
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).reshape(4, 64, 64)


def _gs_repeat(message):
    # Official torch.repeat(1, ch=2, hw=4, hw=4), not flat repetition.
    return np.tile(message.reshape(2, 16, 16), (2, 4, 4))


def _gs_sum(values):
    # Independent indices: [channel copy, channel, h copy, h, w copy, w].
    return values.reshape(2, 2, 4, 16, 4, 16).sum(axis=(0, 2, 4)).reshape(512)


def _seed(key, domain):
    return int.from_bytes(_subkey(key, domain)[:8], "little")


@lru_cache(maxsize=32)
def _spherical_signet(key):
    """Official t=1 sparse R plus one fixed QR K per key; no pickle loading."""
    positions_rng = np.random.default_rng(_seed(key, b"spherical/R"))
    # For each message bit, positions are distinct across its 31 repetitions.
    positions = np.empty((31, 512), dtype=np.int64)
    for bit in range(512):
        positions[:, bit] = positions_rng.permutation(512)[:31]
    frame_rng = np.random.default_rng(_seed(key, b"spherical/K"))
    # Match author's QR convention (no extra positive-diagonal Haar correction).
    frame, _ = np.linalg.qr(frame_rng.standard_normal((128, 128)))
    positions.setflags(write=False)
    frame.setflags(write=False)
    return positions, frame


def _spherical_encode(message, key, amplitude_seed):
    positions, frame = _spherical_signet(key)
    rng = np.random.default_rng(amplitude_seed)
    pad = rng.integers(0, 2, 512, dtype=np.uint8)
    mixed = np.bitwise_xor(message[None, :], pad[positions])
    signs = 2 * np.concatenate((mixed.ravel(), pad)).astype(np.float64) - 1
    # The official implementation multiplies K on the left: COLUMN blocks.
    sphere = frame @ signs.reshape(LATENT_SHAPE)
    radii = np.sqrt(rng.chisquare(128, size=128))
    return sphere * radii[None, :] / np.sqrt(128)


def _state(method, key, nonce):
    configs = {
        "gaussian_shading": {"channel_copy": 2, "hw_copy": 4, "repetitions": 32, "layout": "spatial-channel"},
        "spherical_watermark": {"N": 31, "lm": 512, "lr": 512, "t": 1, "K_len": 128, "layout": "column", "frame_reuse": "per-key"},
    }
    config = configs.get(method, {"repetitions": 32, "block_width": 128, "layout": "row", "frame_reuse": "per-image-per-block" if method != "half_normal" else "none"})
    return {"schema": SCHEMA, "method": method, "key_hex": key.hex(), "nonce_hex": nonce.hex(), "payload_bits": 512, "config": config}


def encode(method, message, key, nonce, amplitude_seed):
    """Return float64[128,128] latent and payload-independent decoder state.

    half_normal / rotated_half_normal / esm use exactly the same Gaussian G
    for any common amplitude_seed and same 32-fold message layout. Rotated HN
    and ESM also share precisely the same per-image, per-block frame.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    _validate_key_nonce(key, nonce)
    message = np.asarray(message)
    if message.shape != (512,) or not np.all((message == 0) | (message == 1)):
        raise ValueError("message must have shape (512,) and binary values")
    if not isinstance(amplitude_seed, (int, np.integer)) or amplitude_seed < 0:
        raise ValueError("amplitude_seed must be a nonnegative integer")
    message = message.astype(np.uint8)
    amplitude_seed = int(amplitude_seed)
    if method == "spherical_watermark":
        z = _spherical_encode(message, key, amplitude_seed)
    else:
        g = np.random.default_rng(amplitude_seed).standard_normal(LATENT_SHAPE)
        if method == "gaussian_shading":
            encrypted = np.bitwise_xor(_gs_repeat(message), _gs_mask(key, nonce))
            z = (2 * encrypted.astype(np.float64) - 1) * np.abs(g.reshape(4, 64, 64))
            z = z.reshape(LATENT_SHAPE)
        else:
            signs = np.tile(2 * message.astype(np.float64) - 1, 32).reshape(LATENT_SHAPE)
            if method == "half_normal":
                z = _control_mask(key, nonce) * signs * np.abs(g)
            elif method == "rotated_half_normal":
                z = _apply_factors(signs * np.abs(g), _factors(key, nonce))
            else:
                sphere = signs * np.linalg.norm(g, axis=1, keepdims=True) / np.sqrt(128)
                z = _apply_factors(sphere, _factors(key, nonce))
    return np.asarray(z, dtype=np.float64), _state(method, key, nonce)


def decode(method, recovered, state):
    """Decode without ground truth; author-native and auxiliary rules named.

    `native` is author hard majority for the two baselines, raw soft sum for
    the three mechanism arms. `soft` for GS/SW is our auxiliary adaptation.
    """
    if method not in METHODS or state.get("schema") != SCHEMA or state.get("method") != method:
        raise ValueError("unknown method, state schema, or mismatched decoder")
    key, nonce = bytes.fromhex(state["key_hex"]), bytes.fromhex(state["nonce_hex"])
    _validate_key_nonce(key, nonce)
    if state != _state(method, key, nonce):
        raise ValueError("decoder state configuration does not match this adapter")
    z = np.asarray(recovered, dtype=np.float64)
    if z.shape != LATENT_SHAPE or not np.isfinite(z).all():
        raise ValueError("recovered must be finite with shape (128,128)")
    if method == "gaussian_shading":
        mask = _gs_mask(key, nonce)
        # Hard decrypt must operate on bits: flipping zero-valued analog
        # coordinates is NOT equivalent to XOR because >0 resolves ties.
        bits = np.bitwise_xor((z.reshape(4, 64, 64) > 0).astype(np.uint8), mask)
        hard = _gs_sum(bits) > 16
        analog = z.reshape(4, 64, 64) * (1 - 2 * mask.astype(np.int16))
        soft = _gs_sum(analog) > 0
        native = hard
    elif method == "spherical_watermark":
        positions, frame = _spherical_signet(key)
        analog = (frame.T @ z).ravel()
        # torch.round((sign(x)+1)/2) uses ties-to-even; x=0 -> bit 0.
        bits = analog > 0
        pad = bits[31 * 512:]
        unmixed = np.bitwise_xor(bits[:31 * 512].reshape(31, 512), pad[positions])
        hard = unmixed.sum(axis=0) > 15.5
        # Auxiliary only: use recovered hard padding signs to undo XOR, then
        # sum analog message coordinates. Not an author or likelihood rule.
        unmasked = analog[:31 * 512].reshape(31, 512) * (1 - 2 * pad[positions].astype(np.int16))
        soft = unmasked.sum(axis=0) > 0
        native = hard
    else:
        analog = z * _control_mask(key, nonce) if method == "half_normal" else _apply_factors(z, _factors(key, nonce), inverse=True)
        repeats = analog.reshape(32, 512)
        hard = (repeats > 0).sum(axis=0) > 16
        soft = repeats.sum(axis=0) > 0
        native = soft
    return {"hard": hard.astype(bool), "soft": soft.astype(bool), "native": native.astype(bool)}


def selftest():
    """Eight independent key/message/nonce cases, all methods, no GPU."""
    checked = []
    for case in range(8):
        key = hashlib.sha256(f"revision-adapter-test/key/{case}".encode()).digest()
        nonce = case.to_bytes(12, "big")
        msg = np.random.default_rng(case).integers(0, 2, 512, dtype=np.uint8)
        for method in METHODS:
            latent, state = encode(method, msg, key, nonce, 123000 + case)
            result = decode(method, latent, state)
            if not all(np.array_equal(msg, value) for value in result.values()):
                raise AssertionError((case, method, "noiseless round trip"))
            checked.append({"case": case, "method": method, "native_exact": True})
    return {"schema": SCHEMA, "cases": 8, "checks": checked}


if __name__ == "__main__":
    import json
    print(json.dumps(selftest(), indent=2))
