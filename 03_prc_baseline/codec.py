"""Pinned official PRC codec with explicit, isolated random streams.

The vendored algorithms are unchanged. GF.Random is supplied an explicit RNG;
otherwise galois uses fresh OS entropy even after numpy.random.seed().
"""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import threading
import numpy as np

HERE = Path(__file__).resolve().parent
_LOCK = threading.RLock()


@lru_cache(None)
def modules():
    loaded = []
    for name in ("prc", "pseudogaussians"):
        spec = importlib.util.spec_from_file_location("esm_official_" + name, HERE / "vendor" / "src" / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        loaded.append(module)
    return tuple(loaded)


class SeededField:
    def __init__(self, field, rng):
        self.field, self.rng = field, rng

    def __call__(self, *args, **kwargs):
        return self.field(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.field, name)

    def Random(self, shape=(), **kwargs):
        if "seed" in kwargs:
            raise ValueError("Unexpected upstream explicit seed")
        return self.field.Random(shape, seed=self.rng, **kwargs)


@contextmanager
def randomness(seed):
    if not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("Seed must be a nonnegative 63-bit integer")
    prc, _ = modules()
    with _LOCK:
        state, field = np.random.get_state(), prc.GF
        np.random.seed(seed % 2**32)
        real_field = field.field if isinstance(field, SeededField) else field
        prc.GF = SeededField(real_field, np.random.default_rng(seed))
        try:
            yield
        finally:
            prc.GF = field
            np.random.set_state(state)


def key_seed(key):
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError("Expected a study key of 32 bytes")
    return int.from_bytes(hashlib.sha256(b"ESM-PRC-key-v1/" + key).digest()[:8], "little") & (2**63-1)


def parameters(n=16384, bits=512, fpr=1e-5, t=3):
    from scipy.special import binom
    secpar = int(np.log2(binom(n, t)))
    test_bits = int(np.ceil(np.log2(1/fpr)))
    dimension = bits + secpar + test_bits
    return {"n": n, "message_length": bits, "false_positive_rate": fpr, "t": t,
            "g": secpar, "r": n-dimension-secpar, "noise_rate": 1-2**(-1/secpar),
            "test_bits": test_bits, "generator_columns": dimension,
            "max_bp_iter": int(np.log(n)/np.log(t))}


@lru_cache(maxsize=12)
def keys(key, n=16384, bits=512):
    p = parameters(n, bits)
    prc, _ = modules()
    with randomness(key_seed(key)):
        pair = prc.KeyGen(n, message_length=bits, false_positive_rate=p["false_positive_rate"], t=p["t"])
    if pair[0][0].shape != (n, p["generator_columns"]) or pair[1][1].shape != (p["r"], n):
        raise ValueError("Official PRC key dimensions differ from protocol")
    return pair


def encode(message, key, seed):
    message = np.asarray(message)
    if message.dtype != np.bool_ or message.shape != (512,):
        raise ValueError("Expected 512 Boolean payload bits")
    prc, gaussian = modules()
    encoding_key, _ = keys(key)
    with randomness(int(seed)):
        codeword = prc.Encode(encoding_key, message=message.astype(np.uint8))
        latent = gaussian.sample(codeword).numpy().reshape(128, 128)
    if not np.isfinite(latent).all():
        raise ValueError("Nonfinite PRC latent")
    return latent


def posteriors(recovered):
    import torch
    recovered = np.asarray(recovered)
    if recovered.shape != (128, 128) or not np.isfinite(recovered).all():
        raise ValueError("Expected finite 128x128 recovered latent")
    _, gaussian = modules()
    tensor = torch.from_numpy(np.array(recovered, dtype=np.float64, copy=True).reshape(-1))
    result = gaussian.recover_posteriors(tensor, variances=1.5)
    return torch.as_tensor(result, dtype=torch.float64, device="cpu")


def decode(recovered, key):
    prc, _ = modules()
    _, decoding_key = keys(key)
    result = prc.Decode(decoding_key, posteriors(recovered))
    if result is None:
        return None
    result = np.asarray(result)
    if result.shape != (512,) or not np.isin(result, [0, 1]).all():
        raise ValueError("Official Decode returned a malformed payload")
    return result.astype(bool)


def metrics(prediction, message, safety_erasure=False):
    """No output is an erasure, never an invented 512-bit prediction."""
    message = np.asarray(message)
    if message.shape != (512,) or message.dtype != np.bool_:
        raise ValueError("Malformed message")
    if safety_erasure and prediction is not None:
        raise ValueError("An erased image cannot have a prediction")
    if prediction is None:
        return {"status": "safety_erasure" if safety_erasure else "decoder_erasure",
                "bit_accuracy": None, "correct_bits": None, "exact": False,
                "delivered_bit_accuracy": 0.0, "decoder_returned": False}
    prediction = np.asarray(prediction)
    if prediction.shape != (512,) or prediction.dtype != np.bool_:
        raise ValueError("Malformed decoder output")
    correct = int(np.sum(prediction == message))
    return {"status": "decoded", "bit_accuracy": correct/512, "correct_bits": correct,
            "exact": correct == 512, "delivered_bit_accuracy": correct/512,
            "decoder_returned": True}
