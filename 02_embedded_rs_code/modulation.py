"""Three matched modulations of a single 1024-codebit/16-repeat RS stream."""
import numpy as np
import codec
from deps import base_modulation as original

METHODS = ("half_normal_rs", "rotated_half_normal_rs", "esm_rs")


def decoder_state(method, key, nonce):
    if method not in METHODS:
        raise ValueError("Unknown ECC modulation")
    original._validate_key_nonce(key, nonce)
    return {"schema": "esm-same-rs512-v1", "method": method, "key_hex": key.hex(),
            "nonce_hex": nonce.hex(), "code_bits": 1024, "repetitions": 16,
            "layout": "row", "bitorder": "big", "interleaver": "identity"}


def encode(method, message, key, nonce, amplitude_seed):
    state = decoder_state(method, key, nonce)
    if type(amplitude_seed) is not int or amplitude_seed < 0:
        raise ValueError("Invalid Gaussian seed")
    code_bits = codec.encode(message)
    signs = np.tile(2*code_bits.astype(np.float64)-1, 16).reshape(128,128)
    g = np.random.default_rng(amplitude_seed).standard_normal((128,128))
    if method == "half_normal_rs":
        z = original._control_mask(key,nonce)*signs*np.abs(g)
    else:
        values = signs*np.abs(g) if method == "rotated_half_normal_rs" else signs*np.linalg.norm(g,axis=1,keepdims=True)/np.sqrt(128)
        z = original._apply_factors(values,original._factors(key,nonce))
    return z, state, code_bits


def demap(method, recovered, state):
    key,nonce = bytes.fromhex(state["key_hex"]),bytes.fromhex(state["nonce_hex"])
    if state != decoder_state(method,key,nonce):
        raise ValueError("Malformed or oracle-bearing decoder state")
    z = np.asarray(recovered)
    if z.shape != (128,128) or not np.issubdtype(z.dtype,np.floating) or not np.isfinite(z).all():
        raise ValueError("Expected a finite recovered latent")
    analog = z*original._control_mask(key,nonce) if method == "half_normal_rs" else original._apply_factors(z,original._factors(key,nonce),inverse=True)
    scores = analog.reshape(16,1024).sum(axis=0)
    coded_bits = scores > 0  # Zero ties have the same fixed bit-0 convention.
    return coded_bits, scores


def decode(method,recovered,state):
    coded_bits,scores = demap(method,recovered,state)
    prediction,details = codec.decode(coded_bits)
    return prediction, {**details,"coded_bits":coded_bits,"scores":scores}
