"""Fixed shortened RS(128,64), with no oracle rejection or free checksum."""
from functools import lru_cache
import numpy as np
from vendor import reedsolo

PARAMETERS = dict(nsym=64, nsize=255, fcr=0, prim=0x11d, generator=2, c_exp=8)


@lru_cache(maxsize=1)
def rs():
    return reedsolo.RSCodec(**PARAMETERS)


def bits(value, length):
    a = np.asarray(value)
    if a.shape != (length,) or a.dtype.kind not in "bui" or not np.isin(a, (0, 1)).all():
        raise ValueError(f"Expected {length} binary bits")
    return a.astype(np.uint8)


def pack(value, length):
    return np.packbits(bits(value, length), bitorder="big").tobytes()


def unpack(value, length):
    if not isinstance(value, (bytes, bytearray)) or len(value)*8 != length:
        raise ValueError("Wrong byte-stream size")
    return np.unpackbits(np.frombuffer(value, dtype=np.uint8), bitorder="big").astype(bool)


def encode(message):
    payload = pack(message, 512)
    codeword = bytes(rs().encode(payload))
    if len(payload) != 64 or len(codeword) != 128 or codeword[:64] != payload:
        raise ValueError("Unexpected shortened systematic code length")
    return unpack(codeword, 1024)


def decode(coded_bits):
    received = pack(coded_bits, 1024)
    try:
        payload, corrected, positions = rs().decode(received)
    except reedsolo.ReedSolomonError:
        return None, {"status": "rs_failure", "corrected_symbols": None}
    if len(payload) != 64 or len(corrected) != 128:
        raise ValueError("RS implementation returned an invalid code length")
    if any(not 0 <= int(i) < 128 for i in positions):
        raise ValueError("RS implementation returned invalid correction positions")
    # Correct payload truth is intentionally unavailable here. Beyond the
    # correction radius a valid but wrong output remains a returned message.
    return unpack(bytes(payload), 512), {"status": "returned", "corrected_symbols": len(positions)}


def metrics(prediction, truth, safety_flag=False):
    truth = bits(truth, 512).astype(bool)
    if type(safety_flag) is not bool:
        raise ValueError("Expected an explicit safety decision")
    if safety_flag and prediction is not None:
        raise ValueError("Safety-erased image cannot return a decoded message")
    returned = prediction is not None
    correct = 0 if not returned else int(np.sum(bits(prediction, 512).astype(bool) == truth))
    return {"decoder_returned": returned, "decoder_erasure": not returned and not safety_flag,
            "safety_erasure": safety_flag, "correct_bits": correct,
            "delivered_bit_accuracy": correct / 512, "delivered_exact": returned and correct == 512,
            "conditional_bit_accuracy": correct / 512 if returned else None}
