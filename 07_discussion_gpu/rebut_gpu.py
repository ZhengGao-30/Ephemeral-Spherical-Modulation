"""ESM rebuttal GPU runner, protocol esm-rebuttal-20261108-v1.

Reuses byte-identical copies of the main study's runtime (base_runtime.py = run_revision.py
of bundle 4963f099f243b838) and modulation.py. Descriptors (key, nonce, payload, amplitude
and generation seeds) are regenerated with the main protocol so every cell pairs with the
saved main run. Never writes outside a fresh output directory.

Tasks
  gen       : encode -> generate -> channels -> DDIM inversion -> decode (e.g. spherical_watermark_perblock)
  reinvert  : load saved main-run original.png -> new channel -> inversion -> decode with saved decoder state
"""
import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

import base_runtime as base
import modulation as mod

HERE = Path(__file__).resolve().parent
PROTOCOL_VERSION = "esm-rebuttal-20261108-v1"
MAIN = Path("/path/to/scratch/esm-iclr2027-revision-20260917")
MAIN_RUNS = MAIN / "runs/4963f099f243b838"
PARENT = base.read_json(HERE / "parent_protocol.json")
MAIN_METHODS = ("esm", "half_normal", "gaussian_shading", "spherical_watermark")

# ---------------------------------------------------------------- SW with per-block frames
SWPB_DOMAIN = b"spherical/perblock-frame"


def _factors_domain(key, nonce, domain, blocks=128, width=128):
    """Identical to modulation._factors except for the ChaCha domain label."""
    g = mod._normals(key, nonce, domain, (blocks, width * (width + 1) // 2))
    result, offset = [], 0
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


def swpb_state(key, nonce):
    return {"schema": "esm-rebuttal-swpb-v1", "method": "spherical_watermark_perblock", "key_hex": key.hex(),
            "nonce_hex": nonce.hex(), "payload_bits": 512,
            "config": {"N": 31, "lm": 512, "lr": 512, "t": 1, "K_len": 128, "layout": "column",
                       "frame_reuse": "per-image-per-block", "frame_domain": SWPB_DOMAIN.decode()}}


def swpb_encode(message, key, nonce, amplitude_seed):
    """SW adapter encoding with ONLY the frame changed: column block b uses its own frame O_b(key, nonce, b)."""
    message = np.asarray(message).astype(np.uint8)
    positions, _ = mod._spherical_signet(key)          # same key-fixed sparse mixing positions as SW
    rng = np.random.default_rng(amplitude_seed)
    pad = rng.integers(0, 2, 512, dtype=np.uint8)       # same padding draw as SW
    mixed = np.bitwise_xor(message[None, :], pad[positions])
    signs = (2 * np.concatenate((mixed.ravel(), pad)).astype(np.float64) - 1).reshape(128, 128)
    # SW: sphere = K @ signs (column j -> K s_j). Here column j -> O_j s_j.
    sphere = mod._apply_factors(signs.T, _factors_domain(key, nonce, SWPB_DOMAIN)).T
    radii = np.sqrt(rng.chisquare(128, size=128))       # same radii draw as SW
    return sphere * radii[None, :] / np.sqrt(128), swpb_state(key, nonce)


def swpb_decode(recovered, state):
    key, nonce = bytes.fromhex(state["key_hex"]), bytes.fromhex(state["nonce_hex"])
    if state != swpb_state(key, nonce):
        raise ValueError("bad swpb state")
    z = np.asarray(recovered, dtype=np.float64)
    positions, _ = mod._spherical_signet(key)
    analog = mod._apply_factors(z.T, _factors_domain(key, nonce, SWPB_DOMAIN), inverse=True).T.ravel()
    # Below: verbatim SW adapter decoder (modulation.decode, spherical_watermark branch).
    bits = analog > 0
    pad = bits[31 * 512:]
    unmixed = np.bitwise_xor(bits[:31 * 512].reshape(31, 512), pad[positions])
    hard = unmixed.sum(axis=0) > 15.5
    unmasked = analog[:31 * 512].reshape(31, 512) * (1 - 2 * pad[positions].astype(np.int16))
    soft = unmasked.sum(axis=0) > 0
    return {"hard": hard.astype(bool), "soft": soft.astype(bool), "native": hard.astype(bool)}


def encode(method, message, key, nonce, amplitude_seed):
    if method == "spherical_watermark_perblock":
        return swpb_encode(message, key, nonce, amplitude_seed)
    return mod.encode(method, message, key, nonce, amplitude_seed)


def decode(method, recovered, state):
    if method == "spherical_watermark_perblock":
        return swpb_decode(recovered, state)
    return mod.decode(method, recovered, state)


def selftest():
    out = []
    for case in range(4):
        key = hashlib.sha256(f"rebuttal-selftest/{case}".encode()).digest()
        nonce = case.to_bytes(12, "big")
        msg = np.random.default_rng(case).integers(0, 2, 512).astype(bool)
        z, st = swpb_encode(msg, key, nonce, 777 + case)
        zs, _ = mod.encode("spherical_watermark", msg, key, nonce, 777 + case)
        assert np.allclose(np.linalg.norm(z, axis=0), np.linalg.norm(zs, axis=0)), "column norms differ from SW"
        d = swpb_decode(z, st)
        assert all(np.array_equal(d[k], msg) for k in d), "roundtrip"
        out.append(case)
    return out


# ---------------------------------------------------------------- channels
def _seed(*parts):
    return int.from_bytes(hashlib.sha256("/".join(map(str, parts)).encode()).digest()[:8], "little")


def _jpeg(image, q):
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=q, subsampling=2)
    buf.seek(0)
    with Image.open(buf) as im:
        return im.convert("RGB")


def _crop_pad(image, box):
    crop = image.crop(tuple(box))
    gray = int(round(float(np.asarray(crop.convert("L"), dtype=np.float64).mean())))
    canvas = Image.new("RGB", image.size, (gray, gray, gray))
    canvas.paste(crop, (box[0], box[1]))
    return canvas


def transform(image, channel, noise_seed):
    image = image.convert("RGB")
    if channel in base.CHANNEL_SPEC:
        return base.transform(image, channel)
    if channel.startswith("gnoise"):
        sigma = {"gnoise002": 0.02, "gnoise005": 0.05}[channel]
        a = np.asarray(image, dtype=np.float64) / 255.0
        a = a + np.random.default_rng(noise_seed).normal(0.0, sigma, a.shape)
        return Image.fromarray(np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8))
    if channel in ("blur1", "blur2"):
        return image.filter(ImageFilter.GaussianBlur(radius=int(channel[-1])))
    if channel in ("bright13", "bright07"):
        return ImageEnhance.Brightness(image).enhance({"bright13": 1.3, "bright07": 0.7}[channel])
    if channel == "contrast13":
        return ImageEnhance.Contrast(image).enhance(1.3)
    if channel in ("median3", "median5"):
        return image.filter(ImageFilter.MedianFilter(size=int(channel[-1])))
    if channel in ("jpeg70", "jpeg10"):
        return _jpeg(image, int(channel[4:]))
    if channel in ("rot2", "rot5"):
        return image.rotate(float(channel[3:]), resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(0, 0, 0))
    if channel == "croppad410":
        return _crop_pad(image, (51, 51, 461, 461))
    if channel == "croppad416grid":
        return _crop_pad(image, (48, 48, 464, 464))
    raise ValueError(channel)


def block_angles(x, y):
    """Angles (radians) between transmitted and recovered row blocks and column blocks."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    def ang(a, b, axis):
        c = (a * b).sum(axis) / (np.linalg.norm(a, axis=axis) * np.linalg.norm(b, axis=axis))
        return np.arccos(np.clip(c, -1, 1))
    return ang(x, y, 1), ang(x, y, 0)


# ---------------------------------------------------------------- helpers
def parse_cases(spec):
    cases = []
    for item in spec.split(";"):
        k, p = item.split(",")
        cases.append((int(k), int(p)))
    return cases


def main_shard(model, k, p):
    index = k * 16 + p
    return MAIN_RUNS / f"{model}-test-{(index // 8) * 8}-8-a1"


def metrics(pred, message, flag):
    out = {}
    for kind in ("native", "hard", "soft"):
        if flag:
            out[f"{kind}_bit_accuracy"] = 0.0
            out[f"{kind}_exact"] = False
        else:
            c = np.asarray(pred[kind]) == message
            out[f"{kind}_bit_accuracy"] = float(c.mean())
            out[f"{kind}_exact"] = bool(c.all())
    return out


class Writer:
    def __init__(self, output, identity):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        base.write_json(self.output / "manifest.json", identity)
        self.handle = (self.output / "records.jsonl").open("a", encoding="utf-8")
        self.n = 0

    def add(self, row):
        self.handle.write(json.dumps(row, sort_keys=True) + "\n")
        self.handle.flush()
        self.n += 1
        print(json.dumps({"done": self.n, "cell": row["cell_id"], "native_exact": row.get("native_exact")}), flush=True)

    def close(self, expected):
        self.handle.close()
        base.write_json(self.output / "complete.json", {"status": "complete", "rows": self.n, "expected": expected})


def make_backend(model):
    base.verify_model(MAIN / "models" / model, PARENT["models"][model])
    return base.DiffusionBackend(MAIN / "models" / model, MAIN / "models/sd15", PARENT["models"][model],
                                 PARENT["models"]["sd15"])


def identity(args, extra):
    return {"protocol_version": PROTOCOL_VERSION, "args": vars(args) | {"output": str(args.output)},
            "source_sha256": {n: base.sha256_file(HERE / n) for n in ("rebut_gpu.py", "base_runtime.py", "modulation.py", "parent_protocol.json")},
            "packages": base.package_versions(), **extra}


# ---------------------------------------------------------------- tasks
def task_gen(args):
    cases = parse_cases(args.cases)
    channels = args.channels.split(",")
    methods = args.methods.split(",")
    writer = Writer(args.output, identity(args, {"task": "gen", "selftest": selftest()}))
    backend = make_backend(args.model)
    for k, p in cases:
        desc, key, nonce, message = base.case_inputs(PARENT, args.model, "test", k, p)
        shard = main_shard(args.model, k, p)
        for method in methods:
            # pairing check against the saved main run (any saved method shares key/nonce/payload)
            ref = shard / "cases" / desc["case_id"] / "spherical_watermark" / "source"
            st_ref = base.read_json(ref / "decoder-state.json")
            with np.load(ref / "source.npz") as d:
                if not np.array_equal(d["message"], message) or st_ref["nonce_hex"] != nonce.hex():
                    raise ValueError("descriptor does not pair with main run")
            stem = writer.output / "cases" / desc["case_id"] / method
            stem.mkdir(parents=True)
            t = time.perf_counter()
            latent, state = encode(method, message.copy(), key, nonce, desc["amplitude_seed"])
            enc_s = time.perf_counter() - t
            assert all(np.array_equal(v, message) for v in decode(method, latent, state).values())
            np.savez_compressed(stem / "source.npz", original=latent, message=message)
            base.write_json(stem / "decoder-state.json", state)
            image, flag, gen_s = backend.generate(latent, desc["prompt"], desc["generation_seed"])
            image = image.convert("RGB")
            image.save(stem / "original.png")
            with Image.open(stem / "original.png") as im:
                original = im.convert("RGB")
            for ch in channels:
                cell = stem / "channels" / ch
                cell.mkdir(parents=True)
                changed = transform(original, ch, _seed("rebuttal-noise", args.model, desc["case_id"], ch))
                changed.save(cell / "channel.png")
                row = {"cell_id": f"{args.model}/{desc['case_id']}/{method}/{ch}", "task": "gen", "model": args.model,
                       "case_id": desc["case_id"], "key_index": k, "prompt_index": p, "method": method, "channel": ch,
                       "safety_flag": bool(flag), "encode_seconds": enc_s, "generation_seconds": gen_s}
                if not flag:
                    y, inv_s = backend.invert(changed)
                    np.savez_compressed(cell / "recovered.npz", recovered=y)
                    pred = decode(method, y, state)
                    row.update(inversion_seconds=inv_s, inversion_rmse=float(np.sqrt(np.mean((latent - y) ** 2))))
                else:
                    pred = None
                row.update(metrics(pred, message, bool(flag)))
                writer.add(row)
    writer.close(len(cases) * len(methods) * len(channels))


def task_reinvert(args):
    cases = parse_cases(args.cases)
    channels = args.channels.split(",")
    methods = args.methods.split(",")
    writer = Writer(args.output, identity(args, {"task": "reinvert", "main_runs": str(MAIN_RUNS)}))
    backend = make_backend(args.model)
    for k, p in cases:
        desc, key, nonce, message = base.case_inputs(PARENT, args.model, "test", k, p)
        shard = main_shard(args.model, k, p)
        for method in methods:
            src = shard / "cases" / desc["case_id"] / method
            state = base.read_json(src / "source/decoder-state.json")
            with np.load(src / "source/source.npz") as d:
                x, saved_message = d["original"], d["message"]
            if not np.array_equal(saved_message, message) or state["nonce_hex"] != nonce.hex():
                raise ValueError("descriptor mismatch with saved main run")
            flag = base.read_json(src / "generation/metadata.json")["safety_flag"]
            with Image.open(src / "generation/original.png") as im:
                original = im.convert("RGB")
            stem = writer.output / "cases" / desc["case_id"] / method
            for ch in channels:
                cell = stem / "channels" / ch
                cell.mkdir(parents=True)
                changed = transform(original, ch, _seed("rebuttal-noise", args.model, desc["case_id"], ch))
                changed.save(cell / "channel.png")
                row = {"cell_id": f"{args.model}/{desc['case_id']}/{method}/{ch}", "task": "reinvert", "model": args.model,
                       "case_id": desc["case_id"], "key_index": k, "prompt_index": p, "method": method, "channel": ch,
                       "safety_flag": bool(flag), "source": str(src)}
                if not flag:
                    y, inv_s = backend.invert(changed)
                    np.savez_compressed(cell / "recovered.npz", recovered=y)
                    pred = decode(method, y, state)
                    if args.angles:
                        rows_a, cols_a = block_angles(x, y)
                        np.savez_compressed(cell / "angles.npz", row_block_angle=rows_a, column_block_angle=cols_a)
                        row.update(mean_row_block_angle=float(rows_a.mean()), mean_column_block_angle=float(cols_a.mean()))
                    row.update(inversion_seconds=inv_s, inversion_rmse=float(np.sqrt(np.mean((x - y) ** 2))))
                else:
                    pred = None
                row.update(metrics(pred, message, bool(flag)))
                writer.add(row)
    writer.close(len(cases) * len(methods) * len(channels))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=("gen", "reinvert", "selftest"))
    ap.add_argument("--model", choices=("sd15", "sd21"))
    ap.add_argument("--methods")
    ap.add_argument("--cases", help="'k,p;k,p;...' test-split indices")
    ap.add_argument("--channels")
    ap.add_argument("--angles", action="store_true")
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    if a.task == "selftest":
        print(json.dumps({"swpb_selftest_cases": selftest(), "modulation_selftest": len(mod.selftest()["checks"])}))
    elif a.task == "gen":
        task_gen(a)
    else:
        task_reinvert(a)
