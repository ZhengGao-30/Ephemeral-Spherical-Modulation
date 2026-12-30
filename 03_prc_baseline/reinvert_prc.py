"""Rebuttal 2026-11-08 (G2 add-on): re-invert saved PRC SD2.1 common-arm images under the G2 distortions and
decode with the official PRC decoder (codec.decode). Same transforms as rebut_gpu.transform (same noise seeds)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import base_runtime as base
import codec

sys.path.insert(1, str(Path(__file__).resolve().parent.parent))
import rebut_gpu  # noqa: E402  (transform + seeds only)

HERE = Path(__file__).resolve().parent
MAIN = Path("/path/to/scratch/esm-iclr2027-revision-20260917")
PRC_RUNS = Path("/path/to/scratch/esm-iclr2027-reviewer-response-prc-20260920/runs/f8cce022a3541fa0")


def main(args):
    parent = base.read_json(HERE / "parent_protocol.json")
    cases = [tuple(map(int, c.split(","))) for c in args.cases.split(";")]
    channels = args.channels.split(",")
    pin = parent["models"]["sd21"]
    base.verify_model(MAIN / "models/sd21", pin)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    base.write_json(out / "manifest.json", {"protocol_version": "esm-rebuttal-20261108-prc-reinvert-v1",
                                            "cases": cases, "channels": channels, "source": str(PRC_RUNS)})
    backend = base.DiffusionBackend(MAIN / "models/sd21", MAIN / "models/sd15", pin, parent["models"]["sd15"])
    for k, q in cases:
        desc, key, nonce, message = base.case_inputs(parent, "sd21", "test", k, q)
        src = PRC_RUNS / f"common-formal-{((k * 16 + q) // 4) * 4}-primary" / "cases" / desc["case_id"] / "prc"
        state = base.read_json(src / "decoder-state.json")
        with np.load(src / "source.npz") as d:
            if not np.array_equal(d["message"], message):
                raise ValueError("descriptor mismatch")
        flag = base.read_json(src / "generation.json")["safety_flag"]
        with Image.open(src / "original.png") as im:
            original = im.convert("RGB")
        for ch in channels:
            cell = out / "cases" / desc["case_id"] / "prc" / "channels" / ch
            cell.mkdir(parents=True)
            changed = rebut_gpu.transform(original, ch, rebut_gpu._seed("rebuttal-noise", "sd21", desc["case_id"], ch))
            pred = None
            if not flag:
                y, _ = backend.invert(changed)
                np.savez_compressed(cell / "recovered.npz", recovered=y)
                pred = codec.decode(y, bytes.fromhex(state["key_hex"]))
            row = {"model": "sd21", "case_id": desc["case_id"], "key_index": k, "prompt_index": q, "method": "prc",
                   "channel": ch, "safety_flag": bool(flag), "source": str(src), **codec.metrics(pred, message, bool(flag))}
            with (out / "records.jsonl").open("a") as h:
                h.write(json.dumps(row, sort_keys=True) + "\n")
            print(json.dumps({"case": desc["case_id"], "channel": ch, "exact": row["exact"]}), flush=True)
    base.write_json(out / "complete.json", {"status": "complete"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--channels", required=True)
    ap.add_argument("--output", required=True)
    main(ap.parse_args())
