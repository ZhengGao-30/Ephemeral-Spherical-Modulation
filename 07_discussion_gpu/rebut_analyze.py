"""Paired crossed-bootstrap analysis for the 2026-11-08 rebuttal runs (CPU, read-only on inputs).

Every cell reports x/n delivered exact recovery and mean delivered bit accuracy (safety-flagged images
count as 0, decoder erasures count as 0). Paired differences are per request (same key/prompt
descriptor), CI = 2.5/97.5% quantiles of 5000 crossed bootstrap draws resampling keys and prompts
independently (same scheme as the PRC/ECC bundles' analyze.py).
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path("/path/to/scratch/esm-rebuttal-20261108")
MAIN = Path("/path/to/scratch/esm-iclr2027-revision-20260917/runs/4963f099f243b838")
PRC = Path("/path/to/scratch/esm-iclr2027-reviewer-response-prc-20260920/runs/f8cce022a3541fa0")
ECC15 = Path("/path/to/scratch/esm-iclr2027-ecc-20260921/runs/6588b60660ce7b55")
SEED, DRAWS = 2026110801, 5000


def load(pattern):
    rows = []
    for f in sorted(glob.glob(str(pattern))):
        with open(f) as h:
            rows += [json.loads(line) for line in h if line.strip()]
    return rows


def ex(r, kind="native"):
    for k in (f"delivered_{kind}_exact", f"{kind}_exact", "delivered_exact", "exact"):
        if k in r:
            return float(bool(r[k]))
    raise KeyError(r.keys())


def ba(r, kind="native"):
    for k in (f"delivered_{kind}_bit_accuracy", f"{kind}_bit_accuracy", "delivered_bit_accuracy"):
        if k in r and r[k] is not None:
            return float(r[k])
    raise KeyError(r.keys())


def crossed(matrix):
    rng = np.random.default_rng(SEED)
    nk, npr = matrix.shape
    ik = rng.integers(0, nk, (DRAWS, nk))
    ip = rng.integers(0, npr, (DRAWS, npr))
    s = matrix[ik[:, :, None], ip[:, None, :]].mean(axis=(1, 2))
    return [float(x) for x in np.quantile(s, [.025, .975])]


def matrix(rows, f):
    keys = sorted({r["key_index"] for r in rows})
    prompts = sorted({r["prompt_index"] for r in rows})
    idx = {(r["key_index"], r["prompt_index"]): r for r in rows}
    if len(idx) != len(rows) or len(idx) != len(keys) * len(prompts):
        raise ValueError(f"not a full crossed grid: {len(rows)} rows, {len(keys)}x{len(prompts)}")
    return np.array([[f(idx[k, p]) for p in prompts] for k in keys], dtype=float), keys, prompts


def cell(rows, kind="native"):
    e, _, _ = matrix(rows, lambda r: ex(r, kind))
    b, _, _ = matrix(rows, lambda r: ba(r, kind))
    return {"n": int(e.size), "exact": int(e.sum()), "exact_ci": crossed(e), "ba": float(b.mean()),
            "ba_ci": crossed(b), "safety": int(sum(r.get("safety_flag", False) for r in rows))}


def paired(a_rows, b_rows, ka="native", kb="native"):
    """a minus b over common descriptors."""
    a = {(r["key_index"], r["prompt_index"]): r for r in a_rows}
    b = {(r["key_index"], r["prompt_index"]): r for r in b_rows}
    common = sorted(set(a) & set(b))
    sub_a = [a[c] for c in common]
    sub_b = {c: b[c] for c in common}
    de, _, _ = matrix(sub_a, lambda r: ex(r, ka) - ex(sub_b[r["key_index"], r["prompt_index"]], kb))
    db, _, _ = matrix(sub_a, lambda r: ba(r, ka) - ba(sub_b[r["key_index"], r["prompt_index"]], kb))
    return {"n_pairs": len(common), "d_exact": float(de.mean()), "d_exact_ci": crossed(de),
            "d_ba": float(db.mean()), "d_ba_ci": crossed(db)}


def index(rows):
    out = defaultdict(list)
    for r in rows:
        out[r.get("model", "sd21"), r["method"], r["channel"]].append(r)
    return out


def main_rows():
    rows = [r for r in load(MAIN / "*-test-*-8-a1/records.jsonl") if r["split"] == "test"]
    return index(rows)


def restrict(rows, ref):
    keep = {(r["key_index"], r["prompt_index"]) for r in ref}
    return [r for r in rows if (r["key_index"], r["prompt_index"]) in keep]


def fmt_cell(c):
    return (f"{c['exact']}/{c['n']} [{100*c['exact_ci'][0]:.1f}, {100*c['exact_ci'][1]:.1f}]% | "
            f"{100*c['ba']:.2f} [{100*c['ba_ci'][0]:.2f}, {100*c['ba_ci'][1]:.2f}]")


def fmt_d(d):
    return (f"{100*d['d_exact']:+.1f} [{100*d['d_exact_ci'][0]:+.1f}, {100*d['d_exact_ci'][1]:+.1f}] | "
            f"{100*d['d_ba']:+.2f} [{100*d['d_ba_ci'][0]:+.2f}, {100*d['d_ba_ci'][1]:+.2f}] (n={d['n_pairs']})")


def report(name):
    M = main_rows()
    out = {}
    if name == "g1":
        G = index(load(R / "runs/g1_swpb/*/*/records.jsonl"))
        lines = ["| model | channel | SW-perblock (new) | SW adapter (saved) | ESM (saved) | SWpb − SW | ESM − SWpb |", "|" + "---|" * 7]
        for (m, meth, ch), rows in sorted(G.items()):
            sw, esm = restrict(M[m, "spherical_watermark", ch], rows), restrict(M[m, "esm", ch], rows)
            c, cs, ce = cell(rows), cell(sw), cell(esm)
            d1, d2 = paired(rows, sw), paired(esm, rows)
            out[f"{m}/{ch}"] = {"swpb": c, "sw": cs, "esm": ce, "swpb_minus_sw": d1, "esm_minus_swpb": d2,
                                "swpb_soft": cell(rows, "soft"), "sw_soft": cell(sw, "soft")}
            lines.append(f"| {m} | {ch} | {fmt_cell(c)} | {fmt_cell(cs)} | {fmt_cell(ce)} | {fmt_d(d1)} | {fmt_d(d2)} |")
        lines += ["", "Auxiliary soft decoder (hard-padding unmix + coordinate sum):", "| model | channel | SWpb soft | SW soft | SWpb−SW soft |", "|---|---|---|---|---|"]
        for (m, meth, ch), rows in sorted(G.items()):
            sw = restrict(M[m, "spherical_watermark", ch], rows)
            lines.append(f"| {m} | {ch} | {fmt_cell(cell(rows,'soft'))} | {fmt_cell(cell(sw,'soft'))} | {fmt_d(paired(rows, sw, 'soft', 'soft'))} |")
    elif name in ("g2", "g3"):
        G = index(load(R / ("runs/g2_distortions/*/*/records.jsonl" if name == "g2" else "runs/g3_croppad/*/*/records.jsonl")))
        lines = ["| model | channel | method | native exact x/n [CI] / BA% [CI] | soft exact / BA | ESM − method (native) |", "|" + "---|" * 6]
        for (m, meth, ch), rows in sorted(G.items(), key=lambda t: (t[0][0], t[0][2], ["esm", "half_normal", "gaussian_shading", "spherical_watermark"].index(t[0][1]))):
            c, cs = cell(rows), cell(rows, "soft")
            d = paired(G[m, "esm", ch], rows) if meth != "esm" else None
            out[f"{m}/{ch}/{meth}"] = {"native": c, "soft": cs, "esm_minus": d}
            lines.append(f"| {m} | {ch} | {meth} | {fmt_cell(c)} | {cs['exact']}/{cs['n']} / {100*cs['ba']:.2f} | {fmt_d(d) if d else '—'} |")
        if name == "g3":
            lines += ["", "Reference: saved main-run crop410 (crop + LANCZOS resize to 512) on the same requests:"]
            for (m, meth, ch), rows in sorted(G.items()):
                if ch == "croppad410":
                    lines.append(f"- {m} {meth} crop410: {fmt_cell(cell(restrict(M[m, meth, 'crop410'], rows)))}")
            ang = defaultdict(list)
            for (m, meth, ch), rows in G.items():
                for r in rows:
                    if "mean_row_block_angle" in r:
                        ang[m, meth, ch].append((r["mean_row_block_angle"], r["mean_column_block_angle"]))
            lines += ["", "Mean block angle between transmitted X and recovered Y (degrees; row blocks / column blocks):"]
            for k in sorted(ang):
                a = np.degrees(np.array(ang[k]))
                lines.append(f"- {k[0]} {k[1]} {k[2]}: row {a[:,0].mean():.1f}, column {a[:,1].mean():.1f} (n={len(a)})")
    elif name == "g4":
        G = index(load(R / "runs/g4_ecc_sd21/*/records.jsonl"))
        lines = ["| channel | method | exact x/n [CI] / BA% [CI] | decoder erasures | ESM+RS − method |", "|---|---|---|---|---|"]
        for (m, meth, ch), rows in sorted(G.items(), key=lambda t: (t[0][2], t[0][1])):
            c = cell(rows)
            d = paired(G[m, "esm_rs", ch], rows) if meth != "esm_rs" else None
            er = sum(r["decoder_erasure"] for r in rows)
            out[f"{m}/{ch}/{meth}"] = {"cell": c, "esm_minus": d, "decoder_erasures": er}
            lines.append(f"| {ch} | {meth} | {fmt_cell(c)} | {er} | {fmt_d(d) if d else '—'} |")
        s = json.load(open("/path/to/scratch/esm-iclr2027-ecc-20260921/analysis/6588b60660ce7b55/primary/summary.json"))
        lines += ["", "SD1.5 (existing analysis summary.json, n=128, paired crossed bootstrap from the original analyze.py):"]
        for c in s["contrasts"]:
            e, b = c["delivered_exact"], c["delivered_bit_accuracy"]
            lines.append(f"- {c['first']} − {c['second']} {c['channel']}: exact {100*e['mean']:+.1f} [{100*e['ci95'][0]:+.1f}, {100*e['ci95'][1]:+.1f}], BA {100*b['mean']:+.2f} [{100*b['ci95'][0]:+.2f}, {100*b['ci95'][1]:+.2f}]")
    elif name == "g5a":
        common = index([r for r in load(PRC / "common-formal-*-primary/records.jsonl")])
        native = load(PRC / "native-formal-*-primary/records.jsonl")
        lines = ["Common arm, SD2.1 (PRC new images vs ESM saved main run on the same 128 descriptors):",
                 "| channel | PRC exact / BA | ESM exact / BA | ESM − PRC |", "|---|---|---|---|"]
        for (m, meth, ch), rows in sorted(common.items()):
            esm = restrict(M["sd21", "esm", ch], rows)
            d = paired(esm, rows)
            out[f"common/{ch}"] = {"prc": cell(rows), "esm": cell(esm), "esm_minus_prc": d,
                                   "prc_decoder_erasures": sum(r["status"] == "decoder_erasure" for r in rows)}
            lines.append(f"| {ch} | {fmt_cell(cell(rows))} (erasures {out[f'common/{ch}']['prc_decoder_erasures']}) | {fmt_cell(cell(esm))} | {fmt_d(d)} |")
        nat = index(native)
        lines += ["", "Native-settings arm, SD2.1 (32 pairs, PRC-native pipeline for both):", "| channel | PRC | ESM | ESM − PRC |", "|---|---|---|---|"]
        for ch in ("clean", "jpeg50", "jpeg30", "resize256", "crop410"):
            p, e = nat["sd21", "prc", ch], nat["sd21", "esm", ch]
            d = paired(e, p)
            out[f"native/{ch}"] = {"prc": cell(p), "esm": cell(e), "esm_minus_prc": d}
            lines.append(f"| {ch} | {fmt_cell(cell(p))} | {fmt_cell(cell(e))} | {fmt_d(d)} |")
    elif name == "g5b":
        G = index([dict(r, model="sd15") for r in load(R / "runs/g5_prc_sd15/*/records.jsonl")])
        lines = ["| channel | PRC (new, SD1.5) | ESM (saved) | ESM − PRC |", "|---|---|---|---|"]
        for (m, meth, ch), rows in sorted(G.items()):
            esm = restrict(M["sd15", "esm", ch], rows)
            d = paired(esm, rows)
            er = sum(r["status"] == "decoder_erasure" for r in rows)
            out[ch] = {"prc": cell(rows), "esm": cell(esm), "esm_minus_prc": d, "prc_decoder_erasures": er}
            lines.append(f"| {ch} | {fmt_cell(cell(rows))} (erasures {er}) | {fmt_cell(cell(esm))} | {fmt_d(d)} |")
    else:
        raise ValueError(name)
    return out, "\n".join(lines)


if __name__ == "__main__":
    name = sys.argv[1]
    out, text = report(name)
    dest = R / "analysis"
    dest.mkdir(exist_ok=True)
    (dest / f"{name}.json").write_text(json.dumps(out, indent=1))
    (dest / f"{name}.md").write_text(text + "\n")
    print(text)
