import json
from pathlib import Path
A = Path("/path/to/scratch/esm-rebuttal-20261108/analysis")
L = lambda n: json.load(open(A / f"{n}.json"))


def c(x):  # cell
    return f"{x['exact']}/{x['n']} ({100*x['ba']:.2f})"


def d(x):  # paired delta exact [CI]; BA delta
    return (f"{100*x['d_exact']:+.1f} [{100*x['d_exact_ci'][0]:+.1f}, {100*x['d_exact_ci'][1]:+.1f}]; "
            f"BA {100*x['d_ba']:+.2f} [{100*x['d_ba_ci'][0]:+.2f}, {100*x['d_ba_ci'][1]:+.2f}]")


out = []
g1 = L("g1")
out.append("### G1 table\n\n| backbone | channel | SW per-block (new) | SW adapter (saved) | ESM (saved) | SWpb − SW (native) | ESM − SWpb | SWpb soft | SW soft |\n|---|---|---|---|---|---|---|---|---|")
for k, v in g1.items():
    m, ch = k.split("/")
    out.append(f"| {m} | {ch} | {c(v['swpb'])} | {c(v['sw'])} | {c(v['esm'])} | {d(v['swpb_minus_sw'])} | {d(v['esm_minus_swpb'])} | {c(v['swpb_soft'])} | {c(v['sw_soft'])} |")

g2 = L("g2")
order = ["jpeg70", "jpeg10", "gnoise002", "gnoise005", "blur1", "blur2", "median3", "median5", "bright13", "bright07", "contrast13", "rot2", "rot5"]
for m in ("sd15", "sd21"):
    out.append(f"\n### G2 table, {m} (n=32 per cell)\n\n| channel | ESM | HN | GS adapter | SW adapter | ESM − HN | ESM − GS | ESM − SW |\n|---|---|---|---|---|---|---|---|")
    for ch in order:
        g = lambda meth: g2[f"{m}/{ch}/{meth}"]
        out.append(f"| {ch} | {c(g('esm')['native'])} | {c(g('half_normal')['native'])} | {c(g('gaussian_shading')['native'])} | {c(g('spherical_watermark')['native'])} | "
                   f"{d(g('half_normal')['esm_minus'])} | {d(g('gaussian_shading')['esm_minus'])} | {d(g('spherical_watermark')['esm_minus'])} |")
    out.append(f"\nAuxiliary soft decoder for GS/SW ({m}; ESM/HN native = soft): " + "; ".join(
        f"{ch}: GS {c(g2[f'{m}/{ch}/gaussian_shading']['soft'])}, SW {c(g2[f'{m}/{ch}/spherical_watermark']['soft'])}" for ch in order))
p = L("g2_prc")
out.append("\n### G2 PRC table (SD2.1, n=32)\n\n| channel | PRC (official decoder) | PRC decoder erasures | ESM | ESM − PRC |\n|---|---|---|---|---|")
for ch in order:
    v = p[ch]
    out.append(f"| {ch} | {c(v['prc'])} | {v['prc_erasures']} | {c(v['esm'])} | {d(v['esm_minus_prc'])} |")

g3 = L("g3")
out.append("\n### G3 table (n=128 per cell)\n\n| backbone | channel | ESM | HN | GS adapter | SW adapter | ESM − HN | ESM − GS | ESM − SW | GS soft | SW soft |\n|---|---|---|---|---|---|---|---|---|---|---|")
for m in ("sd15", "sd21"):
    for ch in ("croppad410", "croppad416grid"):
        g = lambda meth: g3[f"{m}/{ch}/{meth}"]
        out.append(f"| {m} | {ch} | {c(g('esm')['native'])} | {c(g('half_normal')['native'])} | {c(g('gaussian_shading')['native'])} | {c(g('spherical_watermark')['native'])} | "
                   f"{d(g('half_normal')['esm_minus'])} | {d(g('gaussian_shading')['esm_minus'])} | {d(g('spherical_watermark')['esm_minus'])} | {c(g('gaussian_shading')['soft'])} | {c(g('spherical_watermark')['soft'])} |")

g4 = L("g4")
out.append("\n### G4 table (SD2.1, n=128)\n\n| channel | ESM+RS | rotHN+RS | HN+RS | ESM+RS − HN+RS | ESM+RS − rotHN+RS |\n|---|---|---|---|---|---|")
for ch in ("clean", "jpeg50", "jpeg30", "resize256", "crop410"):
    g = lambda meth: g4[f"sd21/{ch}/{meth}"]
    er = lambda meth: g(meth)["decoder_erasures"]
    out.append(f"| {ch} | {c(g('esm_rs')['cell'])} e={er('esm_rs')} | {c(g('rotated_half_normal_rs')['cell'])} e={er('rotated_half_normal_rs')} | {c(g('half_normal_rs')['cell'])} e={er('half_normal_rs')} | "
               f"{d(g('half_normal_rs')['esm_minus'])} | {d(g('rotated_half_normal_rs')['esm_minus'])} |")

g5 = L("g5a")
out.append("\n### G5a table (SD2.1)\n\n| arm | channel | PRC | PRC erasures | ESM | ESM − PRC |\n|---|---|---|---|---|---|")
for k, v in g5.items():
    arm, ch = k.split("/")
    out.append(f"| {arm} | {ch} | {c(v['prc'])} | {v.get('prc_decoder_erasures', '—')} | {c(v['esm'])} | {d(v['esm_minus_prc'])} |")
g5b = L("g5b")
out.append("\n### G5b table (SD1.5 common pipeline, n=128)\n\n| channel | PRC (new) | PRC erasures | ESM (saved) | ESM − PRC |\n|---|---|---|---|---|")
for ch in ("clean", "jpeg50", "jpeg30", "resize256", "crop410"):
    v = g5b[ch]
    out.append(f"| {ch} | {c(v['prc'])} | {v['prc_decoder_erasures']} | {c(v['esm'])} | {d(v['esm_minus_prc'])} |")
g7 = L("g7")
out.append("\n### G7 table (SD2.1, n=32)\n\n| channel | ESM-modulated PRC (new) | erasures | PRC (saved common arm) | erasures | ESM repetition (saved) | ESM·PRC − PRC | ESM − ESM·PRC |\n|---|---|---|---|---|---|---|---|")
for ch in ("clean", "jpeg50", "jpeg30"):
    v = g7[ch]
    out.append(f"| {ch} | {c(v['esm_prc'])} | {v['erasures_esmprc']} | {c(v['prc'])} | {v['erasures_prc']} | {c(v['esm'])} | {d(v['esmprc_minus_prc'])} | {d(v['esm_minus_esmprc'])} |")
print("\n".join(out))
