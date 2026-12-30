"""Analyze full prespecified PRC grids, retaining every decoder and safety erasure."""
import argparse
from pathlib import Path
import numpy as np
import base_runtime as base
import run_prc as experiment
from verify_result import verify_run

HERE=Path(__file__).resolve().parent


def crossed(values,seed,draws=5000):
    rng=np.random.default_rng(seed)
    nk,nprompt=values.shape
    ik=rng.integers(0,nk,(draws,nk))
    ip=rng.integers(0,nprompt,(draws,nprompt))
    sampled=values[ik[:,:,None],ip[:,None,:]].mean(axis=(1,2))
    return [float(x) for x in np.quantile(sampled,[.025,.975])]


def analyze(paths,arm):
    protocol=base.read_json(HERE/"protocol.json")
    records=[]
    identities=[]
    for path in paths:
        verified=verify_run(path,expected_mode="formal",expected_arm=arm)
        records.extend(verified["rows"])
        identities.append({k:verified[k] for k in ("source_digest","model","runtime","safety")})
    if not identities or any(v!=identities[0] for v in identities):
        raise ValueError("Mixed source/model/runtime in analysis")
    spec=protocol["arms"][arm]
    keys,prompts=spec["keys"],spec["prompts"]
    expected={(k,p,m,c) for k in keys for p in prompts for m in experiment.methods(arm) for c in experiment.CHANNELS}
    indexed={(r["key_index"],r["prompt_index"],r["method"],r["channel"]):r for r in records}
    if len(indexed)!=len(records) or set(indexed)!=expected:
        raise ValueError("Analysis requires the complete prespecified grid without duplicate cells")
    summaries=[]
    arrays={}
    seed=protocol["bootstrap"]["seed"]
    for m in experiment.methods(arm):
        for c in experiment.CHANNELS:
            rows=[indexed[k,p,m,c] for k in keys for p in prompts]
            returned=[r for r in rows if r["decoder_returned"]]
            ba=np.array([r["delivered_bit_accuracy"] for r in rows]).reshape(len(keys),len(prompts))
            exact=np.array([r["exact"] for r in rows],dtype=float).reshape(ba.shape)
            arrays[m,c]=(ba,exact)
            summaries.append({"method":m,"channel":c,"n":len(rows),"returned":len(returned),
                "decoder_erasures":sum(r["status"]=="decoder_erasure" for r in rows),
                "safety_erasures":sum(r["status"]=="safety_erasure" for r in rows),
                "delivered_bit_accuracy":float(ba.mean()),"delivered_ba_ci":crossed(ba,seed),
                "exact_count":int(exact.sum()),"exact_rate":float(exact.mean()),"exact_ci":crossed(exact,seed),
                "conditional_bit_accuracy":float(np.mean([r["bit_accuracy"] for r in returned])) if returned else None})
    contrasts=[]
    if arm=="native":
        for c in experiment.CHANNELS:
            for i,label in enumerate(("delivered_bit_accuracy","exact_rate")):
                delta=arrays["esm",c][i]-arrays["prc",c][i]
                contrasts.append({"channel":c,"metric":label,"contrast":"ESM minus PRC",
                    "difference":float(delta.mean()),"ci":crossed(delta,seed)})
    return {"arm":arm,"status":"analyzed","identity":identities[0],"summaries":summaries,"contrasts":contrasts,
        "scope":protocol["scope"],"bootstrap":protocol["bootstrap"],"source_runs":[str(Path(p).resolve()) for p in paths]}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,action="append",required=True)
    p.add_argument("--arm",choices=("common","native"),required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    result=analyze(a.run,a.arm)
    a.output.mkdir(parents=True)
    base.write_json(a.output/"summary.json",result)
    lines=["# PRC results: "+a.arm,"","| Method | Channel | Delivered BA | Exact | Returned | Decoder erasures | Conditional BA |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for s in result["summaries"]:
        conditional="NA" if s["conditional_bit_accuracy"] is None else f"{100*s['conditional_bit_accuracy']:.2f}%"
        lines.append(f"| {s['method']} | {s['channel']} | {100*s['delivered_bit_accuracy']:.2f}% | {s['exact_count']}/{s['n']} | {s['returned']}/{s['n']} | {s['decoder_erasures']} | {conditional} |")
    lines.extend(["",result["scope"],"", "Confidence intervals and paired native ESM−PRC contrasts are in summary.json."])
    (a.output/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
