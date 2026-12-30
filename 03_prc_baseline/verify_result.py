"""Validate coverage and recompute decoded messages and all published metrics."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import base_runtime as base
import codec
import integrity
import run_prc as run

HERE=Path(__file__).resolve().parent


def need(condition,message):
    if not condition: raise ValueError(message)


def verify_run(path,expected_mode=None,expected_arm=None):
    path=Path(path)
    manifest=base.read_json(path/"manifest.json")
    identity=manifest["identity"]
    complete=base.read_json(path/"complete.json")
    arm,mode,start=identity["arm"],identity["mode"],identity["start"]
    need(expected_mode is None or mode==expected_mode,"Wrong split")
    need(expected_arm is None or arm==expected_arm,"Wrong pipeline")
    digest=base.digest_json(identity)
    need(digest==manifest["identity_sha256"]==complete["identity_sha256"],"Identity digest mismatch")
    need(identity["source_digest"]==integrity.bundle_digest(),"Wrong source")
    need(identity["protocol"]==base.read_json(HERE/"protocol.json"),"Wrong protocol")
    integrity.validate_runtime(identity["runtime"],arm)
    parent=base.read_json(HERE/"parent_protocol.json")
    need(all(identity["model"][k]==parent["models"]["sd21"][k] for k in ("model_id","revision")),"Wrong model")
    need(all(identity["safety"][k]==parent["models"]["sd15"][k] for k in ("model_id","revision")),"Wrong safety model")
    if arm=="native": need(len(identity["model"].get("float32_weight_files",[]))==3,"Missing F32 check")
    files={str(p.relative_to(path)).replace("\\","/") for p in path.rglob("*")
           if p.is_file() and p.relative_to(path).parts[0]!="attempts"
           and p.name not in ("complete.json",".runner.lock")}
    need(set(complete["files"])==files,"Unexpected or missing scientific artifacts")
    for name,d in complete["files"].items():
        f=path/name
        need(f.resolve().is_relative_to(path.resolve()),"Unsafe artifact path")
        need(base.sha256_file(f)==d,"Changed artifact: "+name)
    rows=[json.loads(s) for s in (path/"records.jsonl").read_text().splitlines()]
    cases=run.selection(arm,mode,start)
    need(identity["cases"]==[run.inputs(mode,k,p)[0] for k,p in cases],"Different paired descriptors")
    expected={(k,p,m,c) for k,p in cases for m in run.methods(arm) for c in run.CHANNELS}
    need(complete["status"]=="complete" and complete["records"]==len(rows)==len(expected),"Incomplete row count")
    seen=set()
    cached={}
    for row in rows:
        ix=(row["key_index"],row["prompt_index"],row["method"],row["channel"])
        need(ix in expected and ix not in seen,"Wrong or duplicate cell")
        seen.add(ix)
        k,p,m,c=ix
        descriptor,key,nonce,message=run.inputs(mode,k,p)
        need(row["identity_sha256"]==digest and row["case_id"]==descriptor["case_id"] and row["arm"]==arm,"Wrong row identity")
        stem=path/"cases"/descriptor["case_id"]/m
        if ix[:3] not in cached:
            latent,state=run.encode(m,descriptor,key,nonce,message)
            with np.load(stem/"source.npz",allow_pickle=False) as a:
                need(set(a.files)=={"latent","message"},"Wrong source arrays")
                need(np.array_equal(a["latent"],latent) and np.array_equal(a["message"],message),"Source differs from deterministic encoder")
            need(base.read_json(stem/"decoder-state.json")==state,"Decoder state differs")
            gen=base.read_json(stem/"generation.json")
            need(type(gen["safety_flag"])==bool,"Wrong safety flag")
            base.require_seconds(gen["seconds"])
            base.require_seconds(gen["encoding_seconds"])
            with Image.open(stem/"original.png") as im:
                need(im.mode=="RGB" and im.size==(512,512),"Wrong original image")
                original=im.copy()
            cached[ix[:3]]=(state,gen,original)
        state,gen,original=cached[ix[:3]]
        cell=stem/"channels"/c
        need(base.read_json(cell/"record.json")==row,"Cell differs from aggregate")
        with Image.open(cell/"channel.png") as im:
            need(im.mode=="RGB" and im.size==(512,512),"Wrong channel image")
            need(np.array_equal(np.asarray(im),np.asarray(base.transform(original,c))),"Incorrect channel")
        need(row["recovery_seed"]==run.recovery_seed(descriptor["case_id"],c),"Wrong inversion seed")
        need(type(row["safety_flag"])==bool and row["safety_flag"]==gen["safety_flag"],"Wrong row safety")
        need(row["generation_seconds"]==gen["seconds"] and row["encoding_seconds"]==gen["encoding_seconds"],"Wrong generation times")
        prediction=None
        if gen["safety_flag"]:
            need(not (cell/"recovered.npz").exists() and not (cell/"prediction.npy").exists(),"Erasure has a recovery")
            need(row["inversion_seconds"] is None and row["decoding_seconds"] is None,"Erasure has timing")
        else:
            with np.load(cell/"recovered.npz",allow_pickle=False) as a:
                need(set(a.files)=={"recovered"},"Wrong recovery arrays")
                recovered=a["recovered"]
            base.require_latent(recovered)
            base.require_seconds(row["inversion_seconds"])
            base.require_seconds(row["decoding_seconds"])
            prediction=run.decode(m,recovered,state)
            if prediction is None:
                need(not (cell/"prediction.npy").exists(),"Decoder erasure has invented predictions")
            else:
                saved=np.load(cell/"prediction.npy",allow_pickle=False)
                need(saved.dtype==np.bool_ and np.array_equal(saved,prediction),"Stored prediction differs from official decoder")
        metrics=codec.metrics(prediction,message,gen["safety_flag"])
        need(all(row.get(k)==v for k,v in metrics.items()),"Raw-recomputed metrics differ")
    return {"status":"verified","arm":arm,"mode":mode,"start":start,"source_digest":identity["source_digest"],
        "model":identity["model"],"safety":identity["safety"],"runtime":identity["runtime"],"rows":rows,"run":str(path.resolve())}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--mode",choices=("smoke","formal"),required=True)
    p.add_argument("--arm",choices=("common","native"),required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    result=verify_run(a.run,a.mode,a.arm)
    result["records"]=len(result.pop("rows"))
    base.write_json(a.output,result)
    print(base.canonical_json(result))
