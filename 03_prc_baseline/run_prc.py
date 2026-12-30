"""PRC common pipeline and native-settings paired ESM sensitivity experiment."""
import argparse
import hashlib
import os
from pathlib import Path
import time
import numpy as np
from PIL import Image
import base_runtime as base
import codec
import integrity
import modulation

HERE=Path(__file__).resolve().parent
CHANNELS=("clean","jpeg50","jpeg30","resize256","crop410")


def methods(arm):
    if arm=="common": return ("prc",)
    if arm=="native": return ("prc","esm")
    raise ValueError("Unknown arm")


def selection(arm,mode,start):
    methods(arm)
    if mode=="smoke" and start==0: return [(10,20)]
    spec=base.read_json(HERE/"protocol.json")["arms"][arm]
    count=spec["cases_per_shard"]
    cases=[(k,p) for k in spec["keys"] for p in spec["prompts"]]
    if mode!="formal" or type(start)!=int or start not in range(0,len(cases),count):
        raise ValueError("Invalid formal shard boundary")
    return cases[start:start+count]


def inputs(mode,k,p):
    return base.case_inputs(base.read_json(HERE/"parent_protocol.json"),"sd21",
                            "test" if mode=="formal" else "smoke",k,p)


def recovery_seed(case_id,channel):
    return int.from_bytes(hashlib.sha256(f"PRC-native-recovery-v1/{case_id}/{channel}".encode()).digest()[:8],"little") & (2**63-1)


def encode(method,descriptor,key,nonce,message):
    if method=="prc":
        return codec.encode(message,key,descriptor["amplitude_seed"]),{"method":"prc","key_hex":key.hex(),"schema":"official-prc512-t3-v1"}
    if method=="esm": return modulation.encode("esm",message,key,nonce,descriptor["amplitude_seed"])
    raise ValueError("Unknown method")


def decode(method,recovered,state):
    if state.get("method")!=method: raise ValueError("Wrong decoder state")
    base.check_decoder_state(state)
    if method=="prc":
        if set(state)!={"method","key_hex","schema"} or state["schema"]!="official-prc512-t3-v1":
            raise ValueError("Malformed PRC state")
        return codec.decode(recovered,bytes.fromhex(state["key_hex"]))
    if method=="esm": return modulation.decode("esm",recovered,state)["native"]
    raise ValueError("Unknown method")


class CommonBackend:
    def __init__(self,model_path,safety_path,telemetry):
        parent=base.read_json(HERE/"parent_protocol.json")
        self.backend=base.DiffusionBackend(model_path,safety_model_path=safety_path,
            model_settings=parent["models"]["sd21"],safety_model_settings=parent["models"]["sd15"],telemetry=telemetry)
        telemetry.backend_ready(self.backend.environment)
    def generate(self,*args): return self.backend.generate(*args)
    def invert(self,image,seed): return self.backend.invert(image)


def backend_factory(arm,model,safety,telemetry):
    if arm=="common": return CommonBackend(model,safety,telemetry)
    from native_backend import NativeBackend
    return NativeBackend(model,safety,telemetry)


def run(args,factory=backend_factory):
    cases=selection(args.arm,args.mode,args.start)
    digest=integrity.bundle_digest()
    if os.environ.get("WM_BUNDLE_DIGEST")!=digest: raise ValueError("Launch digest differs")
    protocol=base.read_json(HERE/"protocol.json")
    if protocol["channels"]!=list(CHANNELS) or protocol["arms"][args.arm]["methods"]!=list(methods(args.arm)):
        raise ValueError("Protocol/runtime methods differ")
    parent=base.read_json(HERE/"parent_protocol.json")
    model=integrity.model_identity(args.model_path,args.arm)
    safety=base.verify_model(args.safety_path,parent["models"]["sd15"])
    runtime=integrity.runtime(args.arm)
    if args.mode=="formal":
        from verify_result import verify_run
        if args.smoke is None: raise ValueError("Formal run requires a verified smoke")
        smoke=verify_run(args.smoke,expected_mode="smoke",expected_arm=args.arm)
        if any(smoke[k]!=v for k,v in (("source_digest",digest),("model",model),("runtime",runtime),("safety",safety))):
            raise ValueError("Smoke identity differs from formal execution")
    identity={"protocol":protocol,"arm":args.arm,"source_digest":digest,"runtime":runtime,
        "model":model,"safety":safety,"mode":args.mode,"start":args.start,
        "cases":[inputs(args.mode,k,p)[0] for k,p in cases]}
    identity_digest=base.digest_json(identity)
    output=Path(args.output)
    if output.exists() and any(output.iterdir()):
        from verify_result import verify_run
        if not (output/"complete.json").is_file():
            raise ValueError("Retain incomplete attempt; use a fresh output directory")
        old=verify_run(output,expected_mode=args.mode,expected_arm=args.arm)
        if base.read_json(output/"manifest.json")["identity"]!=identity:
            raise ValueError("Existing complete shard has different identity")
        return old["rows"]
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    with base.ShardLock(output),base.AttemptTelemetry(output,identity_digest) as telemetry:
        base.write_json(output/"manifest.json",{"identity":identity,"identity_sha256":identity_digest})
        telemetry.start()
        backend=factory(args.arm,args.model_path,args.safety_path,telemetry)
        for k,p in cases:
            descriptor,key,nonce,message=inputs(args.mode,k,p)
            for method in methods(args.arm):
                stem=output/"cases"/descriptor["case_id"]/method
                stem.mkdir(parents=True)
                begin=time.perf_counter()
                latent,state=encode(method,descriptor,key,nonce,message)
                base.require_latent(latent)
                encoding_seconds=time.perf_counter()-begin
                np.savez_compressed(stem/"source.npz",latent=latent,message=message)
                base.write_json(stem/"decoder-state.json",state)
                image,flag,generation_seconds=backend.generate(latent,descriptor["prompt"],descriptor["generation_seed"])
                if type(flag)!=bool: raise ValueError("Malformed safety flag")
                base.require_seconds(generation_seconds)
                image=image.convert("RGB")
                image.save(stem/"original.png")
                base.write_json(stem/"generation.json",{"safety_flag":flag,"seconds":generation_seconds,"encoding_seconds":encoding_seconds})
                for channel in CHANNELS:
                    cell=stem/"channels"/channel
                    cell.mkdir(parents=True)
                    transformed=base.transform(image,channel)
                    transformed.save(cell/"channel.png")
                    prediction=None
                    inversion_seconds=decoding_seconds=None
                    seed=recovery_seed(descriptor["case_id"],channel)
                    if not flag:
                        recovered,inversion_seconds=backend.invert(transformed,seed)
                        base.require_latent(recovered)
                        base.require_seconds(inversion_seconds)
                        np.savez_compressed(cell/"recovered.npz",recovered=recovered)
                        begin=time.perf_counter()
                        prediction=decode(method,recovered,state)
                        decoding_seconds=time.perf_counter()-begin
                        if prediction is not None:
                            np.save(cell/"prediction.npy",prediction,allow_pickle=False)
                    row={"arm":args.arm,"case_id":descriptor["case_id"],"key_index":k,"prompt_index":p,
                        "method":method,"channel":channel,"safety_flag":flag,"recovery_seed":seed,
                        "identity_sha256":identity_digest,"encoding_seconds":encoding_seconds,
                        "generation_seconds":generation_seconds,"inversion_seconds":inversion_seconds,
                        "decoding_seconds":decoding_seconds,**codec.metrics(prediction,message,flag)}
                    base.write_json(cell/"record.json",row)
                    rows.append(row)
                    base.atomic_write(output/"records.jsonl",("".join(base.canonical_json(x)+"\n" for x in rows)).encode())
                    print(base.canonical_json({"completed":len(rows),"expected":len(cases)*len(methods(args.arm))*5,
                        "arm":args.arm,"case":descriptor["case_id"],"method":method,"channel":channel}),flush=True)
        files={str(p.relative_to(output)).replace("\\","/"):base.sha256_file(p)
               for p in sorted(output.rglob("*")) if p.is_file() and p.name not in (".runner.lock",)
               and p.relative_to(output).parts[0] != "attempts"}
        base.write_json(output/"complete.json",{"status":"complete","identity_sha256":identity_digest,
            "records":len(rows),"files":files})
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("common","native"),required=True)
    p.add_argument("--mode",choices=("smoke","formal"),required=True)
    p.add_argument("--start",type=int,required=True)
    p.add_argument("--model-path",type=Path,required=True)
    p.add_argument("--safety-path",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--smoke",type=Path)
    run(p.parse_args())
