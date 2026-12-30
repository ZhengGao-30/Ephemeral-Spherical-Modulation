"""Source, model and runtime binding without modifying any environment."""
import hashlib
import json
from pathlib import Path
from deps import base_runtime as base

HERE=Path(__file__).resolve().parent


def inventory(root=HERE):
    root=Path(root)
    return {p.relative_to(root).as_posix():base.sha256_file(p) for p in sorted(root.rglob("*"))
            if p.is_file() and not any(t in ("runs","staged","__pycache__") for t in p.relative_to(root).parts)
            and (p.suffix in (".py",".json",".md",".pbs") or p.name=="LICENSE")}


def bundle_digest():
    return base.digest_json(inventory())


def verify_dependencies():
    for name,item in base.read_json(HERE/"dependency-provenance.json").items():
        if base.sha256_file(HERE/"deps"/name)!=item["sha256"]:
            raise ValueError("Changed dependency: "+name)
    for name,value in base.read_json(HERE/"vendor/provenance.json")["files"].items():
        if base.sha256_file(HERE/"vendor"/name)!=value:
            raise ValueError("Changed RS vendor file: "+name)


def runtime():
    return {"packages":base.package_versions(),"python":__import__("platform").python_version(),
            "reedsolo":"vendored1.7.0-pure-python"}


def validate_runtime(value):
    required=("numpy","Pillow","scipy","torch","diffusers","transformers","accelerate","safetensors","pycryptodome")
    if (set(value)!={"packages","python","reedsolo"} or not value["python"]
            or value["reedsolo"]!="vendored1.7.0-pure-python"
            or any(not value["packages"].get(k) for k in required)):
        raise ValueError("Incomplete runtime identity")


def files(root):
    root=Path(root)
    return {p.relative_to(root).as_posix():base.sha256_file(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.name!="complete.json"}


def provenance():
    import os,platform,socket,subprocess,sys
    record={'hostname':socket.gethostname(),'platform':platform.platform(),'python_executable':sys.executable,
            'thread_settings':{k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
            'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'pbs_job_id':os.environ.get('PBS_JOBID')}
    try:
        probe=subprocess.run(['nvidia-smi','--query-gpu=name,uuid,driver_version','--format=csv,noheader'],
                             capture_output=True,text=True,timeout=10,check=True)
        record['nvidia_smi']=probe.stdout.strip()
    except (OSError,subprocess.SubprocessError) as exc:
        record['nvidia_smi_unavailable']=type(exc).__name__
    return record
