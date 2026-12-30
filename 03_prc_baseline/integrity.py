"""Source, model and dependency identity for the two separate PRC pipelines."""
import importlib.metadata
import platform
from pathlib import Path
import base_runtime as base

HERE = Path(__file__).resolve().parent
PACKAGES = ("numpy","scipy","torch","Pillow","galois","ldpc","numba","llvmlite",
            "diffusers","huggingface-hub","transformers","accelerate","safetensors","pycryptodome")


def bundle_digest():
    records=[]
    for line in (HERE/"source.sha256").read_text().splitlines():
        digest,name=line.split("  ",1)
        path=HERE/name
        if not path.resolve().is_relative_to(HERE) or base.sha256_file(path)!=digest:
            raise ValueError("Frozen source differs")
        records.append({"bundle_path":name,"size":path.stat().st_size,"sha256":digest})
    if not records or len(records)!=len({r["bundle_path"] for r in records}):
        raise ValueError("Invalid source index")
    return base.digest_json(records)


def runtime(arm):
    value={"python":platform.python_version(),"packages":{p:importlib.metadata.version(p) for p in PACKAGES}}
    validate_runtime(value,arm)
    return value


def validate_runtime(value,arm):
    if set(value.get("packages",{}))!=set(PACKAGES) or not value.get("python"):
        raise ValueError("Malformed runtime")
    expected={"galois":"0.4.1","ldpc":"0.1.51","numpy":"1.26.4","numba":"0.60.0","llvmlite":"0.43.0",
              "diffusers":"0.31.0" if arm=="common" else "0.21.4"}
    if arm=="native": expected["huggingface-hub"]="0.25.0"
    if any(value["packages"][p]!=v for p,v in expected.items()):
        raise ValueError("PRC runtime differs from fixed dependency configuration")


def model_identity(path,arm):
    parent=base.read_json(HERE/"parent_protocol.json")
    identity=base.verify_model(path,parent["models"]["sd21"])
    if arm=="native":
        from safetensors import safe_open
        names=["unet/diffusion_pytorch_model.safetensors","vae/diffusion_pytorch_model.safetensors","text_encoder/model.safetensors"]
        for name in names:
            if name not in identity["files"]: raise ValueError("Missing native full-precision weights")
            with safe_open(str(Path(path)/name),framework="np") as f:
                dtypes={f.get_slice(k).get_dtype() for k in f.keys()}
            if "F32" not in dtypes or not dtypes.issubset({"F32","I64","I32","BOOL"}):
                raise ValueError("Native model must use original F32 weights")
        identity["float32_weight_files"]=names
    return identity
