"""Input binding shared by execution and independent raw-result verification."""
import hashlib
import importlib.metadata
from pathlib import Path
import platform
import zipfile

import numpy as np

import run_revision as base

HERE = Path(__file__).resolve().parent
RUNTIME_PACKAGES = ("numpy", "Pillow", "scipy", "torch", "diffusers", "transformers",
                    "accelerate", "safetensors", "pycryptodome", "torchvision")


def validate_runtime(record):
    if (not isinstance(record, dict) or not record.get("python_version")
            or not record.get("python_implementation")
            or not isinstance(record.get("packages"), dict)
            or set(record["packages"]) != set(RUNTIME_PACKAGES)
            or any(not isinstance(v, str) or not v for v in record["packages"].values())):
        raise ValueError("Missing regeneration runtime identity")
    return record


def runtime_fingerprint():
    packages = base.package_versions()
    packages["torchvision"] = importlib.metadata.version("torchvision")
    return validate_runtime({"python_version": platform.python_version(),
                             "python_implementation": platform.python_implementation(),
                             "packages": packages})


def require_same_runtime(smoke, current):
    if validate_runtime(smoke) != validate_runtime(current):
        raise ValueError("Smoke runtime differs from this regeneration attempt")


def bundle_digest(root=HERE):
    root = Path(root)
    records = []
    for line in (root / "source.sha256").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or base.sha256_file(path) != expected:
            raise ValueError("Frozen source mismatch")
        records.append({"bundle_path": name, "size": path.stat().st_size, "sha256": expected})
    if len({r["bundle_path"] for r in records}) != len(records):
        raise ValueError("Duplicate frozen source")
    return base.digest_json(records)


def parent_inputs(parent_root, mode, key_index, prompt_index, method, model_info=None):
    config = base.read_json(HERE / "parent_protocol.json")
    split = "test" if mode == "formal" else "smoke"
    descriptor, key, nonce, message = base.case_inputs(config, "sd15", split, key_index, prompt_index)
    start = (key_index * 16 + prompt_index) // 8 * 8 if mode == "formal" else 0
    count = 8 if mode == "formal" else 2
    run = Path(parent_root) / f"sd15-{split}-{start}-{count}-a1"
    manifest = base.read_json(run / "run_manifest.json")
    complete = base.read_json(run / "complete.json")
    identity = manifest["identity"]
    identity_hash = base.digest_json(identity)
    if (manifest["identity_sha256"] != identity_hash or complete.get("identity_sha256") != identity_hash
            or complete.get("status") != "completed" or complete["rows"] != count * 20
            or complete["records_sha256"] != base.sha256_file(run / "records.jsonl")):
        raise ValueError("Parent completion or identity mismatch")
    expected_selection = ([(k, p) for k in range(8) for p in range(16)][start:start+count]
                          if mode == "formal" else [(10, 20), (10, 21)])
    expected_cases = [base.case_inputs(config, "sd15", split, k, p)[0] for k, p in expected_selection]
    checks = {"config_semantic_sha256": base.digest_json(config),
              "config_sha256": base.sha256_file(HERE / "parent_protocol.json"),
              "source_sha256": base.source_hashes(), "protocol_version": base.PROTOCOL_VERSION,
              "model_label": "sd15", "split": split, "case_start": start, "case_count": count,
              "cases": expected_cases}
    if any(identity.get(k) != v for k, v in checks.items()):
        raise ValueError("Parent protocol, source or selected descriptors mismatch")
    if any(identity["model"][k] != config["models"]["sd15"][k] for k in ("model_id", "revision")):
        raise ValueError("Parent model revision mismatch")
    if model_info is not None and identity["model"] != model_info:
        raise ValueError("Regeneration and parent model artifacts differ")
    stem = run / "cases" / descriptor["case_id"] / method
    source = stem / "source"
    source_meta = base.verify_checkpoint(source, base.digest_json({"run": identity_hash, "case": descriptor, "method": method}))
    if set(source_meta["files"]) != {"source.npz", "decoder-state.json"}:
        raise ValueError("Unexpected parent source artifacts")
    state = base.read_json(source / "decoder-state.json")
    base.check_decoder_state(state)
    if state["method"] != method or state["key_hex"] != key.hex() or state["nonce_hex"] != nonce.hex():
        raise ValueError("Parent decoder identity mismatch")
    with np.load(source / "source.npz", allow_pickle=False) as data:
        base.require_latent(data["original"])
        if not np.array_equal(message, data["message"]):
            raise ValueError("Parent payload differs from predetermined case")
    generation = stem / "generation"
    gen_input = base.digest_json({"source": base.sha256_file(source / "metadata.json"),
                                 "prompt": descriptor["prompt"], "seed": descriptor["generation_seed"]})
    gen_meta = base.verify_checkpoint(generation, gen_input)
    if set(gen_meta["files"]) != {"original.png"} or type(gen_meta.get("safety_flag")) is not bool:
        raise ValueError("Malformed parent generation")
    return descriptor, message, state, generation / "original.png", source_meta, gen_meta, identity_hash


def verify_assets(root):
    root = Path(root)
    pin = base.read_json(HERE / "metric_assets_pin.json")
    manifest = base.read_json(root / "asset-manifest.json")
    expected_package = next(p for p in pin["packages"] if p["name"] == "lpips")
    actual_package = next(p for p in manifest["packages"] if p["name"] == "lpips")
    if actual_package != expected_package or manifest["squeezenet_sha256"] != pin["squeezenet_sha256"]:
        raise ValueError("LPIPS asset pin mismatch")
    squeeze = root / "torch/hub/checkpoints/squeezenet1_1-b8a52dc0.pth"
    if base.sha256_file(squeeze) != pin["squeezenet_sha256"]:
        raise ValueError("SqueezeNet checksum mismatch")
    wheel = root / "wheels/lpips-0.1.4-py3-none-any.whl"
    if base.sha256_file(wheel) != expected_package["sha256"]:
        raise ValueError("LPIPS wheel checksum mismatch")
    members = {}
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.startswith("lpips/") and not name.endswith("/"):
                target = root / "deps" / name
                expected = hashlib.sha256(archive.read(name)).hexdigest()
                if not target.resolve().is_relative_to((root / "deps").resolve()) or base.sha256_file(target) != expected:
                    raise ValueError("Extracted LPIPS implementation/weights mismatch")
                members[name] = expected
    return {"package": expected_package, "squeezenet_sha256": pin["squeezenet_sha256"], "members": members}
