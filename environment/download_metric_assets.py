"""Download fixed public metric assets into a new project-specific directory.

No model is executed; no existing environment or file is overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile


def download(url, target):
    target = Path(target)
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {target.name}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "ESM-quality-evaluation/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, target.open("xb") as output:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
    return hashlib.sha256(target.read_bytes()).hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(exist_ok=False, parents=True)
    clip_id = "openai/clip-vit-base-patch32"
    clip_revision = "b33cedfd0df4e43b8238760678fcc89e1a0d38b3"
    clip_files = ("config.json", "merges.txt", "preprocessor_config.json",
                  "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
                  "vocab.json", "model.safetensors")
    hashes = {}
    for name in clip_files:
        hashes[name] = download(f"https://huggingface.co/{clip_id}/resolve/{clip_revision}/{name}",
                                root / "clip-vit-base-patch32" / name)
    write_json(root / "clip-vit-base-patch32/model-pin.json",
               {"model_id": clip_id, "revision": clip_revision, "files": hashes,
                "source": "Official repository's SFconvertbot safetensors conversion, PR 15"})
    name = "weights-inception-2015-12-05-6726825d.pth"
    url = "https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/" + name
    digest = download(url, root / "inception-v3-compat" / name)
    write_json(root / "inception-v3-compat/model-pin.json",
               {"model_id": "torch-fidelity/inception-v3-compat", "revision": "v0.2.0",
                "files": {name: digest}, "source": url, "loading": "torch.load(weights_only=True)"})
    squeeze = "squeezenet1_1-b8a52dc0.pth"
    squeeze_hash = download("https://download.pytorch.org/models/" + squeeze,
                            root / "torch/hub/checkpoints" / squeeze)
    packages = []
    for package, version in (("torch-fidelity", "0.3.0"), ("lpips", "0.1.4")):
        with urllib.request.urlopen(f"https://pypi.org/pypi/{package}/{version}/json", timeout=60) as response:
            metadata = json.load(response)
        wheels = [item for item in metadata["urls"] if item["filename"].endswith("none-any.whl")]
        if len(wheels) != 1:
            raise ValueError(f"Expected one pure-Python wheel for {package}")
        wheel = wheels[0]
        path = root / "wheels" / wheel["filename"]
        observed = download(wheel["url"], path)
        if observed != wheel["digests"]["sha256"]:
            raise ValueError("Wheel checksum mismatch")
        deps = root / "deps"
        deps.mkdir(exist_ok=True)
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                target = (deps / member.filename).resolve()
                if not target.is_relative_to(deps.resolve()) or target.exists():
                    raise ValueError(f"Unsafe or colliding wheel path: {member.filename}")
            archive.extractall(deps)
        packages.append({"name": package, "version": version, "sha256": observed})
    write_json(root / "asset-manifest.json", {"clip_revision": clip_revision,
               "packages": packages, "squeezenet_sha256": squeeze_hash,
               "scope": "Standalone metric assets; base environment is unchanged"})
    print(json.dumps({"status": "complete", "root": str(root)}), flush=True)


if __name__ == "__main__":
    main()
