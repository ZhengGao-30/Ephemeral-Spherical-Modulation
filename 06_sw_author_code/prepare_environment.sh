#!/bin/bash
# Deliberate setup step on login node, never called by PBS inference or this local task.
set -euo pipefail
: "${SW_SOURCE:?}" "${SW_BUNDLE_DIGEST:?}"
[[ "$SW_BUNDLE_DIGEST" =~ ^[a-f0-9]{64}$ ]]
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
ROOT=/path/to/scratch/esm-iclr2027-sw-author-validation-20260921
BASE=/path/to/scratch/venvs/iclr-gpu-py311-torch251-cu124/bin/python
PREFIX=/path/to/scratch/venvs/sw-author-${SW_BUNDLE_DIGEST:0:16}
MODEL=/path/to/scratch/esm-iclr2027-reviewer-response-sd15-fp32-20260920/model
[[ "$SW_SOURCE" == "$ROOT/bundles/${SW_BUNDLE_DIGEST:0:16}" ]]
[[ ! -e "$PREFIX" && ! -e "$ROOT/environment/${SW_BUNDLE_DIGEST:0:16}" ]]
cd "$SW_SOURCE"
"$BASE" -B -c 'import common,os,sys; sys.exit(0 if common.source_digest()==os.environ["SW_BUNDLE_DIGEST"] else "Frozen SW source digest changed")'
"$BASE" -B -c 'import os,sys; s=os.statvfs("/path/to/scratch"); sys.exit(0 if s.f_favail>=10000 else f"Insufficient scratch inode headroom for isolated setup: {s.f_favail} free, 10000 required")'
mkdir -p "$ROOT/environment/${SW_BUNDLE_DIGEST:0:16}"
cd "$SW_SOURCE"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME="$ROOT/environment/${SW_BUNDLE_DIGEST:0:16}/cache"
# A venv made from a venv does not inherit the parent venv's site-packages.
# Link the already verified CUDA runtime explicitly, read-only, after the new
# venv's site-packages so the archived author's exact pins take precedence.
"$BASE" -m venv "$PREFIX"
"$BASE" -B -c 'import pathlib,sys,sysconfig,torch; p=pathlib.Path(sysconfig.get_paths()["purelib"]).resolve(); sys.exit("Common CUDA Torch origin/version changed") if not (p.is_dir() and pathlib.Path(torch.__file__).resolve().is_relative_to(p) and torch.__version__=="2.5.1+cu124" and torch.version.cuda=="12.4") else None; print(p)' > "$ROOT/environment/${SW_BUNDLE_DIGEST:0:16}/base-site.txt"
"$PREFIX/bin/python" -B environment_setup.py --prefix "$PREFIX" --base-site-file "$ROOT/environment/${SW_BUNDLE_DIGEST:0:16}/base-site.txt"
"$PREFIX/bin/python" -B environment_setup.py --prefix "$PREFIX" --base-site-file "$ROOT/environment/${SW_BUNDLE_DIGEST:0:16}/base-site.txt" --verify-inheritance > "$ROOT/environment/${SW_BUNDLE_DIGEST:0:16}/preinstall.json"
# No transitive resolution: in particular, pip must never download or shadow
# the common read-only Torch/CUDA installation. Missing dependencies fail closed.
"$PREFIX/bin/python" -m pip install --no-deps --no-cache-dir --only-binary=:all: --index-url https://pypi.org/simple --report "$ROOT/environment/${SW_BUNDLE_DIGEST:0:16}/pip-report.json" -r requirements-author-core.txt Pillow==10.4.0 numba==0.60.0 llvmlite==0.43.0
"$PREFIX/bin/python" -B environment_setup.py --prefix "$PREFIX" --base-site-file "$ROOT/environment/${SW_BUNDLE_DIGEST:0:16}/base-site.txt" --pip-report "$ROOT/environment/${SW_BUNDLE_DIGEST:0:16}/pip-report.json" > "$ROOT/environment/${SW_BUNDLE_DIGEST:0:16}/pip-verified.json"
"$PREFIX/bin/python" -B environment_setup.py --prefix "$PREFIX" --base-site-file "$ROOT/environment/${SW_BUNDLE_DIGEST:0:16}/base-site.txt" --verify-installed > "$ROOT/environment/${SW_BUNDLE_DIGEST:0:16}/imports-verified.json"
"$PREFIX/bin/python" -m pip check
"$PREFIX/bin/python" -B environment_probe.py --prefix "$PREFIX" --model "$MODEL" > "$ROOT/environment/${SW_BUNDLE_DIGEST:0:16}/ready.json"
"$PREFIX/bin/python" -m pip freeze --all > "$ROOT/environment/${SW_BUNDLE_DIGEST:0:16}/pip-freeze.txt"
