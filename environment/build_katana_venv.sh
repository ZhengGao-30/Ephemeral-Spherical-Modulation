#!/bin/bash
# Build the immutable Katana runtime used by every production PBS template.
# This is a login-node setup action only; it never loads a model or a GPU.

set -euo pipefail

VENV=/path/to/scratch/venvs/iclr-gpu-py311-torch251-cu124
PARTIAL=${VENV}.partial

case "$VENV" in
    /path/to/scratch/venvs/*) ;;
    *) echo "ERROR: venv must be under the user's Katana scratch" >&2; exit 64 ;;
esac
if [ -e "$VENV" ] || [ -e "$PARTIAL" ]; then
    echo "ERROR: immutable venv or partial already exists: $VENV" >&2
    exit 64
fi

module load python/3.11.3
python3 -m venv "$PARTIAL"

"$PARTIAL/bin/python" -m pip install \
    --index-url https://download.pytorch.org/whl/cu124 \
    'torch==2.5.1+cu124' \
    'torchvision==0.20.1+cu124'

"$PARTIAL/bin/python" -m pip install \
    --index-url https://pypi.org/simple \
    'accelerate==1.2.1' \
    'diffusers==0.31.0' \
    'huggingface-hub==0.27.1' \
    'numpy==1.26.4' \
    'Pillow==11.0.0' \
    'pytest==8.3.4' \
    'PyYAML==6.0.2' \
    'safetensors==0.4.5' \
    'scikit-learn==1.5.2' \
    'scipy==1.14.1' \
    'transformers==4.46.3'

"$PARTIAL/bin/python" -m pip check
"$PARTIAL/bin/python" -c 'import importlib.metadata as m, sys; expected={"torch":"2.5.1+cu124","torchvision":"0.20.1+cu124","diffusers":"0.31.0","transformers":"4.46.3","accelerate":"1.2.1","huggingface-hub":"0.27.1","numpy":"1.26.4","scipy":"1.14.1","scikit-learn":"1.5.2","safetensors":"0.4.5","Pillow":"11.0.0","PyYAML":"6.0.2","pytest":"8.3.4"}; observed={k:m.version(k) for k in expected}; assert observed==expected,(observed,expected); assert sys.version.split()[0]=="3.11.3",sys.version'
"$PARTIAL/bin/python" -m pip freeze > "$PARTIAL/ENVIRONMENT_FREEZE.txt"

mv "$PARTIAL" "$VENV"
echo "READY $VENV"

