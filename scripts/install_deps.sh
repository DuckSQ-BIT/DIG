#!/usr/bin/env bash
# Run inside the activated DIG environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 10) else "Activate the Python 3.10 DIG environment first.")'
python -m pip install --index-url https://download.pytorch.org/whl/cu124 \
  torch==2.4.0+cu124 torchvision==0.19.0+cu124
python -m pip install -r requirements.txt
# DeepSpeed needs access to the installed torch package during setup.
python -m pip install --no-build-isolation deepspeed==0.14.4
# Match the original CPython 3.10, torch 2.4, ABI=0 wheel.
wheel=flash_attn-2.6.0+cu122torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
digest=356f7aed8499e747c9614f031f4ad4379919109b1bde33f21d27d2d8e95239ea
python -m pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.0/${wheel}#sha256=${digest}"
# The PyPI decord py3 wheel embeds a stale cp36 tag. Verify its import below.
if ! report=$(python -m pip check); then
  printf '%s\n' "$report" >&2
  [[ "$report" == 'decord 0.6.0 is not supported on this platform' ]] || exit 1
fi
python -c 'import torch, torchvision, flash_attn, deepspeed, decord, cv2, mujoco; print("PyTorch", torch.__version__, "CUDA available", torch.cuda.is_available())'
