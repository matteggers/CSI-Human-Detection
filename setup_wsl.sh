#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

if ! command -v python3 >/dev/null 2>&1; then
  echo 'Install Python 3 first: sudo apt update && sudo apt install -y python3 python3-venv' >&2
  exit 1
fi
if ! python3 -m venv .venv; then
  echo 'Virtual environments are unavailable. Run: sudo apt update && sudo apt install -y python3-venv' >&2
  exit 1
fi

.venv/bin/python -m pip install --upgrade pip
# Official PyTorch CUDA 12.8 wheels; compatible with RTX 5080 / Blackwell.
.venv/bin/python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install 'numpy>=1.26,<3' 'scikit-learn>=1.4,<2' kagglehub

.venv/bin/python - <<'PY'
import torch
import torchvision
print('torch:', torch.__version__, '| torchvision:', torchvision.__version__)
print('CUDA wheel:', torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit('CUDA is unavailable inside WSL. Check Windows NVIDIA driver and WSL GPU passthrough (run nvidia-smi), then retry.')
print('GPU:', torch.cuda.get_device_name(0), '| capability:', torch.cuda.get_device_capability(0))
print('GPU smoke test:', torch.randn(8, 8, device='cuda').sum().item())
PY

echo 'Setup complete. Activate with: source .venv/bin/activate'
