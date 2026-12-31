#!/usr/bin/env bash
# One-click Linux / WSL2 setup for WARP on RTX 4060.
# Usage: bash scripts/local_pc/setup_linux.sh [cu124|cu121]
set -euo pipefail

CUDA_TAG="${1:-cu124}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"
echo "==> Repo root: $REPO_ROOT"

PY_BIN="$(command -v python3.11 || command -v python3)"
if [ ! -x ".venv/bin/python" ]; then
    "$PY_BIN" -m venv .venv
fi
VENV_PY="$REPO_ROOT/.venv/bin/python"

"$VENV_PY" -m pip install --upgrade pip
echo "==> Installing PyTorch + torchvision ($CUDA_TAG)"
"$VENV_PY" -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
"$VENV_PY" -m pip install -r requirements-local.txt

echo "==> Checking CUDA"
"$VENV_PY" -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.version.cuda); print('cuda available:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

echo "==> Running unit tests"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$VENV_PY" -m unittest discover -s tests -p "test_*.py"
"$VENV_PY" -m research.cawm.verify_p1
"$VENV_PY" -m research.cawm.verify_p2

echo "Done. Run next:"
echo "  source .venv/bin/activate"
echo "  bash scripts/local_pc/run_4060.sh quick"
