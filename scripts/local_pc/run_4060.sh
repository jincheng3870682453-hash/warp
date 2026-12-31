#!/usr/bin/env bash
# Run 4060-calibrated experiments on Linux / WSL2.
# Usage: bash scripts/local_pc/run_4060.sh [smoke|quick|full]
set -euo pipefail
PRESET="${1:-quick}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"
VENV_PY="$REPO_ROOT/.venv/bin/python"
if [ ! -x "$VENV_PY" ]; then VENV_PY="python3"; fi

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

echo "==> [1/2] GPU benchmark on this machine"
"$VENV_PY" -m research.physics.visual_phase_crystallization --bench --device cuda --amp

echo "==> [2/2] Visual crystallization & nucleation: preset=$PRESET"
"$VENV_PY" -m research.physics.visual_phase_crystallization --preset "$PRESET" --device cuda --amp --resume
