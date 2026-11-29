#!/usr/bin/env bash
# One-command M3 Pro overnight training launcher (12,000 steps ~8h, saved in gitignored pocs/runs/)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PY_BIN="${REPO_ROOT}/dcpa-train-py/.venv/bin/python"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/dcpa-train-py"
export PYTORCH_ENABLE_MPS_FALLBACK=1

if [[ ! -f "pocs/data/base/train.bin" || ! -f "pocs/data/sft/sft_train.bin" ]]; then
  echo "[1/2] Building ~40 MB M3 overnight dataset in pocs/data/..."
  "${PY_BIN}" pocs/prepare_mac_overnight_data.py "$@"
fi

echo "[2/2] Starting DCPA-Flat 10M Mac overnight run (preventing Mac sleep via caffeinate -i)..."
echo "      Checkpoints -> pocs/runs/flat_10m_mac/checkpoints/"
echo "      Export      -> pocs/runs/flat_10m_mac/export/"
echo "      Logs        -> pocs/runs/flat_10m_mac/logs/"

caffeinate -i "${PY_BIN}" train/train_flat.py \
  --config pocs/dcpa_flat_10m_mac.yaml \
  --data-dir pocs/data/base \
  --cap-data-dir pocs/data/cap \
  --sft-data-dir pocs/data/sft \
  --local-cache-dir pocs/runs/flat_10m_mac \
  --export-dir pocs/runs/flat_10m_mac/export \
  --device mps \
  --resume auto \
  --no-wandb
