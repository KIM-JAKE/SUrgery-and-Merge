#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "${REPO_ROOT}"

"${PYTHON_BIN}" main.py \
  --model "${MODEL:-sum}" \
  --dataset "${DATASET:-seq-cifar100}" \
  --network "${NETWORK:-vit}" \
  --batch_size "${BATCH_SIZE:-16}" \
  --lr "${LEARNING_RATE:-0.00001}" \
  --distribution_alpha "${DISTRIBUTION_ALPHA:-0.5}" \
  --num_epochs "${NUM_EPOCHS:-5}" \
  --num_comm_rounds "${NUM_COMM_ROUNDS:-5}" \
  --num_clients "${NUM_CLIENTS:-10}" \
  --device "${DEVICE:-cpu}" \
  --wandb "${WANDB:-False}" \
  "$@"
