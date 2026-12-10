#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=1
# checks if base directory is set
: "${NANOCHAT_BASE_DIR:?Set NANOCHAT_BASE_DIR to the prepared scratch directory}"

# stops if script ran outside the array without setting an index
task_id="${SLURM_ARRAY_TASK_ID:?Run this script as a Slurm array task}"
depths=(4 6 8 12)

# [FineWeb, FineMath, CodeParrot]
mixtures=(
    "24 3 3"  "3 24 3"  "3 3 24"
    "17 10 3" "17 3 10" "10 17 3"
    "3 17 10" "10 3 17" "3 10 17"
    "10 10 10"
)

depth="${depths[$((task_id / 10))]}"
mix_id=$((task_id % 10))
read -r web math code <<< "${mixtures[$mix_id]}"

python -m scripts.base_train_grid \
    --depth="$depth" \
    --max-seq-len=1024 \
    --window-pattern=L \
    --mixture="fineweb:$web,finemath:$math,codeparrot:$code" \
    --batch-size=512 \
    --device-batch-size="${DEVICE_BS:-32}" \
    --num-iterations=129 \
    --warmup-steps=20 \
    --warmdown-ratio=0 \
    --constant-weight-decay \
    --save-every=26 \
    --eval-every=-1 \
    --sample-every=-1 \
    --model-tag="grid_v1_d${depth}_m${mix_id}"
    