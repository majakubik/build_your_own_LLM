#!/bin/bash
#SBATCH --job-name=grid_v3
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%A_%a.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=maja.kubik@epfl.ch
# Submit from the repo root: sbatch --array=0-19%4 jobs/pretrain_grid_v3.sbatch

set -eo pipefail

cd "$SLURM_SUBMIT_DIR"
source "$SLURM_SUBMIT_DIR/.venv/bin/activate"
set -u

export NANOCHAT_BASE_DIR=/scratch/kubik/nanochat
export DEVICE_BS=16   # L40S has 48 GB, 512-sequence batch unchanged, only split into more chunks

echo "job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname)"
echo "commit: $(git rev-parse --short HEAD)"
echo "NANOCHAT_BASE_DIR: $NANOCHAT_BASE_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv

bash runs/pretrain_grid_v3.sh
