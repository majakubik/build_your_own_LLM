#!/bin/bash
#SBATCH --job-name=eval_grid_v3
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=maja.kubik@epfl.ch
# Submit from the repo root: sbatch jobs/evaluate_grid.sbatch

set -eo pipefail

cd "$SLURM_SUBMIT_DIR"
source "$SLURM_SUBMIT_DIR/.venv/bin/activate"
set -u

export NANOCHAT_BASE_DIR=/scratch/kubik/nanochat

echo "commit: $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv

python -u -m scripts.evaluate_grid --tag-prefix grid_v3

mkdir -p ~/cs433-results/grid_v3
cp "$NANOCHAT_BASE_DIR/results/grid_v3_bpb.csv" ~/cs433-results/grid_v3/
