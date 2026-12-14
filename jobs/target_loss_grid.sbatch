#!/bin/bash
#SBATCH --job-name=sft_bpb
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=maja.kubik@epfl.ch
# SFT-text BPB of every grid_v3 checkpoint

set -eo pipefail

cd "$SLURM_SUBMIT_DIR"
source "$SLURM_SUBMIT_DIR/.venv/bin/activate"
set -u

export NANOCHAT_BASE_DIR=/scratch/kubik/nanochat

echo "commit: $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv

mkdir -p ~/cs433-results/sft
python -u -m experiments.target_loss_grid --prefix grid_v3_ --out ~/cs433-results/sft/grid_v3_sft_bpb.csv
