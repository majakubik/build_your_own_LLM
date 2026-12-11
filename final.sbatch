#!/bin/bash
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --job-name=final
#SBATCH --output=slurm_logs/%x_%j.out
cd /scratch/$USER/CS433-project-build-your-own-llm-main
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
export UV_CACHE_DIR=/scratch/$USER/uv-cache
export PATH=$HOME/.local/bin:$PATH
bash runs/experiment.sh
