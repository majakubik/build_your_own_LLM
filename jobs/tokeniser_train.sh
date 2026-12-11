#!/bin/bash
#SBATCH --job-name=cs433-tokenizer
#SBATCH --partition=academic
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=cs433-tokenizer-%j.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=maja.kubik@epfl.ch

set -eu

export NANOCHAT_BASE_DIR=/scratch/kubik/nanochat

.venv/bin/python -u -m scripts.tok_train
