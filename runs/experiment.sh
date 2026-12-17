#!/bin/bash
# =============================================================================
# Team majarafael: final recipe (based on runs/baseline.sh).
#   data: fineweb + finemath + codeparrot (configs/data/final_math_code.json)
#   pretraining mixture: chosen by our fitted mixture scaling law (experiments/fit_law.ipynb)
#   -> pretrain -> SFT -> official evaluation -> submission
#   bash runs/experiment.sh                  # 1 GPU
#   DEPTH=16 ITERS=3310 bash runs/experiment.sh
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
DEPTH="${DEPTH:-14}"
# steps for ~2.8e18 pretraining FLOPs at 524,288 tokens/step: d12 6900 | d14 4680 | d16 3310
ITERS="${ITERS:-4680}"
TAG="${TAG:-d${DEPTH}_final}"
SFT_TAG="${SFT_TAG:-$TAG}"
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"
MIX="fineweb:0.1,finemath:0.5,codeparrot:0.4"
mkdir -p "$NANOCHAT_BASE_DIR"

command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv --python 3.13
uv sync --extra gpu
source .venv/bin/activate
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [ -z "$SKIP_PRETRAIN" ]; then
python -m scripts.prepare_data --config configs/data/final_math_code.json
python -m scripts.tok_train
$LAUNCH scripts.base_train $SEP \
    --depth=$DEPTH --max-seq-len=1024 --window-pattern=L \
    --mixture="$MIX" --batch-size=512 --num-iterations=$ITERS \
    --device-batch-size=32 --save-every=1000 \
    --model-tag=$TAG --run=$WANDB_RUN
fi

# SFT: best of the four mixtures we compared on the validation suite (see results/)
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,metamathqa:0.5" \
    --device-batch-size=32 --val-every=0 --save-every=25 --run=$WANDB_RUN

$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json
python -m scripts.make_submission --model sft:$SFT_TAG --runner runs/experiment.sh --out submission_${SFT_TAG}
