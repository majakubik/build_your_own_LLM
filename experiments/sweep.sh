#!/bin/bash
# Mixture sweep: every mixture in ${MIXFILE:-experiments/mixtures.txt} x every depth. Run from the project root.
#   bash experiments/sweep.sh                               # defaults: d6 and d8, 1600 steps
#   DEPTHS="4" STEPS=50 SAVE=25 bash experiments/sweep.sh   # quick test
set -eo pipefail
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
source .venv/bin/activate
DEPTHS="${DEPTHS:-6 8}"
STEPS="${STEPS:-1600}"     # 1600 steps x 262K tokens ~ 420M tokens per run
SAVE="${SAVE:-200}"        # one checkpoint (= one data point) every SAVE steps
mkdir -p experiments/logs

while read -r -u 3 NAME MIX; do
  [[ -z "$NAME" || "$NAME" == \#* ]] && continue
  for D in $DEPTHS; do
    TAG="mix_d${D}_${NAME}"
    CK="$NANOCHAT_BASE_DIR/base_checkpoints/$TAG"
    if [ -f "$CK/model_$(printf %06d $STEPS).pt" ]; then echo "skip $TAG (done)"; continue; fi
    python -m scripts.base_train --depth=$D --max-seq-len=1024 --window-pattern=L \
        --mixture="$MIX" --num-iterations=$STEPS --warmdown-ratio=0 \
        --save-every=$SAVE --eval-every=$SAVE --sample-every=-1 \
        --device-batch-size=16 --model-tag=$TAG 2>&1 | tee experiments/logs/$TAG.log
    rm -f "$CK"/optim_*.pt   # optimizer states are only needed to resume training
  done
done 3< ${MIXFILE:-experiments/mixtures.txt}
