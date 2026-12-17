#!/usr/bin/env bash
# Sudoku prescribed-schedule (algorithmic order) self-distillation
# (configs/recipes/sudoku_alg_order.yaml).
#
# Paper setting: teacher-free PSD under the singles-propagation algorithmic-order
# schedule (tau^{p_i} with p_i in [1/3, 3]), start_end_local conditioning, and
# student-only 0->s source endpoint auxiliary KL starting at 4k steps
# (32 -> 2 curriculum every 2k steps).  Global batch 256, LR 3e-4, no weight
# decay:
#   easy / medium : NOISE=1.0, STEPS=10000, NGPU=2
#   hard          : NOISE=0.1, STEPS=40000, NGPU=4
#
#   DIFFICULTY=hard NGPU=4 bash scripts/train/sudoku_afmlm_alg.sh [hydra overrides...]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DIFFICULTY=${DIFFICULTY:?easy, medium or hard}
case $DIFFICULTY in
  easy|medium) DEFAULT_NOISE=1.0; DEFAULT_STEPS=10000; DEFAULT_NGPU=2 ;;
  hard)        DEFAULT_NOISE=0.1; DEFAULT_STEPS=40000; DEFAULT_NGPU=4 ;;
  *) echo "DIFFICULTY must be easy, medium or hard" >&2; exit 2 ;;
esac
NGPU=${NGPU:-$DEFAULT_NGPU}
NOISE=${NOISE:-$DEFAULT_NOISE}
STEPS=${STEPS:-$DEFAULT_STEPS}
GLOBAL_BATCH=${GLOBAL_BATCH:-256}
NAME=${NAME:-sudoku_${DIFFICULTY}_afmlm_alg}
DATA=${DATA:-$ROOT/data/sudoku_$DIFFICULTY}
OUT=${OUT:-$ROOT/outputs/$NAME}
export HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
cd "$ROOT"
exec ${PYTHON:-python} main.py --config-name recipes/sudoku_alg_order \
  hydra.run.dir="$OUT" checkpointing.save_dir="$OUT" \
  data.difficulty="$DIFFICULTY" data.cache_dir="$DATA" \
  sampling.initial_noise_scale=$NOISE \
  trainer.devices=$NGPU loader.global_batch_size=$GLOBAL_BATCH \
  loader.batch_size=$((GLOBAL_BATCH / NGPU)) trainer.max_steps=$STEPS \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=10000 \
  wandb.project=async-fmlm wandb.name="$NAME" \
  "$@"
