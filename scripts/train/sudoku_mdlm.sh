#!/usr/bin/env bash
# Sudoku MDLM (masked diffusion) pretraining; initializes the Sudoku DF teacher.
#
# Paper setting (s-flm Sudoku recipe): 8-block DiT (hidden 512), 180 tokens,
# global batch 256, 20k steps, LR 3e-4 with 2.5k warmup, EMA 0.9999.
# The training/validation puzzles (48k/2k, data seed 42) are generated on
# first use under $DATA.
#
#   DIFFICULTY=hard NGPU=2 bash scripts/train/sudoku_mdlm.sh [hydra overrides...]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DIFFICULTY=${DIFFICULTY:?easy, medium or hard}
NGPU=${NGPU:-2}
GLOBAL_BATCH=${GLOBAL_BATCH:-256}
NAME=${NAME:-sudoku_${DIFFICULTY}_mdlm}
DATA=${DATA:-$ROOT/data/sudoku_$DIFFICULTY}
OUT=${OUT:-$ROOT/outputs/$NAME}
export HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
cd "$ROOT"
exec ${PYTHON:-python} main.py mode=train seed=1 \
  data=sudoku data.difficulty="$DIFFICULTY" data.cache_dir="$DATA" \
  model=mini model.length=180 model.dropout=0.1 algo=mdlm \
  loader.global_batch_size=$GLOBAL_BATCH loader.batch_size=$((GLOBAL_BATCH / NGPU)) \
  loader.eval_batch_size=128 loader.num_workers=8 \
  trainer.devices=$NGPU trainer.accumulate_grad_batches=1 trainer.max_steps=20000 \
  trainer.val_check_interval=20000 trainer.limit_val_batches=0 trainer.num_sanity_val_steps=0 \
  +trainer.check_val_every_n_epoch=null \
  optim.lr=3e-4 optim.weight_decay=0 lr_scheduler.num_warmup_steps=2500 \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=5000 \
  checkpointing.save_dir="$OUT" hydra.run.dir="$OUT" wandb.project=async-fmlm wandb.name="$NAME" \
  "$@"
