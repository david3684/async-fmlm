#!/usr/bin/env bash
# Sudoku aFLM (diffusion-forcing teacher).
# Pass MDLM=<ckpt> to optionally initialize from a Sudoku MDLM checkpoint.
#
# Paper setting: global batch 512, 20k steps, LR 3e-4 with 500 warmup, no
# weight decay, half of the rows on a shared clock, uniformly revealed clean
# cells.
#
#   DIFFICULTY=hard NGPU=2 bash scripts/train/sudoku_aflm.sh
#   DIFFICULTY=hard MDLM=.../mdlm.ckpt NGPU=2 bash scripts/train/sudoku_aflm.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DIFFICULTY=${DIFFICULTY:?easy, medium or hard}
MDLM=${MDLM:-}
NGPU=${NGPU:-2}
GLOBAL_BATCH=${GLOBAL_BATCH:-512}
WARMUP=${WARMUP:-500}
NAME=${NAME:-sudoku_${DIFFICULTY}_aflm}
DATA=${DATA:-$ROOT/data/sudoku_$DIFFICULTY}
OUT=${OUT:-$ROOT/outputs/$NAME}
MDLM_ARG=()
if [[ -n $MDLM ]]; then
  [[ -f $MDLM ]] || { echo "MDLM checkpoint not found: $MDLM" >&2; exit 1; }
  MDLM_ARG=(+algo.mdlm_init_path="$MDLM")
fi
export HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
cd "$ROOT"
exec ${PYTHON:-python} main.py mode=train seed=1 \
  data=sudoku data.difficulty="$DIFFICULTY" data.cache_dir="$DATA" \
  model=mini model.length=180 model.dropout=0.1 \
  algo=aflm algo.shared_time_fraction=0.5 algo.sample_clean=uniform \
  "${MDLM_ARG[@]}" \
  loader.global_batch_size=$GLOBAL_BATCH loader.batch_size=$((GLOBAL_BATCH / NGPU)) \
  loader.eval_batch_size=64 loader.num_workers=0 \
  trainer.devices=$NGPU trainer.accumulate_grad_batches=1 trainer.max_steps=20000 \
  trainer.precision=bf16 trainer.limit_val_batches=0 trainer.num_sanity_val_steps=0 \
  trainer.val_check_interval=20000 +trainer.check_val_every_n_epoch=null trainer.log_every_n_steps=10 \
  optim.lr=3e-4 optim.weight_decay=0 lr_scheduler.num_warmup_steps=$WARMUP \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=5000 \
  checkpointing.save_dir="$OUT" hydra.run.dir="$OUT" wandb.project=async-fmlm wandb.name="$NAME" \
  "$@"
