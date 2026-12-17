#!/usr/bin/env bash
# Sudoku aFMLM distillation (configs/recipes/sudoku_<difficulty>_afmlm.yaml).
#
#   DIFFICULTY  easy | medium | hard
#   ORDER       topk  soft cosine Top-K confidence scheduler (default)
#               eb    soft entropy-bounded scheduler (gamma=0.01, T=0.001, A=12)
#               sync  synchronous scheduler (k = 1)
#
# Paper setting: PSD with local-time clock loss, source curriculum every 2k
# steps, global batch 256, 20k steps, LR 3e-4, weight decay 0.1.  The
# diagonal fraction (0.5 easy, 0.35 medium/hard) and the medium off-diagonal
# time sampler (logit-normal) differ per difficulty and live in the recipes.
#
#   DIFFICULTY=hard TEACHER=.../teacher.ckpt ORDER=topk NGPU=2 bash scripts/train/sudoku_afmlm.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
DIFFICULTY=${DIFFICULTY:?easy, medium or hard}
TEACHER=${TEACHER:?set TEACHER to the Sudoku aFLM teacher checkpoint}
ORDER=${ORDER:-topk}
NGPU=${NGPU:-2}
GLOBAL_BATCH=${GLOBAL_BATCH:-256}
NAME=${NAME:-sudoku_${DIFFICULTY}_afmlm_${ORDER}}
DATA=${DATA:-$ROOT/data/sudoku_$DIFFICULTY}
OUT=${OUT:-$ROOT/outputs/$NAME}
case $ORDER in
  topk) SCHED=() ;;
  eb)   SCHED=(algo.scheduler.order=soft_eb algo.scheduler.gate_speed=12.0
               +algo.scheduler.eb_error_proxy=confidence +algo.scheduler.eb_gamma=0.01
               +algo.scheduler.eb_temperature=0.001 +algo.scheduler.speed_floor=0.1
               +algo.scheduler.eb_rank_temperature=0.0) ;;
  sync) SCHED=(algo.scheduler.order=shared) ;;
  *) echo "ORDER must be topk, eb or sync" >&2; exit 2 ;;
esac
[[ -f $TEACHER ]] || { echo "teacher not found: $TEACHER" >&2; exit 1; }
export HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
cd "$ROOT"
exec ${PYTHON:-python} main.py --config-name recipes/sudoku_${DIFFICULTY}_afmlm \
  hydra.run.dir="$OUT" checkpointing.save_dir="$OUT" data.cache_dir="$DATA" \
  algo.teacher_path="$TEACHER" "${SCHED[@]}" \
  trainer.devices=$NGPU loader.global_batch_size=$GLOBAL_BATCH \
  loader.batch_size=$((GLOBAL_BATCH / NGPU)) trainer.max_steps=20000 \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=5000 \
  eval.generate_samples=false trainer.limit_val_batches=0 trainer.num_sanity_val_steps=0 \
  wandb.project=async-fmlm wandb.name="$NAME" \
  "$@"
