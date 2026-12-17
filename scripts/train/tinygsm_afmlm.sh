#!/usr/bin/env bash
# TinyGSM aFMLM distillation (configs/recipes/tinygsm_afmlm.yaml).
#
#   ORDER   eb    soft entropy-bounded scheduler (paper default)
#           topk  soft cosine Top-K confidence scheduler
#           sync  synchronous scheduler (all tokens share k = 1)
#   SOURCE  rollout      sources from an aFLM teacher / student rollout
#           interpolant  per-token interpolation sources (ablation)
#   NOISE   initial-noise scale of the student (x_0 = NOISE * N(0, I))
#
# Paper setting: global batch 128 (4 GPUs x 16 x 2), PSD with a 2-step
# composition target, 50% diagonal examples, log-speed clock loss, source
# curriculum every 2k steps, source endpoint auxiliary loss, no weight decay.
#
#   TEACHER=.../teacher.ckpt NGPU=4 ORDER=eb NOISE=0.1 bash scripts/train/tinygsm_afmlm.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
TEACHER=${TEACHER:?set TEACHER to the aFLM teacher checkpoint}
ORDER=${ORDER:-eb}
SOURCE=${SOURCE:-rollout}
NOISE=${NOISE:-0.1}
WD=${WD:-0}
STEPS=${STEPS:-200000}
NGPU=${NGPU:-4}
ACCUM=${ACCUM:-$((8 / NGPU > 0 ? 8 / NGPU : 1))}
GLOBAL_BATCH=${GLOBAL_BATCH:-128}
BATCH=$((GLOBAL_BATCH / (NGPU * ACCUM)))
NAME=${NAME:-tinygsm_afmlm_${ORDER}_${SOURCE}_noise${NOISE}}
DATA=${DATA:-$ROOT/data/tinygsm}
OUT=${OUT:-$ROOT/outputs/$NAME}
case $ORDER in
  eb) SCHED=() ;;
  topk) SCHED=(algo.scheduler.order=adaptive_confidence algo.scheduler.soft_budget=true
               algo.scheduler.budget=cosine algo.scheduler.gate_width=0.5) ;;
  sync) SCHED=(algo.scheduler.order=shared) ;;
  *) echo "ORDER must be eb, topk or sync" >&2; exit 2 ;;
esac
case $SOURCE in
  rollout) SRC=() ;;
  interpolant) SRC=(algo.source_mode=interpolant algo.source_rollout_stage_steps=0
                    algo.source_endpoint_aux_weight=0 algo.shared_time_fraction=1.0) ;;
  *) echo "SOURCE must be rollout or interpolant" >&2; exit 2 ;;
esac
[[ -f $TEACHER ]] || { echo "teacher not found: $TEACHER" >&2; exit 1; }
export HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
cd "$ROOT"
exec ${PYTHON:-python} main.py --config-name recipes/tinygsm_afmlm \
  hydra.run.dir="$OUT" checkpointing.save_dir="$OUT" data.cache_dir="$DATA" \
  eval.gsm8k_samples_dir="$OUT/samples" eval.generated_samples_path="$OUT/samples.json" \
  algo.teacher_path="$TEACHER" "${SCHED[@]}" "${SRC[@]}" \
  sampling.initial_noise_scale=$NOISE optim.weight_decay=$WD \
  trainer.devices=$NGPU loader.batch_size=$BATCH trainer.accumulate_grad_batches=$ACCUM \
  loader.global_batch_size=$GLOBAL_BATCH trainer.max_steps=$STEPS \
  trainer.val_check_interval=$((5000 * ACCUM)) \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=10000 \
  wandb.project=async-fmlm wandb.name="$NAME" \
  "$@"
