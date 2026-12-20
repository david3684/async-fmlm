#!/usr/bin/env bash
# TinyGSM asynchronous flow language model (aFLM teacher).
# Pass MDLM=<ckpt> to optionally initialize from an MDLM checkpoint.
#
# Paper setting: global batch 512, 250k steps (the 80k checkpoint is the
# teacher used for distillation), LR 3e-4 with 2.5k warmup, no weight decay,
# half of the rows on a shared clock, uniformly revealed clean tokens
# (4 GPUs x 64 sequences x 2 accumulation steps).  Every 5000
# micro-batches the first 128 GSM8K test problems are decoded with the
# synchronous 32-step sampler and with the EB scheduler.
#
#   NGPU=4 bash scripts/train/tinygsm_aflm.sh [hydra overrides...]
#   MDLM=checkpoints/tinygsm_mdlm.ckpt NGPU=4 bash scripts/train/tinygsm_aflm.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
NGPU=${NGPU:-4}
ACCUM=${ACCUM:-$((8 / NGPU > 0 ? 8 / NGPU : 1))}
GLOBAL_BATCH=${GLOBAL_BATCH:-512}
BATCH=$((GLOBAL_BATCH / (NGPU * ACCUM)))
NAME=${NAME:-tinygsm_aflm}
MDLM=${MDLM:-}
DATA=${DATA:-$ROOT/data/tinygsm}
OUT=${OUT:-$ROOT/outputs/$NAME}
MDLM_ARG=()
if [[ -n $MDLM ]]; then
  [[ -f $MDLM ]] || { echo "MDLM checkpoint not found: $MDLM" >&2; exit 1; }
  MDLM_ARG=(algo.init_mdlm_ckpt_path="$MDLM")
fi
export HYDRA_FULL_ERROR=1 PYTHONUNBUFFERED=1
cd "$ROOT"
exec ${PYTHON:-python} main.py mode=train seed=1 \
  data=tinygsm data.cache_dir="$DATA" model=small model.length=512 \
  algo=aflm algo.shared_time_fraction=0.5 algo.sample_clean=uniform \
  "${MDLM_ARG[@]}" \
  loader.global_batch_size=$GLOBAL_BATCH loader.batch_size=$BATCH loader.eval_batch_size=16 \
  loader.num_workers=4 strategy.find_unused_parameters=false training.antithetic_sampling=True \
  trainer.devices=$NGPU trainer.accumulate_grad_batches=$ACCUM trainer.max_steps=250000 \
  trainer.precision=bf16 trainer.val_check_interval=5000 trainer.limit_val_batches=1 \
  trainer.num_sanity_val_steps=0 +trainer.check_val_every_n_epoch=null \
  optim.lr=3e-4 optim.weight_decay=0 lr_scheduler.num_warmup_steps=2500 \
  sampling.steps=[32] +eval.gsm8k_test_n=128 +eval.gsm8k_exec_timeout=5.0 \
  'eval.gsm8k_scheduler_spec={order: soft_eb, eb_error_proxy: confidence, eb_gamma: 3.0, eb_temperature: 0.3, speed_floor: 0.1, gate_speed: 24.0, eb_rank_temperature: 0.0}' \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=10000 \
  checkpointing.save_dir="$OUT" hydra.run.dir="$OUT" wandb.project=async-fmlm wandb.name="$NAME" \
  "$@"
