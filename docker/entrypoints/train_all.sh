#!/usr/bin/env bash
set -euo pipefail

MODELS="${MODELS:-RLNav MMVC MMVC_A MMCC MMCC_A}"
TRAIN_SEEDS="${TRAIN_SEEDS:-1}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-3000000}"
CHECKPOINT_FREQ="${CHECKPOINT_FREQ:-250000}"
EVAL_FREQ="${EVAL_FREQ:-250000}"
N_TRAIN_ENVS="${N_TRAIN_ENVS:-10}"
N_EVAL_ENVS="${N_EVAL_ENVS:-1}"
N_STEPS="${N_STEPS:-512}"
BATCH_SIZE="${BATCH_SIZE:-128}"
DEVICE="${DEVICE:-cuda}"

mkdir -p /opt/crowdnav/model_weight
mkdir -p /opt/crowdnav/tensorboard_log
mkdir -p /opt/crowdnav/experiment_runs

PYTHONPATH="/opt/crowdnav${PYTHONPATH:+:${PYTHONPATH}}" python scripts/run_experiment_grid.py \
  --mode train \
  --models $MODELS \
  --train_seeds $TRAIN_SEEDS \
  --total_timesteps "$TOTAL_TIMESTEPS" \
  --checkpoint_freq "$CHECKPOINT_FREQ" \
  --eval_freq "$EVAL_FREQ" \
  --n_train_envs "$N_TRAIN_ENVS" \
  --n_eval_envs "$N_EVAL_ENVS" \
  --n_steps "$N_STEPS" \
  --batch_size "$BATCH_SIZE" \
  --render 0 \
  --device "$DEVICE" \
  --dry_run 0
