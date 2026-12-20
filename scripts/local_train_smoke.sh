#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

MODELS="${MODELS:-RLNav MMVC MMVC_A MMCC MMCC_A}"
TRAIN_SEEDS="${TRAIN_SEEDS:-1 2}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-50000}"
CHECKPOINT_FREQ="${CHECKPOINT_FREQ:-10000}"
EVAL_FREQ="${EVAL_FREQ:-10000}"
N_TRAIN_ENVS="${N_TRAIN_ENVS:-1}"
N_EVAL_ENVS="${N_EVAL_ENVS:-1}"
N_STEPS="${N_STEPS:-512}"
BATCH_SIZE="${BATCH_SIZE:-128}"
DEVICE="${DEVICE:-mps}"
DRY_RUN="${DRY_RUN:-0}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if command -v python3.10 >/dev/null 2>&1; then
    PYTHON_BIN="python3.10"
  elif command -v python3.11 >/dev/null 2>&1; then
    PYTHON_BIN="python3.11"
  else
    PYTHON_BIN="python3"
  fi
fi

mkdir -p model_weight
mkdir -p tensorboard_log
mkdir -p experiment_runs

PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" "${PYTHON_BIN}" scripts/run_experiment_grid.py \
  --mode train \
  --models $MODELS \
  --train_seeds $TRAIN_SEEDS \
  --total_timesteps "${TOTAL_TIMESTEPS}" \
  --checkpoint_freq "${CHECKPOINT_FREQ}" \
  --eval_freq "${EVAL_FREQ}" \
  --n_train_envs "${N_TRAIN_ENVS}" \
  --n_eval_envs "${N_EVAL_ENVS}" \
  --n_steps "${N_STEPS}" \
  --batch_size "${BATCH_SIZE}" \
  --render 0 \
  --device "${DEVICE}" \
  --dry_run "${DRY_RUN}"
