#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

MODELS="${MODELS:-RLNav MMVC MMVC_A MMCC MMCC_A}"
TRAIN_SEEDS="${TRAIN_SEEDS:-1 2}"
EVAL_SEEDS="${EVAL_SEEDS:-1}"
N_HUMAN_LIST="${N_HUMAN_LIST:-1}"
PHASES="${PHASES:-fixed_scene}"
N_EVAL_EPISODES="${N_EVAL_EPISODES:-1}"
TIME_LIMIT="${TIME_LIMIT:-10}"
DEVICE="${DEVICE:-mps}"
DRY_RUN="${DRY_RUN:-0}"
AUTOSTART="${AUTOSTART:-1}"
CHECKPOINT_MODEL="${CHECKPOINT_MODEL:-}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if command -v python3.10 >/dev/null 2>&1; then
    PYTHON_BIN="python3.10"
  elif command -v python3.11 >/dev/null 2>&1; then
    PYTHON_BIN="python3.11"
  else
    PYTHON_BIN="python3"
  fi
fi

mkdir -p tensorboard_log
mkdir -p experiment_runs
mkdir -p efficiency_result

if [[ -n "${CHECKPOINT_MODEL}" ]]; then
  EXTRA_ARGS=(--checkpoint_model "${CHECKPOINT_MODEL}")
else
  EXTRA_ARGS=()
fi

PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" "${PYTHON_BIN}" scripts/run_experiment_grid.py \
  --mode eval \
  --models $MODELS \
  --train_seeds $TRAIN_SEEDS \
  --eval_seeds $EVAL_SEEDS \
  --phases $PHASES \
  --n_human_list $N_HUMAN_LIST \
  --n_eval_episodes "${N_EVAL_EPISODES}" \
  --time_limit "${TIME_LIMIT}" \
  --autostart "${AUTOSTART}" \
  --render 0 \
  --device "${DEVICE}" \
  --dry_run "${DRY_RUN}" \
  "${EXTRA_ARGS[@]}"
