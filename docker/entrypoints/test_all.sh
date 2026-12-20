#!/usr/bin/env bash
set -euo pipefail

MODELS="${MODELS:-RLNav MMVC MMVC_A MMCC MMCC_A DWA}"
TRAIN_SEEDS="${TRAIN_SEEDS:-1}"
EVAL_SEEDS="${EVAL_SEEDS:-1 2 3}"
N_HUMAN_LIST="${N_HUMAN_LIST:-1 2 4 8}"
PHASES="${PHASES:-fixed_scene}"
N_EVAL_EPISODES="${N_EVAL_EPISODES:-25}"
TIME_LIMIT="${TIME_LIMIT:-150}"
DEVICE="${DEVICE:-cuda}"
CHECKPOINT_MODEL="${CHECKPOINT_MODEL:-}"
PROJECT_ROOT="${PROJECT_ROOT:-/opt/crowdnav}"

if [[ ! -d "$PROJECT_ROOT" ]]; then
  PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
cd "$PROJECT_ROOT"

RL_MODELS=()
RUN_DWA=0
for MODEL in $MODELS; do
  if [[ "$MODEL" == "DWA" || "$MODEL" == "dwa_policy" ]]; then
    RUN_DWA=1
  else
    RL_MODELS+=("$MODEL")
  fi
done

mkdir -p "$PROJECT_ROOT/tensorboard_log"
mkdir -p "$PROJECT_ROOT/experiment_runs"
mkdir -p "$PROJECT_ROOT/efficiency_result"

if [[ -n "$CHECKPOINT_MODEL" ]]; then
  EXTRA_ARGS=(--checkpoint_model "$CHECKPOINT_MODEL")
else
  EXTRA_ARGS=()
fi

if (( ${#RL_MODELS[@]} > 0 )); then
  PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:${PYTHONPATH}}" python scripts/run_experiment_grid.py \
    --mode eval \
    --models "${RL_MODELS[@]}" \
    --train_seeds $TRAIN_SEEDS \
    --eval_seeds $EVAL_SEEDS \
    --phases $PHASES \
    --n_human_list $N_HUMAN_LIST \
    --n_eval_episodes "$N_EVAL_EPISODES" \
    --time_limit "$TIME_LIMIT" \
    --autostart 1 \
    --render 0 \
    --device "$DEVICE" \
    --dry_run 0 \
    "${EXTRA_ARGS[@]}"
fi

if (( RUN_DWA )); then
  PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:${PYTHONPATH}}" python test_dwa.py \
    --eval_seeds $EVAL_SEEDS \
    --phases $PHASES \
    --n_human_list $N_HUMAN_LIST \
    --n_eval_episodes "$N_EVAL_EPISODES" \
    --time_limit "$TIME_LIMIT" \
    --render 0 \
    --device "$DEVICE"
fi
