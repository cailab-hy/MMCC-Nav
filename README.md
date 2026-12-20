# MMCC-Nav

A training and evaluation pipeline for multi-model crowd navigation in simulation.
Navigation policies based on reinforcement learning (RL), imitation learning (IL), and preference learning are trained and evaluated inside Docker.

---

## Device overview

| Runtime | Device | How to select |
|---|---|---|
| Native Python on Apple Silicon | `mps` | Pass `--device mps` on the CLI |
| Mac / local Docker | `cpu` | Use the CPU compose files |
| Linux NVIDIA Docker | `cuda` | Use the CUDA compose files with `gpus: all` |

> Using MPS from inside a Docker container is not supported.

---

## Compose files

| Purpose | Compose file | Service | Dockerfile | Device |
|---|---|---|---|---|
| Local CPU training smoke run | `docker-compose.train.local.yml` | `train` | `docker/Dockerfile.cpu` | `cpu` |
| Local CPU evaluation smoke run | `docker-compose.test.local.yml` | `test` | `docker/Dockerfile.cpu` | `cpu` |
| Linux NVIDIA training | `docker-compose.train.yml` | `train` | `docker/Dockerfile.cuda` | `cuda` |
| Linux NVIDIA evaluation | `docker-compose.test.yml` | `test` | `docker/Dockerfile.cuda` | `cuda` |

---

## Build

**Local CPU:**

```bash
docker compose -f docker-compose.train.local.yml build
docker compose -f docker-compose.test.local.yml build
```

**Linux NVIDIA:**

```bash
docker compose -f docker-compose.train.yml build
docker compose -f docker-compose.test.yml build
```

---

## Run

The default command is `compose up --build`. To remove the container as soon as it exits, use `run --rm` instead.

### Local CPU: training smoke run

```bash
MODELS="RLNav MMVC MMVC_A MMCC MMCC_A" TRAIN_SEEDS=1 TOTAL_TIMESTEPS=16 CHECKPOINT_FREQ=16 EVAL_FREQ=1000 \
N_TRAIN_ENVS=1 N_EVAL_ENVS=1 N_STEPS=16 BATCH_SIZE=8 \
docker compose -f docker-compose.train.local.yml up --build
```

### Local CPU: evaluation smoke run

```bash
MODELS="RLNav MMVC MMVC_A MMCC MMCC_A" TRAIN_SEEDS=1 EVAL_SEEDS=1 N_HUMAN_LIST=1 N_EVAL_EPISODES=1 TIME_LIMIT=10 \
docker compose -f docker-compose.test.local.yml up --build
```

### Linux NVIDIA: training smoke run

```bash
TOTAL_TIMESTEPS=16 N_TRAIN_ENVS=1 N_EVAL_ENVS=1 N_STEPS=16 BATCH_SIZE=8 \
MODELS="RLNav MMVC MMVC_A MMCC MMCC_A" TRAIN_SEEDS=1 CHECKPOINT_FREQ=16 EVAL_FREQ=1000 \
docker compose -f docker-compose.train.yml up --build
```

### Linux NVIDIA: evaluation smoke run

```bash
MODELS="RLNav MMVC MMVC_A MMCC MMCC_A" TRAIN_SEEDS=1 EVAL_SEEDS=1 N_HUMAN_LIST=1 N_EVAL_EPISODES=1 TIME_LIMIT=10 \
docker compose -f docker-compose.test.yml up --build
```

### Linux NVIDIA: checkpoint evaluation

```bash
CHECKPOINT_MODEL="{model}_3000000_steps.zip" \
MODELS="MMVC MMVC_A MMCC MMCC_A" TRAIN_SEEDS="1 2 3" EVAL_SEEDS="1 2 3" TIME_LIMIT=300 \
docker compose -f docker-compose.test.yml up --build
```

`CHECKPOINT_MODEL` supports the template fields `{model}`, `{train_seed}`, `{eval_seed}`, and `{phase}`.
A relative name is looked up under `model_weight/{MODEL}/seed_{TRAIN_SEED}/checkpoint/`.
For example, with `MMCC`, `train_seed=1`, and `CHECKPOINT_MODEL="{model}_3000000_steps.zip"`,
the file evaluated is `model_weight/MMCC/seed_1/checkpoint/MMCC_3000000_steps.zip`.

---

## Execution chain inside the container

**Training** (`docker-compose.train*.yml` → service `train`):

```
bash docker/entrypoints/train_all.sh
  └─ scripts/run_experiment_grid.py --mode train --dry_run 0
       └─ train.py  (one run per MODEL x TRAIN_SEED)
```

**Evaluation** (`docker-compose.test*.yml` → service `test`):

```
bash docker/entrypoints/test_all.sh
  └─ scripts/run_experiment_grid.py --mode eval --dry_run 0
       └─ test.py  (one run per MODEL x TRAIN_SEED x EVAL_SEED x PHASE x N_HUMAN_LIST)
```

### Defaults for a full training run (device: `cuda`)

| Variable | Default |
|---|---|
| `MODELS` | `RLNav MMVC MMVC_A MMCC MMCC_A` |
| `TRAIN_SEEDS` | `1 2 3` |

### Defaults for a full evaluation run (phase: `fixed_scene`)

| Variable | Default |
|---|---|
| `MODELS` | `RLNav MMVC MMVC_A MMCC MMCC_A` |
| `TRAIN_SEEDS` | `1 2 3` |
| `EVAL_SEEDS` | `1 2 3` |
| `N_HUMAN_LIST` | `1 2 4 8` |

---

## Output locations

Results are written to the host through volume mounts.

```
model_weight/
tensorboard_log/
experiment_runs/
efficiency_result/
```

### Training outputs

```
model_weight/{MODEL}/seed_{TRAIN_SEED}/Last.zip
model_weight/{MODEL}/seed_{TRAIN_SEED}/Last.meta.json
model_weight/{MODEL}/seed_{TRAIN_SEED}/checkpoint/*.zip
model_weight/{MODEL}/seed_{TRAIN_SEED}/checkpoint/*.meta.json
tensorboard_log/train/{MODEL}/seed_{TRAIN_SEED}/
experiment_runs/<timestamp>/manifest.jsonl
experiment_runs/<timestamp>/run.log
experiment_runs/<timestamp>/*train*.txt
```

### Evaluation outputs

```
tensorboard_log/{MODEL}/{PHASE}/train_seed_{TRAIN_SEED}/eval_seed_{EVAL_SEED}/...
tensorboard_log/**/eval.meta.json
experiment_runs/<timestamp>/manifest.jsonl
experiment_runs/<timestamp>/run.log
experiment_runs/<timestamp>/*eval*.txt
efficiency_result/
```

---

## Running from the CLI (local Python / Apple Silicon)

To run directly in a local Python environment without Docker:

**Training:**

```bash
python train.py --extractor MMVC --seed 1 --device mps \
  --total_timesteps 3000000 --n_train_envs 10 --n_eval_envs 1 --render 0
```

**Evaluation:**

```bash
python test.py --extractor MMVC --train_seed 1 --eval_seed 1 \
  --phase fixed_scene --n_human_list 1 2 4 8 \
  --n_eval_episodes 25 --time_limit 150 --autostart 1 --render 0 --device mps
```

---

## Verification status

| Item | Status |
|---|---|
| Local CPU Docker image build | PASS |
| Container startup | PASS |
| OpenGL / headless (EGL/GLES, GLU, `pyglet<2`) | PASS |
| Invalid `cv2.findContours` mode (`-1` → `cv2.RETR_EXTERNAL`) | Patched |
| Local CPU Docker training smoke run (`RLNav`, `MMVC`, `MMCC`, `MMCC_A`; `N_STEPS=16`, `BATCH_SIZE=8`) | PASS |
| Local CPU Docker evaluation smoke run (`RLNav`, `MMVC`, `MMCC`, `MMCC_A`; 1 eval episode) | PASS |
| `MMVC_A` registry / CLI wiring | Added; Docker smoke run not yet verified |
| Linux NVIDIA Docker training / evaluation smoke run | In progress |

---

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for the full text.
