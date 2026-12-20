# MMCC-Nav

멀티 모델 군중 내비게이션 시뮬레이션 학습/평가 파이프라인.
강화학습(RL), 모방학습(IL), 선호학습(Preference Learning) 기반 내비게이션 정책을 Docker 환경에서 학습하고 평가한다.

---

## 디바이스 경로 요약

| 실행 환경 | 디바이스 | 진입 방법 |
|---|---|---|
| Silicon Mac 네이티브 Python | `mps` | CLI 인자로 `--device mps` 전달 |
| Mac/local Docker | `cpu` | CPU compose 사용 |
| Linux NVIDIA Docker | `cuda` | CUDA compose + `gpus: all` |

> Docker 컨테이너 내부에서 MPS를 사용하는 경로는 지원하지 않는다.

---

## Compose 파일 구성

| 목적 | Compose 파일 | 서비스 | Dockerfile | 디바이스 |
|---|---|---|---|---|
| 로컬 CPU 학습 smoke | `docker-compose.train.local.yml` | `train` | `docker/Dockerfile.cpu` | `cpu` |
| 로컬 CPU 평가 smoke | `docker-compose.test.local.yml` | `test` | `docker/Dockerfile.cpu` | `cpu` |
| Linux NVIDIA 학습 | `docker-compose.train.yml` | `train` | `docker/Dockerfile.cuda` | `cuda` |
| Linux NVIDIA 평가 | `docker-compose.test.yml` | `test` | `docker/Dockerfile.cuda` | `cuda` |

---

## 빌드

**로컬 CPU:**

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

## 실행

기본 실행 명령은 `compose up --build`다. 컨테이너를 실행 후 즉시 삭제하려면 `run --rm`을 사용할 수 있다.

### 로컬 CPU — 학습 smoke

```bash
MODELS="RLNav MMVC MMVC_A MMCC MMCC_A" TRAIN_SEEDS=1 TOTAL_TIMESTEPS=16 CHECKPOINT_FREQ=16 EVAL_FREQ=1000 \
N_TRAIN_ENVS=1 N_EVAL_ENVS=1 N_STEPS=16 BATCH_SIZE=8 \
docker compose -f docker-compose.train.local.yml up --build
```

### 로컬 CPU — 평가 smoke

```bash
MODELS="RLNav MMVC MMVC_A MMCC MMCC_A" TRAIN_SEEDS=1 EVAL_SEEDS=1 N_HUMAN_LIST=1 N_EVAL_EPISODES=1 TIME_LIMIT=10 \
docker compose -f docker-compose.test.local.yml up --build
```

### Linux NVIDIA — 학습 smoke

```bash
TOTAL_TIMESTEPS=16 N_TRAIN_ENVS=1 N_EVAL_ENVS=1 N_STEPS=16 BATCH_SIZE=8 \
MODELS="RLNav MMVC MMVC_A MMCC MMCC_A" TRAIN_SEEDS=1 CHECKPOINT_FREQ=16 EVAL_FREQ=1000 \
docker compose -f docker-compose.train.yml up --build
```

### Linux NVIDIA — 평가 smoke

```bash
MODELS="RLNav MMVC MMVC_A MMCC MMCC_A" TRAIN_SEEDS=1 EVAL_SEEDS=1 N_HUMAN_LIST=1 N_EVAL_EPISODES=1 TIME_LIMIT=10 \
docker compose -f docker-compose.test.yml up --build
```

### Linux NVIDIA — checkpoint 평가

```bash
CHECKPOINT_MODEL="{model}_3000000_steps.zip" \
MODELS="MMVC MMVC_A MMCC MMCC_A" TRAIN_SEEDS="1 2 3" EVAL_SEEDS="1 2 3" TIME_LIMIT=300 \
docker compose -f docker-compose.test.yml up --build
```

`CHECKPOINT_MODEL`은 `{model}`, `{train_seed}`, `{eval_seed}`, `{phase}` 템플릿 필드를 지원한다.
상대 이름을 주면 `model_weight/{MODEL}/seed_{TRAIN_SEED}/checkpoint/` 아래에서 찾는다.
예를 들어 `MMCC`, `train_seed=1`, `CHECKPOINT_MODEL="{model}_3000000_steps.zip"`이면
`model_weight/MMCC/seed_1/checkpoint/MMCC_3000000_steps.zip`을 평가한다.

---

## 컨테이너 내부 실행 체인

**학습** (`docker-compose.train*.yml` → 서비스 `train`):

```
bash docker/entrypoints/train_all.sh
  └─ scripts/run_experiment_grid.py --mode train --dry_run 0
       └─ train.py  (MODEL x TRAIN_SEED 조합별 실행)
```

**평가** (`docker-compose.test*.yml` → 서비스 `test`):

```
bash docker/entrypoints/test_all.sh
  └─ scripts/run_experiment_grid.py --mode eval --dry_run 0
       └─ test.py  (MODEL x TRAIN_SEED x EVAL_SEED x PHASE x N_HUMAN_LIST 조합별 실행)
```

### 학습 전체 실행 기본값 (디바이스: `cuda`)

| 변수 | 기본값 |
|---|---|
| `MODELS` | `RLNav MMVC MMVC_A MMCC MMCC_A` |
| `TRAIN_SEEDS` | `1 2 3` |

### 평가 전체 실행 기본값 (phase: `fixed_scene`)

| 변수 | 기본값 |
|---|---|
| `MODELS` | `RLNav MMVC MMVC_A MMCC MMCC_A` |
| `TRAIN_SEEDS` | `1 2 3` |
| `EVAL_SEEDS` | `1 2 3` |
| `N_HUMAN_LIST` | `1 2 4 8` |

---

## 산출물 위치

결과는 volume mount를 통해 host에 자동으로 남는다.

```
model_weight/
tensorboard_log/
experiment_runs/
efficiency_result/
```

### 학습 산출물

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

### 평가 산출물

```
tensorboard_log/{MODEL}/{PHASE}/train_seed_{TRAIN_SEED}/eval_seed_{EVAL_SEED}/...
tensorboard_log/**/eval.meta.json
experiment_runs/<timestamp>/manifest.jsonl
experiment_runs/<timestamp>/run.log
experiment_runs/<timestamp>/*eval*.txt
efficiency_result/
```

---

## CLI 직접 실행 (로컬 Python 환경 / Silicon Mac)

Docker를 사용하지 않고 로컬 Python 환경에서 직접 실행하는 경우.

**학습:**

```bash
python train.py --extractor MMVC --seed 1 --device mps \
  --total_timesteps 3000000 --n_train_envs 10 --n_eval_envs 1 --render 0
```

**평가:**

```bash
python test.py --extractor MMVC --train_seed 1 --eval_seed 1 \
  --phase fixed_scene --n_human_list 1 2 4 8 \
  --n_eval_episodes 25 --time_limit 150 --autostart 1 --render 0 --device mps
```

---

## 현재 검증 상태

| 항목 | 상태 |
|---|---|
| 로컬 CPU Docker 이미지 빌드 | PASS |
| 컨테이너 기동 | PASS |
| OpenGL/headless (EGL/GLES, GLU, `pyglet<2`) | PASS |
| `cv2.findContours` 잘못된 모드 (`-1` → `cv2.RETR_EXTERNAL`) | 패치 완료 |
| 로컬 CPU Docker 학습 smoke (`RLNav`, `MMVC`, `MMCC`, `MMCC_A`; `N_STEPS=16`, `BATCH_SIZE=8`) | PASS |
| 로컬 CPU Docker 평가 smoke (`RLNav`, `MMVC`, `MMCC`, `MMCC_A`; 1 eval episode) | PASS |
| `MMVC_A` registry/CLI 연결 | 추가됨, Docker smoke는 별도 검증 필요 |
| Linux NVIDIA Docker 학습/평가 smoke | 검증 중 |
