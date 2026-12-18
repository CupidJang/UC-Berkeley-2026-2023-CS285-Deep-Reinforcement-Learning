#!/usr/bin/env bash
# 과제 스크립트를 공용 환경(.venv)으로 실행한다. 과제 폴더로 들어가 그 과제 코드만 PYTHONPATH에 둔다.
#   bash tools/run.sh <homework 폴더 이름> <python 인자...>
#   예) bash tools/run.sh hw1_2026_imitation_learning_flow_matching src/hw1_imitation/train.py --policy-type mse
#       bash tools/run.sh hw1_2023_imitation_learning_bc_dagger cs285/scripts/run_hw1.py --help
# 과제마다 같은 이름의 패키지(cs285/, infrastructure/ 등)를 쓰므로 설치하지 않고 이렇게 실행한다. 과제 폴더 안에서 `uv run`을 쓰지 않는다.
# 기본값(바꾸려면 앞에 환경 변수를 준다)
#   노트북 보호: 메모리 상한 CS285_MEM=1200M, 스레드 4개. GPU 머신이나 systemd가 없으면 상한 없이 실행한다.
#   WANDB_MODE: wandb에 로그인돼 있으면(~/.netrc 또는 WANDB_API_KEY) online, 아니면 offline. TORCH_COMPILE_DISABLE=1(GPU에서는 0으로).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ $# -ge 2 ] || { sed -n '2,10p' "$0"; exit 1; }
HW="$ROOT/homework/$1"; shift
[ -d "$HW" ] || { echo "과제 폴더가 없다: $HW ($(ls "$ROOT/homework" | tr '\n' ' '))"; exit 1; }
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || { echo "공용 환경이 없다. 먼저: bash tools/setup_env.sh"; exit 1; }
if [ -d "$HW/src" ]; then CODE="$HW/src"; else CODE="$HW"; fi   # 2026: src/ 아래, 2023: 폴더 바로 아래 cs285/
export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"
if [ -z "${WANDB_MODE:-}" ]; then  # 로그인 전에는 offline
  if [ -n "${WANDB_API_KEY:-}" ] || grep -qs 'api.wandb.ai' "$HOME/.netrc"; then WANDB_MODE=online; else WANDB_MODE=offline; fi
fi
echo "[run.sh] WANDB_MODE=$WANDB_MODE" >&2
export WANDB_MODE TORCH_COMPILE_DISABLE="${TORCH_COMPILE_DISABLE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
cd "$HW"
if command -v systemd-run >/dev/null && [ -d /run/systemd/system ] && [ "${CS285_MEM:-1200M}" != "none" ]; then
  exec systemd-run --user --scope -q -p MemoryMax="${CS285_MEM:-1200M}" \
    -E PYTHONPATH -E WANDB_MODE -E TORCH_COMPILE_DISABLE -E OMP_NUM_THREADS -E MKL_NUM_THREADS "$PY" "$@"
fi
exec "$PY" "$@"
