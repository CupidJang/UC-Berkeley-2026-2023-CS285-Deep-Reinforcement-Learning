#!/usr/bin/env bash
# 모든 과제가 함께 쓰는 가상환경 하나(저장소 맨 위 .venv)를 만든다. 버전은 pyproject.toml·uv.lock에 있다.
#   bash tools/setup_env.sh          # 노트북: CPU판 torch
#   bash tools/setup_env.sh --gpu    # Kaggle 등 GPU: CUDA판 torch(같은 버전, PyPI)
# 하는 일
#   1. box2d-py 빌드에 필요한 swig를 uv tool로 둔다(sudo 불필요).
#   2. uv sync. torch는 pyproject의 pytorch-cpu 소스, --gpu면 그 소스를 무시한다(--no-sources).
#   3. gym 0.25.2의 hopper.xml·walker2d.xml을 tools/mujoco_xml_local/의 것으로 바꾼다.
#      원본은 "global coordinates"를 써서 MuJoCo 3.x가 읽지 못한다. MuJoCo 2.2.0으로 읽어 다시 저장한 파일이다.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
UV="$(command -v uv || echo ~/.local/bin/uv)"
CAP=(); command -v systemd-run >/dev/null && [ -d /run/systemd/system ] && CAP=(systemd-run --user --scope -q -p MemoryMax=1200M)

command -v swig >/dev/null || "$UV" tool install -q "swig==4.0.2"
if [ "${1:-}" = "--gpu" ]; then "${CAP[@]}" "$UV" sync -q --no-sources; else "${CAP[@]}" "$UV" sync -q; fi

GA="$("$ROOT/.venv/bin/python" -c 'import gym, os; print(os.path.join(os.path.dirname(gym.__file__), "envs", "mujoco", "assets"))' 2>/dev/null | tail -1)"
for f in hopper.xml walker2d.xml; do
  [ -e "$GA/$f.orig" ] || cp "$GA/$f" "$GA/$f.orig"
  cp "$ROOT/tools/mujoco_xml_local/$f" "$GA/$f"
done
"$ROOT/.venv/bin/python" -c "
import warnings; warnings.filterwarnings('ignore')
import torch, gym, mujoco
for e in ('Hopper-v4', 'Walker2d-v4'): gym.make(e).reset(seed=0)
print('ok: torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| mujoco', mujoco.__version__, '| gym', gym.__version__)"
