#!/usr/bin/env bash
# Kaggle에서 offline으로 남긴 W&B run을 노트북 로그인 계정으로 올린다.
#   bash tools/kaggle_hw3/wandb_sync.sh <offline-run 폴더>... [-- 추가 인자]
# 로컬 wandb 0.23의 `wandb sync`는 업로드하지 못해서 uvx로 wandb 0.24.2의 `wandb beta sync`를 쓴다.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
[ $# -ge 1 ] || { sed -n '2,3p' "$0"; exit 1; }
ENTITY="$("$ROOT/.venv/bin/python" -I -c 'import wandb; print(wandb.Api().default_entity)' 2>/dev/null | tail -1)"
[ -n "$ENTITY" ] && [ "$ENTITY" != "None" ] || { echo "W&B 기본 entity를 못 읽었다(로그인 확인)"; exit 1; }
exec systemd-run --user --scope -q -p MemoryMax=700M "$HOME/.local/bin/uvx" --from wandb==0.24.2 \
  wandb beta sync --no-skip-synced -e "$ENTITY" -p hw3 "$@"
