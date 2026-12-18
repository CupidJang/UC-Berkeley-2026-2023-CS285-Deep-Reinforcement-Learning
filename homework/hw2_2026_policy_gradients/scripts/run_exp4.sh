#!/usr/bin/env bash
# HW2 Exp 4 (InvertedPendulum-v4)를 하나씩 돌린다. 첫 줄은 HW2-2026 p.9의 기본 설정이고, 아래에 튜닝한 설정을 붙여 간다.
# 줄 형식: "exp 이름|인자|씨앗 목록". 끝난 실행(agent.pt가 있는 폴더)은 건너뛴다.
#   bash homework/hw2_2026_policy_gradients/scripts/run_exp4.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
HW="$ROOT/homework/hw2_2026_policy_gradients"
mkdir -p "$HW/exp"
runs=(
  "pendulum|-n 100 -b 5000 -eb 1000|1"
  "pendulum_b1000_rtg_na_g0.95|-n 100 -b 1000 -eb 1000 -rtg -na --discount 0.95|1 2 3 4 5"
)
for r in "${runs[@]}"; do
  IFS="|" read -r name flags seeds <<< "$r"
  for SEED in $seeds; do
    if compgen -G "$HW/exp/InvertedPendulum-v4_${name}_sd${SEED}_*/agent.pt" >/dev/null; then echo "[skip] $name sd$SEED"; continue; fi
    echo "[start $(date +%H:%M:%S)] $name sd$SEED ($flags)"
    # shellcheck disable=SC2086
    if bash "$ROOT/tools/run.sh" hw2_2026_policy_gradients src/scripts/run.py \
        --env_name InvertedPendulum-v4 $flags --seed "$SEED" --exp_name "$name" > "$HW/exp/${name}_sd${SEED}.out" 2>&1; then
      echo "[done  $(date +%H:%M:%S)] $name sd$SEED"
    else
      echo "[FAIL  $(date +%H:%M:%S)] $name sd$SEED (exp/${name}_sd${SEED}.out)"
    fi
  done
done
