#!/usr/bin/env bash
# HW2 Exp 2 (HalfCheetah)를 하나씩 돌린다. 앞의 둘은 HW2-2026 p.7 명령 그대로, 뒤의 둘은 "-bgs나 -blr를 줄인" 비교 실험이다.
# 끝난 실행(agent.pt가 있는 폴더)은 건너뛴다. 실행당 약 9분(노트북 CPU).
#   bash homework/hw2_2026_policy_gradients/scripts/run_exp2.sh            # 씨앗 1
#   SEED=2 bash homework/hw2_2026_policy_gradients/scripts/run_exp2.sh     # baseline이 300을 못 넘을 때 다른 씨앗
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
HW="$ROOT/homework/hw2_2026_policy_gradients"
SEED="${SEED:-1}"
mkdir -p "$HW/exp"
COMMON="-n 100 -b 5000 -eb 3000 -rtg --discount 0.95 -lr 0.01"
runs=(
  "cheetah_baseline|--use_baseline -blr 0.01 -bgs 5"
  "cheetah|"
  "cheetah_baseline_bgs1|--use_baseline -blr 0.01 -bgs 1"
  "cheetah_baseline_blr0.001|--use_baseline -blr 0.001 -bgs 5"
)
for r in "${runs[@]}"; do
  name="${r%%|*}"; flags="${r#*|}"
  if compgen -G "$HW/exp/HalfCheetah-v4_${name}_sd${SEED}_*/agent.pt" >/dev/null; then echo "[skip] $name sd$SEED"; continue; fi
  echo "[start $(date +%H:%M:%S)] $name sd$SEED ($flags)"
  # shellcheck disable=SC2086
  if bash "$ROOT/tools/run.sh" hw2_2026_policy_gradients src/scripts/run.py \
      --env_name HalfCheetah-v4 $COMMON $flags --seed "$SEED" --exp_name "$name" > "$HW/exp/${name}_sd${SEED}.out" 2>&1; then
    echo "[done  $(date +%H:%M:%S)] $name sd$SEED"
  else
    echo "[FAIL  $(date +%H:%M:%S)] $name sd$SEED (exp/${name}_sd${SEED}.out)"
  fi
done
