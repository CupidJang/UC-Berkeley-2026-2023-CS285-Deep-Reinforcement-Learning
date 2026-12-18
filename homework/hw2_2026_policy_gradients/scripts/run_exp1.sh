#!/usr/bin/env bash
# HW2 Exp 1 (CartPole) 8개를 하나씩 돌린다. 명령은 HW2-2026 p.5 그대로다.
# 끝난 실행(agent.pt가 있는 폴더)은 건너뛴다. 다시 부르면 남은 것부터 이어 간다.
#   bash homework/hw2_2026_policy_gradients/scripts/run_exp1.sh
# 실행마다 출력은 exp/<이름>.out, 진행은 표준 출력에 한 줄씩.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
HW="$ROOT/homework/hw2_2026_policy_gradients"
mkdir -p "$HW/exp"
runs=(
  "cartpole|-b 1000"
  "cartpole_rtg|-b 1000 -rtg"
  "cartpole_na|-b 1000 -na"
  "cartpole_rtg_na|-b 1000 -rtg -na"
  "cartpole_lb|-b 4000"
  "cartpole_lb_rtg|-b 4000 -rtg"
  "cartpole_lb_na|-b 4000 -na"
  "cartpole_lb_rtg_na|-b 4000 -rtg -na"
)
for r in "${runs[@]}"; do
  name="${r%%|*}"; flags="${r#*|}"
  if compgen -G "$HW/exp/CartPole-v0_${name}_sd1_*/agent.pt" >/dev/null; then echo "[skip] $name"; continue; fi
  echo "[start $(date +%H:%M:%S)] $name ($flags)"
  # shellcheck disable=SC2086
  if bash "$ROOT/tools/run.sh" hw2_2026_policy_gradients src/scripts/run.py \
      --env_name CartPole-v0 -n 100 $flags --exp_name "$name" > "$HW/exp/${name}.out" 2>&1; then
    echo "[done  $(date +%H:%M:%S)] $name"
  else
    echo "[FAIL  $(date +%H:%M:%S)] $name (exp/${name}.out)"
  fi
done
