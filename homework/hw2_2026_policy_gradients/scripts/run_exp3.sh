#!/usr/bin/env bash
# HW2 Exp 3 (LunarLander-v2, GAE)를 λ ∈ {0, 0.95, 0.98, 0.99, 1}로 하나씩 돌린다. 명령은 HW2-2026 p.8 그대로다.
# 끝난 실행(agent.pt가 있는 폴더)은 건너뛴다.
#   bash homework/hw2_2026_policy_gradients/scripts/run_exp3.sh            # 씨앗 1
#   SEED=2 bash homework/hw2_2026_policy_gradients/scripts/run_exp3.sh     # 가장 좋은 실행이 150을 못 넘을 때 다른 씨앗
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
HW="$ROOT/homework/hw2_2026_policy_gradients"
SEED="${SEED:-1}"
mkdir -p "$HW/exp"
COMMON="--ep_len 1000 --discount 0.99 -n 200 -b 2000 -eb 2000 -l 3 -s 128 -lr 0.001 --use_reward_to_go --use_baseline"
for lam in 0 0.95 0.98 0.99 1; do
  name="lunar_lander_lambda${lam}"
  if compgen -G "$HW/exp/LunarLander-v2_${name}_sd${SEED}_*/agent.pt" >/dev/null; then echo "[skip] $name sd$SEED"; continue; fi
  echo "[start $(date +%H:%M:%S)] $name sd$SEED"
  # shellcheck disable=SC2086
  if bash "$ROOT/tools/run.sh" hw2_2026_policy_gradients src/scripts/run.py \
      --env_name LunarLander-v2 $COMMON --gae_lambda "$lam" --seed "$SEED" --exp_name "$name" > "$HW/exp/${name}_sd${SEED}.out" 2>&1; then
    echo "[done  $(date +%H:%M:%S)] $name sd$SEED"
  else
    echo "[FAIL  $(date +%H:%M:%S)] $name sd$SEED (exp/${name}_sd${SEED}.out)"
  fi
done
