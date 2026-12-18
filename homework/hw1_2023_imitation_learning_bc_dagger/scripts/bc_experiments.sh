#!/usr/bin/env bash
# 2023 HW1 §3 BC 실험 실행기(저장소 맨 위에서). stdout은 results/logs/<이름>.log에 남고, 표·그림은 scripts/bc_report.py가 만든다.
#
#   bash homework/hw1_2023_imitation_learning_bc_dagger/scripts/bc_experiments.sh table            # §3.1: 네 환경 × 시드 1·2·3
#   bash homework/hw1_2023_imitation_learning_bc_dagger/scripts/bc_experiments.sh sweep <Env> <인자> <값...>
#        예: ... sweep Ant num_agent_train_steps_per_iter 100 300 1000 3000 10000                    # §3.2
#
set -euo pipefail
HW=hw1_2023_imitation_learning_bc_dagger
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
OUT="$ROOT/homework/$HW/results/logs"
mkdir -p "$OUT"

run() {  # run <로그 이름> <run_hw1 인자...>
  local name="$1"; shift
  if [ -s "$OUT/$name.log" ] && grep -q "Done logging" "$OUT/$name.log"; then
    echo "skip $name (이미 있음)"; return 0
  fi
  local t0=$SECONDS
  WANDB_MODE=disabled bash "$ROOT/tools/run.sh" "$HW" cs285/scripts/run_hw1.py "$@" > "$OUT/$name.log" 2>&1 \
    || { echo "FAIL $name (로그: $OUT/$name.log)"; return 1; }
  echo "$name: $(grep -E '^Eval_AverageReturn' "$OUT/$name.log" | tail -1) ($((SECONDS - t0))초)"
}

bc_args() {  # bc_args <Env>
  echo --expert_policy_file "cs285/policies/experts/$1.pkl" --expert_data "cs285/expert_data/expert_data_$1-v4.pkl" \
       --env_name "$1-v4" --exp_name "bc_$1" --n_iter 1 --video_log_freq -1 --eval_batch_size 5000
}

case "${1:-}" in
  table)
    for env in Ant HalfCheetah Hopper Walker2d; do
      for seed in 1 2 3; do
        # shellcheck disable=SC2046
        run "table_${env}_s${seed}" $(bc_args "$env") --seed "$seed"
      done
    done ;;
  sweep)
    env="$2"; param="$3"; shift 3
    for v in "$@"; do
      for seed in 1 2 3; do
        # shellcheck disable=SC2046
        run "sweep_${env}_${param}_${v}_s${seed}" $(bc_args "$env") --"$param" "$v" --seed "$seed"
      done
    done ;;
  actmean)  # actmean <Env> <스텝 수...>: 평균 행동(--act_mean). 같은 시드의 sweep_*_num_agent_train_steps_per_iter_* 로그(샘플 행동)와 짝을 이룬다
    env="$2"; shift 2
    for v in "$@"; do
      for seed in 1 2 3; do
        # shellcheck disable=SC2046
        run "actmean_${env}_steps${v}_s${seed}" $(bc_args "$env") --num_agent_train_steps_per_iter "$v" --act_mean --seed "$seed"
      done
    done ;;
  dagger)  # dagger <Env>: DAgger 10회, 샘플 행동과 평균 행동(--act_mean) 각각 시드 1·2·3
    env="$2"
    for mode in sample mean; do
      extra=""; [ "$mode" = mean ] && extra="--act_mean"
      for seed in 1 2 3; do
        # shellcheck disable=SC2046,SC2086
        run "dagger_${env}_${mode}_s${seed}" $(bc_args "$env") --n_iter 10 --do_dagger --exp_name "dagger_$env" $extra --seed "$seed"
      done
    done ;;
  *) sed -n '2,10p' "$0"; exit 1 ;;
esac
