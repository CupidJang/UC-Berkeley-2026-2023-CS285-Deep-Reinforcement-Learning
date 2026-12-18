# HW1 (Spring 2026): Push-T imitation learning, MSE policy vs flow matching policy

[English](README.en.md) | **한국어**

핵심 `TODO`(policy 두 개와 학습 루프)는 직접 구현했고, 그래프·재평가 스크립트와 README는 Claude와 함께 만들었다.

- 과제: Push-T(블록을 T자 목표에 밀어 넣기)에서 human demonstration으로 action chunk(K = 8)를 내는 policy를 학습한다. ① MSE regression policy(기준 보상 0.5), ② flow matching policy(기준 0.7).
- 관측: 5차원 state `[x_agent, y_agent, x_block, y_block, θ_block]`(속도 없음). 행동: agent 목표 위치 2차원. 둘 다 데이터 평균·표준편차로 정규화한다.
- 보상: `clip(coverage / 0.95, 0, 1)`. `eval/mean_reward`는 100 episode 각각의 최대 보상의 평균이고, 성공률이 아니다. 성공은 coverage 95% 초과(보상 1, episode 종료).

## 결과 요약

| | MSE | Flow matching (n = 10) |
|---|---|---|
| W&B 평가 최고 / 마지막 | 0.664 (70k) / 0.648 | 0.818 / 0.818 (75.6k, 끝까지 상승 중) |
| checkpoint 재평가 평균 최대 보상 | 0.664 (deterministic) | 0.819 ± 0.030 (noise seed 3개) |
| 성공 / 100 | 9 | 12 · 14 · 14 |
| 최대 보상 0.8 이상 / 100 | 55 | 73 · 75 · 79 |
| 최대 보상 0.2 미만 / 100 | 16 | 9 · 4 · 5 |
| parameter 수 | 137,232 | 141,584 |
| 학습 시간 (노트북 CPU, 4 thread) | 9분 44초 | 11분 46초 |

![MSE 대 flow](figures/mse_vs_flow.png)

- 두 policy 모두 기준(0.5, 0.7)을 넘었다.
- flow가 MSE보다 평균 최대 보상이 약 0.155 높다. noise seed만 바꿔 재평가할 때의 흔들림(±0.030)의 약 5배다.
- 한계: 두 policy 모두 학습 seed 하나(42)로 한 번씩만 학습해서, 재학습 간 편차는 모른다. MSE loss는 행동 오차, flow loss는 velocity 오차라 서로 비교하지 않았다.

## 영상

같은 초기 state에서 왼쪽은 MSE policy(step 70k, W&B 평가 최고), 오른쪽은 flow policy(step 75.6k, Euler 10 step)다. 초록 T가 목표 자세다.

<img src="figures/videos/pusht_mse_vs_flow_seed6.gif" width="736">

*seed 6: flow는 T를 목표에 맞춰 성공했고, MSE는 coverage 0.29에서 멈췄다.*

- seed 0–19의 평균 최대 coverage는 MSE 0.66, flow 0.87로 100 episode 평가(0.664 대 0.818)와 같은 경향이다. 영상은 그중 flow만 성공한 경우다.
- 다시 만들기: `WANDB_MODE=disabled bash tools/run.sh hw1_2026_imitation_learning_flow_matching scripts/make_videos.py --scan --seeds 6`

## 구조와 학습 설정 (두 policy 공통)

- MLP: Linear → ReLU → [Linear(256→256) → ReLU] × 2 → Linear(256→16). hidden layer 3개(256), 마지막 층은 activation 없음(정규화된 행동의 약 절반이 음수). 출력 16 = chunk 8 × 행동 2.
- Adam(lr 3e-4, weight decay 0), batch 128, 400 epoch(75,600 step). 10,000 step마다와 마지막에 100 episode 평가. 평가 때는 chunk 하나를 받아 8 step을 open-loop로 실행한다.

| | MSE | Flow matching |
|---|---|---|
| 입력 | state 5 | state 5 + noisy chunk 16 + τ 1 = 22 |
| 출력 | action chunk (8, 2) | velocity (8, 2) |
| loss | sample마다 chunk 전체 squared error의 합, batch 평균 | τ ~ U(0, 1), A_τ = τA + (1−τ)A₀ (A₀ ~ N(0, I))에서 velocity `A − A₀`에 대한 같은 꼴의 squared error |
| 행동 생성 | forward 한 번 | A₀ ~ N(0, I)에서 Euler `A ← A + (1/n)·v_θ`를 n = 10번 |

## Part 1. MSE policy

![MSE 학습 곡선](figures/mse_training_curves.png)

- loss는 끝까지 내려갔지만(5.30 → 0.27) 보상은 30k부터 0.6 근처에서 평평하다. loss는 학습 데이터의 state 분포에서, 보상은 policy가 실제로 방문하는 state 분포에서 잰다.
- 70k checkpoint 재평가에서 최대 보상 0.8 이상이 55개인데 성공은 9개다. 블록을 목표 근처(coverage 76% 이상)까지는 밀지만 마지막 정밀한 맞춤에 실패한다.
- 실패한 seed 1 rollout에서 agent가 같은 자리를 오간다. deterministic MSE policy가 두 행동 mode(블록 왼쪽/오른쪽으로 돌기)의 경계 근처에서 출력이 뒤집히며 맴도는 것으로 보인다(검증하지 않은 가설).

## Part 2. Flow matching policy

![Flow 학습 곡선](figures/flow_training_curves.png)

- 40k에서 기준 0.7을 넘었고, 마지막(75.6k)까지 보상과 loss가 계속 좋아졌다. 더 길게 학습하면 더 오를 수 있다.
- loss가 0으로 가지 않는 것은 정상이다. 같은 입력 (o, A_τ, τ)를 만드는 (A, A₀) 쌍이 여럿이라 target velocity 자체에 분산이 있고, 네트워크는 그 conditional mean을 배운다. 남는 분산은 θ와 무관한 상수다(Flow Matching 논문 Theorem 2).

### Euler step 수 n (75.6k checkpoint, noise seed 0)

| n | 1 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| 평균 최대 보상 | 0.599 | 0.684 | 0.780 | 0.785 | 0.821 |
| 최대 보상 0.8 이상 | 38 | 58 | 73 | 73 | 73 |
| 성공 | 7 | 3 | 12 | 14 | 13 |

- n = 1은 MSE(0.664)보다 나쁘다. τ = 0에서 A₀는 행동과 독립이라 학습되는 velocity는 E[A | o] − A₀이고, 한 step이면 A₀가 상쇄되어 MSE와 같은 E[A | o]가 나온다. 다만 flow 네트워크는 모든 τ를 함께 배우므로 이 평균을 MSE 전용 네트워크보다 덜 정확하게 낸다.
- n = 5에서 대부분 회복하고 5 → 10은 거의 같다(0.8 이상 개수는 73에서 정체). n을 늘리면 Euler 오차는 줄지만 네트워크 근사 오차는 남는다. 10 → 20의 +0.036은 noise seed 흔들림(±0.030)과 같은 크기라 차이로 보지 않는다.
- 성공 수는 noise seed에 크게 흔들린다(n = 10에서 12~14, seed를 고정하지 않은 다른 재평가에서는 20). 비교에는 평균 최대 보상이 더 안정적이다.

## Toy 검증: 1차원 bimodal 행동

같은 관측에서 행동이 −1 또는 +1(반반)인 데이터로 두 policy를 학습했다(`scripts/toy_bimodal.py`, 과제에서 구현한 policy 코드 그대로).

- MSE는 출력 2000개가 전부 0 근처다. loss 1.000은 이 데이터의 이론적 하한 E[(A − E[A])²] = 1이다. 기대 loss를 최소화하는 답이 평균 0이라, 어느 demonstration에도 없는 두 mode 사이 행동을 낸다.
- flow는 −1과 +1에 945 · 964개로 갈라진다. flow loss의 이론적 하한은 약 1.02(학습된 모델의 400 batch 평균 1.077)로 MSE와 거의 같지만 출력 분포는 정반대다. loss값으로는 policy 품질을 비교할 수 없다.
- 같은 모델에서 Euler step 수만 바꾸면 n = 1은 가운데로 collapse하고(|출력| > 0.5 비율 0.02), n = 2 · 3 · 5 · 10에서 0.62 · 0.86 · 0.94 · 0.98로 갈라진다. 전체 평균은 τ = 0의 첫 step에서만 일어나고, 이후 step은 현재 점을 지나는 쌍들끼리만 평균하기 때문이다.

## 재현

공용 가상환경은 저장소 맨 위 `tools/setup_env.sh`로 만들고 `tools/run.sh`로 실행한다(메모리 상한 1200M, thread 4개).

```bash
# 학습 (W&B에 로그인돼 있으면 online 기록)
bash tools/run.sh hw1_2026_imitation_learning_flow_matching src/hw1_imitation/train.py --policy-type mse
bash tools/run.sh hw1_2026_imitation_learning_flow_matching src/hw1_imitation/train.py --policy-type flow

# checkpoint 재평가 (flow는 step 수·noise seed 지정 가능)
WANDB_MODE=disabled bash tools/run.sh hw1_2026_imitation_learning_flow_matching scripts/eval_checkpoint.py \
    ../../runs/hw1_2026_imitation_learning_flow_matching/local/seed_42_20261103_215714/checkpoint_step_75600.pkl --steps 1 2 5 10 20 --seed 0

# 그림
bash tools/run.sh hw1_2026_imitation_learning_flow_matching scripts/plot_wandb_curves.py --run <W&B run id> --policy flow --title "Flow matching policy" --out figures/flow_training_curves.png
bash tools/run.sh hw1_2026_imitation_learning_flow_matching scripts/plot_comparison.py

# toy bimodal
bash tools/run.sh hw1_2026_imitation_learning_flow_matching scripts/toy_bimodal.py
```

| 파일 | 내용 |
|---|---|
| `src/hw1_imitation/model.py` | `MSEPolicy`, `FlowMatchingPolicy` (과제 TODO) |
| `src/hw1_imitation/train.py` | 학습 루프 (과제 TODO), progress bar |
| `scripts/eval_checkpoint.py` | checkpoint를 학습 중 평가와 같은 방식으로 100 episode 재평가 |
| `scripts/plot_wandb_curves.py` | W&B 기록 → `results/<run>_history.csv` → 학습 곡선 그림 |
| `scripts/plot_comparison.py` | MSE 대 flow 비교 그림 |
| `scripts/make_videos.py` | MSE·flow를 같은 seed로 나란히 돌린 GIF |
| `scripts/toy_bimodal.py` | 1차원 bimodal toy 검증 |
| `results/` | W&B 기록 CSV(MSE `fuadt0v5`, flow `55dyjyr9`), 재평가 출력 |

원본 starter code와 과제 안내는 [berkeleydeeprlcourse/homework_spring2026](https://github.com/berkeleydeeprlcourse/homework_spring2026)의 `hw1` 폴더에 있다. 여기서는 원본의 uv 환경 대신 저장소 공용 환경(Python 3.10, torch 2.9.1 CPU, zarr 2.18 등)으로 돌렸다.
