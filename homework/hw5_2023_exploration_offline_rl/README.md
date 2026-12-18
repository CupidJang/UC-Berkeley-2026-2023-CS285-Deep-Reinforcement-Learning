# HW5 (Fall 2023): Exploration and Offline RL

[English](README.en.md) | **한국어**

PointMass grid world(easy·medium·hard, 이산 행동 5개, 행동 noise 표준편차 0.5)에서 보상 없이 exploration으로 데이터를 모으고(RND), 그 데이터로 offline RL(DQN, CQL, AWAC, IQL)을 학습한 뒤 online fine-tuning까지 한다. 핵심 `TODO`는 직접 구현했고(`cs285/agents/random_agent.py`, `dqn_agent.py`, `rnd_agent.py`, `cql_agent.py` 등), 실험 스크립트·그림·이 문서는 Claude와 함께 만들었다.

실행 환경
- exploration과 easy·medium offline: 노트북 CPU(`tools/run.sh`: 메모리 상한 1200MB, 스레드 4개). exploration run은 10K step에 약 2분, offline run은 100K step에 6–8분.
- hard(200K step)와 fine-tuning: Kaggle CPU 세션에서 여러 run을 동시에 돌렸다(실행기 `tools/kaggle_hw5_2023/`, 결과 `runs/hw5_2023_exploration_offline_rl/kaggle_hw5_2023_{s7,s8a,s8b}/`).
- 모든 run의 scalar 로그는 `runs/hw5_2023_exploration_offline_rl/local/<run>/scalars.csv.gz`에 있다(tensorboard 로그에서 뽑은 값).
- 모든 run은 seed 하나다.

## §1 Analysis: reward bonus로 distribution shift 막기

offline 데이터를 모은 behavior policy를 π_β라 할 때, 제약 D(π, π_β) ≤ ε를 reward bonus r̄ = r + λ·b(s, a)로 거는 문제다 [HW5-2023 p.1–2]. 세 문항을 같은 방식으로 풀었다.

1. divergence를 π를 따라갈 때(s ~ p_π, a ~ π)의 기댓값 꼴로 쓴다.
2. bonus의 기댓값이 divergence의 음수가 되도록, 그 기댓값 안의 식으로 b를 고른다: $\mathbb{E}_{s\sim p_\pi}\mathbb{E}_{a\sim\pi}[b(s,a)]=-D(\pi,\pi_\beta)$ (양의 상수배는 λ에 흡수).
3. 그러면 $\mathbb{E}_{s,a\sim p_\pi}[r+\lambda b]=\tfrac1H J(\pi)-\lambda D(\pi,\pi_\beta)$이고, 가정 1에 따라 bonus 갱신 (3)(4)가 제약 문제 (2)를 푼다.

### 문항 1: KL

$$
b(s,a)=\log\pi_\beta(a\mid s)-\log\pi(a\mid s)
$$

- 확인: $\mathbb{E}_{a\sim\pi}[b]=\mathbb{E}_{a\sim\pi}[\log\pi_\beta-\log\pi]=-D_{KL}[\pi(\cdot\mid s)\,\|\,\pi_\beta(\cdot\mid s)]$.
- 해석: $-\log\pi$는 PDF가 예로 든 SAC entropy bonus와 같고, $\log\pi_\beta$는 데이터에서 흔한 행동에 보상을 줘 π를 데이터 쪽으로 끌어당긴다. π_β가 uniform이면 $\log\pi_\beta$가 상수라 entropy 항만 남아 π를 무작위 쪽으로 묶는다(강의의 "too pessimistic" [2023 lec-16 p.4]).

### 문항 2: 일반 f-divergence

$$
b(s,a)=-\frac{\pi_\beta(a\mid s)}{\pi(a\mid s)}\,f\!\left(\frac{\pi(a\mid s)}{\pi_\beta(a\mid s)}\right)
$$

- 확인: divergence의 안쪽 기댓값은 π_β 아래인데 bonus는 π가 고른 행동에서 받으므로 importance weight π_β/π가 필요하다. $\mathbb{E}_{a\sim\pi}[b]=-\sum_a\pi_\beta f(\pi/\pi_\beta)=-D_f[\pi\,\|\,\pi_\beta]$.
- $f(x)=x\log x$를 넣으면 $-\log(\pi/\pi_\beta)$로 문항 1과 같다.
- weight π_β/π는 데이터에서는 흔한데 π가 덜 고르는 행동에서 커진다.
- 데이터에 거의 없는 행동(π_β(a) → 0, π(a) = 0.5)의 bonus는 KL이면 −∞로 가고 TVD면 −½에서 멈춘다. TVD는 데이터 밖 행동의 penalty에 상한이 있다.

| π_β(a₂) | KL bonus b(a₂) | TVD bonus b(a₂) |
|---|---|---|
| 0.1 | −1.61 | −0.40 |
| 0.01 | −3.91 | −0.49 |
| 0.0001 | −8.52 | −0.50 |

### 문항 3: 상태 궤적의 KL

행동을 marginalize한 상태 전이 $p_\pi(s'\mid s)=\sum_a\pi(a\mid s)\,p(s'\mid s,a)$를 쓴다. 두 궤적 분포는 초기 상태 분포가 같아 log ratio에서 지워지고, 전이 H−1개의 합이 남는다.

$$
\log\frac{p_\pi(\tau)}{p_{\pi_\beta}(\tau)}=\sum_{t=1}^{H-1}\Big[\log p_\pi(s_{t+1}\mid s_t)-\log p_{\pi_\beta}(s_{t+1}\mid s_t)\Big]
$$

그래서 전이마다 $b(s,a,s')=\log p_{\pi_\beta}(s'\mid s)-\log p_\pi(s'\mid s)$다. reward r(s, a)는 s′를 보기 전에 정해지므로 s′에 대해 평균을 내 (s, a)의 함수로 바꾼다(조건부 기댓값이라 총 기대 bonus는 같다).

$$
b(s,a)=\mathbb{E}_{s'\sim p(\cdot\mid s,a)}\Big[\log p_{\pi_\beta}(s'\mid s)-\log p_\pi(s'\mid s)\Big]
$$

- 확인: $\mathbb{E}_{a\sim\pi}[b(s,a)]=-D_{KL}[p_\pi(\cdot\mid s)\,\|\,p_{\pi_\beta}(\cdot\mid s)]$이고, 궤적을 따라 더하면 $-D_{KL}[p_\pi(\tau)\,\|\,p_{\pi_\beta}(\tau)]$다. 마지막 시점의 bonus는 0으로 두고, 1/H 같은 상수는 λ에 흡수된다.
- 문항 1과의 차이: 다른 행동을 골라도 다음 상태 분포가 같으면 이 bonus는 0이다(문항 1은 0이 아니다). 그만큼 덜 보수적이다.

### 이 과제의 데이터로 계산하려면
- π_β의 확률은 데이터셋에 없다(buffer는 관측·행동·보상·다음 관측·종료만 저장한다). 게다가 데이터는 RND bonus로 학습되던 DQN의 ε-greedy(ε = 0.3) 정책이 10K step 동안 바뀌며 모은 혼합이라 BC로 추정해야 한다. ε = 0.3이므로 참 혼합은 모든 행동에 0.06 이상을 준다.
- dynamics는 환경 코드에 있다. 행동은 단위 이동(정지 포함, `cs285/envs/pointmass.py:230-236`)에 표준편차 0.5의 Gaussian noise를 더한 뒤(`:414`) sub-step 10개로 진행하고, 막힌 축은 움직이지 않는다(`:360-371`). 벽이 없는 곳에서는 normalization 전 좌표로 s′ ~ N(s + Δ_a, 0.5²I)다. 일반적인 offline 설정에서는 학습한 model로 대신해야 한다.
- 과제의 CQL·AWAC·IQL은 π_β의 확률 없이 데이터 sample만 쓴다. 위 bonus는 원리를 보는 문제다("the best modern offline RL methods do not do either of these things" [2023 lec-16 p.6]).

### 숫자 검산
`cs285/scripts/check_analysis_bonus.py`: 상태 하나, 행동 둘, π = (0.5, 0.5), π_β = (0.9, 0.1). 행동별 bonus를 π로 평균한 값과, 정의로 따로 계산한 divergence를 비교한다.

| 항목 | bonus b (행동별) | E_π[b] | −D (정의) |
|---|---|---|---|
| 문항 1 (KL) | (0.5878, −1.6094) | −0.5108 | −0.5108 |
| 문항 2 (f = x log x) | (0.5878, −1.6094), 문항 1과 같음 | −0.5108 | −0.5108 |
| 문항 2 (f = TVD) | (−0.4, −0.4) | −0.4000 | −0.4000 |
| 틀린 예: importance weight 없음 | (−0.2222, −2.0) | −1.1111 | −0.4000 |

π = π_β이면 두 bonus 모두 0이다.

## §3 Exploration: random vs RND

설정: 환경마다 10K step. random은 행동을 uniform하게 고르고(`TimeLimit` 100), RND는 RND bonus만 보상으로 받는 DQN이다(환경 보상에는 0을 곱함, `rnd_weight` 1.0, ε-greedy ε = 0.3). buffer 전체를 offline 데이터셋으로 저장한다. 그림은 exploration 뒤의 상태 coverage다(RND 그림 오른쪽은 마지막 RND 오차 지도, 밝을수록 오차가 크다).

| 환경 | random | RND |
|---|---|---|
| easy | ![](figures/explore_easy_random.png) | ![](figures/explore_easy_rnd.png) |
| medium | ![](figures/explore_medium_random.png) | ![](figures/explore_medium_rnd.png) |
| hard | ![](figures/explore_hard_random.png) | ![](figures/explore_hard_rnd.png) |

데이터 안의 목표 도달 수(보상 0인 전이 수):

| 환경 | random | RND |
|---|---|---|
| easy | 3 | 384 |
| medium | 4 | 44 |
| hard | 0 | 2 |

- random은 시작 방 근처에 머물고, hard에서는 시작 방을 거의 벗어나지 못한다. RND는 easy·medium을 넓게 덮는다. hard에서는 방 세 개를 덮지만 목표가 있는 오른쪽 위 방에는 조금만 들어가고, 오차 지도도 그 방에서 가장 밝다.
- 두 방법의 조건이 완전히 같지는 않다. exploration 스크립트는 평가에 학습용 env를 그대로 쓰는데, 평가가 끝나면 env의 남은 step 수가 0 이하가 되어 DQN 계열(RND)의 다음 학습 에피소드에는 time limit이 걸리지 않는다. 그래서 RND의 첫 학습 에피소드는 easy 399, medium 125, hard 407 step으로 길었고 셋 다 목표에서 끝났다. hard의 목표 도달 2번 중 1번이 이 에피소드에서 나왔다. random은 `TimeLimit`이 따로 있어 이 문제가 없다.

### RND bonus normalization
과제는 "오차를 정규화한다"고만 하고 방법은 정하지 않는다. batch 안에서 평균을 빼고 표준편차로 나눴다.

$$
b(s')=\begin{cases}0 & \sigma\le10^{-5}\,\bar e\ \ (\text{batch 안 오차가 거의 같을 때})\\ (e(s')-\bar e)/\sigma & \text{그 밖}\end{cases}
$$

- 같은 상태만 든 batch에서는 σ가 0이거나, float32 반올림 때문에 평균의 약 10⁻⁷배가 된다. 그래서 기준을 절댓값이 아니라 평균에 비례하게 두었다. 저장된 데이터셋은 이 처리를 넣기 전의 (e − ē)/(σ + 10⁻⁸)로 만들었고, 두 식은 퇴화한 batch에서만 다르다.
- 평균을 빼야 한다. easy에서 평균을 빼지 않고 σ로만 나눈 판(bonus가 모두 양수)과 비교했다.

  | 판 | 목표 도달(10K step) | 2.5K step 구간별 | 뒤 절반 |
  |---|---|---|---|
  | 평균 빼기 | 384 | 55 · 109 · 114 · 106 | 가로 통로에 33% |
  | σ로만 나누기 | 61 | 21 · 37 · 1 · 2 | 세로 통로에 96%, 가로 통로 1%, 목표 근처 0.1% |

  ![std-only RND](figures/explore_easy_rnd_stdonly.png)

  bonus가 모두 양수이면 오래 살아남을수록 보상이 쌓인다. 목표에 닿으면 에피소드가 끝나므로, Q가 이것을 배운 뒤로는 목표 쪽을 피했다(Q 마지막 값: 평균 빼기 1.7, σ로만 나누기 10.9). 종료가 있는 과제에서 보상에 상수를 더하면 양수는 종료를 미루고 음수는 종료를 서두르게 만든다.

## §4.1 Offline RL: DQN과 CQL

설정
- 데이터: RND exploration 10K step(`datasets/pointmass_{easy,medium}_rnd.pkl`). 학습 100K step, double Q, MLP 64×2, γ = 0.95, seed 1. yaml은 `experiments/offline/`의 원본 그대로이고, α sweep용으로 `pointmass_medium_cql_alpha1.yaml`, `pointmass_medium_cql_alpha10.yaml`을 더했다. α = 0은 DQN yaml이다(기본 설정이 double Q라 CQL과 조건이 같다).
- 평가: 10K step마다 10 에피소드, critic의 greedy 행동(ε = 0, `cs285/agents/dqn_agent.py:43`). 보상은 step마다 −1이고 목표에 들어간 step만 0이며 거기서 끝나므로 return = −(도달 step − 1)이다. 목표에 못 가면 에피소드 상한에서 끝나 easy −50, medium −150이다.
- 기준선: noise 없이 한 칸씩 가는 최단 경로의 return은 easy −13, medium −19다(벽 지도에서 BFS로 계산). 행동 noise가 있어 실제 최선은 이보다 조금 나쁘다. 참 Q는 −1/(1 − γ) = −20과 0 사이에 있다.

![DQN vs CQL](figures/offline_dqn_vs_cql.png)

| 환경 | run | 평가 return (50K–90K 평균) | 최고 | 데이터 행동 Q (50K–100K) | CQL 항 (50K–100K) |
|---|---|---|---|---|---|
| easy | DQN (α = 0) | −14.1 | −12.8 | −6.2 | – |
| easy | CQL (α = 0.1) | −14.0 | −12.9 | −6.1 | 1.29 |
| medium | DQN (α = 0) | −23.0 | −20.6 | −9.7 | – |
| medium | CQL (α = 0.1) | −23.6 | −21.9 | −9.9 | 1.61 |
| medium | CQL (α = 1) | −25.7 | −23.5 | −11.8 | 1.53 |
| medium | CQL (α = 10) | −106.1 | −95.8 | −11.3 | 1.44 |

easy·medium 모두 DQN과 CQL(α = 0.1)이 최단 경로 근처까지 갔고, 둘의 차이는 평가 noise 안이다.

### α의 효과 (medium)

![CQL alpha sweep](figures/offline_medium_alpha_sweep.png)

왼쪽은 평가 return, 오른쪽은 데이터 행동의 Q(batch 평균, 1K step 구간 평균)다.
- α ≤ 1에서는 return이 −23 ~ −26으로 최단 경로(−19) 근처이고 서로 비슷하다. α = 10에서는 −106으로 떨어져 목표에 못 가는 에피소드가 많다.
- Q는 모든 α에서 참 Q의 범위 [−20, 0] 안에 있고, α = 0(DQN)에서도 overestimation이 보이지 않는다. α가 클수록 데이터 행동의 Q가 조금 낮아지지만(−9.7 → −11.3 ~ −11.8) 차이가 작고 단조롭지도 않다.
- 이 데이터에서 α는 Q를 낮추기보다 행동 선택을 바꿨다. α가 너무 크면 정책이 데이터를 모은 exploration 정책을 따라 해 성능이 떨어진다.

해석
- DQN이 무너지지 않은 이유: behavior policy가 ε = 0.3의 ε-greedy라 어느 상태에서든 각 행동이 최소 0.3/5 = 0.06의 확률로 나온다. 데이터 밖 행동이 거의 없어 target의 max가 잘못 높은 행동을 찾아갈 여지가 작다. 이 과제에서 더 큰 위험은 데이터 밖 행동이 아니라 데이터가 가 보지 않은 상태다.
- CQL 항: 과제의 regularizer log Σ_a exp Q(s, a) − Q(s, a_data)는 데이터 행동과 softmax(Q) 사이의 cross-entropy다. softmax(Q)가 데이터의 행동 분포와 같을 때 가장 작고, 최솟값은 그 분포의 entropy다. Q(s, ·) 전체에 같은 상수를 더해도 값이 같으므로 Q의 높이가 아니라 행동 사이의 차이만 바꾼다.
  - 행동 5개의 Q가 모두 같으면 log 5 = 1.609다. α = 0.1의 1.61은 행동 사이 차이가 거의 없다는 뜻이다(PointMass에서 한 step의 차이는 할인된 −1 정도로 작다).
  - α = 10의 1.44는 softmax(Q)가 데이터 행동 분포에 다가간 것이다. exploration 정책이 한 행동을 계속 greedy로 골랐다면 그 상태의 행동 분포는 (0.76, 0.06 × 4)이고 entropy는 0.88이다. 실제 값이 이보다 큰 것은 exploration 정책의 greedy 행동이 10K step 동안 바뀌었기 때문으로 본다(추론).
- α = 10이 실패한 이유: 평가는 greedy라 exploration의 무작위 30%를 따라 하지는 않는다. greedy 행동은 softmax(Q)의 최빈값, 곧 그 자리에서 exploration 정책이 가장 자주 고른 행동이다. exploration 정책은 환경 보상 없이 RND bonus로만 학습했으므로 그 행동은 목표가 아니라 새로운 곳으로 향하고, 그것을 따라 하면 목표에 잘 가지 못한다(추론).

## §4.2 AWAC와 IQL

설정: 원본 yaml 그대로(hard AWAC `temperature` 10, IQL `expectile` 0.99·`temperature` 10, 200K step). temperature는 과제 식대로 나누기(weight = min(exp(A/T), 100))로 구현했고, 곱하기 해석(β = 10)은 T = 0.1로 따로 돌렸다. Kaggle CPU에서 돌렸다(`runs/hw5_2023_exploration_offline_rl/kaggle_hw5_2023_s7`, `…_s8b`).

평가 행동: 과제 코드의 평가는 `agent.get_action`을 부르는데, 이 메서드가 `dqn_agent.py`에만 있어 AWAC·IQL도 critic의 argmax로 행동한다. actor는 학습되지만 평가에 쓰이지 않는다. 그래서 actor 분포의 최빈값으로도 같은 평가를 했다(점선, `cs285/infrastructure/utils.py`의 `log_actor_eval`).

![AWAC vs IQL](figures/offline_awac_iql.png)

| 환경 | run | critic argmax: 뒤 절반 평균 (최고) | actor: 뒤 절반 평균 (최고) |
|---|---|---|---|
| hard | DQN | −99.2 (−74.0) | – |
| hard | CQL α 0.1 | −99.7 (−75.4) | – |
| hard | AWAC T 10 | −100.0 (−50.9) | −100.0 (−100.0) |
| hard | AWAC T 0.1 | −100.0 (−55.5) | −100.0 (−58.3) |
| hard | IQL | −100.0 (−95.7) | −100.0 (−100.0) |
| medium | IQL | **−23.8** (−20.0) | **−114.7** (−99.6) |

- hard에서는 모든 방법이 실패했다(에피소드 상한 100 step, noise 없는 최단 경로 −33). 데이터 1만 개 중 목표 도달이 2번뿐이라 방법보다 데이터가 한계다. 같은 IQL이 medium(목표 도달 44번)에서는 최단 경로 근처(−24)까지 간다. AWAC는 초반에 한두 번 목표에 닿다가(최고 −51) 곧 잃는다. seed 하나라 방법 사이의 차이는 해석하지 않는다.
- actor와 critic argmax의 결과가 크게 다르다. medium IQL에서 critic argmax는 −24인데 actor는 −115다. T = 10으로 나누면 advantage(대략 2 이하)에 대한 weight가 0.97–1.04라 actor는 사실상 데이터 행동의 BC인데, 데이터는 목표가 아니라 새로움을 좇던 exploration 정책이 모았다(§4.1의 α = 10과 같은 이유). critic argmax는 IQL의 "데이터 support 안에서 가장 좋은 행동"을 바로 고른다.
- IQL의 `vs_adv`(V − Q의 평균)는 hard 0.28, medium 0.42로 양수다. τ = 0.99에서 V가 Q 분포의 위쪽에 있다는 뜻이라 expectile 방향이 맞다.

## §4.3 Data ablation (medium, CQL α = 0.1)

같은 RND exploration run(seed 하나)을 1K·5K·10K·20K step에서 저장한 데이터셋으로 CQL을 100K step 학습했다. 10K는 §4.1의 CQL 0.1 run이다.

| 데이터 | coverage | 목표 도달 | 평가 return (50K–90K 평균) | 데이터 행동 Q (50K–100K) |
|---|---|---|---|---|
| 1K | ![](figures/explore_medium_rnd_1k.png) | 1 | −130.4 (70K까지 실패, 90K에 −95) | −6.6 |
| 5K | ![](figures/explore_medium_rnd_5k.png) | 5 | −29.7 | −10.4 |
| 10K | ![](figures/explore_medium_rnd.png) | 44 | −23.6 | −9.9 |
| 20K | ![](figures/explore_medium_rnd_20k.png) | 143 | −24.6 | −8.8 |

![data ablation](figures/offline_medium_data_ablation.png)

- 5K부터 최단 경로(−19) 근처까지 가고, 10K와 20K는 차이가 없다. 목표까지 이어진 경로가 데이터에 몇 개라도 있으면 충분했다.
- 1K는 목표에 거의 못 가는데도 Q가 −6.6으로 가장 높다. 목표에 못 가는 정책의 참값은 −20에 가까우므로 overestimation이다. 데이터가 적으면 α = 0.1의 보수성으로는 모자란 것으로 보인다(추론). CQL 논문도 데이터가 많을수록 필요한 α가 작다고 말한다.

## §5 Offline → online fine-tuning (hard)

설정: offline 100K step(데이터만) → online 100K step. 데이터셋 1만 개를 buffer 앞에 그대로 두고 online 전이를 뒤에 쌓는다(덮어쓰기 없음). 예시 yaml(CQL α 1)에는 `use_reward: true`를 넣었다(없으면 보상에 0이 곱해지고, CLI `--use_reward`는 읽히지 않는다). online 행동은 ε-greedy(ε = 0.3), 평가는 5K step마다. 비교용 run 두 개를 같은 그림에 더했다.
- RLPD식 DQN: pretraining 없이 online 100K, batch의 반은 데이터·반은 online 전이(Ball et al.의 방법에서 반반 sampling만 가져왔고 LayerNorm·ensemble·높은 update 비율은 없다).
- online DQN: offline 데이터 없이 online 100K(대조군).

![finetune](figures/finetune_hard.png)

| run | online 뒤 절반 평균 | 최고 | 학습 에피소드 중 목표 도달 |
|---|---|---|---|
| CQL (α 1) offline → online | −98.4 | −91.1 | 151 / 1031 |
| IQL offline → online (critic argmax) | −74.4 | −44.7 | 686 / 1241 |
| IQL offline → online (actor) | −77.5 | −52.2 | – |
| RLPD식 DQN | −83.7 | −57.5 | 468 / 1129 |
| online DQN (데이터 없음) | **−34.7** | **−31.5** | 1399 / 1621 |

- PDF가 기준으로 둔 "−20 이상"에는 어떤 run도 닿지 않았다. hard 지도에서 noise 없는 최단 경로가 34 step(return −33)이라(BFS 계산) 이 env로는 −20이 불가능하다고 본다. online DQN이 −33 근처까지 갔다.
- online 시작 직후의 성능 하락은 보이지 않는다. offline 단계에서 이미 −100(실패)이라 잃을 성능이 없었다. 오른쪽 Q 그림에서 IQL의 Q는 online 시작 뒤 −12에서 −14로 내려갔다가 천천히 다시 오르며 값을 다시 맞춘다.
- CQL(α 1)은 online에서도 거의 개선되지 않았다. CQL 항이 online 단계에서도 계속 작용해 buffer 속 행동을 따라 하게 만든다. 강의의 "too conservative to fine-tune" [2023 lec-16 영상 Part 4 01:01]과 맞는다. IQL은 online 30K 뒤부터 목표에 닿기 시작했다.
- offline 데이터가 오히려 방해가 됐다. 데이터 없이 시작한 online DQN이 가장 좋았고, 데이터를 반씩 섞은 RLPD식이 그다음이었다. 해석(추론, seed 하나):
  1. 처음부터 학습하는 DQN의 Q는 0 근처에서 시작한다. 참값(−20 쪽)보다 높은 optimistic initialization이 덜 가 본 행동을 시도하게 만든다(오른쪽 그림에서 online DQN의 Q는 −2에서 시작).
  2. pretraining한 CQL·IQL의 Q는 이미 −12 근처로 맞춰져 있어 이 optimism이 없다. 강의도 online 단계에서는 optimistic한 값이 exploration에 중요하다고 말한다 [2026 lec-18 p.25].
  3. hard 데이터는 보상이 거의 다 −1이라(목표 도달 2번), batch의 반을 데이터에서 뽑는 RLPD식은 Q를 빨리 낮춰 optimism을 잃는다(Q가 −15까지 내려감).
  4. 이 데이터는 목표 신호가 거의 없는 exploration 데이터라 RLPD가 가정하는 "유용한 offline 데이터"와 다르다.

## 구현 메모
- RND (`cs285/agents/rnd_agent.py`): 오차는 predictor와 고정 target 출력의 제곱 오차를 출력 축으로 평균한 값이다. bonus는 §3의 식(평균 빼기, σ로 나누기, 퇴화 batch는 0)이고 환경 보상에 더한다(exploration 단계에서는 환경 보상에 0을 곱한다). `rnd_use_mean: false`로 평균을 빼지 않는 판을 고를 수 있다(§3 비교용으로 원본에 더함).
- CQL (`cs285/agents/cql_agent.py`): DQN loss에 α·mean_i[T·logsumexp(Q(s_i, ·)/T) − Q(s_i, a_i)]를 더한다(logsumexp는 행동 축). T(`cql_temperature`)는 logsumexp에만 곱하므로 어떤 T에서도 Q 전체를 상수만큼 옮겨도 값이 그대로이고, T → 0이면 max가 된다. 모든 실험은 기본값 T = 1이라 과제 식과 같다. CQL 항은 `cql_loss`로 따로 기록한다.
- AWAC (`cs285/agents/awac_agent.py`): critic target = r + γ(1 − d)·Σ_a′ π(a′|s′)·Q_target(s′, a′). PDF 식 (7)은 괄호가 빠져 γ 항의 부호가 반대라 강의 식 [2023 lec-16 p.8]을 따랐다. advantage = Q(s, a) − Σ_a π(a|s)·Q(s, a)(gradient 없음). actor loss = −mean[log π(a|s)·min(exp(A/T), 100)]. 행동이 5개라 기댓값은 sampling 없이 확률 가중합으로 정확히 계산한다.
- IQL (`cs285/agents/iql_agent.py`): Q target = r + γ(1 − d)·V_target(s′). V는 데이터 행동의 Q(s, a)에 expectile loss(V > Q면 1 − τ, 아니면 τ)로 맞춘다. advantage = Q(s, a) − V(s). actor는 AWAC의 `update_actor`를 물려받는다.
- fine-tuning (`cs285/scripts/run_hw5_finetune.py`): 데이터셋 전이를 buffer(용량 `total_steps`)에 순서대로 넣고, `offline_steps` 전에는 env를 밟지 않는다. TODO 밖에서 고친 곳은 offline 단계의 `epsilon = None`, 관측이 있을 때만 시각화, 평가 뒤 항상 `env.reset()`이다. 평가가 학습용 env를 쓰므로 리셋하지 않으면 첫 online 전이의 상태가 어긋난다(고치기 전에는 한 step에 맵을 가로지르는 전이가 들어갔다: 이동 0.846, 데이터셋 최대 0.201). 끝에서 buffer를 `--dataset_dir`의 데이터셋 이름으로 저장하므로, 원본 `datasets/`를 덮어쓰지 않게 복사한 폴더를 준다(Kaggle 실행기는 job마다 복사).
- 원본 코드에 더한 것: actor 평가(`utils.ActorArgmaxPolicy`, `log_actor_eval`), fine-tuning의 RLPD식 옵션(`buffer_capacity`, `use_offline_data`, `symmetric_sampling`), `cql_config`의 `log_suffix`(data ablation 폴더 구별), §1 검산 `cs285/scripts/check_analysis_bonus.py`, 그림 `scripts/plot_hw5_offline.py`.

## 재현

```bash
# 저장소 맨 위에서. 로컬은 tools/run.sh(메모리 상한 1200MB, 스레드 4개)
HW=hw5_2023_exploration_offline_rl
# §3 exploration (데이터셋 datasets/*.pkl, coverage 그림 exploration_visualization/*.png → figures/explore_*.png로 복사)
for y in pointmass_{easy,medium,hard}_{random,rnd} pointmass_medium_rnd_{1k,5k,20k} pointmass_easy_rnd_stdonly; do
  bash tools/run.sh $HW cs285/scripts/run_hw5_explore.py -cfg experiments/exploration/$y.yaml --dataset_dir datasets
done
# §4.1·§4.3 (로컬, run당 6–8분)
for y in pointmass_easy_dqn pointmass_easy_cql pointmass_medium_dqn pointmass_medium_cql \
         pointmass_medium_cql_alpha1 pointmass_medium_cql_alpha10 pointmass_medium_cql_data{1k,5k,20k}; do
  bash tools/run.sh $HW cs285/scripts/run_hw5_offline.py -cfg experiments/offline/$y.yaml --dataset_dir datasets
done
# §4.2 (Kaggle CPU, 4개 동시 약 50분)
python3 tools/kaggle_hw5_2023/launch.py push s8b --hours 2.5 --stage 4:1 \
  --job "hard-awac-t10 offline -cfg experiments/offline/pointmass_hard_awac.yaml" \
  --job "hard-awac-t0.1 offline -cfg experiments/offline/pointmass_hard_awac_temp0.1.yaml" \
  --job "hard-iql offline -cfg experiments/offline/pointmass_hard_iql.yaml" \
  --job "medium-iql offline -cfg experiments/offline/pointmass_medium_iql.yaml"
#   hard DQN·CQL도 같은 방식(pointmass_hard_dqn.yaml, pointmass_hard_cql.yaml)
# §5 (Kaggle CPU, 4개 동시 약 1.5시간)
python3 tools/kaggle_hw5_2023/launch.py push s8a --hours 2.5 --stage 4:1 \
  --job "ft-cql finetune -cfg experiments/finetuning/pointmass_hard_cql_finetune.yaml -ei 5000" \
  --job "ft-iql finetune -cfg experiments/finetuning/pointmass_hard_iql_finetune.yaml -ei 5000" \
  --job "rlpd-dqn finetune -cfg experiments/finetuning/pointmass_hard_rlpd_dqn.yaml -ei 5000" \
  --job "online-dqn finetune -cfg experiments/finetuning/pointmass_hard_online_dqn.yaml -ei 5000"
python3 tools/kaggle_hw5_2023/launch.py fetch s8a -o runs/$HW/kaggle_hw5_2023_s8a
#   회수한 폴더의 data/<run>/은 runs/$HW/local/로 옮기고, tensorboard 로그를 csv로 바꾼다
bash tools/run.sh $HW ../../tools/tb2csv.py ../../runs/$HW/local
# 그림 6장과 표. runs/$HW/local/<run>/scalars.csv.gz(tensorboard 로그에서 뽑은 값)를 읽는다. 인자로 finetune 또는 awac_iql을 주면 그 그림만
bash tools/run.sh $HW scripts/plot_hw5_offline.py
```
