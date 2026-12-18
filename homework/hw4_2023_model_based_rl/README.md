# HW4 (Fall 2023): Model-Based RL

[English](README.en.md) | **한국어**

학습한 dynamics model로 계획하는 MBRL 과제다. 정규화한 상태 변화량을 예측하는 ensemble 모델을 만들고, random shooting과 CEM을 MPC로 써서 obstacles·reacher·cheetah를 풀었다. 핵심 `TODO`는 직접 구현했고(`cs285/agents/model_based_agent.py`, `cs285/scripts/run_hw4.py`), 실험 스크립트·그림·이 문서는 Claude와 함께 만들었다.

- Problem 1·2는 노트북 CPU(공용 `.venv`, `tools/run.sh`), Problem 3–6은 Kaggle T4에서 돌렸다. Kaggle 실행기는 `tools/kaggle_hw4/`, 실행 결과는 `runs/hw4_2023_model_based_rl/`에 있다.
- eval return은 평가 trajectory(P2·P3 obstacles는 20개, 나머지는 10개)의 평균이고, 그림의 띠는 trajectory 사이 ±1 표준편차다.

## 영상

| cheetah: MBPO (rollout length 10) | obstacles: MPC (random shooting) | reacher: MPC (random shooting) |
|---|---|---|
| <img src="figures/videos/cheetah_mbpo.gif" width="300"> | <img src="figures/videos/obstacles_mpc.gif" width="240"> | <img src="figures/videos/reacher_mpc.gif" width="300"> |
| SAC 정책, 500 step(5초 전체). return 964.5 | 파란 점이 agent, 초록 원이 목표, 회색이 장애물. 경로 셋(46·34·33 step) | 파란 구가 손끝, 초록 구가 목표. 200 step(4초 전체). return −250.4 |

- cheetah(P6, rollout length 10): Kaggle T4. 회차 0–9 eval return은 −202, 66, 424, 754, 588, 751, 775, 832, 885, 940이다(GPU 연산이 결정적이지 않아 아래 표의 run, 마지막 864와 다르다). 평가처럼 정책 분포에서 행동을 뽑았고, seed 0–4 중 return이 가장 큰 에피소드를 골랐다(5개 범위 929–965). 하늘과 가까운 바닥은 잘랐다.
- obstacles(P3): 노트북 CPU 17분. 회차 0–11 eval return은 최고 −23.1, 마지막 −41.7이다(원래 run은 최고 −23.1, 마지막 −52.0). 시작 위치가 무작위인 seed 1–10이 모두 목표에 도달했고, 그중 50 step 이하에서 장애물을 돌아가는 가장 긴 경로 셋을 이었다.
- reacher(P3): Kaggle T4 41분. 회차 0–14 eval return은 0회차 −376.2 뒤로 −259 ~ −277 사이이고, 뒤 절반 평균 −267.6, 마지막 −264.9다(원래 run은 뒤 절반 −265.8, 마지막 −268.8). seed 0–4 중 return이 가장 큰 에피소드를 골랐다(seed 4, 5개 범위 −271.1 ~ −250.4). 50 step 안에 목표에 닿고 그 자리를 지킨다.
- 다시 만들기: 각 설정(`-cfg experiments/mpc/halfcheetah_mbpo_rollout10.yaml --sac_config_file experiments/sac/halfcheetah_clipq_rollout10.yaml`, `-cfg experiments/mpc/obstacles_multi_iter.yaml`, `-cfg experiments/mpc/reacher_multi_iter.yaml`)으로 학습하면 `run_hw4.py`가 평가마다 `actor_agent.pt`를 남긴다. 그다음 `MUJOCO_GL=egl bash tools/run.sh hw4_2023_model_based_rl scripts/make_videos.py <actor_agent.pt가 있는 폴더> [--env obstacles|reacher]`

## Problem 1: Dynamics model 학습

`halfcheetah_0_iter.yaml`(무작위 transition 20040개, 모델 3개, 500 step). PDF 기준은 "the loss should go below 0.2 by iteration 500"이다.

| 설정 | 0.2 아래로 | 500 step 손실 | 파라미터 수 |
|---|---|---|---|
| 기본: 1층 · 32 | 약 175 step | 약 0.07 | 1,589 |
| 3층 · 32 | 약 170 step | 약 0.08 | 3,701 |
| 1층 · 128 | 약 55 step | 약 0.055 | 6,293 |

![P1 default](figures/p1_loss_default_l1_h32.png)
![P1 3 layers](figures/p1_loss_l3_h32.png)
![P1 width 128](figures/p1_loss_l1_h128.png)

너비 128은 손실이 훨씬 빨리 내려갔고, 3층은 파라미터가 2.3배인데도 기본과 차이가 없었다. 크기만으로는 설명되지 않으니, 500 step의 짧은 학습에서 깊은 망의 최적화가 느렸던 것으로 추정한다. 학습 손실만 비교했으므로 planning 성능 차이는 알 수 없다.

## Problem 2: 한 회차 MPC (obstacles)

`obstacles_1_iter.yaml`, random shooting. `eval_return` = −41.7 (기준 > −70). trajectory 길이는 평균 38.4(17–101), return은 최소 −138.5, 최대 −12.6.

## Problem 3: 여러 회차 MBRL

![P3 returns](figures/p3_returns.png)

| 환경 | 마지막 회차 | 최고 | 뒤 절반 평균 | PDF 기대 |
|---|---|---|---|---|
| obstacles | −52.0 | −23.1 | −37.6 | −25 ~ −20 |
| reacher | −268.8 | −259.3 | −265.8 | −300 ~ −250 |
| cheetah (horizon 15) | 394.4 | 420.8 | 386.5 | 250–350 |

reacher와 cheetah는 기대 범위 안이거나 그 위다. cheetah는 회차마다 on-policy 데이터가 쌓이며 꾸준히 오른다. obstacles는 회차마다 −23 ~ −54를 오가고 평균이 기대보다 낮다. 평가 trajectory 사이 표준편차가 최대 53이고 101 step을 다 쓴 trajectory가 있어서, 목표에 못 간 trajectory 몇 개(하나에 약 −187)가 평균을 끌어내린 것으로 보인다. 회차당 모델 학습이 20 step뿐인 설정도 원인일 수 있다. 둘 다 확인하지는 않았다.

## Problem 4: 하이퍼파라미터 ablation (reacher)

`reacher_ablation.yaml`에서 한 번에 하나만 바꿨다(`experiments/mpc/reacher_ablation_{ens1,ens5,seq100,seq3000,h5,h20}.yaml`). 표는 15회차 중 뒤 절반의 평균 eval return이다.

![P4 ablation](figures/p4_ablation.png)

| 바꾼 값 | 작음 | 기본 | 큼 | 걸린 시간(분) |
|---|---|---|---|---|
| ensemble 크기 1 · 3 · 5 | −275.2 | −269.4 | −267.4 | 11 · 30 · 41 |
| action sequence 수 100 · 1000 · 3000 | −306.2 | −269.4 | −261.1 | 16 · 30 · 36 |
| horizon 5 · 10 · 20 | −249.0 | −269.4 | −304.2 | 13 · 30 · 47 |

- horizon: 짧을수록 좋았다. horizon이 길면 모델 예측 오차가 rollout 동안 쌓여 action sequence의 평가가 부정확해지고, random shooting은 7차원 × 20 = 140차원을 샘플 1000개로 찾아야 해서 좋은 sequence를 만나기 어렵다. reacher 보상은 매 step 손끝과 목표 사이 거리라서 짧게 봐도 좋은 방향을 알 수 있다.
- ensemble: 클수록 조금 나았지만 차이는 평가 잡음 수준이다. reacher 모델은 손실 약 0.009까지 학습되어 모델끼리 예측이 거의 같으므로, 여러 모델로 평균해도 하나로 평가할 때와 크게 다르지 않다. 계산 시간은 크기에 비례해 늘었다.
- action sequence 수: 많을수록 좋은 sequence를 만날 확률이 높아 나아지지만 1000 이상에서는 차이가 작다. 100개로는 7 × 10 = 70차원 공간을 너무 듬성듬성 덮는다.

## Problem 5: CEM 대 random shooting (cheetah)

`halfcheetah_cem.yaml`(CEM iteration 4)과 `halfcheetah_cem_iters2.yaml`(CEM iteration 2). random shooting은 Problem 3의 cheetah run이다(action 선택 방식과 회차 수만 다르다).

![P5 CEM vs random](figures/p5_cem_vs_random.png)

| 방법 | 회차 0 | 1 | 2 | 3 | 4 | 걸린 시간 |
|---|---|---|---|---|---|---|
| random shooting | 138 | 233 | 297 | 365 | 346 | — |
| CEM, iteration 2 | 187 | 425 | 505 | 499 | 577 | 57분 |
| CEM, iteration 4 | 324 | 662 | 707 | 837 | **902** | 111분 |

iteration 4는 PDF 기대("around 800 or higher")를 넘었다. iteration을 거듭할수록 샘플 분포가 좋은 영역으로 좁혀져 elite가 한 곳에 모이므로, 마지막 elite 평균이 믿을 만한 계획이 된다. iteration 2에서는 분포가 아직 넓어 흩어진 elite를 평균하게 된다. 정답을 아는 toy objective(−‖A − A*‖²)에서 첫 action 오차는 iteration 2가 0.174, 4가 0.042였다. 평가하는 sequence 총수(2000 대 4000)와 실행 시간도 두 배다.

## Problem 6: MBPO (cheetah)

`halfcheetah_mbpo.yaml` + `--sac_config_file experiments/sac/halfcheetah_clipq.yaml`(critic 2개의 min, temperature 0.05). rollout length만 바꾼 설정은 `experiments/{mpc,sac}/..._rollout1.yaml`, `..._rollout10.yaml`이다. SAC는 2026 HW3에서 직접 구현한 것을 그대로 썼다(구현 메모 참고).

![P6 MBPO](figures/p6_mbpo.png)

| rollout length | 회차 0–9 eval return | 처음 700 이상 | 뒤 절반 평균 | 걸린 시간 |
|---|---|---|---|---|
| 0 (SAC만) | −797, −146, −19, 1, −142, 76, 350, 372, 284, 645 | — | 345.4 | 22분 |
| 1 (Dyna식) | 54, −4, 46, 162, 279, 581, 663, 740, 689, 623 | 7회차 | 659.0 | 25분 |
| 10 (MBPO) | 136, 132, 195, 466, 728, 681, 738, 762, 832, **864** | 4회차 | 775.4 | 39분 |

rollout length 10은 PDF 기대("around 700 or higher")를 넘었다.

세 run 모두 회차당 실제 transition 5000개, SAC update 5000번으로 같고, 다른 것은 update마다 모델로 만들어 넣는 transition 수 L뿐이다. 같은 실제 데이터로 SAC가 학습하는 데이터가 (1 + L)배가 되고, model rollout은 현재 정책의 action으로 굴리므로 지금 정책이 고를 action의 결과도 담긴다. 길이 10이 가장 빨리 배운 것은 이 데이터 증폭 효과로 본다.

모델 오차가 쌓이는데도 길이 10이 나았던 것은 10 step이 짧아서 오차가 크게 쌓이지 않았기 때문이다. rollout은 실제 상태에서 시작하므로 오차는 많아야 10 step 쌓이고, 이는 episode 길이 500 step, discount 0.99의 유효 horizon(약 1/(1 − γ) = 100 step)보다 훨씬 짧다. rollout 끝 너머의 가치는 critic target r + γQ(s′, a′)가 이어 준다. 다만 HW4에서 L을 키우면 rollout length와 모델 데이터 양(실제 데이터 비율 1/(1 + L): 100% · 50% · 약 9%)이 함께 바뀌므로, 이 비교만으로 길이 자체의 효과를 떼어 볼 수는 없다. MBPO 논문은 둘을 나눠, HalfCheetah에서 길이 1 rollout을 환경 step당 400개 만든다(논문 부록 표 1).

코드는 모델 데이터를 비우지 않는다. 10회차 동안 들어가는 transition이 55만 개로 buffer 용량 100만보다 적어 아무것도 빠지지 않으므로, 9회차에도 SAC buffer의 약 45%가 0–4회차의 옛 모델이 만든 데이터다. SAC critic은 (s, a, r, s′)가 맞기만 하면 어느 정책이 만든 데이터든 쓸 수 있으므로, 옛 데이터의 문제는 주로 옛 모델의 예측 오차다. 이보다 rollout length에서 오는 오차가 더 크다고 보았지만, seed 하나이고 buffer를 비우는 실험은 하지 않아서 확인하지 못했다.

길이 0은 회차마다 크게 흔들리다 마지막에 645로 올라 9회차만 보면 길이 1(623)과 비슷하지만, 뒤 절반 평균은 345 대 659로 길이 1이 앞선다.

## Analysis 2.1: Alternative Simulation Lemma

**설정** [HW4-2023 p.2]. 표 형식 할인 MDP $M$, 보상 $\in[0,1]$, $\gamma\in(0,1)$. $(s,a)$마다 시뮬레이터를 $N$번 불러 $\widehat P(s'\mid s,a)=\text{count}(s,a,s')/N$을 만든다. $\widehat M$은 $M$에서 dynamics만 $\widehat P$로 바꾼 MDP이고, $\widehat Q^\pi,\widehat V^\pi$는 $\widehat M$에서의 가치다. 벡터 표기는 강의를 따른다 [2023 lec-17 p.8]: $P$는 $\lvert S\rvert\lvert A\rvert\times\lvert S\rvert$, $\Pi$는 $\lvert S\rvert\times\lvert S\rvert\lvert A\rvert$(원소 $\pi(a\mid s)$), $P^\pi=P\Pi$, $V^\pi=\Pi Q^\pi$.

**보일 식**

$$
Q^\pi-\widehat Q^\pi=\gamma\,(I-\gamma P^\pi)^{-1}(P-\widehat P)\,\widehat V^\pi
$$

**증명**

$$
\begin{aligned}
Q^\pi-\widehat Q^\pi
&=(I-\gamma P^\pi)^{-1}r-\widehat Q^\pi &&\text{(1) 참 MDP의 Bellman식 } Q^\pi=r+\gamma P^\pi Q^\pi\text{을 } Q^\pi\text{에 대해 푼다}\\
&=(I-\gamma P^\pi)^{-1}r-(I-\gamma P^\pi)^{-1}(I-\gamma P^\pi)\widehat Q^\pi &&\text{(2) } \widehat Q^\pi \text{ 앞에 항등 행렬을 끼운다}\\
&=(I-\gamma P^\pi)^{-1}(I-\gamma\widehat P^\pi)\widehat Q^\pi-(I-\gamma P^\pi)^{-1}(I-\gamma P^\pi)\widehat Q^\pi &&\text{(3) 모델 MDP의 Bellman식 } r=(I-\gamma\widehat P^\pi)\widehat Q^\pi\\
&=(I-\gamma P^\pi)^{-1}\big[(I-\gamma\widehat P^\pi)-(I-\gamma P^\pi)\big]\widehat Q^\pi &&\text{(4) 공통 인자로 묶는다}\\
&=\gamma\,(I-\gamma P^\pi)^{-1}(P^\pi-\widehat P^\pi)\widehat Q^\pi &&\text{(5) } I\text{가 지워지고 } +\gamma(P^\pi-\widehat P^\pi)\text{가 남는다}\\
&=\gamma\,(I-\gamma P^\pi)^{-1}(P-\widehat P)\,\Pi\,\widehat Q^\pi &&\text{(6) } P^\pi=P\Pi,\ \widehat P^\pi=\widehat P\Pi\\
&=\gamma\,(I-\gamma P^\pi)^{-1}(P-\widehat P)\,\widehat V^\pi &&\text{(7) } \widehat V^\pi=\Pi\widehat Q^\pi
\end{aligned}
$$

- 역행렬이 있는 이유((1), (2)): $P^\pi$의 각 행은 확률 분포라 합이 1이므로 $\Vert P^\pi v\Vert_\infty\le\Vert v\Vert_\infty$이고 $\Vert(\gamma P^\pi)^t\Vert_\infty\le\gamma^t$다. $\gamma<1$이면 $\sum_{t\ge0}(\gamma P^\pi)^t$가 수렴하고, $(I-\gamma P^\pi)\sum_{t\ge0}(\gamma P^\pi)^t=I$이므로 이것이 역행렬이다. 원소가 $[0,1]$ 안에 있는 것만으로는 부족하다. 원소가 모두 0.9인 $3\times3$ 행렬은 고윳값이 2.7이라 급수가 발산한다. 행의 합이 1이어서 벡터를 키우지 않는다는 점이 필요하고, $\widehat P^\pi$도 마찬가지다.
- 같은 $\Pi$와 $r$을 쓰는 이유((3), (6), (7)): $\widehat M$은 $M$에서 dynamics만 바꾼 MDP다 [HW4-2023 p.2]. 두 Q가 같은 정책 $\pi$의 가치라 $\Pi$가 같고, 보상 $r$도 같아서 (3)에서 바꿔 쓸 수 있다.
- 강의 판과 비교 [2023 lec-17 p.9]: 강의 식 $\gamma(I-\gamma\widehat P^\pi)^{-1}(P-\widehat P)V^\pi$는 (1)에서 모델 MDP의 식으로 $\widehat Q^\pi$를 쓰고 (3)에서 참 MDP의 Bellman식을 쓴다. 과제 판은 두 MDP의 역할이 바뀌어, 평가 연산자는 참 MDP의 것이고 확률 차이에 곱하는 가치는 모델 MDP의 것이다.
- 수치 확인: `scripts/check_simulation_lemma.py`가 무작위 MDP와 count 기반 모델에서 양변을 직접 계산한다. 세 설정($\lvert S\rvert,\lvert A\rvert,\gamma,N$ = (4, 3, 0.9, 5), (10, 4, 0.99, 20), (3, 2, 0.5, 2))에서 양변의 최대 차이는 $3\times10^{-13}$ 이하였고, $(P-\widehat P)$를 $(\widehat P-P)$로 뒤집으면 차이가 0.6–3.0으로 벌어진다.

## Analysis 2.2: 어느 진술이 맞나

**답: 1과 3이 맞고, 2와 4는 틀리다.**

PDF Hint 1에 따라, 인용한 부등식을 올바르게 적용했고 적용 전에 그 가정이 성립해야 맞는 진술로 본다 [HW4-2023 p.3]. Hoeffding은 i.i.d. 표본과 정해진 범위를 가정한다 [2023 lec-17 p.6]. $(s,a)$에서 관측한 다음 상태 $s'_i$마다 $X_i=\mathbb{I}_{s'_i}\cdot V=V(s'_i)$로 두면 $\mathbb E[X_i]=P(\cdot\mid s,a)\cdot V$, $\frac1N\sum_iX_i=\widehat P(\cdot\mid s,a)\cdot V$다. $s'_i$들은 독립이지만, $V$가 바로 그 표본들로 계산된 벡터이면 $X_i$들이 독립이라고 할 수 없다.

**네 벡터** (hat은 관측한 transition으로 만든 모델 MDP $\widehat M$의 값이다 [HW4-2023 p.2]. star는 최적이라는 뜻일 뿐 데이터와 관계없다)

| 벡터 | 어느 MDP | 관측한 transition과 무관한가 |
|---|---|---|
| $V^\pi$ | 참 $M$ | 무관 |
| $V^\star$ | 참 $M$ | 무관 |
| $\widehat V^\pi$ | 모델 $\widehat M$ | 의존 |
| $\widehat V^\star$ | 모델 $\widehat M$ | 의존 |

**진술별 판단**
1. **맞다.**
   - 첫 부등호($\lvert(P-\widehat P)(\cdot\mid s,a)\cdot V\rvert\le\Vert P(\cdot\mid s,a)-\widehat P(\cdot\mid s,a)\Vert_1\Vert V\Vert_\infty$, Hölder)는 확률이 들지 않는 결정적 부등식이라 데이터에 의존하는 $\widehat V^\pi$에도 성립한다. 보상이 $[0,1]$이라 $\Vert\widehat V^\pi\Vert_\infty\le1/(1-\gamma)$도 항상 성립한다.
   - 둘째 부등호의 좌변 $\max_{s,a}\Vert P-\widehat P\Vert_1$에는 $V$가 없어서 독립성 문제가 생기지 않는다.
   - 상수: 이산 분포 집중 [2023 lec-17 p.7]에 union bound($\delta/(\lvert S\rvert\lvert A\rvert)$)를 쓰면 $\sqrt{\lvert S\rvert/N}+\sqrt{\lvert S\rvert\log(\lvert S\rvert\lvert A\rvert/\delta)/N}$이고, $\log(\lvert S\rvert\lvert A\rvert/\delta)\ge1$이면 두 항을 묶어 $2\sqrt{\cdots}=\sqrt{4\lvert S\rvert\log(\lvert S\rvert\lvert A\rvert/\delta)/N}$이다.
   - 진술이 든 "Hoeffding과 union bound"로도 나온다. $\Vert x\Vert_1=\max_{u\in\{\pm1\}^{\lvert S\rvert}}u\cdot x$이고 부호 벡터 $u$는 데이터와 무관하다. $u$마다 범위 2인 Hoeffding을 쓰고 $2^{\lvert S\rvert}\lvert S\rvert\lvert A\rvert$개 사건에 union bound를 걸면 $\sqrt{2(\lvert S\rvert\log2+\log(\lvert S\rvert\lvert A\rvert/\delta))/N}$이고, $\lvert S\rvert\lvert A\rvert/\delta\ge2$이면 이것도 위 값 이하다. $\lvert S\rvert$는 부호 벡터 $2^{\lvert S\rvert}$개에 건 union bound에서 온다.
   - 이 bound는 $\pi$와 무관하므로 모든 $\pi$에 동시에 성립한다.
2. **틀리다.** $\widehat V^\pi$는 관측한 transition으로 만든 $\widehat M$의 값이라, $X_i=\widehat V^\pi(s'_i)$들이 독립이라는 Hoeffding의 가정이 성립하지 않는다. 이 양은 1번처럼 1-norm 경로로 묶어야 하고, 그러면 $\sqrt{\lvert S\rvert}$가 붙는다.
3. **맞다.** $V^\star$는 참 MDP의 최적 가치라 데이터와 무관한 고정 벡터다. 그래서 $X_i$들이 독립이고 $0\le X_i\le\Vert V^\star\Vert_\infty\le1/(1-\gamma)$다. PDF Hint 3의 형식대로 $(s,a)$마다 확률 $1-\delta/(\lvert S\rvert\lvert A\rvert)$ 이상으로 $\sqrt{2\Vert V^\star\Vert_\infty^2\log(2\lvert S\rvert\lvert A\rvert/\delta)/N}$이 성립한다. 양쪽 꼬리를 쓰므로 로그 안에 2가 붙고, $\lvert S\rvert\lvert A\rvert$개 사건에 union bound를 걸면 무한 노름 bound가 된다. 범위 폭을 $\Vert V\Vert_\infty$로 잡으면 $\Vert V\Vert_\infty\sqrt{\log(2\lvert S\rvert\lvert A\rvert/\delta)/(2N)}$까지 줄어드는데, Hint 3의 상수는 폭 $2\Vert V\Vert_\infty$에 해당하는 2배 느슨한 상한이라 여전히 맞다.
4. **틀리다.** $\widehat V^\star$는 $\widehat M$의 최적 가치라 데이터에 의존한다. 2번과 같은 이유로 Hoeffding을 바로 쓸 수 없고, 1-norm 경로를 쓰면 $\sqrt{4\lvert S\rvert\log(\lvert S\rvert\lvert A\rvert/\delta)/N}$ 꼴이 된다.

고정된 벡터에는 Hoeffding으로 $\sqrt{\lvert S\rvert}$ 없는 bound가 나오지만, Alternative lemma에 들어 있는 $\widehat V^\pi$는 데이터에 의존해서 1-norm 경로를 써야 한다. 2.1의 식, 둘째 보조정리 [2023 lec-17 p.10], 진술 1을 이으면 $\Vert Q^\pi-\widehat Q^\pi\Vert_\infty\le\frac{\gamma}{1-\gamma}\Vert(P-\widehat P)\widehat V^\pi\Vert_\infty\le\frac{\gamma}{(1-\gamma)^2}\sqrt{4\lvert S\rvert\log(\lvert S\rvert\lvert A\rvert/\delta)/N}$이고, 강의 판과 같은 차수(표본 수에 $1/\sqrt N$, horizon에 제곱)다 [2023 lec-17 p.11–12].

## 구현 메모

- 모델: 다음 상태 대신 정규화한 상태 변화량을 예측한다. 입력·출력 통계는 매 회차 replay buffer 전체로 다시 구하고, 학습과 예측이 같은 `register_buffer` 값을 쓴다. 표준편차가 정확히 0인 차원(obstacles `obs[2:4]` 목표, reacher `obs[17:20]` 목표, cheetah `obs[19]` 몸통 y)이 있어서 분모에 상수 1e-8을 더한다. 학습에 안 쓴 무작위 transition에서 정규화 MSE는 0.077(학습 손실 0.074)이다.
- action sequence 평가: ensemble의 모델마다 자기 rollout의 상태로 따로 굴리고 보상 합을 ensemble 평균한다. 보상은 예측한 다음 관측으로 계산한다(환경의 `step`과 같다). PDF는 "discounted"라고 쓰지만 주어진 코드를 따라 discount 없이 더한다.
- CEM
  - 첫 iteration은 uniform 샘플을 그대로 평가한다. elite는 보상 상위 5개다(코드는 보상 최대화, PDF 식은 비용 최소화).
  - 평균·표준편차는 시점·action 차원마다 따로 둔다(대각 Gaussian, `(H, ac_dim)`).
  - `cem_alpha`는 PDF와 코드에 정의가 없어서 새 elite 통계의 가중치로 해석했다: μ ← α·μ̂ + (1 − α)·μ. 설정값 1이면 새 elite 통계로 그대로 바꾼다. 초깃값은 uniform 샘플 전체의 평균·표준편차다(α = 1이면 영향 없음).
  - 샘플은 매 iteration action 범위로 clip한 뒤 평가한다. 모델이 본 적 없는 범위 밖 action을 평가하지 않기 위해서다.
  - 마지막 elite 평균 sequence의 첫 action을 반환한다.
- MBPO rollout: 다음 관측은 코드 주석대로 ensemble 예측의 평균이다. 강의는 ensemble 예측을 확률 혼합으로 다루라고 하지만(MPC 쪽은 그렇게 했다), 과제 기준과 비교할 수 있도록 주석을 따랐다.
- SAC: `cs285/agents/soft_actor_critic.py`가 2026 HW3에서 직접 구현한 SAC의 바이트 동일 사본(`cs285/agents/hw3_2026_sac/sac_agent.py`)을 상속한다. adapter는 2023 설정의 인자 두 개(`actor_gradient_type`은 reparametrize, `num_actor_samples`는 1만 허용)를 받고, numpy batch를 tensor로 바꾸고, SAC가 HW4와 같은 `pytorch_util`(같은 device)을 쓰게 한다.
- 패키지 버전: 공용 `.venv`(Python 3.10, torch 2.9.1, gym 0.25.2, mujoco 3.4.0, numpy 1.26.4)로 돌렸고, 과제 `requirements.txt`의 고정 버전(mujoco 2.2.0, torch 1.13.1)과 다르다. Kaggle에서도 `uv.lock`의 같은 버전을 설치한다.

## 재현

로컬(저장소 맨 위에서):

```bash
bash tools/run.sh hw4_2023_model_based_rl cs285/scripts/run_hw4.py -cfg experiments/mpc/halfcheetah_0_iter.yaml       # P1 (_l3, _h128 설정도 같은 방식)
bash tools/run.sh hw4_2023_model_based_rl cs285/scripts/run_hw4.py -cfg experiments/mpc/obstacles_1_iter.yaml          # P2
bash tools/run.sh hw4_2023_model_based_rl scripts/plot_hw4.py                                                          # 그림
```

Kaggle(GPU, 비공개 커널):

```bash
python3 tools/kaggle_hw4/launch.py push p3 --device gpu --hours 5 --stage 3:1 \
  --job "chee experiments/mpc/halfcheetah_multi_iter.yaml" --job "rea experiments/mpc/reacher_multi_iter.yaml" \
  --job "obs experiments/mpc/obstacles_multi_iter.yaml"
python3 tools/kaggle_hw4/launch.py fetch p3 -o runs/hw4_2023_model_based_rl/kaggle_hw4_p3_20261130
```

P4–P6의 job별 명령과 설정은 `runs/hw4_2023_model_based_rl/`의 `kaggle_hw4_p4_20261130/`, `kaggle_hw4_p5_20261130/`, `kaggle_hw4_p6_20261201/`에 있는 `summary.json`과 `jobs/<job>/`에 있다. 영상용으로 다시 돌린 cheetah·reacher는 같은 곳의 `kaggle_hw4_p6video_20261216/`, `kaggle_hw4_p3reacher_20261219/`다.

과제 원본(starter code)은 [berkeleydeeprlcourse/homework_fall2023](https://github.com/berkeleydeeprlcourse/homework_fall2023)의 `hw4` 폴더다.
