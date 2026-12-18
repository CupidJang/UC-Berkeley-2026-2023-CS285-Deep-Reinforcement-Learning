# HW1 (Fall 2023): MuJoCo Imitation Learning (Behavioral Cloning, DAgger)

[English](README.en.md) | **한국어**

핵심 `TODO`(policy, rollout, minibatch, DAgger)는 직접 구현했고, 실험 스크립트·그림·문서는 Claude와 함께 만들었다. 2026 HW1(Push-T, flow matching)은 `../hw1_2026_imitation_learning_flow_matching/`에 있다.

## 영상

Hopper는 같은 시작 상태에서 BC(DAgger iteration 0, 왼쪽)와 DAgger(iteration 9, 오른쪽)를 나란히 돌렸다. 나머지 세 환경은 DAgger iteration 9 policy다.

<img src="figures/videos/hopper_bc_vs_dagger.gif" width="736">

*Hopper seed 4: BC는 269 step에서 넘어진다(return 916). DAgger는 1000 step을 끝까지 간다(return 3718, 앞 6초).*

| Ant | HalfCheetah | Walker2d |
|---|---|---|
| <img src="figures/videos/ant_dagger.gif" width="240"> | <img src="figures/videos/halfcheetah_dagger.gif" width="240"> | <img src="figures/videos/walker2d_dagger.gif" width="240"> |
| return 4820 (expert 4682) | return 4149 (expert 4035) | return 5464 (expert 5383) |

- 가중치는 §4와 같은 설정(seed 1, sample action, `--save_params`)으로 다시 학습해 저장했다. Hopper는 eval return이 iteration 0에서 1038, 9에서 3716으로 §4 표와 같은 흐름이다. Ant·HalfCheetah·Walker2d는 §4에 없는 추가 run이고, iteration 9 eval return은 3953, 4112, 5389다(각 1분 안쪽, 노트북 CPU).
- 행동은 평가처럼 policy 분포에서 뽑았고, seed 0–4 중 DAgger return이 가장 큰 seed를 썼다. 다섯 seed의 범위: Hopper BC 864–1175(261–394 step)·DAgger 3711–3718, Ant 4498–4820, HalfCheetah 4030–4149, Walker2d 2994–5464(seed 1만 590 step에서 넘어짐).
- 다시 만들기: `bash tools/run.sh hw1_2023_imitation_learning_bc_dagger cs285/scripts/run_hw1.py -epf cs285/policies/experts/<Env>.pkl -ed cs285/expert_data/expert_data_<Env>-v4.pkl -env <Env>-v4 -exp dagger_<Env>_video -n 10 --do_dagger --video_log_freq -1 --eval_batch_size 5000 --seed 1 --save_params`로 학습한 뒤 `MUJOCO_GL=egl bash tools/run.sh hw1_2023_imitation_learning_bc_dagger scripts/make_videos.py <run 폴더>`(Hopper 비교 영상) 또는 `... <run 폴더> --env <Env>-v4 --single`.

## 환경 (gym 0.25.2, MuJoCo 3.4.0)

| 환경 | obs / action 차원 | 종료 조건 | expert return (데이터 rollout 2개 평균) |
|---|---|---|---|
| Ant-v4 | 27 / 8 | torso 높이가 [0.2, 1.0] 밖 | 4682 |
| HalfCheetah-v4 | 17 / 6 | 없음(1000 step time limit만) | 4035 |
| Hopper-v4 | 11 / 3 | 높이 < 0.7 또는 torso 각도가 ±0.2 rad 밖 | 3718 |
| Walker2d-v4 | 17 / 6 | 높이가 [0.8, 2.0] 밖 또는 각도가 ±1 rad 밖 | 5383 |

action 범위는 모두 [−1, 1]이고 episode는 최대 1000 step이다. Expert data는 환경마다 1000-step rollout 2개(transition 2000개)다.

## 구현

- **Policy** (`cs285/policies/MLP_policy.py`): Gaussian policy $\pi_\theta(a|s)=\mathcal N(\mu_\theta(s),\sigma^2)$. mean은 MLP(hidden 2층 × 64, Tanh)이고 $\sigma=\exp(\text{logstd})$는 state와 무관한 학습 파라미터다. `forward`는 `Independent(Normal(μ, σ), 1)`을 돌려주고, loss가 negative log-likelihood라 $\mu$와 $\sigma$를 함께 학습한다. `get_action`은 분포에서 sample하거나(기본) mean을 낸다(`use_mean`).
- **Rollout** (`cs285/infrastructure/utils.py`): action → `env.step` → 종료(done 또는 최대 길이) 판정.
- **Minibatch** (`cs285/scripts/run_hw1.py`): buffer 전체 인덱스를 섞어 앞의 `train_batch_size`개를 obs·action에 같은 인덱스로 쓴다.
- **DAgger** (`cs285/scripts/run_hw1.py`): iteration 1부터 현재 policy로 `batch_size`(1000) env step을 모으고(`utils.sample_trajectories`), rollout마다 obs를 expert policy(`LoadedGaussianPolicy`)에 넣어 `action`을 expert label로 교체한 뒤 buffer에 추가한다. policy는 iteration마다 새로 만들지 않고 이어서 1000 step 학습한다.
- 원본에서 바꾼 곳:
  - `ReplayBuffer.__len__`: 원본 `if self.obs:`는 numpy 배열의 진릿값을 물어 에러가 나서 `is not None`으로 고쳤다.
  - `run_hw1.py`: `--expert_data_size k`(expert transition 중 무작위 k개만 사용), `--act_mean`(mean action) 추가. training loss 10구간 평균(`TrainLossCurve`)과 학습된 σ(`PolicyStd`)를 출력한다.

## §3.1 BC가 되는 환경과 안 되는 환경

| 환경 | expert | BC seed 1: rollout 평균 ± std (rollout 수) | BC seed 1·2·3 평균 ± seed 간 std | expert 대비 |
|---|---|---|---|---|
| **Ant** (되는 쪽) | 4682 | 4671 ± 123 (5) | 4302 ± 603 (4671, 3606, 4630) | **92%** |
| HalfCheetah | 4035 | 3909 ± 31 (5) | 3920 ± 98 (3909, 3828, 4023) | 97% |
| **Hopper** (안 되는 쪽) | 3718 | 1038 ± 108 (16) | 998 ± 192 (1038, 790, 1167) | **27%** |
| Walker2d | 5383 | 2009 ± 1601 (11) | 1575 ± 393 (2009, 1243, 1473) | 29% |

*표 1. 공통 설정: MLP hidden 2층 × 64(Tanh), expert transition 2000개 전부, gradient step 1000(batch 100, Adam lr 5e-3, 약 50 epoch), `n_iter 1`. 평가는 `eval_batch_size 5000`, `ep_len 1000`(episode가 일찍 끝나면 rollout 수가 늘어난다), action은 분포에서 sample. 노트북 CPU에서 run당 7~17초.*

- 종료 조건이 엄격할수록 BC가 무너진다. Hopper는 평균 300 step 안팎에서 넘어지고, Walker2d는 바로 넘어지는 rollout(return 1, 25)과 오래 걷는 rollout이 섞여 std가 평균만큼 크다. HalfCheetah는 종료 조건이 없어 실수해도 계속 달리며 회복한다.
- 강의의 줄타기 예와 같다. 한 번 넘어지면 회복할 수 없고, 넘어지기 직전의 state는 expert data에 없다. Ant도 seed 2에서 rollout 15개 중 하나가 뒤집혀 일찍 끝났다(최소 return 1128).
- Hopper의 실패는 gradient step 1000 조건의 결과이고 일부는 덜 학습한 탓이다. step을 10배로 늘리면 50%가 된다(그림 2).

## §3.2 Hyperparameter: expert data 양, gradient step 수 (Hopper)

![데이터 양](figures/bc_sweep_data_size_hopper.png)

*그림 1. Expert data 양: transition 2000개 중 무작위 subset k개(seed로 고정), gradient step 1000 고정, seed 3개 평균 ± std. 고른 이유: BC가 데이터가 적어서만 실패하는지 확인하려고. 무작위 subset이라 trajectory 전체를 성기게 보는 효과만 잰다. step을 고정했으므로 k가 작을수록 같은 데이터를 더 많이 반복한다(k = 125는 800 epoch).*

| k | 125 | 250 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|
| return | 248 ± 60 | 633 ± 340 | 873 ± 573 | 844 ± 437 | 1064 ± 123 |

- 데이터를 줄이면 크게 떨어지고(k = 125는 7%, 평균 188 step에 넘어짐) 500 이상에서는 seed 오차 안에서 평평하다. 모두 30% 아래다.
- Expert data를 더 모으면 expert가 가는 state에서의 오차는 줄지만, 실패는 expert가 가지 않는 state(넘어지기 직전)에서 생기고 그런 state는 expert data에 들어오지 않는다.
- k = 125는 training loss(−5.70)가 가장 낮은데 성능은 가장 나쁘다. 데이터 125개를 외운 overfitting이다.

![경사 스텝 수](figures/bc_sweep_train_steps_hopper.png)

*그림 2. Gradient step 수(iteration 1회 안의 step, batch 100, expert transition 2000개 전부), seed 3개 평균 ± std. 고른 이유: 1000 step에서 training loss가 마지막 구간까지 내려가고 있어서(수렴 전) 덜 학습한 것인지 확인하려고.*

| step | 100 | 300 | 1000 | 3000 | 10000 |
|---|---|---|---|---|---|
| return | 150 ± 63 | 380 ± 132 | 998 ± 192 | 1349 ± 326 | 1846 ± 464 |

- 10000 step까지 계속 오른다(50%). 데이터 2000개와 작은 network(파라미터 약 5천 개)에서도 500 epoch은 아직 덜 학습된 상태이고, 10000 step의 loss도 내려가는 중이다(−6.25 → −6.36).
- 그래도 평균 episode 길이는 683(seed 1)으로 일찍 넘어진다.

## 추가: mean action vs sample action (Hopper)

seed가 같으면 학습된 weight가 같고(`get_action`은 학습에 쓰이지 않는다) 평가 때 action만 다르다.

| step | sample action | mean action | 차이 | 학습된 σ |
|---|---|---|---|---|
| 1000 | 998 (1038, 790, 1167) | 1193 (1429, 917, 1233) | +195 (+20%), seed 3개 모두 + | 약 0.08 |
| 10000 | 1846 (2339, 1781, 1418) | 1967 (2602, 1514, 1786) | +121 (+7%), seed 2는 − | 약 0.03 |

- action 범위 [−1, 1]에 σ ≈ 0.08의 noise를 매 step 더하는 것만으로 1000 step에서 20% 차이가 난다. 작은 오차가 쌓이는 compounding error다.
- 오래 학습하면 σ가 줄어 차이도 줄고, 10000 step에서는 seed 오차와 구분되지 않는다.
- 1000 → 10000 step의 개선은 대부분 mean(policy 자체)이 좋아진 덕이다. noise 없는 mean action으로도 1193 → 1967이다.

## §4 DAgger

![DAgger](figures/dagger_curves.png)

*그림 3. DAgger iteration별 eval return(seed 3개 평균 ± std). iteration 0은 expert data만으로 학습한 BC이고, 이후 iteration마다 현재 policy로 1000 env step을 모아 expert label을 붙여 합친다. network·학습 설정은 표 1과 같다(iteration마다 gradient step 1000, batch 100). 평가 `eval_batch_size 5000`, `ep_len 1000`. 파랑 = 수집·평가 모두 sample action, 주황 = mean action(`--act_mean`), 점선 = expert data의 return. run당 50~90초.*

| iteration | 0 (BC) | 1 | 2 | 3 | 4 | 5 | 6 | 9 |
|---|---|---|---|---|---|---|---|---|
| Hopper, sample | 998 ± 192 | 1822 ± 910 | 3191 ± 383 | 3474 ± 344 | 3033 ± 854 | **3722 ± 10** | 3637 ± 124 | 3717 ± 4 |
| Hopper, mean | 1193 ± 259 | 991 ± 30 | 2359 ± 978 | 3275 ± 202 | 2526 ± 873 | 3250 ± 802 | **3716 ± 9** | 3718 ± 14 |
| Ant, sample | 4302 ± 603 | 4596 ± 89 | 4393 ± 329 | 4688 ± 99 | 4707 ± 65 | 4702 ± 29 | 4609 ± 97 | 4434 ± 418 |
| Ant, mean | 4678 ± 112 | 4702 ± 34 | 4702 ± 37 | 4653 ± 69 | 4470 ± 439 | 4762 ± 30 | 4711 ± 41 | 4664 ± 100 |

- **Hopper**: BC(27~32%)가 DAgger 몇 iteration 만에 expert 수준이 된다. sample action은 iteration 5(transition 약 7000개)에서 3722 ± 10에 도달하고, mean action은 iteration 6에서 도달했다가 흔들린 뒤 iteration 9에서 안정된다. BC는 데이터를 4배로 늘려도 평평했고(그림 1) gradient step을 10배로 늘려도 50%였다. 차이는 expert data를 더 모으는 데서가 아니라 policy가 실제로 가는 state에 label을 받는 데서 나온다.
- **Ant**: BC가 이미 expert의 92%(mean action이면 100%)라 DAgger로 더 얻을 것이 거의 없다. iteration마다 4200~4800 사이에서 흔들린다(rollout 몇 개의 차이).
- **Sample vs mean**: BC 평가에서는 mean action이 나았지만(1000 step에서 +20%), Hopper DAgger에서는 sample action으로 모은 쪽이 더 빨리 올라갔다(iteration 1: 1822 대 991, iteration 5: 3722 대 3250). noise 때문에 경로에서 조금씩 벗어난 state를 방문하고, 거기에 expert label이 붙어 회복 데이터가 늘어난 것으로 본다. demonstration에 일부러 noise를 넣는 DART(Laskey et al. 2017, arXiv 1703.09327)와 같은 방향이다. seed가 3개뿐이고 중간 iteration의 error bar가 커서 관찰로만 둔다.
- iteration 0 값은 같은 설정의 BC 결과와 같다(Hopper sample 998 = 표 1, mean 1193 = mean action 실험).

## §1 Analysis: distribution shift의 상한

**설정** (과제 PDF p.1). discrete MDP, horizon $T$, deterministic expert $\pi^{\star}$. 학습 policy의 실수 확률을 $m(s)=\pi_\theta(a\neq\pi^{\star}(s)\mid s)$, 시각 $t$의 실수율을 $\varepsilon_t=\mathbb E_{p_{\pi^{\star}}(s_t)}[m(s_t)]$라 하면 가정은 $\frac1T\sum_{t=1}^T\varepsilon_t\le\varepsilon$, 곧 $\sum_t\varepsilon_t\le T\varepsilon$이다.

강의보다 약한 가정이다. 강의의 첫 분석은 training data의 모든 state에서 $m(s)\le\epsilon$을, 둘째 분석은 시각마다 $\varepsilon_t\le\epsilon$을 가정했다(2026 Lecture 2 슬라이드 p.27–28). 과제는 시간 평균만 가정하므로 실수가 특정 시각에 몰려도 된다. 이 평균은 expert transition을 시각과 상관없이 섞어 뽑은 state 위의 실수율이고, 여기서 쓴 minibatch(buffer 전체에서 무작위)가 뽑는 분포와 같다.

### 1번: $\sum_{s_t}\lvert p_{\pi_\theta}(s_t)-p_{\pi^{\star}}(s_t)\rvert\le 2T\varepsilon$

1. **나란히 걷기.** 학습 policy와 expert를 같은 시작 state에서 같이 돌린다. 학습 policy는 첫 실수 전까지 expert와 같은 action을 하므로 같은 state를 지나고, 첫 실수에서 갈라진다.
2. **첫 실수의 확률.** $E_k$ = "학습 policy가 시각 $k$에 처음 틀림". 첫 실수 직전까지는 expert 경로 위에 있으므로
   $$P(E_k)=\sum_{s_{1:k}}p_{\pi^{\star}}(s_{1:k})\Big[\prod_{j<k}(1-m(s_j))\Big]m(s_k)\le\sum_{s_{1:k}}p_{\pi^{\star}}(s_{1:k})\,m(s_k)=\varepsilon_k .$$
   "시각 $k$에 틀림"(학습 policy 경로 위)으로 정의하면 그 확률은 $p_{\pi_\theta}(s_k)$ 위의 평균이라 $\varepsilon_k$로 묶을 수 없다.
3. **Union bound.** $q_t$ = "$t$ 전에 한 번이라도 틀림" $=\bigcup_{k<t}E_k$의 확률.
   $$q_t\le\sum_{k=1}^{t-1}P(E_k)\le\sum_{k=1}^{t-1}\varepsilon_k\le\sum_{k=1}^{T}\varepsilon_k\le T\varepsilon .$$
   ($E_k$끼리 배반이라 첫 부등호는 등호다.) 시각마다 $\varepsilon t$로는 묶을 수 없다. 예: $T=100,\ \varepsilon=0.01$에서 시각 1에서만 늘 틀리면($\varepsilon_1=1$) 평균은 $0.01$이지만 $q_2=1$이다.
4. **공유 덩어리 상쇄.** $A(s)=P(t\text{ 전에 안 틀림},\ s_t=s)$는 둘이 아직 같이 있는 경우라 두 분포에 똑같이 들어 있다($A\le p_{\pi^{\star}}$, $A\le p_{\pi_\theta}$, $\sum_sA=1-q_t$).
   $$p_{\pi_\theta}=A+B,\quad p_{\pi^{\star}}=A+C,\qquad B,C\ge0,\quad \textstyle\sum_sB=\sum_sC=q_t .$$
   $B$는 갈라진 뒤 학습 policy의 위치, $C$는 갈라진 뒤 expert의 위치다(expert가 틀린 것이 아니다). 따라서
   $$\sum_s\lvert p_{\pi_\theta}(s_t)-p_{\pi^{\star}}(s_t)\rvert=\sum_s\lvert B-C\rvert\le\sum_sB+\sum_sC=2q_t\le 2T\varepsilon .$$

**강의 식과의 차이.** 강의 슬라이드 p.28처럼 $p_{\pi_\theta}=(1-q_t)\,p_{\pi^{\star}}+q_t\,p_{\text{mistake}}$로 쓰면 안 틀린 경로의 분포가 expert 분포를 같은 비율로 줄인 것이라고 가정하게 된다. 학습 policy가 특정 state에서 더 잘 틀리면 이 가정이 깨진다. 예: 시작 $\{A,B\}$ 반반, expert action이면 $A\to A',\ B\to B'$, 학습 policy는 $A$에서만 0.2 확률로 틀려 $X$로 간다. 그러면 $t=2$에서 $p_{\pi_\theta}=(0.4, 0.5, 0.1)$, $(1-q)p_{\pi^{\star}}=(0.45, 0.45, 0)$이라 $p_{\text{mistake}}(A')=-0.5$가 되어 분포가 아니다. 공유 덩어리 $A=(0.4, 0.5, 0)$로 쓰면 $B=(0,0,0.1)$, $C=(0.1,0,0)$이고 $\sum\lvert B-C\rvert=0.2=2q_2$로 꽉 찬다.

**실수는 action 기준이다.** $a\neq\pi^{\star}(s)$이면 같은 state에 도착해도 실수로 센다. 그런 경우 $B=C$가 되어 분포 차이는 0인데 $\varepsilon>0$이다. $\varepsilon=0$이면 분포가 같지만 역은 성립하지 않고, 이 상한은 expert와 다른 action을 모두 해롭다고 보는 비관적인 값이다.

### 2번: $J(\pi)=\sum_{t=1}^T\mathbb E_{p_\pi(s_t)}[r(s_t)]$, $\lvert r\rvert\le R_{\max}$

**(a) reward가 마지막 state에만 있을 때.** $t<T$ 항이 모두 0이라
$$\lvert J(\pi^{\star})-J(\pi_\theta)\rvert=\Big\lvert\sum_s\big(p_{\pi^{\star}}(s_T)-p_{\pi_\theta}(s_T)\big)r(s)\Big\rvert\le R_{\max}\sum_s\lvert p_{\pi^{\star}}(s_T)-p_{\pi_\theta}(s_T)\rvert\le 2T\varepsilon R_{\max}=O(T\varepsilon).$$

**(b) 임의의 reward.** 시각마다 (a)와 같은 상한이 붙고 그런 항이 $T$개다.
$$\lvert J(\pi^{\star})-J(\pi_\theta)\rvert\le\sum_{t=1}^T R_{\max}\sum_s\lvert p_{\pi^{\star}}(s_t)-p_{\pi_\theta}(s_t)\rvert\le T\cdot 2T\varepsilon R_{\max}=O(T^2\varepsilon).$$

강의는 시각마다 $2\epsilon t$를 써서 $\sum_t 2\epsilon t\approx\epsilon T^2$를 얻었고, 과제는 약한 가정 때문에 시각마다 전체 예산 $2T\varepsilon$를 쓴다. 상수만 2배 다르고 차수는 같다. 이 차수는 줄일 수 없다. state $G_1\to\cdots\to G_T$(reward $+R$)와 흡수 state $X$(reward $-R$)에서 학습 policy가 $G_1$에서만 확률 $T\varepsilon$로 틀려 $X$로 빠지면, 시간 평균 실수율은 $\varepsilon$인데 $J(\pi^{\star})-J(\pi_\theta)=2T(T-1)\varepsilon R$로 상한의 $(T-1)/T$다.

수치 확인(증명 아님): `scripts/analysis_bound_check.py`는 무작위 discrete MDP 2000개(state 6, action 3, $T=8$)에서 중간 단계($A\le p$, $q_t\le\sum_{k<t}\varepsilon_k$, $\sum\lvert\cdot\rvert\le2q_t$)와 1번·2(b)의 상한을 확인하고, 위의 꽉 찬 예를 계산한다($T=50,\ \varepsilon=0.01$: 차이 49, 상한 50).

## 재현

명령은 저장소 맨 위에서 실행한다. 공용 가상환경과 실행 wrapper는 `tools/`에 있다(`tools/run.sh`: 메모리 상한 1200M, thread 4개). 원본의 conda·`pip install -e .` 설치는 쓰지 않는다. 원본 과제 코드와 안내: [berkeleydeeprlcourse/homework_fall2023](https://github.com/berkeleydeeprlcourse/homework_fall2023) (`hw1/`).

```bash
# 한 번 실행 (과제 PDF의 예)
bash tools/run.sh hw1_2023_imitation_learning_bc_dagger cs285/scripts/run_hw1.py \
  --expert_policy_file cs285/policies/experts/Ant.pkl --expert_data cs285/expert_data/expert_data_Ant-v4.pkl \
  --env_name Ant-v4 --exp_name bc_ant --n_iter 1 --video_log_freq -1 --eval_batch_size 5000

# 표 1, 그림 1–3, mean action 실험 (실행 log는 results/logs/)
S=homework/hw1_2023_imitation_learning_bc_dagger/scripts
bash $S/bc_experiments.sh table
bash $S/bc_experiments.sh sweep Hopper expert_data_size 125 250 500 1000 2000
bash $S/bc_experiments.sh sweep Hopper num_agent_train_steps_per_iter 100 300 1000 3000 10000
bash $S/bc_experiments.sh actmean Hopper 1000 10000
bash $S/bc_experiments.sh dagger Hopper
bash $S/bc_experiments.sh dagger Ant
bash tools/run.sh hw1_2023_imitation_learning_bc_dagger scripts/bc_report.py table
bash tools/run.sh hw1_2023_imitation_learning_bc_dagger scripts/bc_report.py sweep Hopper expert_data_size \
  --xlabel "expert transitions used (random subset of 2000; 1000 gradient steps)" --out figures/bc_sweep_data_size_hopper.png
bash tools/run.sh hw1_2023_imitation_learning_bc_dagger scripts/bc_report.py sweep Hopper num_agent_train_steps_per_iter \
  --xlabel "gradient steps (batch 100; all 2000 expert transitions)" --out figures/bc_sweep_train_steps_hopper.png
bash tools/run.sh hw1_2023_imitation_learning_bc_dagger scripts/bc_report.py dagger Ant Hopper --out figures/dagger_curves.png

# §1 Analysis 수치 확인 (numpy만, 몇 초)
.venv/bin/python homework/hw1_2023_imitation_learning_bc_dagger/scripts/analysis_bound_check.py
```
