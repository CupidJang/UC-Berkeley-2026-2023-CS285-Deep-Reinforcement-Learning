# HW3 (Spring 2026): Q-Learning and Actor-Critic

[English](README.en.md) | **한국어**

Discrete action은 DQN으로 CartPole → LunarLander(double Q) → MsPacman, continuous action은 SAC로 InvertedPendulum → HalfCheetah를 풀고 temperature auto-tuning과 clipped double-Q를 비교했다. 2.4–3.6과 3.5 선택 실험(고정 temperature sweep)까지 했다. 핵심 `TODO`는 직접 구현했고(`src/agents/dqn_agent.py`, `src/agents/sac_agent.py`, `src/scripts/run_dqn.py`, `src/scripts/run_sac.py`), 실험 스크립트·그림·이 문서는 Claude와 함께 만들었다.

- 실행 위치: CartPole과 sanity check는 노트북 CPU(공용 `.venv`, `tools/run.sh`), LunarLander·Hopper는 Kaggle CPU, MsPacman·HalfCheetah는 Kaggle T4. Kaggle 실행기는 `tools/kaggle_hw3/`, 결과는 `runs/hw3_2026_dqn_sac/`에 있다.
- eval return은 eval episode 10개의 평균이다. DQN은 greedy(ε = 0), SAC는 학습 때처럼 actor 분포에서 sample(`get_action`의 `.sample()`)해 평가한다.

## 영상

모두 run의 마지막 weight(`agent.pt`)이고, DQN은 greedy(ε = 0), SAC는 policy 분포에서 sample했다. seed 0–4 중 return이 가장 큰 episode를 골랐다(괄호는 5개의 범위). 성능은 아래 각 절의 eval 수치가 기준이다.

| CartPole (DQN) | LunarLander (double Q) | MsPacman (double Q) |
|---|---|---|
| <img src="figures/videos/cartpole.gif" width="260"> | <img src="figures/videos/lunarlander.gif" width="300"> | <img src="figures/videos/mspacman.gif" width="200"> |
| return 129(122 ~ 129) | return 298(251 ~ 298) | score 2200(690 ~ 2200), 앞 31초 |

| HalfCheetah (SAC, temperature auto-tuning) | Hopper (SAC, clipped double Q) |
|---|---|
| <img src="figures/videos/halfcheetah.gif" width="400"> | <img src="figures/videos/hopper.gif" width="360"> |
| return 9662(7670 ~ 9662), 1000 step 중 앞 8초 | return 3378(1284 ~ 3378), 1000 step 중 앞 6초 |

- 다시 만들기: `MUJOCO_GL=egl bash tools/run.sh hw3_2026_dqn_sac scripts/make_videos.py [cartpole lunarlander mspacman halfcheetah hopper]`

## 2.4 CartPole: 기본 DQN

![CartPole DQN](figures/dqn_cartpole.png)

왼쪽은 env step 대 eval return(2500 step마다 eval)이다. 오른쪽은 Q 값 점검으로, 점선은 target 복사 k번을 Bellman backup k번으로 볼 때 매 step 보상 1인 상태의 값 (1 − γ^k)/(1 − γ)이다.

| seed | eval이 처음 500에 닿은 step | 500인 eval 수 | 마지막 10번 평균 |
|---|---|---|---|
| 1 | 22,500 | 2/40 | 208 |

과제 기준("학습 중 한 번이라도 500")을 22,500 step에 넘었지만 500을 유지하지는 못했다. CartPole은 디버그용이고, 같은 코드로 LunarLander·MsPacman 기준을 넘었다.

## 2.5 Double Q: LunarLander와 MsPacman

### LunarLander-v2 (50만 step, seed 1)

![LunarLander double-Q DQN](figures/dqn_lunarlander.png)

| eval이 처음 200에 닿은 step | 200 이상인 eval 수 | 최대 | 마지막 10번 평균 |
|---|---|---|---|
| 130,000 | 20/50 | 275 | 223 |

과제 기준("한 번이라도 200")을 13만 step에 넘었다. Kaggle CPU에서 50.5분, W&B run `puagxcuw`.

### MsPacman (100만 step, seed 1)

![MsPacman train and eval return](figures/dqn_mspacman.png)

- train은 episode마다 점, 최근 20 episode의 이동 평균을 선으로 그렸다. eval은 10판 평균이다.
- eval 평균이 처음 1500에 닿은 것은 40만 step이다. 1500 이상인 eval은 100번 중 26번, 최대 eval 평균은 2776, 한 판 최대는 4840이다.
- Kaggle T4에서 2시간 25분, W&B run `aouqrftt`.

| 구간 | ε | train 평균 | eval 평균 |
|---|---|---|---|
| 0–2만 | 1.0 (random) | 240 | 60 |
| 6만–15만 | 약 0.9 → 0.75 | 334 | 512 |
| 15만–30만 | 약 0.75 → 0.5 | 553 | 718 |
| 50만 이후 | 0.01 | 두 곡선이 거의 붙음 | |

**train과 eval이 초반에 다른 이유**
- ε = 1인 2만 step 전에는 eval이 train보다 훨씬 낮았다(60 대 240). eval은 아직 학습되지 않은 Q network의 greedy policy라 같은 행동을 되풀이하다 갇히고, train은 random하게 움직여 더 많이 먹었다.
- 6만–30만 step에서는 반대로 eval이 높았다(512 대 334, 718 대 553). Q가 쓸 만해져 greedy 행동은 좋아졌지만 train은 ε이 0.9–0.5라 대부분 random이었다.
- ε이 0.01이 된 50만 step 뒤로는 두 policy가 거의 같아져 곡선이 붙었다. 남은 차이는 1%의 random 행동과 noise 차이다(train은 한 판씩, eval은 10판 평균).
- ε은 2만 step까지 1.0이고, 그 뒤 50만 step까지 0.01로 선형 감소한다(`src/configs/dqn_config.py`). eval은 `get_action`의 기본값 ε = 0을 쓴다.

## 2.6 Hyperparameter: target network 갱신 주기 (LunarLander)

![LunarLander target_update_period sweep](figures/dqn_lunarlander_tup.png)

| `target_update_period` | eval이 처음 200에 닿은 step | 200 이상인 eval 수 | 최대 | 마지막 10번 평균 |
|---|---|---|---|---|
| 1000 (기본) | 130,000 | 20/50 | 275 | 223 |
| 2000 | 220,000 | 17/50 | 275 | 199 |
| 3000 | 260,000 | 14/50 | 267 | 221 |
| 4000 | 470,000 | 1/50 | 219 | 102 |

- **고른 이유:** 주기가 길면 online network와 target network의 상관이 낮아져 double Q가 overestimation을 더 잘 줄일 것으로 기대했다. 반대로 target이 드물게 바뀌면 값이 복사 한 번에 한 단계씩만 전파되어 학습이 느려질 것으로 보았다.
- **결과:** 주기가 길수록 늦게 배웠다. eval 평균이 처음 200에 닿은 시점은 13만(1000) → 22만 → 26만 → 47만 step(4000)이다. 4000은 50만 step 안에 200을 한 번만 넘어 수렴하지 못했고, 9.5만–10.5만 step의 training batch 평균 Q도 37.9(1000) → 9.2(4000)로 낮았다. 출렁임이 줄 것이라는 예상과 달리 25만 step 이후 eval 곡선(eval마다의 평균)의 표준편차는 오히려 커졌다(49 → 81).
- **한계:** seed 1개. 기본값보다 짧은 주기는 돌리지 않았다. Q를 실제 discounted return과 비교하지 않아 overestimation이 실제로 줄었는지는 확인하지 못했다.

2000·3000·4000은 Kaggle CPU에서 동시에 돌렸다(77분). W&B run `teu60uk6`, `x3f7c693`, `9bxnur31`.

## 3.4 HalfCheetah: SAC (고정 temperature 0.1)

![HalfCheetah SAC](figures/sac_halfcheetah.png)

| seed | eval이 처음 6000에 닿은 step | 6000 이상인 eval 수 | 최대 | 마지막 10번 평균 |
|---|---|---|---|---|
| 1 | 345,000 | 128/200 | 9525 | 9387 |
| 2 | 245,000 | 148/200 | 9858 | 9375 |

- 두 seed 모두 과제 기준("한 번이라도 6000")을 넘었다.
- 100만 step, Kaggle T4에서 seed마다 3시간 51분(71.7 steps/s, 두 seed를 GPU 1장씩 동시에). W&B run `bsvbvosy`, `g2nzqvvj`.
- entropy는 3.7에서 약 −6.2로 내려갔다(6차원 action이라 최대 entropy는 6·log 2 ≈ 4.16). Q는 약 800까지 올랐다.

## 3.5 Temperature auto-tuning

![HalfCheetah fixed vs auto-tuned temperature](figures/sac_halfcheetah_autotune.png)

색은 방법, 선 모양은 seed(실선 1, 점선 2)다. 오른쪽 그림에서 고정 temperature run은 0.1 수평선이다. Auto-tuning은 α = exp(log α)를 Adam으로 배우고, target entropy는 −dim A = −6, 시작값은 0.1이다.

| | 고정 0.1 (seed 1 / 2) | auto-tuning (seed 1 / 2) |
|---|---|---|
| 6000 첫 도달 | 34.5만 / 24.5만 | 22만 / 24.5만 |
| 6000 이상인 eval 수 | 128 / 148 (200번 중) | 155 / 149 (200번 중) |
| 최대 | 9525 / 9858 | 9844 / 9751 |
| 마지막 10번 평균 | 9387 / 9375 | 9665 / 9587 |
| α (끝) | 0.1 | 0.130 / 0.133 |

**① Auto-tuning이 고정 temperature만큼 하나?**
seed 2개라 단정할 수 없지만 고정 0.1과 비슷하거나 조금 나았다(마지막 10번 평균 9665·9587 대 9387·9375, 6000 첫 도달 22만·24.5만 대 34.5만·24.5만 step). temperature를 손으로 고르지 않고 이만큼 얻었다.

**② Temperature는 어떻게 변하나?**
α는 0.1에서 3만 step 만에 0.022까지 내려갔다가 계속 올라 100만 step에서 0.13이 되었다. 끝까지 천천히 오르고 있어 완전히 안정되지는 않았다. 내려갔다가 수렴할 것으로 예상했고, 다시 오르는 것은 예상하지 못했다.

**③ HalfCheetah에서 왜 이렇게 변하나?**
α는 entropy가 target(−6)보다 크면 내려가고 작으면 올라간다. 초기 policy는 entropy가 약 3.7로 target보다 훨씬 커서 α가 빠르게 줄었다. 그 뒤 Q가 0에서 약 900까지 커지면서 actor가 더 결정적으로 가려 했고, entropy를 target에 붙잡아 두려면 α도 커져야 했다(Q 479 → 905일 때 α 0.077 → 0.130). 실제로 entropy는 50만 step 뒤 평균 −6.0으로 target을 지켰다. α는 reward(Q)의 크기를 따라가며 entropy와 return의 균형을 맞춘다.

100만 step, Kaggle T4에서 seed마다 약 4시간. W&B run `tkd0v27f`, `947kotvi`.

### 선택 실험: 고정 temperature sweep

![HalfCheetah temperature sweep](figures/sac_halfcheetah_temp_sweep.png)

모두 seed 1이다. 파란색이 진할수록 β가 크고, 주황은 auto-tuning이다. 0.1은 3.4의 seed 1 run, auto-tuning은 위 seed 1 run이다.

| temperature | eval이 처음 6000에 닿은 step | 6000 이상인 eval 수 | 최대 | 마지막 10번 평균 | entropy (50만 step 이후 평균) |
|---|---|---|---|---|---|
| 0.01 | 250,000 | 146/200 | 8638 | 8404 | −16.9 |
| 0.05 | 235,000 | 153/200 | 9902 | 9737 | −9.3 |
| 0.1 | 345,000 | 128/200 | 9525 | 9387 | −6.1 |
| 0.5 | — | 0/200 | 4179 | 4140 | 1.6 |
| 1.0 | — | 0/200 | 2812 | 2780 | 3.0 |
| auto-tuning (끝 α 0.13) | 220,000 | 155/200 | 9844 | 9665 | −6.0 |

**Temperature에 얼마나 민감한가?**
0.01–0.1에서는 모두 6000을 넘었고 마지막 10번 평균도 8404–9737로 차이가 작았다. 0.5부터는 6000에 한 번도 닿지 못했다(최대 4179, 1.0은 2812). 이 두 run은 entropy가 1.6, 3.0으로 target(−6)보다 훨씬 커서 policy가 거의 무작위에 머물렀다. 반대로 0.01은 entropy −16.9로 지나치게 결정적이 되어 0.05·0.1보다 최대와 마지막 평균이 낮았다. 너무 작으면 조금 손해지만, 너무 크면(0.5 이상) 학습 자체가 안 된다.

**Auto-tuning은 손으로 찾지 않고 좋은 값을 찾았나?**
끝 α가 0.13으로 잘 된 범위(0.05–0.1) 가까이에 있었고, 결과는 sweep에서 가장 좋은 0.05 바로 다음이었다(마지막 10번 평균 9665 대 9737). 6000에는 가장 먼저 닿았다(22만 step). 값 다섯 개를 따로 돌리지 않고 run 하나로 이만큼 얻었다. 모두 seed 1 하나라 작은 차이는 seed에 따라 바뀔 수 있다.

0.01·0.05·0.5·1.0 네 run을 Kaggle T4 kernel 하나에서 동시에 돌렸다(GPU 1장에 2개씩, 각 7시간). W&B run `2q3ly6zz`(0.01), `hs9q50qk`(0.05), `nzt02mtb`(0.5), `whu8ajng`(1.0).

## 3.6 Clipped double-Q (Hopper)

![Hopper single-Q vs clipped double-Q](figures/sac_hopper_q.png)

| | single-Q (critic 1개, mean) | clipped double-Q (critic 2개, min) |
|---|---|---|
| eval 최대 | 827 | 2266 |
| eval 마지막 10번 평균 | 708 | 1715 |
| eval 1500 이상 | 0/100 | 15/100 (첫 도달 39.5만 step) |
| episode 길이 / step당 reward (마지막 10번) | 213 / 3.32 | 482 / 3.56 |
| training batch 평균 Q (45만 step 이후) | 263 | 251 |
| 실제 discounted return 추정 (아래) | 약 180–184 | 약 273–276 |

**어느 쪽이 나았고, overestimation과는 어떤 관계인가**
- clipped double-Q가 훨씬 나았다(eval 최대 2266 대 827, 마지막 10번 평균 1715 대 708).
- single-Q는 Q가 더 높았는데(263 대 251) return은 절반도 안 됐다. episode 길이와 step당 reward로 실제 discounted return을 대략 계산하면 single은 약 180으로 Q가 약 43% overestimation이고, clipped는 약 275로 오히려 조금 underestimation이다. min backup이 비관적으로 잡아 overestimation을 없앤 것과 맞는다.
- overestimation된 Q를 따라 actor가 실제로는 나쁜 행동을 좋게 보고 고르면서 성능이 떨어진 것으로 보인다.
- 한계: seed 1개. 두 설정은 critic 수, backup 방식, actor 결합을 함께 바꾸므로 차이를 min 하나의 효과로 단정할 수 없다(아래 구현 메모). Q는 옛 policy 데이터가 섞인 buffer batch에서 잰 값이라 비교는 대략적이다.
- 실제 discounted return 추정: episode 평균 길이 L과 step당 평균 reward r로 각 상태의 discounted return-to-go r·(1 − γ^(L−t))/(1 − γ)를 t에 대해 평균했다(γ = 0.99). entropy bonus β·H(β = 0.1, 기록된 entropy)를 reward에 더한 값까지 범위로 적었다.

50만 step, 둘을 Kaggle CPU에서 동시에 돌렸다(single 4시간 2분, clipped 5시간 17분). W&B run `q87oqofd`, `v5b7dvlk`.

## 구현 메모
- **actor loss와 critic 결합:** backup이 `min`이면 actor loss도 critic들의 min을, 아니면 평균을 쓴다(`sac_agent.py`의 `actor_loss_reparametrize`). 그래서 3.6의 두 설정은 critic 수와 backup뿐 아니라 actor가 보는 Q도 다르다.
- **Entropy:** tanh-Gaussian은 entropy의 closed form이 없어 reparameterized sample 하나로 −log π(a|s)를 추정한다. critic target에는 γ(1 − d) 안쪽에 β·H(π(·|s′))를 더한다.
- **Temperature auto-tuning:** `log_alpha`를 학습 parameter로 두고 loss E[−α(log π + H_target)]을 Adam으로 줄인다(dual gradient descent). H_target = −dim A.
- **원본에서 고친 곳**
  - `WANDB_MODE` 환경 변수를 따르게 했다(`log_utils.py`, 두 실행 스크립트).
  - eval 평균이 가장 높았던 policy를 `agent_best.pt`로 따로 저장한다(`run_dqn.py`, `run_sac.py`).
  - Pylance·pyright 타입 오류 104개를 없앴다. 대부분 시작 코드의 타입 표기를 실제로 넘기는 값에 맞춘 것이다(`Sequence[int]`, `parameters()`의 iterator, torch 2의 `LRScheduler`, `from_numpy`·`to_numpy`의 overload, replay buffer가 받는 int·float·bool). gym 0.25의 4개·5개 반환 union은 `cast`로, 늦게 채우는 속성은 `None`이 아님을 알리는 `assert`로 처리했다. 실행 동작은 그대로이고, 결과 표의 run은 모두 이 수정 전에 돌렸다.
  - 검증: seed를 고정한 fingerprint 비교에서 수정 전후가 같았다(두 buffer의 sample, DQN(CartPole·Atari)과 SAC(auto temperature·min backup, 고정 std)의 action·update 통계·parameter, 분포 세 가지, trajectory 수집, Atari wrapper, logger). 2500 step짜리 DQN·SAC 학습도 끝까지 돌았다.

## 재현

**로컬.** 저장소 맨 위에서 실행한다. `tools/run.sh`가 이 과제 코드를 `PYTHONPATH`에 두고 과제 폴더로 들어가며, 메모리 상한(1200M)과 스레드 4개를 건다.

```bash
bash tools/run.sh hw3_2026_dqn_sac src/scripts/run_dqn.py -cfg experiments/dqn/cartpole.yaml --eval_interval 2500
bash tools/run.sh hw3_2026_dqn_sac src/scripts/run_sac.py -cfg experiments/sac/sanity_invertedpendulum.yaml
bash tools/run.sh hw3_2026_dqn_sac src/scripts/run_sac.py -cfg experiments/sac/sanity_invertedpendulum_autotune.yaml
```

**Kaggle.** `tools/kaggle_hw3/launch.py`로 비공개 kernel을 만든다. 설정 yaml은 원본 그대로이고, 2.6과 temperature sweep만 `키=값`으로 사본을 고쳤다. 회수는 `launch.py fetch NAME -o runs/<폴더>`, W&B 업로드는 `bash tools/kaggle_hw3/wandb_sync.sh <offline-run 폴더>`다. 쓴 명령:

```bash
K="python3 tools/kaggle_hw3/launch.py push"
$K ll-dq-sd1    --device cpu --hours 3   --stage 1:1 --job "ll_dq_sd1 experiments/dqn/lunarlander.yaml --seed 1"
$K pacman-sd1   --device gpu --hours 4.5 --job "pacman_sd1 experiments/dqn/mspacman.yaml --seed 1"
$K ll-sweep-tup --device cpu --hours 4   --stage 3:1 \
   --job "tup2000 experiments/dqn/lunarlander.yaml target_update_period=2000 exp_name=dqn_tup2000 --seed 1" \
   --job "tup3000 experiments/dqn/lunarlander.yaml target_update_period=3000 exp_name=dqn_tup3000 --seed 1" \
   --job "tup4000 experiments/dqn/lunarlander.yaml target_update_period=4000 exp_name=dqn_tup4000 --seed 1"
$K hc-sd12      --device gpu --hours 6   --stage 2:2 \
   --job "hc_sd1 experiments/sac/halfcheetah.yaml --seed 1" --job "hc_sd2 experiments/sac/halfcheetah.yaml --seed 2"
$K hc-autotune  --device gpu --hours 6   --stage 2:2 \
   --job "hc_at_sd1 experiments/sac/halfcheetah_autotune.yaml --seed 1" --job "hc_at_sd2 experiments/sac/halfcheetah_autotune.yaml --seed 2"
$K hc-temp-sweep --device gpu --hours 9 --stage 4:1 \
   --job "hc_t0.01 experiments/sac/halfcheetah.yaml temperature=0.01 exp_name=sac_temp0.01 --seed 1" \
   --job "hc_t0.05 experiments/sac/halfcheetah.yaml temperature=0.05 exp_name=sac_temp0.05 --seed 1" \
   --job "hc_t0.5 experiments/sac/halfcheetah.yaml temperature=0.5 exp_name=sac_temp0.5 --seed 1" \
   --job "hc_t1.0 experiments/sac/halfcheetah.yaml temperature=1.0 exp_name=sac_temp1.0 --seed 1"
$K hopper-q     --device cpu --hours 9   --stage 2:2 \
   --job "hop_single experiments/sac/hopper_singleq.yaml --seed 1" --job "hop_clip experiments/sac/hopper_clipq.yaml --seed 1"
```

**그림.** 회수한 `runs/hw3_2026_dqn_sac/kaggle_hw3_*`와 로컬 CartPole run `runs/hw3_2026_dqn_sac/local/`을 읽는다.

```bash
bash tools/run.sh hw3_2026_dqn_sac scripts/plot_dqn_cartpole.py
bash tools/run.sh hw3_2026_dqn_sac scripts/plot_dqn_lunarlander.py
bash tools/run.sh hw3_2026_dqn_sac scripts/plot_dqn_mspacman.py
bash tools/run.sh hw3_2026_dqn_sac scripts/plot_sac.py
```

---

원본 과제 코드와 설명: [berkeleydeeprlcourse/homework_spring2026](https://github.com/berkeleydeeprlcourse/homework_spring2026)의 `hw3`.
