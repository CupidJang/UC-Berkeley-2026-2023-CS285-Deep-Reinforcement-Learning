# HW2 (Spring 2026): Policy Gradients

[English](README.en.md) | **한국어**

REINFORCE에 reward-to-go, advantage normalization, 신경망 baseline, GAE를 차례로 붙여 CartPole·HalfCheetah·LunarLander·InvertedPendulum에서 비교했다. 핵심 `TODO`는 직접 구현했고, 실험 스크립트·그림·이 문서는 Claude와 함께 만들었다. 모든 실행은 노트북 CPU(공용 `.venv`, `tools/run.sh`)에서 했다.

진행: Exp 1–4 완료

## 영상

환경마다 대표 run의 마지막 가중치(`runs/hw2_2026_policy_gradients/local/<run>/agent.pt`)로 episode 하나를 그렸다. 행동은 학습 중 평가처럼 정책 분포에서 뽑았고, 시연용이라 seed 0–4 중 return이 가장 큰 episode를 골랐다(괄호는 5개의 범위). 성능 수치는 각 Exp의 평가를 기준으로 한다.

| CartPole (reward-to-go + advantage normalization) | LunarLander (GAE λ = 0.98) |
|---|---|
| <img src="figures/videos/cartpole.gif" width="400"> | <img src="figures/videos/lunarlander.gif" width="400"> |
| return 200(최대, 5개 모두 200) | return 248(5개 −30 ~ 248) |
| HalfCheetah (신경망 baseline) | InvertedPendulum (seed 3) |
| <img src="figures/videos/halfcheetah.gif" width="400"> | <img src="figures/videos/invertedpendulum.gif" width="300"> |
| return 525(5개 262 ~ 525). 1000 step 중 앞 8초 | return 1000(최대, 5개 825 ~ 1000). 앞 6초 |

- 다시 만들기: `MUJOCO_GL=egl bash tools/run.sh hw2_2026_policy_gradients scripts/make_videos.py`

## Exp 1. CartPole: return estimator, normalization, batch size

![Exp 1 learning curves](figures/exp1_cartpole.png)

x축은 env step(`Train_EnvstepsSoFar`), y축은 Eval 평균 return이다. 점선은 normalization 없음, 실선은 `-na`. seed 1 하나로 돌렸다.

| run | Eval이 처음 200에 닿은 env step | 마지막 10 iteration Eval 평균 |
|---|---|---|
| `cartpole` | 60,390 | 167.0 |
| `cartpole_rtg` | 28,488 | 188.6 |
| `cartpole_na` | 23,487 | 200.0 |
| `cartpole_rtg_na` | 25,377 | 200.0 |
| `cartpole_lb` | 76,902 | 186.5 |
| `cartpole_lb_rtg` | 52,691 | 200.0 |
| `cartpole_lb_na` | 68,869 | 200.0 |
| `cartpole_lb_rtg_na` | 52,424 | 196.5 |

8개 모두 최대 return 200에 닿았다. 표 원본: [`results/exp1_summary.md`](results/exp1_summary.md)

**Normalization 없이 어느 estimator가 나았나?** reward-to-go. 처음 200까지 작은 batch에서 60k → 28k step, 큰 batch에서 77k → 53k step이었고, 마지막 10 iteration 평균도 두 batch size 모두 reward-to-go가 높다.

**왜 하나를 일반적으로 선호하나?** reward-to-go는 지금 행동이 바꿀 수 없는 과거 reward 항을 뺀다. 그 항의 기대값은 0이라 gradient의 기대값은 그대로이고 variance만 줄어든다. 이 실험은 `--discount`가 기본값 1.0이라 두 estimator의 기대값이 정확히 같다. 반례도 있었다. normalization을 켜면 trajectory return 쪽이 더 안정적이었다(작은 batch의 `rtg_na`는 200에 닿은 뒤 50k step 근처에서 90까지 떨어졌다가 회복). seed가 1개라 우연인지는 가리지 못했다.

**Normalization이 도움이 되었나?** 그렇다. trajectory return에서 크고(작은 batch 60k → 23k, 큰 batch 77k → 69k), reward-to-go에서는 작다(28k → 25k, 53k → 52k). CartPole은 reward가 매 step +1이라 trajectory return은 궤적의 모든 행동에 같은 큰 양수를 곱한다. 짧게 끝난 나쁜 궤적의 행동도 확률이 올라가고, 좋고 나쁨은 크기 차이로만 드러난다. batch 평균을 빼면 평균보다 짧은 궤적의 행동은 확률이 내려간다. reward-to-go는 실패 직전 행동의 가중치가 이미 작아서 normalization으로 더 얻을 것이 적다.

**Batch size가 영향을 주었나?** 그렇다. 큰 batch(`-b 4000`)는 gradient 추정의 variance가 작아 곡선이 덜 흔들리고 크게 무너지지 않았다. 대신 같은 env step에서 update 횟수가 4분의 1이라 처음 200에 닿은 step은 오히려 늦었다(작은 batch 23–60k, 큰 batch 52–77k). 안정성과 sample efficiency를 맞바꾼다.

명령(과제 PDF p.5 그대로, `scripts/run_exp1.sh`):

```bash
python src/scripts/run.py --env_name CartPole-v0 -n 100 -b 1000 --exp_name cartpole
python src/scripts/run.py --env_name CartPole-v0 -n 100 -b 1000 -rtg --exp_name cartpole_rtg
python src/scripts/run.py --env_name CartPole-v0 -n 100 -b 1000 -na --exp_name cartpole_na
python src/scripts/run.py --env_name CartPole-v0 -n 100 -b 1000 -rtg -na --exp_name cartpole_rtg_na
python src/scripts/run.py --env_name CartPole-v0 -n 100 -b 4000 --exp_name cartpole_lb
python src/scripts/run.py --env_name CartPole-v0 -n 100 -b 4000 -rtg --exp_name cartpole_lb_rtg
python src/scripts/run.py --env_name CartPole-v0 -n 100 -b 4000 -na --exp_name cartpole_lb_na
python src/scripts/run.py --env_name CartPole-v0 -n 100 -b 4000 -rtg -na --exp_name cartpole_lb_rtg_na
```

나머지 인자는 기본값이다(`--discount 1.0`, `-lr 5e-3`, `-l 2`, `-s 64`, `-eb 400`, `--seed 1`).

## Exp 2. HalfCheetah: 신경망 baseline

![Exp 2 baseline loss and eval return](figures/exp2_cheetah.png)

공통 인자는 `-n 100 -b 5000 -eb 3000 -rtg --discount 0.95 -lr 0.01`, seed 1이다. 왼쪽은 critic의 MSE(iteration마다 마지막 `-bgs` gradient step의 값), 오른쪽은 Eval 평균 return이다.

| run | 마지막 Eval return | 마지막 10 iteration Eval 평균 | baseline loss 처음 → 마지막 |
|---|---|---|---|
| baseline (`-blr 0.01 -bgs 5`, 과제 명령) | **453.6** | 425.6 | 200.2 → 17.6 |
| baseline 없음 (과제 명령) | -159.0 | -179.3 | - |
| baseline, `-bgs 1` | 5.7 | 51.2 | 230.6 → 62.5 |
| baseline, `-blr 0.001` | 163.3 | 186.2 | 191.6 → 15.6 |

baseline run은 seed 1에서 과제 기준(학습 끝 평균 return 300 이상)을 넘었다. 표 원본: [`results/exp2_summary.md`](results/exp2_summary.md)

**`-bgs`나 `-blr`를 줄이면 (a) baseline 학습 곡선은?** 기본값에서는 loss가 처음 2만 step 안에 200에서 수십으로 떨어진다. 줄이면 처음 10만 step 동안 loss가 높게 머물고 크게 요동친다(0–100k 평균: 기본 42, `-bgs 1` 173, `-blr 0.001` 264, 최고 약 490). `-blr 0.001`은 결국 기본값 수준(16)까지 내려오지만, `-bgs 1`은 끝까지 더 높고 흔들린다(63).

**(b) 정책 성능은?** 학습이 느려진다. 마지막 return이 기본 454, `-blr 0.001` 163, `-bgs 1` 6이다. critic이 덜 맞은 처음 10만 step 동안 두 run의 return은 baseline 없는 run과 거의 같고(0–100k 평균: 없음 -824, `-bgs 1` -809, `-blr 0.001` -892, 기본 -674), critic이 따라잡은 뒤에야 위로 벌어진다. state에만 의존하는 baseline은 틀려도 gradient를 bias시키지 않으므로, critic이 부정확하면 학습이 틀린 방향으로 가지 않고 variance 감소만 덜 얻어 느려진다. critic은 MC reward-to-go에 회귀하므로 `-blr`·`-bgs`가 variance 감소의 크기를 정한다.

명령(`scripts/run_exp2.sh`):

```bash
python src/scripts/run.py --env_name HalfCheetah-v4 -n 100 -b 5000 -eb 3000 -rtg --discount 0.95 -lr 0.01 --exp_name cheetah
python src/scripts/run.py --env_name HalfCheetah-v4 -n 100 -b 5000 -eb 3000 -rtg --discount 0.95 -lr 0.01 --use_baseline -blr 0.01 -bgs 5 --exp_name cheetah_baseline
python src/scripts/run.py --env_name HalfCheetah-v4 -n 100 -b 5000 -eb 3000 -rtg --discount 0.95 -lr 0.01 --use_baseline -blr 0.01 -bgs 1 --exp_name cheetah_baseline_bgs1
python src/scripts/run.py --env_name HalfCheetah-v4 -n 100 -b 5000 -eb 3000 -rtg --discount 0.95 -lr 0.01 --use_baseline -blr 0.001 -bgs 5 --exp_name cheetah_baseline_blr0.001
```

## Exp 3. LunarLander: GAE λ

![Exp 3 learning curves](figures/exp3_lunar_lander.png)

공통 인자는 과제 명령 그대로(`--ep_len 1000 --discount 0.99 -n 200 -b 2000 -eb 2000 -l 3 -s 128 -lr 0.001 -rtg --use_baseline`), seed 1이다. 굵은 선은 10 iteration moving average, 옅은 선은 iteration마다의 Eval 평균 return이다. 표는 moving average 전 값이다.

| λ | Eval 최대 | 처음 150을 넘은 env step | 150을 넘은 iteration 수(200 중) | 마지막 10 iteration Eval 평균 | 마지막 10 iteration episode 길이 |
|---|---|---|---|---|---|
| 0 | 132.1 | - | 0 | -61.6 | 321 |
| 0.95 | 128.8 | - | 0 | -52.4 | 1000 |
| 0.98 | **240.8** | 358,804 | **17** | **166.3** | 507 |
| 0.99 | 179.4 | 276,558 | 7 | 77.8 | 579 |
| 1 | 227.5 | 340,960 | 4 | 125.4 | 933 |

가장 좋은 run(λ = 0.98)이 학습 중 150을 넘어 과제 기준을 채웠다. 표 원본: [`results/exp3_summary.md`](results/exp3_summary.md)

**λ는 성능에 어떤 영향을 주었나?** 양 끝보다 1에 가까운 중간값이 나았다. λ = 0은 한 번도 150에 닿지 못했고 학습 내내 가장 낮았다. λ = 0.98이 150을 넘은 iteration이 가장 많고(17번) 마지막 평균도 가장 높았으며, λ = 1과 0.99도 150을 넘었다. λ = 0.95는 마지막 episode가 시간 제한(1000 step)까지 가서, 착륙도 추락도 하지 않고 떠 있는 쪽으로 간 것으로 보인다(영상으로는 확인하지 않음). seed가 1개라 0.98 · 1 · 0.99 사이의 순서는 우연일 수 있다.

**λ = 0과 λ = 1은 무엇에 해당하나?** λ = 0이면 과제 PDF 식(21)에서 첫 항만 남아 advantage가 1-step TD error δ_t = r_t + γV(s_{t+1}) − V(s_t)다. variance는 작지만 critic이 틀린 만큼 bias가 생긴다. λ = 1이면 V 항이 telescoping으로 지워져 (reward-to-go) − V(s_t)가 되고, Exp 2의 baseline 설정과 같은 Monte Carlo advantage다. bias는 없지만 variance가 크다. 이 실험에서는 critic이 학습 초반 크게 틀리는(baseline loss가 처음 1만 이상) 동안 그 값을 그대로 믿는 λ = 0이 가장 나빴고, critic을 조금만 섞는 1에 가까운 λ가 bias와 variance 사이에서 가장 나았다.

참고: 과제 PDF는 "noisy actions가 있는 LunarLander"라고 적지만, 2026 코드는 `gym.make(args.env_name)`으로 환경을 그대로 만들고(`src/scripts/run.py:27`) `src`에 action noise wrapper가 없다.

명령(과제 PDF p.8, `scripts/run_exp3.sh`. run당 11–20분):

```bash
python src/scripts/run.py --env_name LunarLander-v2 --ep_len 1000 --discount 0.99 -n 200 -b 2000 -eb 2000 -l 3 -s 128 -lr 0.001 --use_reward_to_go --use_baseline --gae_lambda <lambda> --exp_name lunar_lander_lambda<lambda>
# <lambda> ∈ {0, 0.95, 0.98, 0.99, 1}
```

## Exp 4. InvertedPendulum: 10만 step 안에 return 1000

![Exp 4 default vs tuned](figures/exp4_pendulum.png)

왼쪽은 전체 구간, 오른쪽은 처음 12만 step 확대다. 기본 설정은 seed 1, 튜닝 설정은 seed 1–5로 돌렸다. 1000에 가장 먼저 닿은 seed 3을 굵게, 나머지 seed를 옅게 그렸다.

| 설정 | seed | Eval이 처음 1000에 닿은 env step | 10만 step 안에서 1000을 찍은 iteration 수 | 10만 step 안 Eval 최대 | 마지막 10 iteration Eval 평균 |
|---|---|---|---|---|---|
| 기본(`-b 5000`) | 1 | 438,506 | 0 | 69 | 93 |
| 튜닝 | 1 | 72,510 | 8 | 1000 | 864 |
| 튜닝 | 2 | - | 0 | 182 | 160 |
| 튜닝 | **3 (최선)** | **49,924** | 23 | 1000 | 965 |
| 튜닝 | 4 | 74,104 | 15 | 1000 | 576 |
| 튜닝 | 5 | 72,260 | 21 | 1000 | 1000 |

튜닝 설정은 seed 5개 중 4개가 10만 step 안에 1000에 닿았고(처음 닿은 step 4만 9천–7만 4천), seed 2는 닿지 못했다(최대 182). 과제는 최선 run 하나만 요구하지만 cherry-picking이 되지 않게 seed 5개를 모두 적었다. 기본 설정은 10만 step까지 최대 69였고, 43만 step에서 한 번 1000에 닿은 뒤 몇 iteration 만에 35까지 무너졌다. 표 원본: [`results/exp4_summary.md`](results/exp4_summary.md)

**최선 설정**: `-b 1000 -rtg -na --discount 0.95`, 나머지는 기본값(`-lr 5e-3`, `-l 2`, `-s 64`, baseline·GAE 없음, `-eb 1000`).

**어떤 hyperparameter가 중요했나?** 기본값에서 넷을 한꺼번에 바꿨으므로 각각의 기여는 이 실험만으로 가르지 못했다. 고른 이유와 앞 실험의 근거:
- **`-b 1000`**: on-policy라 update마다 새 batch가 필요하다. 10만 step 안의 update가 약 20번(`-b 5000`)에서 약 90번으로 늘었다. 대신 gradient 하나의 variance가 커서 1000에 닿은 뒤에도 return이 200–600까지 출렁였다. Exp 1에서 본 sample efficiency와 안정성의 trade-off다.
- **`-rtg -na`**: 버티는 동안 매 step reward +1이라 CartPole과 구조가 같다. Exp 1에서 둘 다 처음 200에 닿는 step을 줄였다. normalization의 평균 빼기는 상수 baseline 역할도 한다.
- **`--discount 0.95`**: 막대가 넘어지는 원인은 최근 수십 step의 행동이라 약 20 step(1/(1−γ)) horizon이면 충분하다고 봤다. 넘어지기 직전 행동의 reward-to-go가 확 작아져 신호가 그쪽에 모인다. 대신 처음 state에서는 100 step을 버틴 궤적과 1000 step을 버틴 궤적의 discounted return이 둘 다 약 20으로 비슷해진다.
- **baseline 없음**: Exp 2에서 critic은 처음 2만–10만 step 동안 뒤처졌다. 예산이 10만 step이라 critic이 따라잡기 전에 끝날 수 있다고 봤다.

명령(`scripts/run_exp4.sh`. 기본 설정 run당 약 4분, 튜닝 설정 약 1–2분):

```bash
python src/scripts/run.py --env_name InvertedPendulum-v4 -n 100 -b 5000 -eb 1000 --exp_name pendulum
python src/scripts/run.py --env_name InvertedPendulum-v4 -n 100 -b 1000 -eb 1000 -rtg -na --discount 0.95 --seed 3 --exp_name pendulum_b1000_rtg_na_g0.95
# 튜닝 설정은 --seed 1–5로 돌렸고, 최선은 --seed 3
```

## 재현

저장소 맨 위에서 실행한다. `tools/run.sh`가 이 과제 코드를 `PYTHONPATH`에 두고 메모리 상한(1200M)과 thread 4개를 건다.

```bash
bash homework/hw2_2026_policy_gradients/scripts/run_exp1.sh     # Exp 1 (8개, 약 20분)
bash homework/hw2_2026_policy_gradients/scripts/run_exp2.sh     # Exp 2 (4개, run당 약 9분)
bash homework/hw2_2026_policy_gradients/scripts/run_exp3.sh     # Exp 3 (λ 5개, run당 11–20분)
bash homework/hw2_2026_policy_gradients/scripts/run_exp4.sh     # Exp 4 (기본 1개 + 튜닝 seed 5개)
bash tools/run.sh hw2_2026_policy_gradients scripts/plot_exp1.py
bash tools/run.sh hw2_2026_policy_gradients scripts/plot_exp2.py
bash tools/run.sh hw2_2026_policy_gradients scripts/plot_exp3.py
bash tools/run.sh hw2_2026_policy_gradients scripts/plot_exp4.py
```

실행 스크립트는 끝난 run(`agent.pt`가 있는 폴더)을 건너뛰므로 중간에 끊겨도 다시 부르면 이어 간다. 결과는 `exp/`(git 제외)에 쌓인다. 이 README의 run 기록은 `runs/hw2_2026_policy_gradients/local/`에 있고, `agent.pt`는 영상에 쓴 4개 run만 올렸다.

---

원본 starter code와 README: [berkeleydeeprlcourse/homework_spring2026](https://github.com/berkeleydeeprlcourse/homework_spring2026)의 `hw2/`
