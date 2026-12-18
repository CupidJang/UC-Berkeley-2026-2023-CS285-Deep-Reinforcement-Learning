# HW5 (Spring 2026): Offline RL

[English](README.en.md) | **한국어**

OGBench의 연속 제어 과제 두 개(`cube-single-play-singletask-task1-v0`, `antsoccer-arena-navigate-singletask-task1-v0`)에서 데이터만으로 정책을 학습한다. Gaussian policy를 쓰는 SAC+BC(Part 1)와 IQL(Part 2), flow policy를 쓰는 FQL(Part 3)을 구현해 비교했다. 핵심 `TODO`(`src/agents/sacbc_agent.py`, `src/agents/iql_agent.py`, `src/agents/fql_agent.py`)는 직접 구현했고, 실험 스크립트·그림·이 문서는 Claude와 함께 만들었다. 세 Part 모두 PDF 기준을 통과했다.

실행 환경
- 구현 점검(가짜 텐서로 손 계산과 대조, 수백 스텝 시험)은 노트북 CPU(공용 `.venv`, `tools/run.sh`)에서 했고, 학습은 모두 Kaggle 2×T4에서 돌렸다. 실행기는 `tools/kaggle_hw5/`, 실행 결과는 `runs/hw5_2026_offline_rl/`에 있다.
- 한 세션에 run 여러 개를 함께 돌렸다(GPU 하나에 2–4개). Kaggle 세션은 CPU가 4개라 세션 전체 처리량이 약 160–180 it/s로 묶이고, 이것을 run 수로 나눠 쓴다.
- 고른 run은 PDF의 폴더 구조대로 `runs/hw5_2026_offline_rl/local/q{1,2,3}/<과제>/`에 모았다(과제 폴더의 `exp/`가 이곳을 가리키는 링크다). `agent.pt`는 영상에 쓴 q3 두 개만 올렸다.

평가: success rate는 10만 스텝마다 eval episode 25개로 잰다. 그래서 4% 단위로 움직이고, p = 0.2에서 standard error √(p(1−p)/25)는 약 0.08이다. 한 점은 잡음이 커서 표에는 100만 스텝 값과 뒤 절반(50만–100만, 평가 6번) 평균을 함께 적었다. 모든 run은 seed 0 하나다(PDF가 최고 seed 하나만 요구한다 [HW5-2026 p.4]).

## 영상

Part 3의 FQL(두 과제 모두 가장 좋은 방법)을 저장된 에이전트(`runs/hw5_2026_offline_rl/local/q3/<과제>/agent.pt`)로 돌렸다. 평가와 같이 잡음 z를 뽑아 행동한다.

| cube-single (α = 300) | antsoccer-arena (α = 10) |
|---|---|
| <img src="figures/videos/cube_fql.gif" width="400"> | <img src="figures/videos/antsoccer_fql.gif" width="400"> |
| seed 0·1·2를 이어 붙였다. 셋 다 성공(57–61 step) | 성공한 에피소드 하나(293 step). 1M 평가 success rate는 40% |

- 다시 만들기: `MUJOCO_GL=egl bash tools/run.sh hw5_2026_offline_rl scripts/make_videos.py [cube antsoccer]`

## Part 1: SAC+BC

PDF 기준(100만 스텝): cube-single success rate 75% 초과, antsoccer-arena 5% 초과 [HW5-2026 p.3]. 결과는 cube-single α = 100에서 100%, antsoccer-arena α = 3에서 16%로 둘 다 통과했다.

![SAC+BC best runs](figures/q1_best.png)

선은 success rate, 띠는 binomial standard error ±1, 점선은 PDF 기준이다. 고른 run의 로그는 `runs/hw5_2026_offline_rl/local/q1/`(`cube-single/`, `antsoccer-arena/`)에 있다.

### α(BC 계수)의 효과

![SAC+BC alpha sweep](figures/q1_alpha_sweep.png)

| 과제 | α | 100만 성공률 | 50만–100만 평균 | 최고 | actor MSE (50만–100만) | 배치 Q 평균 (50만–100만) |
|---|---|---|---|---|---|---|
| cube-single | 30 | 0.48 | 0.52 | 0.88 | 0.0501 | −23.3 |
| cube-single | **100** | **1.00** | **0.95** | 1.00 | 0.0419 | −32.1 |
| cube-single | 300 | 0.84 | 0.93 | 1.00 | 0.0396 | −42.4 |
| cube-single | 1000 | 0.88 | 0.85 | 0.96 | 0.0388 | −69.9 |
| antsoccer-arena | 1 | 0.00 | 0.01 | 0.04 | 0.2885 | −61.0 |
| antsoccer-arena | **3** | **0.16** | **0.15** | 0.24 | 0.1631 | −73.7 |
| antsoccer-arena | 10 | 0.00 | 0.11 | 0.32 | 0.1248 | −93.8 |
| antsoccer-arena | 30 | 0.04 | 0.03 | 0.08 | 0.1211 | −98.3 |

- actor MSE(`actor/mse`): actor에서 뽑은 행동과 데이터 행동의 제곱 오차(행동 차원 평균). 표본으로 재므로 정책의 퍼짐도 들어간다.
- 배치 Q(`critic/q_mean`): 데이터의 (s, a)에서 잰 Q. 보상이 {−1, 0}이고 γ = 0.99라 참값은 [−100, 0] 안에 있다.

**cube-single.** 가운데 α(100, 300)가 가장 좋고, 둘의 차이(뒤 절반 평균 0.95 대 0.93)는 평가 잡음 안이다. 양 끝은 이유가 다르다.
- α = 30(BC 약함): MSE가 가장 크고(0.050) Q도 가장 높은데(−23) success rate는 절반이다. Q가 높으면 critic이 이 정책을 목표에 가장 빨리 닿는 정책으로 본다는 뜻이라 실제 성적과 맞지 않는다. 정책이 Q를 따라 데이터 밖 행동으로 가고, 그 행동의 과대추정이 target으로 번진 것으로 본다. antmaze 디버그의 α = 1에서는 더 뚜렷했다. 데이터 행동의 Q 최댓값이 +21까지 올라갔는데, 보상이 0 이하라 나올 수 없는 값이다(`runs/hw5_2026_offline_rl/kaggle_hw5_s1_20261210/`).
- α = 1000(BC 강함): 정책이 데이터에 가장 가깝지만(MSE 0.039) 초반 상승이 느리고(10만 스텝에 0.32, α = 100은 0.96) 끝까지 흔들린다. 데이터가 과제와 무관하게 모은 play 데이터라, BC에 강하게 묶일수록 데이터의 평균적인 행동을 따라 하게 된다.
- MSE는 α가 커질수록 줄지만 100 → 1000에서는 0.042 → 0.039로 거의 같은데 success rate는 떨어진다. BC 항은 Q를 믿을 수 없는 데이터 밖으로 나가지 않을 만큼이면 되고, 그보다 강하면 Q가 가리키는 개선을 막는다.

![SAC+BC diagnostics on cube-single](figures/q1_cube_diagnostics.png)

오른쪽 그림처럼 데이터 행동의 Q 자체가 α에 따라 달라진다. SAC+BC의 critic target은 다음 상태에서 actor가 고른 행동의 Q(Q̄(s′, a′), a′ ~ π(·|s′))를 쓰므로 critic이 actor에 묶여 있다. IQL은 critic이 actor와 독립이라 α만 다른 run들의 Q 통계가 같았다(`runs/hw5_2026_offline_rl/kaggle_hw5_s3_20261211/`).

**antsoccer-arena.** 기준(5%)은 넘었지만 모든 α가 약하고 들쭉날쭉하다. α = 10은 60만 스텝에 32%까지 올랐다가 100만에서 0%로 끝났다. 25 episode 평가 한 번이 0.16과 0.00 사이를 오갈 만큼 잡음이 커서 α = 3이 α = 10보다 낫다고 단정할 수 없다. PDF 기준이 "100만 스텝에서"라서 100만 값과 뒤 절반 평균이 모두 가장 높은 α = 3을 골랐다. α = 1은 MSE가 0.29로 나머지(0.12–0.16)보다 훨씬 커서 데이터를 벗어났고, 거의 성공하지 못했다.

100만 스텝 run 8개를 한 세션에 함께 돌렸더니(각 22 it/s) 12시간 상한에 걸려 90만 스텝에서 끊겼고, 90만 체크포인트부터 이어 돌려 끝냈다. 이어 붙인 곳은 점검했다: eval.csv가 0–100만 11행이고, 90만 success rate가 끊기기 전과 같고, 90만 앞뒤로 Q와 MSE가 튀지 않는다.

## Part 2: IQL

PDF 기준(100만 스텝): cube-single success rate 60% 초과, antsoccer-arena 5% 초과 [HW5-2026 p.5]. 결과는 cube-single α = 1에서 96%, antsoccer-arena α = 10에서 12%로 둘 다 통과했다.

![IQL best runs](figures/q2_best.png)

고른 run의 로그는 `runs/hw5_2026_offline_rl/local/q2/`에 있다. antsoccer-arena는 100만 스텝 값이 α = 1과 10에서 같아서(0.12) 뒤 절반 평균이 높은 α = 10을 골랐다.

### α(inverse temperature)의 효과

IQL의 α는 SAC+BC와 뜻이 반대다. 가중치 exp(α·A)의 inverse temperature라서 클수록 advantage가 큰 행동 쪽으로 greedy해지고, 0이면 순수 behavior cloning이다 [HW5-2026 p.4].

![IQL alpha sweep](figures/q2_alpha_sweep.png)

| 과제 | α | 100만 성공률 | 50만–100만 평균 | 최고 | actor MSE (50만–100만) | 배치 Q 평균 (50만–100만) |
|---|---|---|---|---|---|---|
| cube-single | **1** | **0.96** | 0.93 | 1.00 | 0.0183 | −40.9 |
| cube-single | 3 | 0.84 | 0.79 | 0.88 | 0.0246 | −40.9 |
| cube-single | 10 | 0.84 | 0.93 | 1.00 | 0.0275 | −40.9 |
| antsoccer-arena | 1 | 0.12 | 0.05 | 0.12 | 0.1110 | −67.5 |
| antsoccer-arena | 3 | 0.08 | 0.17 | 0.32 | 0.1602 | −67.5 |
| antsoccer-arena | **10** | **0.12** | 0.16 | 0.32 | 0.1460 | −67.5 |

- 같은 과제에서는 Q가 α와 상관없이 소수점 넷째 자리까지 같다. IQL의 critic과 value는 데이터의 (s, a)와 r + γV(s′)만으로 학습해서 actor가 끼어들 자리가 없고 [2026 lec-18 p.15], seed가 같아 critic 학습이 완전히 같다. SAC+BC는 critic target에 actor 행동 a′ ~ π(·|s′)가 들어가서 α마다 Q가 달랐다(Part 1 진단 그림).
- α가 클수록 데이터에서 멀어진다(cube MSE 0.018 → 0.028). α의 뜻이 반대라 SAC+BC와 방향도 반대다.
- IQL의 `actor/mse`는 정책의 평균 행동(`dist.mode`)과 데이터 행동의 거리다(starter code `src/agents/iql_agent.py:143`). SAC+BC는 표본 행동으로 재서 퍼짐도 들어가므로 두 방법의 MSE는 직접 비교하지 않는다.
- cube-single에서 α = 3이 1과 10보다 낮다(뒤 절반 0.79). α에 대해 단조롭지 않아 seed 하나의 잡음일 가능성이 크다. seed를 늘려 확인하지는 않았다.

### SAC+BC 대 IQL

![SAC+BC vs IQL](figures/q2_sacbc_vs_iql.png)

| 과제 | 방법 (가장 좋은 α) | 100만 성공률 | 50만–100만 평균 | 최고 | α 후보 사이 뒤 절반 평균의 폭 |
|---|---|---|---|---|---|
| cube-single | SAC+BC (100) | 1.00 | 0.95 | 1.00 | 0.52–0.95 (α 30–1000, 33배 범위) |
| cube-single | IQL (1) | 0.96 | 0.93 | 1.00 | 0.79–0.93 (α 1–10, 10배 범위) |
| antsoccer-arena | SAC+BC (3) | 0.16 | 0.15 | 0.24 | 0.01–0.15 (α 1–30) |
| antsoccer-arena | IQL (10) | 0.12 | 0.16 | 0.32 | 0.05–0.17 (α 1–10) |

**비교**(PDF 요구: 최고 성능과 α 민감도, 1–2문장): α를 잘 고르면 두 방법의 최고 성능은 비슷하다(1M success rate cube SAC+BC 1.00 대 IQL 0.96, antsoccer 0.16 대 0.12로 25 episode 평가의 잡음 범위 안). α 후보 사이의 뒤 절반 평균은 SAC+BC가 더 크게 변해(cube 0.52–0.95 대 0.79–0.93) α에 더 민감해 보이지만, seed가 하나이고 두 방법의 α 뜻과 PDF가 권한 후보 범위(33배 대 10배)가 달라서 이 차이는 감안해서 읽어야 한다.

## Part 3: FQL

PDF 기준: cube-single은 100만 스텝의 **최종** success rate 80% 초과, antsoccer-arena는 100만 스텝 안의 **최고** success rate 30% 초과 [HW5-2026 p.8]. 결과는 cube-single α = 300에서 100%(100만 스텝), antsoccer-arena α = 10에서 최고 64%(80만 스텝, 100만 스텝 값은 40%)로 둘 다 통과했다.

![FQL best runs](figures/q3_best.png)

고른 run의 로그는 `runs/hw5_2026_offline_rl/local/q3/`에 있다. cube-single은 100만 스텝 값이 α = 300과 1000에서 같아서(1.00) 뒤 절반 평균이 높은 α = 300을 골랐다. antsoccer-arena는 최고값으로 골라도 100만 스텝 값으로 골라도 α = 10이다.

본실험 전에 디버그 과제 antmaze-medium(선택)을 20만 스텝 돌렸다. α = 10에서 20만 스텝 success rate는 0.76으로 기준 80%에 못 미쳤지만 평가 잡음(p = 0.8에서 standard error 약 0.08) 안이고, 10만–20만 스텝 평균은 0.83이었다 [HW5-2026 p.9]. 결과는 `runs/hw5_2026_offline_rl/kaggle_hw5_s5_20261212/`에 있다.

### α(distillation 계수)의 효과

FQL의 α는 one-step policy를 BC flow policy 쪽으로 당기는 distillation 항의 계수이고, SAC+BC처럼 가장 중요한 hyperparameter다 [HW5-2026 p.8]. 클수록 데이터의 행동 분포에 가깝게 묶인다.

![FQL alpha sweep](figures/q3_alpha_sweep.png)

| 과제 | α | 100만 성공률 | 50만–100만 평균 | 최고 | one-step MSE (50만–100만) | 배치 Q 평균 (50만–100만) |
|---|---|---|---|---|---|---|
| cube-single | 30 | 0.60 | 0.41 | 0.64 | 0.0372 | −20.8 |
| cube-single | 100 | 0.96 | 0.98 | 1.00 | 0.0283 | −28.7 |
| cube-single | **300** | **1.00** | 1.00 | 1.00 | 0.0258 | −37.3 |
| cube-single | 1000 | 1.00 | 0.95 | 1.00 | 0.0254 | −46.2 |
| antsoccer-arena | 1 | 0.00 | 0.00 | 0.00 | 0.3410 | −56.4 |
| antsoccer-arena | 3 | 0.16 | 0.10 | 0.24 | 0.2190 | −69.6 |
| antsoccer-arena | **10** | 0.40 | 0.41 | **0.64** | 0.1846 | −86.8 |
| antsoccer-arena | 30 | 0.00 | 0.03 | 0.04 | 0.1804 | −98.4 |

- α가 작을수록 데이터에서 멀어지고 Q는 높아진다. 두 과제 모두 α가 작아지면 MSE와 배치 Q 평균이 함께 커지는데, success rate는 가장 작은 α에서 가장 낮다(cube α = 30은 0.41, antsoccer α = 1은 0). 높아진 Q는 더 좋은 행동이 아니라 데이터 밖 행동을 과대평가한 것으로 읽힌다(추론). antmaze 디버그의 α = 1에서도 같은 모양이 나왔다(q_max > 0, MSE 0.33–0.41).
- α가 너무 크면 개선이 없다. antsoccer α = 30은 MSE가 α = 10과 거의 같지만(0.180 대 0.185) success rate가 0.03이다. 데이터 근처에 머무르기만 해서는 이 과제를 못 풀고, Q 최대화가 행동을 충분히 바꿔야 한다. SAC+BC의 antsoccer α = 30(0.03)과 같은 모양이다.
- antsoccer α = 10 곡선은 뒤 절반에서 0.24–0.64 사이를 오간다. 25 episode 평가의 standard error(p = 0.4에서 약 0.10)를 감안해도 흔들림이 커서 "최고 64%"는 운 좋은 한 점일 수 있다. 뒤 절반 평균 0.41도 기준 30%는 넘는다.
- FQL의 `onestep_actor/mse`는 잡음 z로 뽑은 one-step 행동과 데이터 행동의 거리다(`src/agents/fql_agent.py:158`). SAC+BC처럼 표본 행동으로 잰다.

### 세 방법 비교 (가장 좋은 α)

| 과제 | 방법 (α) | 100만 성공률 | 50만–100만 평균 | 최고 |
|---|---|---|---|---|
| cube-single | SAC+BC (100) | 1.00 | 0.95 | 1.00 |
| cube-single | IQL (1) | 0.96 | 0.93 | 1.00 |
| cube-single | FQL (300) | 1.00 | 1.00 | 1.00 |
| antsoccer-arena | SAC+BC (3) | 0.16 | 0.15 | 0.24 |
| antsoccer-arena | IQL (10) | 0.12 | 0.16 | 0.32 |
| antsoccer-arena | FQL (10) | 0.40 | 0.41 | 0.64 |

- cube-single은 세 방법 모두 거의 100%라 차이를 가를 수 없다.
- antsoccer-arena에서는 FQL의 뒤 절반 평균(0.41)이 Gaussian policy를 쓰는 두 방법(0.15–0.16)보다 높다. 뒤 절반 평균은 episode 150개로 잰 값이라 standard error가 약 0.04이므로 평가 잡음보다 훨씬 큰 차이다. seed가 하나라 seed 사이의 차이는 재지 못했다.
- 이 차이가 flow policy의 표현력에서 왔는지는 이 실험만으로 가를 수 없다. 방법마다 α 후보가 다르고 평가 행동도 다르다(FQL은 one-step policy의 표본, SAC+BC·IQL은 평균 행동).

## 구현 메모
- **SAC+BC critic:** 두 Q의 TD 오차 제곱을 배치 평균해 더한다. target은 r + γ(1 − d)·(두 target Q의 평균)(s′, a′), a′ ~ π(·|s′)이고, entropy 항은 target에 넣지 않는다 [HW5-2026 p.2].
- **SAC+BC actor:** reparameterized 표본 a ~ π(·|s)로 −(두 Q의 평균) + α·‖a − a_data‖²(행동 차원 평균) + β·log π(a|s). BC 항은 PDF가 권한 α 후보와 척도를 맞추려고 행동 차원 평균으로 뒀다 [HW5-2026 p.3].
- **IQL value:** V(s)를 데이터 행동의 Q(두 **target** Q의 최솟값)에 expectile τ로 회귀한다. 손실 |τ − 𝟙(V − Q > 0)|·(V − Q)²에서 V가 Q보다 아래면 가중치가 τ(= 0.9)라서 V가 Q 분포의 위쪽으로 간다 [HW5-2026 p.4 식(6)].
- **IQL critic:** target은 r + γ(1 − d)·V(s′)이다. 다음 행동을 고르지 않으므로 데이터 밖 행동을 한 번도 묻지 않는다 [HW5-2026 p.4 식(5)]. 식에 없는 (1 − d)는 PDF 팁대로 넣었다 [HW5-2026 p.4].
- **IQL actor:** advantage A = min(두 **online** Q) − V로 가중치 min(exp(α·A), 100)을 만들고, 데이터 행동의 −log π에 곱한다(AWR식 weighted BC) [HW5-2026 p.4 식(7)(8)]. IQL 논문은 V 손실과 advantage 모두에 target Q를 쓴다 [IQL p.5 식(5)(7)]. advantage에 online Q를 쓰는 것은 이 과제의 선택이다.
- **FQL BC flow:** a_t = (1 − t)·z + t·a, z ~ N(0, I), t ~ U(0, 1)에서 속도 v(s, a_t, t)를 a − z에 회귀한다(행동 차원 평균). 행동은 `flow_steps`번의 Euler 적분으로 만들고 [−1, 1]로 자른다.
- **FQL critic:** target은 r + γ(1 − d)·(두 target Q의 평균)(s′, a′)이고, a′ = clip(one-step policy(s′, z))이다. antsoccer에서는 최솟값 대신 평균을 써야 한다는 PDF 팁을 따랐다 [HW5-2026 p.9].
- **FQL one-step actor:** −(두 Q의 평균)(s, clip(π_ω(s, z))) + α·‖π_ω(s, z) − π_v(s, z)‖²(행동 차원 평균)이다. distillation 항의 one-step 행동은 자르지 않고, BC flow 행동 π_v는 gradient를 막는다 [HW5-2026 p.9 팁]. 평가와 Bellman backup 모두 one-step policy를 쓰고, 평가 행동은 잡음 z로 뽑은 표본이다.
- **원본에서 고친 곳:** `src/infrastructure/log_utils.py`가 `WANDB_MODE` 환경 변수를 따르게 했다. 점검용 실행은 W&B에 남지 않게 `offline`·`disabled`로 돌렸다.

## 재현

**로컬 점검.** 저장소 맨 위에서 실행한다. `tools/run.sh`가 이 과제 코드를 `PYTHONPATH`에 두고 과제 폴더로 들어가며, 메모리 상한(1200M), 스레드 4개, `TORCH_COMPILE_DISABLE=1`을 건다.

```bash
WANDB_MODE=disabled bash tools/run.sh hw5_2026_offline_rl src/scripts/run.py --run_group=smoke --base_config=sacbc \
    --env_name=antmaze-medium-navigate-singletask-task1-v0 --seed=0 --alpha=10 \
    --training_steps=400 --log_interval=100 --eval_interval=400 --num_eval_trajectories=1   # CPU에서 약 40초
```

**Kaggle.** `tools/kaggle_hw5/launch.py`로 비공개 커널을 만든다. `ENV`에는 줄임말(cube, antsoccer, antmaze)을 쓸 수 있고, 회수는 `launch.py fetch NAME -o runs/<폴더>`다.

```bash
K="python3 tools/kaggle_hw5/launch.py push"
Q1="--run_group=q1 --base_config=sacbc --seed=0"
# Part 1: cube α 4개는 GPU 0, antsoccer α 4개는 GPU 1
$K s2 --device gpu --hours 12 --stage 8:1 --compile on \
   --job "cube-a30 $Q1 --env_name=cube --alpha=30 @gpu=0"   --job "cube-a100 $Q1 --env_name=cube --alpha=100 @gpu=0" \
   --job "cube-a300 $Q1 --env_name=cube --alpha=300 @gpu=0" --job "cube-a1000 $Q1 --env_name=cube --alpha=1000 @gpu=0" \
   --job "soc-a1 $Q1 --env_name=antsoccer --alpha=1 @gpu=1"  --job "soc-a3 $Q1 --env_name=antsoccer --alpha=3 @gpu=1" \
   --job "soc-a10 $Q1 --env_name=antsoccer --alpha=10 @gpu=1" --job "soc-a30 $Q1 --env_name=antsoccer --alpha=30 @gpu=1"
# Part 2: IQL α 3개씩. 6개를 한 세션에(각 32 it/s, 8.7시간)
Q2="--run_group=q2 --base_config=iql --seed=0"
$K s4 --device gpu --hours 12 --stage 6:1 --compile on \
   --job "iqlcube-a1 $Q2 --env_name=cube --alpha=1 @gpu=0" --job "iqlcube-a3 $Q2 --env_name=cube --alpha=3 @gpu=0" \
   --job "iqlcube-a10 $Q2 --env_name=cube --alpha=10 @gpu=0" \
   --job "iqlsoc-a1 $Q2 --env_name=antsoccer --alpha=1 @gpu=1" --job "iqlsoc-a3 $Q2 --env_name=antsoccer --alpha=3 @gpu=1" \
   --job "iqlsoc-a10 $Q2 --env_name=antsoccer --alpha=10 @gpu=1"
# Part 3: FQL α 4개씩, 과제마다 세션 하나(세션 둘을 동시에). GPU마다 2개, 각 약 39 it/s, 7.2시간
Q3="--run_group=q3 --base_config=fql --seed=0"
$K s6a --device gpu --hours 12 --stage 4:1 --compile on \
   --job "fqlcube-a30 $Q3 --env_name=cube --alpha=30 @gpu=0"   --job "fqlcube-a300 $Q3 --env_name=cube --alpha=300 @gpu=0" \
   --job "fqlcube-a100 $Q3 --env_name=cube --alpha=100 @gpu=1" --job "fqlcube-a1000 $Q3 --env_name=cube --alpha=1000 @gpu=1"
$K s6b --device gpu --hours 12 --stage 4:1 --compile on \
   --job "fqlsoc-a1 $Q3 --env_name=antsoccer --alpha=1 @gpu=0"  --job "fqlsoc-a10 $Q3 --env_name=antsoccer --alpha=10 @gpu=0" \
   --job "fqlsoc-a3 $Q3 --env_name=antsoccer --alpha=3 @gpu=1"  --job "fqlsoc-a30 $Q3 --env_name=antsoccer --alpha=30 @gpu=1"
# 상한에 걸려 끊기면: 회수한 exp에서 체크포인트 뒤의 train.csv 행을 잘라 비공개 Dataset으로 올리고, 같은 job으로 이어 돌린다
python3 tools/kaggle_hw5/launch.py upload-exp s2resume --from runs/<잘라 낸 사본>
$K s2b --device gpu --hours 3 --stage 8:1 --compile on --resume <Kaggle 사용자>/cs285-hw5-exp-s2resume  # job 8개는 위와 같다
```

**그림.** 그림 스크립트는 회수한 `runs/hw5_2026_offline_rl/kaggle_hw5_*/exp/`를 읽는다. 같은 run이 여러 세션 폴더에 있으면(이어 돌린 경우) 이름순으로 마지막 세션 것을 쓴다.

```bash
bash tools/run.sh hw5_2026_offline_rl scripts/plot_hw5.py
```

---

원본 starter code와 과제 안내는 [berkeleydeeprlcourse/homework_spring2026](https://github.com/berkeleydeeprlcourse/homework_spring2026)의 `hw5` 폴더에 있다.
