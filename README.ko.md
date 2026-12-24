# CS285 Deep RL 과제 풀이

[English](README.md) | **한국어**

UC Berkeley CS285(Deep Reinforcement Learning)를 공부하며 Fall 2023과 Spring 2026의 코딩 과제 7개를 푼 저장소다.

- 각 과제의 핵심 `TODO`는 직접 구현했다. 실험 스크립트·그림·문서는 Claude와 함께 만들었다.
- 과제마다 결과, 서술형 답, 환경별 영상은 해당 주차 폴더의 README에 있다.

| 1주차: Push-T, MSE 대 flow | 2주차: LunarLander, GAE | 3주차: HalfCheetah, SAC |
|---|---|---|
| <img src="homework/hw1_2026_imitation_learning_flow_matching/figures/videos/pusht_mse_vs_flow_seed6.gif" width="280"> | <img src="homework/hw2_2026_policy_gradients/figures/videos/lunarlander.gif" width="280"> | <img src="homework/hw3_2026_dqn_sac/figures/videos/halfcheetah.gif" width="280"> |
| 4주차: cheetah, MBPO | 5주차: cube, FQL | |
| <img src="homework/hw4_2023_model_based_rl/figures/videos/cheetah_mbpo.gif" width="280"> | <img src="homework/hw5_2026_offline_rl/figures/videos/cube_fql.gif" width="280"> | |

## 과제

| 주차 | 과제 | 주제 | 주요 결과 |
|---|---|---|---|
| 1 | [HW1 (Spring 2026)](homework/hw1_2026_imitation_learning_flow_matching/README.ko.md) | Push-T 모방 학습: MSE 정책 대 flow matching 정책 | 평균 최대 보상 MSE 0.664, flow 0.819 ± 0.030 (기준 0.5, 0.7) |
| 1 | [HW1 (Fall 2023)](homework/hw1_2023_imitation_learning_bc_dagger/README.ko.md) | MuJoCo BC와 DAgger, 분포 변화 상한 증명 | Hopper에서 BC는 넘어지고(return 864–1175), DAgger는 전문가 수준(3711–3718) |
| 2 | [HW2 (Spring 2026)](homework/hw2_2026_policy_gradients/README.ko.md) | REINFORCE, reward-to-go, 신경망 baseline, GAE | HalfCheetah(baseline)·LunarLander(GAE λ = 0.98) 과제 기준 통과 |
| 3 | [HW3 (Spring 2026)](homework/hw3_2026_dqn_sac/README.ko.md) | DQN·double Q(CartPole, LunarLander, MsPacman), SAC(HalfCheetah, Hopper), 온도 자동 조정, clipped double-Q | CartPole 500, LunarLander 200, HalfCheetah 6000 기준 통과 |
| 4 | [HW4 (Fall 2023)](homework/hw4_2023_model_based_rl/README.ko.md) | 동역학 모델 앙상블, random shooting·CEM MPC, MBPO, simulation lemma | MBPO(롤아웃 10) cheetah eval return 864 |
| 5 | [HW5 (Spring 2026)](homework/hw5_2026_offline_rl/README.ko.md) | OGBench offline RL: SAC+BC, IQL, FQL | 세 Part 모두 과제 기준 통과, FQL cube-single 성공률 100% |
| 5 | [HW5 (Fall 2023)](homework/hw5_2023_exploration_offline_rl/README.ko.md) | RND 탐험 → DQN·CQL·AWAC·IQL offline → online fine-tuning | hard는 데이터에 목표 도달이 2번뿐이라 모든 offline 방법이 실패(README에 분석) |

## 저장소 구조

```
homework/   과제 7개(코드, README, figures/)
runs/       실험 기록. runs/<과제 폴더>/kaggle_*(Kaggle 실행), runs/<과제 폴더>/local(노트북 실행)
tools/      공용 환경 설치·실행 스크립트, Kaggle 실행기, GIF 도구
```

## 실행 환경

- 과제 7개가 저장소 맨 위의 가상환경 하나(`.venv`)를 함께 쓴다.
  - 버전: Python 3.10, torch 2.9.1, MuJoCo 3.4.0, gym 0.25.2
  - 고정 버전은 `pyproject.toml`과 `uv.lock`에 있다.
- 설치와 실행
  ```bash
  bash tools/setup_env.sh                       # GPU 머신이면 --gpu
  bash tools/run.sh <과제 폴더 이름> <스크립트와 인자>
  # 예) bash tools/run.sh hw2_2026_policy_gradients src/scripts/run.py --env_name CartPole-v0 -n 100 -b 1000 -rtg
  ```
- 짧은 실험은 노트북 CPU에서 돌렸다. 긴 학습은 Kaggle(T4 GPU 또는 CPU)에서 돌렸고, 실행기는 `tools/kaggle_*/`에 있다.

## 출처

- 과제 시작 코드는 [berkeleydeeprlcourse/homework_fall2023](https://github.com/berkeleydeeprlcourse/homework_fall2023)과 [berkeleydeeprlcourse/homework_spring2026](https://github.com/berkeleydeeprlcourse/homework_spring2026)이다(MIT, 과제 폴더마다 `LICENSE`).
- 강의 영상·슬라이드·과제 PDF는 강의 사이트에 있다: [Spring 2026](https://rail.eecs.berkeley.edu/deeprlcourse/), [Fall 2023](https://rail.eecs.berkeley.edu/deeprlcourse-fa23/). 재배포 허락이 없어서 이 저장소에 넣지 않았다.
