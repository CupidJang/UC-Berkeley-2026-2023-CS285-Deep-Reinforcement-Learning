# CS285 Deep RL Homework Solutions

**English** | [한국어](README.md)

Solutions to the 7 coding assignments of UC Berkeley CS285 (Deep Reinforcement Learning) from Fall 2023 and Spring 2026, done while studying the course.

- I implemented the core `TODO`s myself; the experiment scripts, figures, and documents were made with Claude.
- Results, written answers, and per-environment videos for each assignment are in the README of that week's folder.

| Week 1: Push-T, MSE vs flow | Week 2: LunarLander, GAE | Week 3: HalfCheetah, SAC |
|---|---|---|
| <img src="homework/hw1_2026_imitation_learning_flow_matching/figures/videos/pusht_mse_vs_flow_seed6.gif" width="280"> | <img src="homework/hw2_2026_policy_gradients/figures/videos/lunarlander.gif" width="280"> | <img src="homework/hw3_2026_dqn_sac/figures/videos/halfcheetah.gif" width="280"> |
| Week 4: cheetah, MBPO | Week 5: cube, FQL | |
| <img src="homework/hw4_2023_model_based_rl/figures/videos/cheetah_mbpo.gif" width="280"> | <img src="homework/hw5_2026_offline_rl/figures/videos/cube_fql.gif" width="280"> | |

## Assignments

| Week | Assignment | Topic | Main result |
|---|---|---|---|
| 1 | [HW1 (Spring 2026)](homework/hw1_2026_imitation_learning_flow_matching/README.en.md) | Push-T imitation learning: MSE policy vs flow matching policy | Mean max reward MSE 0.664, flow 0.819 ± 0.030 (targets 0.5, 0.7) |
| 1 | [HW1 (Fall 2023)](homework/hw1_2023_imitation_learning_bc_dagger/README.en.md) | MuJoCo BC and DAgger, proof of the distribution shift bound | On Hopper, BC falls over (return 864–1175) and DAgger reaches expert level (3711–3718) |
| 2 | [HW2 (Spring 2026)](homework/hw2_2026_policy_gradients/README.en.md) | REINFORCE, reward-to-go, neural network baseline, GAE | HalfCheetah (baseline) and LunarLander (GAE λ = 0.98) met the assignment targets |
| 3 | [HW3 (Spring 2026)](homework/hw3_2026_dqn_sac/README.en.md) | DQN and double Q (CartPole, LunarLander, MsPacman), SAC (HalfCheetah, Hopper), automatic temperature tuning, clipped double-Q | Met the CartPole 500, LunarLander 200, HalfCheetah 6000 targets |
| 4 | [HW4 (Fall 2023)](homework/hw4_2023_model_based_rl/README.en.md) | Dynamics model ensemble, random shooting and CEM MPC, MBPO, simulation lemma | MBPO (rollout length 10) cheetah eval return 864 |
| 5 | [HW5 (Spring 2026)](homework/hw5_2026_offline_rl/README.en.md) | OGBench offline RL: SAC+BC, IQL, FQL | All three Parts met the assignment targets; FQL cube-single success rate 100% |
| 5 | [HW5 (Fall 2023)](homework/hw5_2023_exploration_offline_rl/README.en.md) | RND exploration → DQN, CQL, AWAC, IQL offline → online fine-tuning | On hard the data has only 2 goal reaches, so every offline method failed (analysis in the README) |

## Repository layout

```
homework/   7 assignments (code, README, figures/)
runs/       Experiment records. runs/<assignment folder>/kaggle_* (Kaggle runs), runs/<assignment folder>/local (laptop runs)
tools/      Shared environment setup and run scripts, Kaggle launcher, GIF tools
```

## Environment

- All 7 assignments share one virtual environment (`.venv`) at the repository root.
  - Versions: Python 3.10, torch 2.9.1, MuJoCo 3.4.0, gym 0.25.2
  - Pinned versions are in `pyproject.toml` and `uv.lock`.
- Setup and running
  ```bash
  bash tools/setup_env.sh                       # add --gpu on a GPU machine
  bash tools/run.sh <assignment folder name> <script and args>
  # e.g. bash tools/run.sh hw2_2026_policy_gradients src/scripts/run.py --env_name CartPole-v0 -n 100 -b 1000 -rtg
  ```
- Short experiments ran on the laptop CPU. Long training ran on Kaggle (T4 GPU or CPU); the launchers are in `tools/kaggle_*/`.

## Sources

- The starter code is from [berkeleydeeprlcourse/homework_fall2023](https://github.com/berkeleydeeprlcourse/homework_fall2023) and [berkeleydeeprlcourse/homework_spring2026](https://github.com/berkeleydeeprlcourse/homework_spring2026) (MIT, `LICENSE` in each assignment folder).
- Lecture videos, slides, and assignment PDFs are on the course sites: [Spring 2026](https://rail.eecs.berkeley.edu/deeprlcourse/), [Fall 2023](https://rail.eecs.berkeley.edu/deeprlcourse-fa23/). They are not included in this repository because there is no permission to redistribute them.
