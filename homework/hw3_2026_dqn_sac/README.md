# HW3 (Spring 2026): Q-Learning and Actor-Critic

**English** | [한국어](README.ko.md)

Discrete actions were solved with DQN on CartPole → LunarLander (double Q) → MsPacman, and continuous actions with SAC on InvertedPendulum → HalfCheetah; temperature auto-tuning and clipped double-Q were compared. Covered 2.4–3.6 and the optional 3.5 experiment (fixed temperature sweep). I implemented the core `TODO`s myself (`src/agents/dqn_agent.py`, `src/agents/sac_agent.py`, `src/scripts/run_dqn.py`, `src/scripts/run_sac.py`); the experiment scripts, figures, and this document were made with Claude.

- Where it ran: CartPole and sanity checks on a laptop CPU (shared `.venv`, `tools/run.sh`), LunarLander and Hopper on Kaggle CPU, MsPacman and HalfCheetah on Kaggle T4. The Kaggle launcher is in `tools/kaggle_hw3/`, and the results are in `runs/hw3_2026_dqn_sac/`.
- Eval return is the mean over 10 eval episodes. DQN is evaluated greedily (ε = 0); SAC is evaluated by sampling from the actor distribution as in training (`.sample()` in `get_action`).

## Videos

All videos use the final weights of the run (`agent.pt`); DQN acts greedily (ε = 0) and SAC samples from the policy distribution. The episode with the highest return among seeds 0–4 was chosen (parentheses give the range over the 5). For performance, the eval numbers in each section below are the reference.

| CartPole (DQN) | LunarLander (double Q) | MsPacman (double Q) |
|---|---|---|
| <img src="figures/videos/cartpole.gif" width="260"> | <img src="figures/videos/lunarlander.gif" width="300"> | <img src="figures/videos/mspacman.gif" width="200"> |
| return 129(122 ~ 129) | return 298(251 ~ 298) | score 2200(690 ~ 2200), first 31 s |

| HalfCheetah (SAC, temperature auto-tuning) | Hopper (SAC, clipped double Q) |
|---|---|
| <img src="figures/videos/halfcheetah.gif" width="400"> | <img src="figures/videos/hopper.gif" width="360"> |
| return 9662(7670 ~ 9662), first 8 s of 1000 steps | return 3378(1284 ~ 3378), first 6 s of 1000 steps |

- To regenerate: `MUJOCO_GL=egl bash tools/run.sh hw3_2026_dqn_sac scripts/make_videos.py [cartpole lunarlander mspacman halfcheetah hopper]`

## 2.4 CartPole: basic DQN

![CartPole DQN](figures/dqn_cartpole.png)

Left: eval return vs env step (eval every 2500 steps). Right: a check on the Q values; the dashed line is (1 − γ^k)/(1 − γ), the value of a state with reward 1 at every step, treating k target copies as k Bellman backups.

| seed | first step with eval at 500 | evals at 500 | mean of final 10 |
|---|---|---|---|
| 1 | 22,500 | 2/40 | 208 |

The assignment criterion ("500 at least once during training") was met at 22,500 steps, but the return did not stay at 500. CartPole is for debugging; the same code met the LunarLander and MsPacman criteria.

## 2.5 Double Q: LunarLander and MsPacman

### LunarLander-v2 (500k steps, seed 1)

![LunarLander double-Q DQN](figures/dqn_lunarlander.png)

| first step with eval at 200 | evals ≥ 200 | max | mean of final 10 |
|---|---|---|---|
| 130,000 | 20/50 | 275 | 223 |

The assignment criterion ("200 at least once") was met at 130k steps. 50.5 min on Kaggle CPU, W&B run `puagxcuw`.

### MsPacman (1M steps, seed 1)

![MsPacman train and eval return](figures/dqn_mspacman.png)

- Train return is plotted as one dot per episode, with the moving average over the last 20 episodes as a line. Eval is the mean of 10 games.
- The eval mean first reached 1500 at 400k steps. 26 of 100 evals were ≥ 1500; the max eval mean was 2776 and the max single game was 4840.
- 2 h 25 min on Kaggle T4, W&B run `aouqrftt`.

| Steps | ε | train mean | eval mean |
|---|---|---|---|
| 0–20k | 1.0 (random) | 240 | 60 |
| 60k–150k | about 0.9 → 0.75 | 334 | 512 |
| 150k–300k | about 0.75 → 0.5 | 553 | 718 |
| after 500k | 0.01 | the two curves nearly overlap | |

**Why train and eval differ early on**
- Before 20k steps, while ε = 1, eval was much lower than train (60 vs 240). Eval runs the greedy policy of a Q network that is not trained yet, so it repeats the same action and gets stuck; train moved randomly and ate more.
- From 60k–300k steps eval was higher instead (512 vs 334, 718 vs 553). Q had become usable, so greedy actions improved, but train had ε at 0.9–0.5 and was mostly random.
- After 500k steps, where ε reaches 0.01, the two policies became nearly the same and the curves overlapped. The remaining gap comes from the 1% random actions and the difference in noise (train is one game at a time, eval a mean of 10 games).
- ε is 1.0 up to 20k steps, then decays linearly to 0.01 at 500k steps (`src/configs/dqn_config.py`). Eval uses the `get_action` default ε = 0.

## 2.6 Hyperparameter: target network update period (LunarLander)

![LunarLander target_update_period sweep](figures/dqn_lunarlander_tup.png)

| `target_update_period` | first step with eval at 200 | evals ≥ 200 | max | mean of final 10 |
|---|---|---|---|---|
| 1000 (default) | 130,000 | 20/50 | 275 | 223 |
| 2000 | 220,000 | 17/50 | 275 | 199 |
| 3000 | 260,000 | 14/50 | 267 | 221 |
| 4000 | 470,000 | 1/50 | 219 | 102 |

- **Why this choice:** I expected a longer period to lower the correlation between the online and target networks, so that double Q would reduce overestimation better. On the other hand, if the target changes rarely, values propagate only one step per copy, so I expected learning to slow down.
- **Result:** the longer the period, the slower the learning. The eval mean first reached 200 at 130k (1000) → 220k → 260k → 470k steps (4000). 4000 passed 200 only once within 500k steps and did not converge, and its mean training-batch Q over 95k–105k steps was also lower, 37.9 (1000) → 9.2 (4000). Contrary to the expectation that oscillation would shrink, the std of the eval curve (the per-eval means) after 250k steps grew (49 → 81).
- **Limitations:** 1 seed. Periods shorter than the default were not run. Q was not compared with the actual discounted return, so whether overestimation actually decreased was not verified.

2000, 3000, and 4000 ran concurrently on Kaggle CPU (77 min). W&B runs `teu60uk6`, `x3f7c693`, `9bxnur31`.

## 3.4 HalfCheetah: SAC (fixed temperature 0.1)

![HalfCheetah SAC](figures/sac_halfcheetah.png)

| seed | first step with eval at 6000 | evals ≥ 6000 | max | mean of final 10 |
|---|---|---|---|---|
| 1 | 345,000 | 128/200 | 9525 | 9387 |
| 2 | 245,000 | 148/200 | 9858 | 9375 |

- Both seeds met the assignment criterion ("6000 at least once").
- 1M steps, 3 h 51 min per seed on Kaggle T4 (71.7 steps/s, both seeds concurrently, 1 GPU each). W&B runs `bsvbvosy`, `g2nzqvvj`.
- Entropy dropped from 3.7 to about −6.2 (with a 6-dim action, the max entropy is 6·log 2 ≈ 4.16). Q rose to about 800.

## 3.5 Temperature auto-tuning

![HalfCheetah fixed vs auto-tuned temperature](figures/sac_halfcheetah_autotune.png)

Color is the method and line style is the seed (solid 1, dashed 2). In the right panel, the fixed-temperature runs are a horizontal line at 0.1. Auto-tuning learns α = exp(log α) with Adam; the target entropy is −dim A = −6 and the initial value is 0.1.

| | fixed 0.1 (seed 1 / 2) | auto-tuning (seed 1 / 2) |
|---|---|---|
| first reached 6000 | 345k / 245k | 220k / 245k |
| evals ≥ 6000 | 128 / 148 (of 200) | 155 / 149 (of 200) |
| max | 9525 / 9858 | 9844 / 9751 |
| mean of final 10 | 9387 / 9375 | 9665 / 9587 |
| α (final) | 0.1 | 0.130 / 0.133 |

**① Does auto-tuning do as well as a fixed temperature?**
With 2 seeds this is not conclusive, but it was similar to or slightly better than fixed 0.1 (mean of final 10: 9665·9587 vs 9387·9375; first reached 6000 at 220k·245k vs 345k·245k steps). This was obtained without picking the temperature by hand.

**② How does the temperature change?**
α fell from 0.1 to 0.022 within 30k steps, then kept rising and reached 0.13 at 1M steps. It was still rising slowly at the end, so it had not fully settled. I expected it to drop and then converge; I did not expect it to rise again.

**③ Why does it change this way on HalfCheetah?**
α decreases when the entropy is above the target (−6) and increases when it is below. The initial policy had an entropy of about 3.7, far above the target, so α dropped quickly. After that, as Q grew from 0 to about 900, the actor pushed toward more deterministic actions, and α had to grow to hold the entropy at the target (α 0.077 → 0.130 as Q went 479 → 905). The entropy did stay at the target, averaging −6.0 after 500k steps. α follows the scale of the reward (Q) and balances entropy against return.

1M steps, about 4 h per seed on Kaggle T4. W&B runs `tkd0v27f`, `947kotvi`.

### Optional experiment: fixed temperature sweep

![HalfCheetah temperature sweep](figures/sac_halfcheetah_temp_sweep.png)

All runs are seed 1. Darker blue means larger β; orange is auto-tuning. 0.1 is the seed 1 run from 3.4, and auto-tuning is the seed 1 run above.

| temperature | first step with eval at 6000 | evals ≥ 6000 | max | mean of final 10 | entropy (mean after 500k steps) |
|---|---|---|---|---|---|
| 0.01 | 250,000 | 146/200 | 8638 | 8404 | −16.9 |
| 0.05 | 235,000 | 153/200 | 9902 | 9737 | −9.3 |
| 0.1 | 345,000 | 128/200 | 9525 | 9387 | −6.1 |
| 0.5 | — | 0/200 | 4179 | 4140 | 1.6 |
| 1.0 | — | 0/200 | 2812 | 2780 | 3.0 |
| auto-tuning (final α 0.13) | 220,000 | 155/200 | 9844 | 9665 | −6.0 |

**How sensitive is it to the temperature?**
All of 0.01–0.1 passed 6000, and the mean of the final 10 was close across them, 8404–9737. From 0.5 up the return never reached 6000 (max 4179; 2812 for 1.0). These two runs had entropy 1.6 and 3.0, far above the target (−6), so the policy stayed close to random. In the other direction, 0.01 had entropy −16.9 and became too deterministic, so its max and final mean were lower than those of 0.05 and 0.1. Too small a temperature costs a little; too large (0.5 or more) prevents learning altogether.

**Did auto-tuning find a good value without a manual search?**
The final α of 0.13 was close to the range that worked well (0.05–0.1), and the result was second only to 0.05, the best in the sweep (mean of final 10: 9665 vs 9737). It was the first to reach 6000 (220k steps). This came from a single run instead of five separate runs. All runs use seed 1 only, so small differences may change with the seed.

The four runs 0.01, 0.05, 0.5, and 1.0 ran concurrently in one Kaggle T4 kernel (1 GPU per 2 runs, 7 h each). W&B runs `2q3ly6zz`(0.01), `hs9q50qk`(0.05), `nzt02mtb`(0.5), `whu8ajng`(1.0).

## 3.6 Clipped double-Q (Hopper)

![Hopper single-Q vs clipped double-Q](figures/sac_hopper_q.png)

| | single-Q (1 critic, mean) | clipped double-Q (2 critics, min) |
|---|---|---|
| eval max | 827 | 2266 |
| eval mean of final 10 | 708 | 1715 |
| eval ≥ 1500 | 0/100 | 15/100 (first at 395k steps) |
| episode length / reward per step (final 10) | 213 / 3.32 | 482 / 3.56 |
| mean training-batch Q (after 450k steps) | 263 | 251 |
| estimated actual discounted return (below) | about 180–184 | about 273–276 |

**Which was better, and how this relates to overestimation**
- Clipped double-Q was much better (eval max 2266 vs 827, mean of final 10 1715 vs 708).
- Single-Q had a higher Q (263 vs 251) but less than half the return. A rough estimate of the actual discounted return from episode length and reward per step gives about 180 for single, so its Q overestimates by about 43%, and about 275 for clipped, which slightly underestimates. This is consistent with the min backup being pessimistic and removing the overestimation.
- The performance drop appears to come from the actor following the overestimated Q: it rates actions that are actually bad as good and picks them.
- Limitations: 1 seed. The two settings change the number of critics, the backup, and how the actor combines the critics all at once, so the difference cannot be attributed to the min alone (see implementation notes below). Q is measured on buffer batches that mix in data from old policies, so the comparison is rough.
- Estimate of the actual discounted return: with mean episode length L and mean reward per step r, the discounted return-to-go of each state, r·(1 − γ^(L−t))/(1 − γ), was averaged over t (γ = 0.99). The range extends to the value with the entropy bonus β·H (β = 0.1, logged entropy) added to the reward.

500k steps, both run concurrently on Kaggle CPU (single 4 h 2 min, clipped 5 h 17 min). W&B runs `q87oqofd`, `v5b7dvlk`.

## Implementation notes
- **Actor loss and critic combination:** if the backup is `min`, the actor loss also uses the min over the critics; otherwise it uses the mean (`actor_loss_reparametrize` in `sac_agent.py`). So the two settings in 3.6 differ not only in the number of critics and the backup but also in the Q the actor sees.
- **Entropy:** the tanh-Gaussian has no closed-form entropy, so −log π(a|s) is estimated from a single reparameterized sample. In the critic target, β·H(π(·|s′)) is added inside γ(1 − d).
- **Temperature auto-tuning:** `log_alpha` is a learned parameter, and the loss E[−α(log π + H_target)] is minimized with Adam (dual gradient descent). H_target = −dim A.
- **Changes from the original**
  - The code follows the `WANDB_MODE` environment variable (`log_utils.py`, both run scripts).
  - The policy with the highest eval mean is saved separately as `agent_best.pt` (`run_dqn.py`, `run_sac.py`).
  - Removed 104 Pylance/pyright type errors. Most were fixed by matching the starter code's type annotations to the values actually passed (`Sequence[int]`, the iterator from `parameters()`, torch 2's `LRScheduler`, overloads of `from_numpy` and `to_numpy`, the int, float, and bool values the replay buffer takes). The union of 4- and 5-value returns in gym 0.25 was handled with `cast`, and attributes filled in later with an `assert` that they are not `None`. Runtime behavior is unchanged, and all runs in the result tables were run before this fix.
  - Verification: a fixed-seed fingerprint comparison gave identical results before and after the fix (samples from both buffers; actions, update statistics, and parameters of DQN (CartPole, Atari) and SAC (auto temperature with min backup, fixed std); the three distributions; trajectory collection; the Atari wrapper; the logger). 2500-step DQN and SAC training runs also completed.

## Reproduction

**Local.** Run from the repository root. `tools/run.sh` puts this assignment's code on `PYTHONPATH`, changes into the assignment folder, and sets a memory cap (1200M) and 4 threads.

```bash
bash tools/run.sh hw3_2026_dqn_sac src/scripts/run_dqn.py -cfg experiments/dqn/cartpole.yaml --eval_interval 2500
bash tools/run.sh hw3_2026_dqn_sac src/scripts/run_sac.py -cfg experiments/sac/sanity_invertedpendulum.yaml
bash tools/run.sh hw3_2026_dqn_sac src/scripts/run_sac.py -cfg experiments/sac/sanity_invertedpendulum_autotune.yaml
```

**Kaggle.** `tools/kaggle_hw3/launch.py` creates a private kernel. The config yamls are unchanged from the original; only 2.6 and the temperature sweep override values in a copy with `key=value`. Fetch with `launch.py fetch NAME -o runs/<folder>` and upload to W&B with `bash tools/kaggle_hw3/wandb_sync.sh <offline-run folder>`. Commands used:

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

**Figures.** The scripts read the fetched `runs/hw3_2026_dqn_sac/kaggle_hw3_*` and the local CartPole run `runs/hw3_2026_dqn_sac/local/`.

```bash
bash tools/run.sh hw3_2026_dqn_sac scripts/plot_dqn_cartpole.py
bash tools/run.sh hw3_2026_dqn_sac scripts/plot_dqn_lunarlander.py
bash tools/run.sh hw3_2026_dqn_sac scripts/plot_dqn_mspacman.py
bash tools/run.sh hw3_2026_dqn_sac scripts/plot_sac.py
```

---

Original assignment code and instructions: `hw3` in [berkeleydeeprlcourse/homework_spring2026](https://github.com/berkeleydeeprlcourse/homework_spring2026).
