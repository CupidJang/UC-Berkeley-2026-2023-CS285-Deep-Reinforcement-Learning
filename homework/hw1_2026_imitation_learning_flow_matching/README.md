# HW1 (Spring 2026): Push-T imitation learning, MSE policy vs flow matching policy

**English** | [한국어](README.ko.md)

I implemented the core `TODO`s (the two policies and the training loop) myself; the plotting and re-evaluation scripts and this README were made with Claude.

- Task: on Push-T (push a block into a T-shaped target), train policies that output action chunks (K = 8) from human demonstrations. ① MSE regression policy (threshold reward 0.5), ② flow matching policy (threshold 0.7).
- Observation: 5-dimensional state `[x_agent, y_agent, x_block, y_block, θ_block]` (no velocities). Action: 2-dimensional agent target position. Both are normalized with the data mean and standard deviation.
- Reward: `clip(coverage / 0.95, 0, 1)`. `eval/mean_reward` is the mean over 100 episodes of each episode's maximum reward, not a success rate. Success is coverage above 95% (reward 1, episode ends).

## Results summary

| | MSE | Flow matching (n = 10) |
|---|---|---|
| W&B eval best / final | 0.664 (70k) / 0.648 | 0.818 / 0.818 (75.6k, still rising at the end) |
| Checkpoint re-evaluation, mean max reward | 0.664 (deterministic) | 0.819 ± 0.030 (3 noise seeds) |
| Successes / 100 | 9 | 12 · 14 · 14 |
| Max reward ≥ 0.8 / 100 | 55 | 73 · 75 · 79 |
| Max reward < 0.2 / 100 | 16 | 9 · 4 · 5 |
| Parameters | 137,232 | 141,584 |
| Training time (laptop CPU, 4 threads) | 9 min 44 s | 11 min 46 s |

![MSE vs flow](figures/mse_vs_flow.png)

- Both policies exceeded their thresholds (0.5, 0.7).
- Flow's mean max reward is about 0.155 higher than MSE's. This is about 5× the variation from re-evaluating with only the noise seed changed (±0.030).
- Limitations: each policy was trained only once, with a single training seed (42), so the variation across retraining is unknown. The MSE loss is an action error and the flow loss is a velocity error, so the two losses were not compared.

## Videos

From the same initial state, the left is the MSE policy (step 70k, best W&B eval) and the right is the flow policy (step 75.6k, 10 Euler steps). The green T is the target pose.

<img src="figures/videos/pusht_mse_vs_flow_seed6.gif" width="736">

*seed 6: flow aligned the T with the target and succeeded; MSE stopped at coverage 0.29.*

- Over seeds 0–19, the mean max coverage was 0.66 for MSE and 0.87 for flow, the same trend as the 100-episode evaluation (0.664 vs 0.818). The video is one of the cases where only flow succeeded.
- To regenerate: `WANDB_MODE=disabled bash tools/run.sh hw1_2026_imitation_learning_flow_matching scripts/make_videos.py --scan --seeds 6`

## Architecture and training setup (shared by both policies)

- MLP: Linear → ReLU → [Linear(256→256) → ReLU] × 2 → Linear(256→16). 3 hidden layers (256), no activation on the last layer (about half of the normalized actions are negative). Output 16 = chunk 8 × action 2.
- Adam (lr 3e-4, weight decay 0), batch 128, 400 epochs (75,600 steps). 100-episode evaluation every 10,000 steps and at the end. At evaluation, each predicted chunk is executed open-loop for 8 steps.

| | MSE | Flow matching |
|---|---|---|
| Input | state 5 | state 5 + noisy chunk 16 + τ 1 = 22 |
| Output | action chunk (8, 2) | velocity (8, 2) |
| loss | per sample, squared error summed over the whole chunk; mean over the batch | the same form of squared error on the velocity `A − A₀`, with τ ~ U(0, 1), A_τ = τA + (1−τ)A₀ (A₀ ~ N(0, I)) |
| Action generation | one forward pass | from A₀ ~ N(0, I), Euler `A ← A + (1/n)·v_θ` n = 10 times |

## Part 1. MSE policy

![MSE training curves](figures/mse_training_curves.png)

- The loss kept decreasing to the end (5.30 → 0.27), but the reward has been flat near 0.6 since 30k. The loss is measured on the state distribution of the training data, the reward on the state distribution the policy actually visits.
- In the 70k checkpoint re-evaluation, 55 episodes reached max reward ≥ 0.8, but only 9 succeeded. The policy pushes the block close to the target (coverage ≥ 76%) but fails the final precise alignment.
- In the failed seed 1 rollout, the agent moves back and forth over the same spot. The deterministic MSE policy appears to circle near the boundary between two action modes (going around the left or the right of the block) as its output flips (untested hypothesis).

## Part 2. Flow matching policy

![Flow training curves](figures/flow_training_curves.png)

- Passed the 0.7 threshold at 40k, and reward and loss kept improving until the end (75.6k). Longer training may raise the reward further.
- The loss not going to 0 is expected. Many (A, A₀) pairs produce the same input (o, A_τ, τ), so the target velocity itself has variance, and the network learns its conditional mean. The remaining variance is a constant independent of θ (Flow Matching paper, Theorem 2).

### Number of Euler steps n (75.6k checkpoint, noise seed 0)

| n | 1 | 2 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| Mean max reward | 0.599 | 0.684 | 0.780 | 0.785 | 0.821 |
| Max reward ≥ 0.8 | 38 | 58 | 73 | 73 | 73 |
| Successes | 7 | 3 | 12 | 14 | 13 |

- n = 1 is worse than MSE (0.664). At τ = 0, A₀ is independent of the action, so the learned velocity is E[A | o] − A₀; with one step, A₀ cancels and the output is E[A | o], the same as MSE. However, the flow network learns all τ jointly, so it produces this mean less accurately than a network dedicated to MSE.
- Most of the gap is recovered at n = 5, and 5 → 10 is nearly the same (the count of ≥ 0.8 stays at 73). Increasing n reduces the Euler error, but the network approximation error remains. The +0.036 from 10 → 20 is the same size as the noise-seed variation (±0.030), so it is not counted as a difference.
- The success count varies strongly with the noise seed (12–14 at n = 10, and 20 in another re-evaluation without a fixed seed). Mean max reward is more stable for comparison.

## Toy check: 1-D bimodal actions

Trained both policies on data where the action for the same observation is −1 or +1, half each (`scripts/toy_bimodal.py`, with the policy code implemented for the homework unchanged).

- MSE: all 2000 outputs are near 0. The loss of 1.000 is this data's theoretical lower bound E[(A − E[A])²] = 1. The minimizer of the expected loss is the mean 0, so the policy outputs an action between the two modes that appears in no demonstration.
- Flow: the outputs split into −1 and +1, 945 and 964 of them. The theoretical lower bound of the flow loss is about 1.02 (the trained model's mean over 400 batches is 1.077), almost the same as MSE, but the output distributions are opposite. Loss values cannot be used to compare policy quality.
- With the same model and only the number of Euler steps changed, n = 1 collapses to the middle (fraction with |output| > 0.5: 0.02), and n = 2, 3, 5, 10 split with fractions 0.62, 0.86, 0.94, 0.98. This is because averaging over all pairs happens only in the first step at τ = 0; later steps average only over pairs that pass through the current point.

## Reproduction

The shared virtual environment is created with `tools/setup_env.sh` at the repository root, and scripts run through `tools/run.sh` (memory limit 1200M, 4 threads).

```bash
# training (logs online if logged in to W&B)
bash tools/run.sh hw1_2026_imitation_learning_flow_matching src/hw1_imitation/train.py --policy-type mse
bash tools/run.sh hw1_2026_imitation_learning_flow_matching src/hw1_imitation/train.py --policy-type flow

# checkpoint re-evaluation (for flow, the number of steps and the noise seed can be set)
WANDB_MODE=disabled bash tools/run.sh hw1_2026_imitation_learning_flow_matching scripts/eval_checkpoint.py \
    ../../runs/hw1_2026_imitation_learning_flow_matching/local/seed_42_20261103_215714/checkpoint_step_75600.pkl --steps 1 2 5 10 20 --seed 0

# figures
bash tools/run.sh hw1_2026_imitation_learning_flow_matching scripts/plot_wandb_curves.py --run <W&B run id> --policy flow --title "Flow matching policy" --out figures/flow_training_curves.png
bash tools/run.sh hw1_2026_imitation_learning_flow_matching scripts/plot_comparison.py

# toy bimodal
bash tools/run.sh hw1_2026_imitation_learning_flow_matching scripts/toy_bimodal.py
```

| File | Contents |
|---|---|
| `src/hw1_imitation/model.py` | `MSEPolicy`, `FlowMatchingPolicy` (homework TODO) |
| `src/hw1_imitation/train.py` | training loop (homework TODO), progress bar |
| `scripts/eval_checkpoint.py` | re-evaluates a checkpoint on 100 episodes, the same way as evaluation during training |
| `scripts/plot_wandb_curves.py` | W&B logs → `results/<run>_history.csv` → training curve figure |
| `scripts/plot_comparison.py` | MSE vs flow comparison figure |
| `scripts/make_videos.py` | GIF of MSE and flow run side by side on the same seed |
| `scripts/toy_bimodal.py` | 1-D bimodal toy check |
| `results/` | W&B log CSVs (MSE `fuadt0v5`, flow `55dyjyr9`), re-evaluation outputs |

The original starter code and assignment instructions are in the `hw1` folder of [berkeleydeeprlcourse/homework_spring2026](https://github.com/berkeleydeeprlcourse/homework_spring2026). Here they were run in the shared repository environment (Python 3.10, torch 2.9.1 CPU, zarr 2.18, etc.) instead of the original uv environment.
