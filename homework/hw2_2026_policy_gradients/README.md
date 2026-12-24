# HW2 (Spring 2026): Policy Gradients

**English** | [한국어](README.ko.md)

Added reward-to-go, advantage normalization, a neural-network baseline, and GAE to REINFORCE one at a time and compared them on CartPole, HalfCheetah, LunarLander, and InvertedPendulum. I implemented the core `TODO`s myself; the experiment scripts, figures, and this document were made with Claude. All runs were on a laptop CPU (shared `.venv`, `tools/run.sh`).

Status: Exp 1–4 done

## Videos

For each environment, one episode was rendered with the final weights of a representative run (`runs/hw2_2026_policy_gradients/local/<run>/agent.pt`). Actions were sampled from the policy distribution, as in evaluation during training. Since the videos are for demonstration, the episode with the highest return among seeds 0–4 was chosen (parentheses give the range over the 5). Performance numbers are based on the evaluation in each Exp.

| CartPole (reward-to-go + advantage normalization) | LunarLander (GAE λ = 0.98) |
|---|---|
| <img src="figures/videos/cartpole.gif" width="400"> | <img src="figures/videos/lunarlander.gif" width="400"> |
| return 200 (max; all 5 are 200) | return 248 (5 episodes: −30 to 248) |
| HalfCheetah (neural-network baseline) | InvertedPendulum (seed 3) |
| <img src="figures/videos/halfcheetah.gif" width="400"> | <img src="figures/videos/invertedpendulum.gif" width="300"> |
| return 525 (5 episodes: 262 to 525). First 8 s of 1000 steps | return 1000 (max; 5 episodes: 825 to 1000). First 6 s |

- To regenerate: `MUJOCO_GL=egl bash tools/run.sh hw2_2026_policy_gradients scripts/make_videos.py`

## Exp 1. CartPole: return estimator, normalization, batch size

![Exp 1 learning curves](figures/exp1_cartpole.png)

x-axis: env steps (`Train_EnvstepsSoFar`); y-axis: mean Eval return. Dashed lines are without normalization, solid lines are `-na`. Ran with a single seed, 1.

| run | Env step when Eval first reached 200 | Mean Eval over final 10 iterations |
|---|---|---|
| `cartpole` | 60,390 | 167.0 |
| `cartpole_rtg` | 28,488 | 188.6 |
| `cartpole_na` | 23,487 | 200.0 |
| `cartpole_rtg_na` | 25,377 | 200.0 |
| `cartpole_lb` | 76,902 | 186.5 |
| `cartpole_lb_rtg` | 52,691 | 200.0 |
| `cartpole_lb_na` | 68,869 | 200.0 |
| `cartpole_lb_rtg_na` | 52,424 | 196.5 |

All 8 reached the maximum return of 200. Source table: [`results/exp1_summary.md`](results/exp1_summary.md)

**Without normalization, which estimator was better?** Reward-to-go. Steps to first reach 200 went from 60k → 28k with the small batch and 77k → 53k with the large batch, and the mean over the final 10 iterations is also higher with reward-to-go for both batch sizes.

**Why is one generally preferred?** Reward-to-go drops the past reward terms that the current action cannot change. Their expected value is 0, so the expected gradient stays the same and only the variance decreases. In this experiment `--discount` is the default 1.0, so the two estimators have exactly the same expectation. There was also a counterexample: with normalization on, trajectory return was more stable (with the small batch, `rtg_na` reached 200, then dropped to 90 around 50k steps before recovering). With 1 seed, it could not be determined whether this was chance.

**Did normalization help?** Yes. The effect is large with trajectory return (small batch 60k → 23k, large batch 77k → 69k) and small with reward-to-go (28k → 25k, 53k → 52k). In CartPole the reward is +1 every step, so trajectory return multiplies every action in a trajectory by the same large positive number. Actions in bad trajectories that ended early also get their probability raised, and good versus bad shows up only as a difference in magnitude. Subtracting the batch mean lowers the probability of actions in trajectories shorter than average. With reward-to-go, actions just before failure already have small weights, so there is less to gain from normalization.

**Did batch size matter?** Yes. The large batch (`-b 4000`) has lower variance in the gradient estimate, so its curves fluctuated less and did not collapse badly. On the other hand, it makes 1/4 as many updates for the same env steps, so it reached 200 later (small batch 23–60k, large batch 52–77k). It trades sample efficiency for stability.

Commands (as given in the homework PDF p.5, `scripts/run_exp1.sh`):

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

Other arguments are defaults (`--discount 1.0`, `-lr 5e-3`, `-l 2`, `-s 64`, `-eb 400`, `--seed 1`).

## Exp 2. HalfCheetah: neural-network baseline

![Exp 2 baseline loss and eval return](figures/exp2_cheetah.png)

Shared arguments: `-n 100 -b 5000 -eb 3000 -rtg --discount 0.95 -lr 0.01`, seed 1. Left: critic MSE (value at the last of the `-bgs` gradient steps in each iteration). Right: mean Eval return.

| run | Final Eval return | Mean Eval over final 10 iterations | baseline loss first → final |
|---|---|---|---|
| baseline (`-blr 0.01 -bgs 5`, homework command) | **453.6** | 425.6 | 200.2 → 17.6 |
| no baseline (homework command) | -159.0 | -179.3 | - |
| baseline, `-bgs 1` | 5.7 | 51.2 | 230.6 → 62.5 |
| baseline, `-blr 0.001` | 163.3 | 186.2 | 191.6 → 15.6 |

The baseline run passed the homework criterion (mean return of at least 300 at the end of training) with seed 1. Source table: [`results/exp2_summary.md`](results/exp2_summary.md)

**With lower `-bgs` or `-blr`, (a) what happens to the baseline learning curve?** With the defaults, the loss falls from 200 to the tens within the first 20k steps. With lower values, the loss stays high and fluctuates strongly for the first 100k steps (mean over 0–100k: default 42, `-bgs 1` 173, `-blr 0.001` 264, peak about 490). `-blr 0.001` eventually comes down to the default level (16), but `-bgs 1` stays higher and noisier to the end (63).

**(b) What happens to policy performance?** Learning slows down. Final return: default 454, `-blr 0.001` 163, `-bgs 1` 6. During the first 100k steps, while the critic fits poorly, the returns of these two runs are almost the same as the run without a baseline (mean over 0–100k: none -824, `-bgs 1` -809, `-blr 0.001` -892, default -674); they pull ahead only after the critic catches up. A baseline that depends only on the state does not bias the gradient even when it is wrong, so an inaccurate critic does not push learning in the wrong direction; it only gives less variance reduction, and learning slows. The critic regresses onto MC reward-to-go, so `-blr` and `-bgs` set how much variance is reduced.

Commands (`scripts/run_exp2.sh`):

```bash
python src/scripts/run.py --env_name HalfCheetah-v4 -n 100 -b 5000 -eb 3000 -rtg --discount 0.95 -lr 0.01 --exp_name cheetah
python src/scripts/run.py --env_name HalfCheetah-v4 -n 100 -b 5000 -eb 3000 -rtg --discount 0.95 -lr 0.01 --use_baseline -blr 0.01 -bgs 5 --exp_name cheetah_baseline
python src/scripts/run.py --env_name HalfCheetah-v4 -n 100 -b 5000 -eb 3000 -rtg --discount 0.95 -lr 0.01 --use_baseline -blr 0.01 -bgs 1 --exp_name cheetah_baseline_bgs1
python src/scripts/run.py --env_name HalfCheetah-v4 -n 100 -b 5000 -eb 3000 -rtg --discount 0.95 -lr 0.01 --use_baseline -blr 0.001 -bgs 5 --exp_name cheetah_baseline_blr0.001
```

## Exp 3. LunarLander: GAE λ

![Exp 3 learning curves](figures/exp3_lunar_lander.png)

Shared arguments are the homework command as given (`--ep_len 1000 --discount 0.99 -n 200 -b 2000 -eb 2000 -l 3 -s 128 -lr 0.001 -rtg --use_baseline`), seed 1. Thick lines are a 10-iteration moving average; faint lines are the mean Eval return of each iteration. The table uses values before the moving average.

| λ | Max Eval | Env step when first above 150 | Iterations above 150 (of 200) | Mean Eval over final 10 iterations | Episode length over final 10 iterations |
|---|---|---|---|---|---|
| 0 | 132.1 | - | 0 | -61.6 | 321 |
| 0.95 | 128.8 | - | 0 | -52.4 | 1000 |
| 0.98 | **240.8** | 358,804 | **17** | **166.3** | 507 |
| 0.99 | 179.4 | 276,558 | 7 | 77.8 | 579 |
| 1 | 227.5 | 340,960 | 4 | 125.4 | 933 |

The best run (λ = 0.98) exceeded 150 during training and met the homework criterion. Source table: [`results/exp3_summary.md`](results/exp3_summary.md)

**How did λ affect performance?** Intermediate values close to 1 did better than either end. λ = 0 never reached 150 and was the lowest throughout training. λ = 0.98 had the most iterations above 150 (17) and the highest final mean, and λ = 1 and 0.99 also exceeded 150. With λ = 0.95 the final episodes ran to the time limit (1000 steps), which suggests the policy moved toward hovering without landing or crashing (not checked on video). With 1 seed, the ordering among 0.98, 1, and 0.99 may be chance.

**What do λ = 0 and λ = 1 correspond to?** With λ = 0, only the first term of Eq. (21) in the homework PDF remains, and the advantage is the 1-step TD error δ_t = r_t + γV(s_{t+1}) − V(s_t). Variance is low, but bias appears to the extent the critic is wrong. With λ = 1, the V terms cancel by telescoping, leaving (reward-to-go) − V(s_t), the same Monte Carlo advantage as the baseline setup in Exp 2. There is no bias, but variance is high. In this experiment, while the critic was badly wrong early in training (baseline loss initially 10k or more), λ = 0, which trusts those values as they are, was the worst, and λ close to 1, which mixes in only a little of the critic, struck the best balance between bias and variance.

Note: the homework PDF says "LunarLander with noisy actions", but the 2026 code creates the environment as is with `gym.make(args.env_name)` (`src/scripts/run.py:27`), and there is no action noise wrapper in `src`.

Commands (homework PDF p.8, `scripts/run_exp3.sh`; 11–20 min per run):

```bash
python src/scripts/run.py --env_name LunarLander-v2 --ep_len 1000 --discount 0.99 -n 200 -b 2000 -eb 2000 -l 3 -s 128 -lr 0.001 --use_reward_to_go --use_baseline --gae_lambda <lambda> --exp_name lunar_lander_lambda<lambda>
# <lambda> ∈ {0, 0.95, 0.98, 0.99, 1}
```

## Exp 4. InvertedPendulum: return 1000 within 100k steps

![Exp 4 default vs tuned](figures/exp4_pendulum.png)

Left: the full run. Right: zoom on the first 120k steps. The default setting ran with seed 1, the tuned setting with seeds 1–5. Seed 3, the first to reach 1000, is drawn thick and the other seeds faint.

| Setting | seed | Env step when Eval first reached 1000 | Iterations at 1000 within 100k steps | Max Eval within 100k steps | Mean Eval over final 10 iterations |
|---|---|---|---|---|---|
| default (`-b 5000`) | 1 | 438,506 | 0 | 69 | 93 |
| tuned | 1 | 72,510 | 8 | 1000 | 864 |
| tuned | 2 | - | 0 | 182 | 160 |
| tuned | **3 (best)** | **49,924** | 23 | 1000 | 965 |
| tuned | 4 | 74,104 | 15 | 1000 | 576 |
| tuned | 5 | 72,260 | 21 | 1000 | 1000 |

With the tuned setting, 4 of 5 seeds reached 1000 within 100k steps (first reached at 49k–74k steps), and seed 2 did not (max 182). The homework asks only for the best run, but all 5 seeds are reported to avoid cherry-picking. The default setting reached at most 69 by 100k steps; it hit 1000 once at 430k steps and then collapsed to 35 within a few iterations. Source table: [`results/exp4_summary.md`](results/exp4_summary.md)

**Best setting**: `-b 1000 -rtg -na --discount 0.95`, others default (`-lr 5e-3`, `-l 2`, `-s 64`, no baseline or GAE, `-eb 1000`).

**Which hyperparameters mattered?** Four were changed from the defaults at once, so this experiment alone cannot separate their individual contributions. Reasons for each choice and the evidence from earlier experiments:
- **`-b 1000`**: on-policy learning needs a new batch for every update. The number of updates within 100k steps went from about 20 (`-b 5000`) to about 90. On the other hand, each gradient has higher variance, so even after reaching 1000 the return swung as low as 200–600. This is the sample efficiency vs stability trade-off seen in Exp 1.
- **`-rtg -na`**: the reward is +1 every step while the pole stays up, the same structure as CartPole. In Exp 1 both reduced the steps needed to first reach 200. The mean subtraction in normalization also acts as a constant baseline.
- **`--discount 0.95`**: the pole falls because of the actions in the last few tens of steps, so I judged a horizon of about 20 steps (1/(1−γ)) to be enough. The reward-to-go of actions just before a fall drops sharply, which concentrates the signal there. The cost is that from the initial state, a trajectory that lasted 100 steps and one that lasted 1000 steps both have a discounted return of about 20.
- **No baseline**: in Exp 2 the critic lagged behind for the first 20k–100k steps. With a budget of 100k steps, I expected training could end before the critic caught up.

Commands (`scripts/run_exp4.sh`; about 4 min per run for the default setting, about 1–2 min for the tuned setting):

```bash
python src/scripts/run.py --env_name InvertedPendulum-v4 -n 100 -b 5000 -eb 1000 --exp_name pendulum
python src/scripts/run.py --env_name InvertedPendulum-v4 -n 100 -b 1000 -eb 1000 -rtg -na --discount 0.95 --seed 3 --exp_name pendulum_b1000_rtg_na_g0.95
# the tuned setting was run with --seed 1–5; the best is --seed 3
```

## Reproduction

Run from the repository root. `tools/run.sh` puts this homework's code on `PYTHONPATH` and sets a memory limit (1200M) and 4 threads.

```bash
bash homework/hw2_2026_policy_gradients/scripts/run_exp1.sh     # Exp 1 (8 runs, about 20 min)
bash homework/hw2_2026_policy_gradients/scripts/run_exp2.sh     # Exp 2 (4 runs, about 9 min per run)
bash homework/hw2_2026_policy_gradients/scripts/run_exp3.sh     # Exp 3 (5 λ values, 11–20 min per run)
bash homework/hw2_2026_policy_gradients/scripts/run_exp4.sh     # Exp 4 (1 default + 5 tuned seeds)
bash tools/run.sh hw2_2026_policy_gradients scripts/plot_exp1.py
bash tools/run.sh hw2_2026_policy_gradients scripts/plot_exp2.py
bash tools/run.sh hw2_2026_policy_gradients scripts/plot_exp3.py
bash tools/run.sh hw2_2026_policy_gradients scripts/plot_exp4.py
```

The run scripts skip finished runs (folders that contain `agent.pt`), so if interrupted, calling them again continues where they left off. Outputs accumulate in `exp/` (git-ignored). The run records for this README are in `runs/hw2_2026_policy_gradients/local/`, and `agent.pt` was uploaded only for the 4 runs used in the videos.

---

Original starter code and README: `hw2/` in [berkeleydeeprlcourse/homework_spring2026](https://github.com/berkeleydeeprlcourse/homework_spring2026)
