# HW5 (Spring 2026): Offline RL

**English** | [한국어](README.ko.md)

Policies are learned from data alone on two OGBench continuous-control tasks (`cube-single-play-singletask-task1-v0`, `antsoccer-arena-navigate-singletask-task1-v0`). Implemented and compared SAC+BC (Part 1) and IQL (Part 2), which use a Gaussian policy, and FQL (Part 3), which uses a flow policy. I implemented the core `TODO`s myself (`src/agents/sacbc_agent.py`, `src/agents/iql_agent.py`, `src/agents/fql_agent.py`); the experiment scripts, figures, and this document were made with Claude. All three Parts passed the PDF criteria.

Compute
- Implementation checks (comparison against hand calculations on fake tensors, trial runs of a few hundred steps) ran on a laptop CPU (shared `.venv`, `tools/run.sh`); all training ran on Kaggle 2×T4. The launcher is in `tools/kaggle_hw5/` and the run outputs are in `runs/hw5_2026_offline_rl/`.
- Several runs shared one session (2–4 per GPU). A Kaggle session has 4 CPUs, so total session throughput is capped at about 160–180 it/s, and the runs split it among themselves.
- Selected runs were collected in `runs/hw5_2026_offline_rl/local/q{1,2,3}/<task>/` following the PDF's folder layout (the homework folder's `exp/` is a link to this location). Of the `agent.pt` files, only the two q3 ones used for the videos were uploaded.

Evaluation: success rate was measured with 25 eval episodes every 100k steps. It therefore moves in steps of 4%, and at p = 0.2 the standard error √(p(1−p)/25) is about 0.08. A single point is noisy, so the tables report both the value at 1M steps and the mean over the second half (500k–1M, 6 evaluations). All runs use a single seed, 0 (the PDF asks only for the best seed [HW5-2026 p.4]).

## Videos

Ran the Part 3 FQL agents (the best method on both tasks) from the saved checkpoints (`runs/hw5_2026_offline_rl/local/q3/<task>/agent.pt`). As in evaluation, the agent samples noise z to act.

| cube-single (α = 300) | antsoccer-arena (α = 10) |
|---|---|
| <img src="figures/videos/cube_fql.gif" width="400"> | <img src="figures/videos/antsoccer_fql.gif" width="400"> |
| Seeds 0, 1, 2 concatenated. All three succeeded (57–61 steps) | One successful episode (293 steps). Success rate at the 1M evaluation is 40% |

- To regenerate: `MUJOCO_GL=egl bash tools/run.sh hw5_2026_offline_rl scripts/make_videos.py [cube antsoccer]`

## Part 1: SAC+BC

PDF criteria (1M steps): cube-single success rate above 75%, antsoccer-arena above 5% [HW5-2026 p.3]. Results: 100% on cube-single with α = 100 and 16% on antsoccer-arena with α = 3, so both passed.

![SAC+BC best runs](figures/q1_best.png)

Lines are success rate, bands are ±1 binomial standard error, and dashed lines are the PDF criteria. Logs of the selected runs are in `runs/hw5_2026_offline_rl/local/q1/` (`cube-single/`, `antsoccer-arena/`).

### Effect of α (BC coefficient)

![SAC+BC alpha sweep](figures/q1_alpha_sweep.png)

| Task | α | Success rate at 1M | Mean 500k–1M | Best | actor MSE (500k–1M) | Mean batch Q (500k–1M) |
|---|---|---|---|---|---|---|
| cube-single | 30 | 0.48 | 0.52 | 0.88 | 0.0501 | −23.3 |
| cube-single | **100** | **1.00** | **0.95** | 1.00 | 0.0419 | −32.1 |
| cube-single | 300 | 0.84 | 0.93 | 1.00 | 0.0396 | −42.4 |
| cube-single | 1000 | 0.88 | 0.85 | 0.96 | 0.0388 | −69.9 |
| antsoccer-arena | 1 | 0.00 | 0.01 | 0.04 | 0.2885 | −61.0 |
| antsoccer-arena | **3** | **0.16** | **0.15** | 0.24 | 0.1631 | −73.7 |
| antsoccer-arena | 10 | 0.00 | 0.11 | 0.32 | 0.1248 | −93.8 |
| antsoccer-arena | 30 | 0.04 | 0.03 | 0.08 | 0.1211 | −98.3 |

- actor MSE (`actor/mse`): squared error between actions sampled from the actor and dataset actions (averaged over action dimensions). It is measured on samples, so it also includes the spread of the policy.
- Batch Q (`critic/q_mean`): Q measured at dataset (s, a). Rewards are in {−1, 0} and γ = 0.99, so the true value lies in [−100, 0].

**cube-single.** The middle α values (100, 300) are best, and the gap between them (second-half mean 0.95 vs 0.93) is within evaluation noise. The two ends fall short for different reasons.
- α = 30 (weak BC): MSE is the largest (0.050) and Q is also the highest (−23), but success rate is half. A high Q means the critic regards this policy as the one that reaches the goal fastest, which does not match its actual performance. I attribute this to the policy following Q into out-of-distribution actions, with the overestimation of those actions propagating into the target. It was clearer with α = 1 on the antmaze debug task: the maximum Q of dataset actions rose to +21, a value that cannot occur because rewards are at most 0 (`runs/hw5_2026_offline_rl/kaggle_hw5_s1_20261210/`).
- α = 1000 (strong BC): the policy is closest to the data (MSE 0.039), but it rises slowly early on (0.32 at 100k steps vs 0.96 for α = 100) and keeps fluctuating to the end. The dataset is play data collected independently of the task, so the more tightly the policy is tied to BC, the more it imitates the average behavior in the data.
- MSE decreases as α grows, but over 100 → 1000 it is nearly flat (0.042 → 0.039) while success rate drops. The BC term only needs to be strong enough to keep the policy from leaving the data, where Q cannot be trusted; anything stronger blocks the improvement Q points to.

![SAC+BC diagnostics on cube-single](figures/q1_cube_diagnostics.png)

As the right panel shows, the Q of dataset actions itself changes with α. The SAC+BC critic target uses the Q of the action the actor picks at the next state (Q̄(s′, a′), a′ ~ π(·|s′)), so the critic is tied to the actor. In IQL the critic is independent of the actor, and runs that differed only in α had identical Q statistics (`runs/hw5_2026_offline_rl/kaggle_hw5_s3_20261211/`).

**antsoccer-arena.** The criterion (5%) was passed, but every α is weak and erratic. α = 10 rose to 32% at 600k steps and ended at 0% at 1M. A single 25-episode evaluation is noisy enough to swing between 0.16 and 0.00, so α = 3 cannot be said to be better than α = 10. The PDF criterion is "at 1M steps", so α = 3 was picked: it has both the highest value at 1M and the highest second-half mean. α = 1 has MSE 0.29, far above the others (0.12–0.16); it left the data and almost never succeeded.

The 8 runs of 1M steps shared one session (22 it/s each), hit the 12-hour limit, and stopped at 900k steps; they were resumed from the 900k checkpoint and finished. The splice was checked: eval.csv has 11 rows covering 0–1M, the 900k success rate matches the value before the cutoff, and Q and MSE show no jump around 900k.

## Part 2: IQL

PDF criteria (1M steps): cube-single success rate above 60%, antsoccer-arena above 5% [HW5-2026 p.5]. Results: 96% on cube-single with α = 1 and 12% on antsoccer-arena with α = 10, so both passed.

![IQL best runs](figures/q2_best.png)

Logs of the selected runs are in `runs/hw5_2026_offline_rl/local/q2/`. On antsoccer-arena the 1M-step value was the same for α = 1 and 10 (0.12), so α = 10, with the higher second-half mean, was picked.

### Effect of α (inverse temperature)

α in IQL has the opposite meaning from SAC+BC. It is the inverse temperature in the weight exp(α·A), so a larger α is greedier toward high-advantage actions, and 0 means pure behavior cloning [HW5-2026 p.4].

![IQL alpha sweep](figures/q2_alpha_sweep.png)

| Task | α | Success rate at 1M | Mean 500k–1M | Best | actor MSE (500k–1M) | Mean batch Q (500k–1M) |
|---|---|---|---|---|---|---|
| cube-single | **1** | **0.96** | 0.93 | 1.00 | 0.0183 | −40.9 |
| cube-single | 3 | 0.84 | 0.79 | 0.88 | 0.0246 | −40.9 |
| cube-single | 10 | 0.84 | 0.93 | 1.00 | 0.0275 | −40.9 |
| antsoccer-arena | 1 | 0.12 | 0.05 | 0.12 | 0.1110 | −67.5 |
| antsoccer-arena | 3 | 0.08 | 0.17 | 0.32 | 0.1602 | −67.5 |
| antsoccer-arena | **10** | **0.12** | 0.16 | 0.32 | 0.1460 | −67.5 |

- Within a task, Q is identical to the fourth decimal place regardless of α. IQL's critic and value are trained only from dataset (s, a) and r + γV(s′), which leaves no room for the actor [2026 lec-18 p.15], and with the same seed the critic training is exactly the same. In SAC+BC the critic target includes the actor action a′ ~ π(·|s′), so Q differed for each α (Part 1 diagnostics figure).
- Larger α moves further from the data (cube MSE 0.018 → 0.028). Because α has the opposite meaning, the direction is also opposite to SAC+BC.
- IQL's `actor/mse` is the distance between the policy's mean action (`dist.mode`) and the dataset action (starter code `src/agents/iql_agent.py:143`). SAC+BC measures it on sampled actions, which includes the spread, so the MSE of the two methods is not compared directly.
- On cube-single, α = 3 is lower than 1 and 10 (second half 0.79). The trend is not monotonic in α, so it is likely single-seed noise. This was not checked with more seeds.

### SAC+BC vs IQL

![SAC+BC vs IQL](figures/q2_sacbc_vs_iql.png)

| Task | Method (best α) | Success rate at 1M | Mean 500k–1M | Best | Range of the second-half mean across α candidates |
|---|---|---|---|---|---|
| cube-single | SAC+BC (100) | 1.00 | 0.95 | 1.00 | 0.52–0.95 (α 30–1000, 33× range) |
| cube-single | IQL (1) | 0.96 | 0.93 | 1.00 | 0.79–0.93 (α 1–10, 10× range) |
| antsoccer-arena | SAC+BC (3) | 0.16 | 0.15 | 0.24 | 0.01–0.15 (α 1–30) |
| antsoccer-arena | IQL (10) | 0.12 | 0.16 | 0.32 | 0.05–0.17 (α 1–10) |

**Comparison** (PDF asks for best performance and α sensitivity, 1–2 sentences): with a well-chosen α the two methods reach similar best performance (1M success rate on cube SAC+BC 1.00 vs IQL 0.96, on antsoccer 0.16 vs 0.12, within the noise of a 25-episode evaluation). SAC+BC's second-half mean varies more across α candidates (cube 0.52–0.95 vs 0.79–0.93), so it looks more sensitive to α, but there is only one seed, and the meaning of α and the candidate ranges the PDF recommends (33× vs 10×) differ between the methods, so this difference should be read with these caveats.

## Part 3: FQL

PDF criteria: cube-single **final** success rate at 1M steps above 80%, antsoccer-arena **best** success rate within 1M steps above 30% [HW5-2026 p.8]. Results: 100% on cube-single with α = 300 (at 1M steps) and a best of 64% on antsoccer-arena with α = 10 (at 800k steps; 40% at 1M steps), so both passed.

![FQL best runs](figures/q3_best.png)

Logs of the selected runs are in `runs/hw5_2026_offline_rl/local/q3/`. On cube-single the 1M-step value was the same for α = 300 and 1000 (1.00), so α = 300, with the higher second-half mean, was picked. On antsoccer-arena, selecting by best value or by 1M-step value both give α = 10.

Before the main experiments, the debug task antmaze-medium (optional) was run for 200k steps. With α = 10 the success rate at 200k steps was 0.76, below the 80% criterion but within evaluation noise (standard error about 0.08 at p = 0.8), and the mean over 100k–200k steps was 0.83 [HW5-2026 p.9]. Results are in `runs/hw5_2026_offline_rl/kaggle_hw5_s5_20261212/`.

### Effect of α (distillation coefficient)

α in FQL is the coefficient of the distillation term that pulls the one-step policy toward the BC flow policy, and as in SAC+BC it is the most important hyperparameter [HW5-2026 p.8]. Larger α ties the policy more closely to the data's action distribution.

![FQL alpha sweep](figures/q3_alpha_sweep.png)

| Task | α | Success rate at 1M | Mean 500k–1M | Best | one-step MSE (500k–1M) | Mean batch Q (500k–1M) |
|---|---|---|---|---|---|---|
| cube-single | 30 | 0.60 | 0.41 | 0.64 | 0.0372 | −20.8 |
| cube-single | 100 | 0.96 | 0.98 | 1.00 | 0.0283 | −28.7 |
| cube-single | **300** | **1.00** | 1.00 | 1.00 | 0.0258 | −37.3 |
| cube-single | 1000 | 1.00 | 0.95 | 1.00 | 0.0254 | −46.2 |
| antsoccer-arena | 1 | 0.00 | 0.00 | 0.00 | 0.3410 | −56.4 |
| antsoccer-arena | 3 | 0.16 | 0.10 | 0.24 | 0.2190 | −69.6 |
| antsoccer-arena | **10** | 0.40 | 0.41 | **0.64** | 0.1846 | −86.8 |
| antsoccer-arena | 30 | 0.00 | 0.03 | 0.04 | 0.1804 | −98.4 |

- Smaller α moves further from the data and gives higher Q. On both tasks MSE and mean batch Q grow together as α shrinks, while success rate is lowest at the smallest α (cube α = 30: 0.41, antsoccer α = 1: 0). The higher Q reads as overestimation of out-of-distribution actions, not as better actions (inference). The same pattern appeared with α = 1 on the antmaze debug task (q_max > 0, MSE 0.33–0.41).
- Too large an α gives no improvement. On antsoccer, α = 30 has almost the same MSE as α = 10 (0.180 vs 0.185) but a success rate of 0.03. Staying near the data is not enough to solve this task; Q maximization has to change the actions enough. This matches SAC+BC on antsoccer with α = 30 (0.03).
- The antsoccer α = 10 curve swings within 0.24–0.64 in the second half. Even allowing for the standard error of a 25-episode evaluation (about 0.10 at p = 0.4), the fluctuation is large, so the "best 64%" may be a single lucky point. The second-half mean of 0.41 also clears the 30% criterion.
- FQL's `onestep_actor/mse` is the distance between the one-step action sampled with noise z and the dataset action (`src/agents/fql_agent.py:158`). As in SAC+BC, it is measured on sampled actions.

### Comparison of the three methods (best α)

| Task | Method (α) | Success rate at 1M | Mean 500k–1M | Best |
|---|---|---|---|---|
| cube-single | SAC+BC (100) | 1.00 | 0.95 | 1.00 |
| cube-single | IQL (1) | 0.96 | 0.93 | 1.00 |
| cube-single | FQL (300) | 1.00 | 1.00 | 1.00 |
| antsoccer-arena | SAC+BC (3) | 0.16 | 0.15 | 0.24 |
| antsoccer-arena | IQL (10) | 0.12 | 0.16 | 0.32 |
| antsoccer-arena | FQL (10) | 0.40 | 0.41 | 0.64 |

- On cube-single all three methods are near 100%, so they cannot be separated.
- On antsoccer-arena, FQL's second-half mean (0.41) is higher than that of the two Gaussian-policy methods (0.15–0.16). The second-half mean is measured over 150 episodes, with a standard error of about 0.04, so the gap is far larger than evaluation noise. With one seed, seed-to-seed variation was not measured.
- These experiments alone cannot tell whether the gap comes from the expressiveness of the flow policy. The α candidates differ per method, and so do the evaluation actions (FQL uses samples from the one-step policy, SAC+BC and IQL use the mean action).

## Implementation notes
- **SAC+BC critic:** the squared TD errors of the two Qs are averaged over the batch and summed. The target is r + γ(1 − d)·(mean of the two target Qs)(s′, a′), a′ ~ π(·|s′), and no entropy term is added to the target [HW5-2026 p.2].
- **SAC+BC actor:** with a reparameterized sample a ~ π(·|s), −(mean of the two Qs) + α·‖a − a_data‖² (averaged over action dimensions) + β·log π(a|s). The BC term is averaged over action dimensions so that its scale matches the α candidates recommended in the PDF [HW5-2026 p.3].
- **IQL value:** V(s) is regressed onto the Q of the dataset action (min of the two **target** Qs) with expectile τ. In the loss |τ − 𝟙(V − Q > 0)|·(V − Q)², the weight is τ (= 0.9) when V is below Q, so V moves toward the upper part of the Q distribution [HW5-2026 p.4 Eq. (6)].
- **IQL critic:** the target is r + γ(1 − d)·V(s′). It never picks a next action, so it never queries out-of-distribution actions [HW5-2026 p.4 Eq. (5)]. The (1 − d), which is not in the equation, was added following the PDF tip [HW5-2026 p.4].
- **IQL actor:** the advantage A = min(two **online** Qs) − V gives the weight min(exp(α·A), 100), which multiplies −log π of the dataset action (AWR-style weighted BC) [HW5-2026 p.4 Eq. (7)(8)]. The IQL paper uses target Q for both the V loss and the advantage [IQL p.5 Eq. (5)(7)]. Using online Q for the advantage is this homework's choice.
- **FQL BC flow:** with a_t = (1 − t)·z + t·a, z ~ N(0, I), t ~ U(0, 1), the velocity v(s, a_t, t) is regressed onto a − z (averaged over action dimensions). Actions are generated by `flow_steps` Euler integration steps and clipped to [−1, 1].
- **FQL critic:** the target is r + γ(1 − d)·(mean of the two target Qs)(s′, a′), with a′ = clip(one-step policy(s′, z)). Followed the PDF tip to use the mean instead of the min on antsoccer [HW5-2026 p.9].
- **FQL one-step actor:** −(mean of the two Qs)(s, clip(π_ω(s, z))) + α·‖π_ω(s, z) − π_v(s, z)‖² (averaged over action dimensions). The one-step action in the distillation term is not clipped, and gradients through the BC flow action π_v are stopped [HW5-2026 p.9 tip]. Both evaluation and the Bellman backup use the one-step policy, and evaluation actions are samples drawn with noise z.
- **Changes to the original:** made `src/infrastructure/log_utils.py` follow the `WANDB_MODE` environment variable. Check runs used `offline` or `disabled` so they would not be logged to W&B.

## Reproduction

**Local check.** Run from the repository root. `tools/run.sh` puts this homework's code on `PYTHONPATH`, changes into the homework folder, and sets a memory limit (1200M), 4 threads, and `TORCH_COMPILE_DISABLE=1`.

```bash
WANDB_MODE=disabled bash tools/run.sh hw5_2026_offline_rl src/scripts/run.py --run_group=smoke --base_config=sacbc \
    --env_name=antmaze-medium-navigate-singletask-task1-v0 --seed=0 --alpha=10 \
    --training_steps=400 --log_interval=100 --eval_interval=400 --num_eval_trajectories=1   # about 40 s on CPU
```

**Kaggle.** `tools/kaggle_hw5/launch.py` creates private kernels. `ENV` accepts short names (cube, antsoccer, antmaze), and results are fetched with `launch.py fetch NAME -o runs/<folder>`.

```bash
K="python3 tools/kaggle_hw5/launch.py push"
Q1="--run_group=q1 --base_config=sacbc --seed=0"
# Part 1: 4 cube α values on GPU 0, 4 antsoccer α values on GPU 1
$K s2 --device gpu --hours 12 --stage 8:1 --compile on \
   --job "cube-a30 $Q1 --env_name=cube --alpha=30 @gpu=0"   --job "cube-a100 $Q1 --env_name=cube --alpha=100 @gpu=0" \
   --job "cube-a300 $Q1 --env_name=cube --alpha=300 @gpu=0" --job "cube-a1000 $Q1 --env_name=cube --alpha=1000 @gpu=0" \
   --job "soc-a1 $Q1 --env_name=antsoccer --alpha=1 @gpu=1"  --job "soc-a3 $Q1 --env_name=antsoccer --alpha=3 @gpu=1" \
   --job "soc-a10 $Q1 --env_name=antsoccer --alpha=10 @gpu=1" --job "soc-a30 $Q1 --env_name=antsoccer --alpha=30 @gpu=1"
# Part 2: 3 IQL α values per task. All 6 in one session (32 it/s each, 8.7 hours)
Q2="--run_group=q2 --base_config=iql --seed=0"
$K s4 --device gpu --hours 12 --stage 6:1 --compile on \
   --job "iqlcube-a1 $Q2 --env_name=cube --alpha=1 @gpu=0" --job "iqlcube-a3 $Q2 --env_name=cube --alpha=3 @gpu=0" \
   --job "iqlcube-a10 $Q2 --env_name=cube --alpha=10 @gpu=0" \
   --job "iqlsoc-a1 $Q2 --env_name=antsoccer --alpha=1 @gpu=1" --job "iqlsoc-a3 $Q2 --env_name=antsoccer --alpha=3 @gpu=1" \
   --job "iqlsoc-a10 $Q2 --env_name=antsoccer --alpha=10 @gpu=1"
# Part 3: 4 FQL α values per task, one session per task (two sessions in parallel). 2 per GPU, about 39 it/s each, 7.2 hours
Q3="--run_group=q3 --base_config=fql --seed=0"
$K s6a --device gpu --hours 12 --stage 4:1 --compile on \
   --job "fqlcube-a30 $Q3 --env_name=cube --alpha=30 @gpu=0"   --job "fqlcube-a300 $Q3 --env_name=cube --alpha=300 @gpu=0" \
   --job "fqlcube-a100 $Q3 --env_name=cube --alpha=100 @gpu=1" --job "fqlcube-a1000 $Q3 --env_name=cube --alpha=1000 @gpu=1"
$K s6b --device gpu --hours 12 --stage 4:1 --compile on \
   --job "fqlsoc-a1 $Q3 --env_name=antsoccer --alpha=1 @gpu=0"  --job "fqlsoc-a10 $Q3 --env_name=antsoccer --alpha=10 @gpu=0" \
   --job "fqlsoc-a3 $Q3 --env_name=antsoccer --alpha=3 @gpu=1"  --job "fqlsoc-a30 $Q3 --env_name=antsoccer --alpha=30 @gpu=1"
# If a session hits the time limit: in the fetched exp, cut the train.csv rows after the checkpoint, upload it as a private Dataset, and resume with the same jobs
python3 tools/kaggle_hw5/launch.py upload-exp s2resume --from runs/<trimmed copy>
$K s2b --device gpu --hours 3 --stage 8:1 --compile on --resume <Kaggle user>/cs285-hw5-exp-s2resume  # the 8 jobs are the same as above
```

**Figures.** The plotting script reads the fetched `runs/hw5_2026_offline_rl/kaggle_hw5_*/exp/`. If the same run appears in several session folders (resumed runs), the last session in name order is used.

```bash
bash tools/run.sh hw5_2026_offline_rl scripts/plot_hw5.py
```

---

The original starter code and homework instructions are in the `hw5` folder of [berkeleydeeprlcourse/homework_spring2026](https://github.com/berkeleydeeprlcourse/homework_spring2026).
