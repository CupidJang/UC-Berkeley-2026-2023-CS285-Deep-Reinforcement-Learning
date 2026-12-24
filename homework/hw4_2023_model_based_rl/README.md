# HW4 (Fall 2023): Model-Based RL

**English** | [한국어](README.ko.md)

An MBRL assignment: plan with a learned dynamics model. Built an ensemble model that predicts normalized state changes, and solved obstacles, reacher, and cheetah with random shooting and CEM as MPC. I implemented the core `TODO`s myself (`cs285/agents/model_based_agent.py`, `cs285/scripts/run_hw4.py`); the experiment scripts, figures, and this document were made with Claude.

- Problems 1 and 2 ran on a laptop CPU (shared `.venv`, `tools/run.sh`), Problems 3–6 on a Kaggle T4. The Kaggle launcher is in `tools/kaggle_hw4/`, and run outputs are in `runs/hw4_2023_model_based_rl/`.
- Eval return is the mean over evaluation trajectories (20 for P2 and P3 obstacles, 10 otherwise). The bands in the figures are ±1 standard deviation across trajectories.

## Videos

| cheetah: MBPO (rollout length 10) | obstacles: MPC (random shooting) | reacher: MPC (random shooting) |
|---|---|---|
| <img src="figures/videos/cheetah_mbpo.gif" width="300"> | <img src="figures/videos/obstacles_mpc.gif" width="240"> | <img src="figures/videos/reacher_mpc.gif" width="300"> |
| SAC policy, 500 steps (the full 5 s). Return 964.5 | Blue dot: agent; green circle: goal; gray: obstacles. Three paths (46, 34, 33 steps) | Blue sphere: fingertip; green sphere: goal. 200 steps (the full 4 s). Return −250.4 |

- cheetah (P6, rollout length 10): Kaggle T4. Eval returns for iterations 0–9 were −202, 66, 424, 754, 588, 751, 775, 832, 885, 940 (GPU computation is not deterministic, so this differs from the run in the table below, whose final value is 864). Actions were sampled from the policy distribution as in evaluation, and the episode with the highest return among seeds 0–4 was chosen (range over the 5: 929–965). The sky and the floor near the camera were cropped.
- obstacles (P3): laptop CPU, 17 min. Over iterations 0–11, the best eval return was −23.1 and the final −41.7 (original run: best −23.1, final −52.0). All of seeds 1–10, which have random start positions, reached the goal. The video joins the three longest paths among them that go around the obstacles in 50 steps or fewer.
- reacher (P3): Kaggle T4, 41 min. Over iterations 0–14, eval return was −376.2 at iteration 0 and between −259 and −277 afterwards; mean over the second half −267.6, final −264.9 (original run: second half −265.8, final −268.8). The episode with the highest return among seeds 0–4 was chosen (seed 4; range over the 5: −271.1 to −250.4). The arm reaches the goal within 50 steps and stays there.
- To regenerate: training with each config (`-cfg experiments/mpc/halfcheetah_mbpo_rollout10.yaml --sac_config_file experiments/sac/halfcheetah_clipq_rollout10.yaml`, `-cfg experiments/mpc/obstacles_multi_iter.yaml`, `-cfg experiments/mpc/reacher_multi_iter.yaml`) makes `run_hw4.py` save `actor_agent.pt` at every evaluation. Then run `MUJOCO_GL=egl bash tools/run.sh hw4_2023_model_based_rl scripts/make_videos.py <folder containing actor_agent.pt> [--env obstacles|reacher]`

## Problem 1: Dynamics model training

`halfcheetah_0_iter.yaml` (20040 random transitions, 3 models, 500 steps). The PDF criterion is "the loss should go below 0.2 by iteration 500".

| Config | Below 0.2 at | Loss at 500 steps | Parameters |
|---|---|---|---|
| Default: 1 layer · 32 | ~175 steps | ~0.07 | 1,589 |
| 3 layers · 32 | ~170 steps | ~0.08 | 3,701 |
| 1 layer · 128 | ~55 steps | ~0.055 | 6,293 |

![P1 default](figures/p1_loss_default_l1_h32.png)
![P1 3 layers](figures/p1_loss_l3_h32.png)
![P1 width 128](figures/p1_loss_l1_h128.png)

Width 128 brought the loss down much faster, while 3 layers made no difference from the default despite 2.3× the parameters. Size alone does not explain this, so I suspect the deeper network optimized more slowly in the short 500-step training. Only training loss was compared, so differences in planning performance are unknown.

## Problem 2: Single-iteration MPC (obstacles)

`obstacles_1_iter.yaml`, random shooting. `eval_return` = −41.7 (criterion > −70). Trajectory length: mean 38.4 (17–101). Return: min −138.5, max −12.6.

## Problem 3: Multi-iteration MBRL

![P3 returns](figures/p3_returns.png)

| Environment | Final iteration | Best | Mean over second half | PDF expected |
|---|---|---|---|---|
| obstacles | −52.0 | −23.1 | −37.6 | −25 to −20 |
| reacher | −268.8 | −259.3 | −265.8 | −300 to −250 |
| cheetah (horizon 15) | 394.4 | 420.8 | 386.5 | 250–350 |

reacher and cheetah are within or above the expected range. cheetah rises steadily as on-policy data accumulates each iteration. obstacles swings between −23 and −54 across iterations, and its mean is below the expected range. The standard deviation across evaluation trajectories reaches 53 and some trajectories used all 101 steps, so a few trajectories that did not reach the goal (about −187 each) appear to pull the mean down. The config's 20 model-training steps per iteration may also be a cause. Neither was checked.

## Problem 4: Hyperparameter ablation (reacher)

Changed one value at a time from `reacher_ablation.yaml` (`experiments/mpc/reacher_ablation_{ens1,ens5,seq100,seq3000,h5,h20}.yaml`). The table shows the mean eval return over the second half of 15 iterations.

![P4 ablation](figures/p4_ablation.png)

| Changed value | Smaller | Default | Larger | Time (min) |
|---|---|---|---|---|
| ensemble size 1 · 3 · 5 | −275.2 | −269.4 | −267.4 | 11 · 30 · 41 |
| number of action sequences 100 · 1000 · 3000 | −306.2 | −269.4 | −261.1 | 16 · 30 · 36 |
| horizon 5 · 10 · 20 | −249.0 | −269.4 | −304.2 | 13 · 30 · 47 |

- horizon: shorter was better. With a long horizon, model prediction error accumulates over the rollout and makes the evaluation of action sequences inaccurate, and random shooting has to search 7 dimensions × 20 = 140 dimensions with 1000 samples, so it rarely hits a good sequence. The reacher reward is the fingertip-to-goal distance at every step, so a short look-ahead is enough to find a good direction.
- ensemble: larger was slightly better, but the difference is at the level of evaluation noise. The reacher models train to a loss of about 0.009 and their predictions are nearly identical, so averaging over several models differs little from evaluating with one. Compute time grew in proportion to the size.
- number of action sequences: more sequences raise the chance of hitting a good one, so results improve, but the difference is small above 1000. With 100, the 7 × 10 = 70-dimensional space is covered too sparsely.

## Problem 5: CEM vs random shooting (cheetah)

`halfcheetah_cem.yaml` (4 CEM iterations) and `halfcheetah_cem_iters2.yaml` (2 CEM iterations). Random shooting is the cheetah run from Problem 3 (only the action selection method and the number of iterations differ).

![P5 CEM vs random](figures/p5_cem_vs_random.png)

| Method | Iteration 0 | 1 | 2 | 3 | 4 | Time |
|---|---|---|---|---|---|---|
| random shooting | 138 | 233 | 297 | 365 | 346 | — |
| CEM, 2 iterations | 187 | 425 | 505 | 499 | 577 | 57 min |
| CEM, 4 iterations | 324 | 662 | 707 | 837 | **902** | 111 min |

CEM with 4 iterations exceeded the PDF expectation ("around 800 or higher"). Each CEM iteration narrows the sampling distribution toward good regions and the elites gather in one place, so the final elite mean is a reliable plan. With 2 iterations the distribution is still wide, and the mean is taken over scattered elites. On a toy objective with a known optimum (−‖A − A*‖²), the first-action error was 0.174 with 2 iterations and 0.042 with 4. The total number of evaluated sequences (2000 vs 4000) and the run time are also doubled.

## Problem 6: MBPO (cheetah)

`halfcheetah_mbpo.yaml` + `--sac_config_file experiments/sac/halfcheetah_clipq.yaml` (min over 2 critics, temperature 0.05). The configs that change only the rollout length are `experiments/{mpc,sac}/..._rollout1.yaml` and `..._rollout10.yaml`. SAC is the one I implemented myself in 2026 HW3, used unchanged (see Implementation notes).

![P6 MBPO](figures/p6_mbpo.png)

| rollout length | Eval return, iterations 0–9 | First ≥ 700 | Mean over second half | Time |
|---|---|---|---|---|
| 0 (SAC only) | −797, −146, −19, 1, −142, 76, 350, 372, 284, 645 | — | 345.4 | 22 min |
| 1 (Dyna-style) | 54, −4, 46, 162, 279, 581, 663, 740, 689, 623 | iteration 7 | 659.0 | 25 min |
| 10 (MBPO) | 136, 132, 195, 466, 728, 681, 738, 762, 832, **864** | iteration 4 | 775.4 | 39 min |

Rollout length 10 exceeded the PDF expectation ("around 700 or higher").

All three runs use the same 5000 real transitions and 5000 SAC updates per iteration; the only difference is L, the number of model-generated transitions added per update. From the same real data, SAC trains on (1 + L) times as much data, and since model rollouts use actions from the current policy, they also contain the outcomes of actions the current policy would choose. I attribute length 10 learning fastest to this data amplification.

Length 10 did better despite accumulating model error because 10 steps is short enough that the error does not grow large. Rollouts start from real states, so error accumulates for at most 10 steps, much shorter than the 500-step episode and the effective horizon for discount 0.99 (about 1/(1 − γ) = 100 steps). The critic target r + γQ(s′, a′) carries the value beyond the end of the rollout. However, in HW4 increasing L changes both the rollout length and the amount of model data (real-data fraction 1/(1 + L): 100%, 50%, about 9%), so this comparison alone cannot isolate the effect of length itself. The MBPO paper separates the two: on HalfCheetah it generates 400 rollouts of length 1 per environment step (paper appendix, Table 1).

The code never clears model data. The 10 iterations add 550k transitions, fewer than the buffer capacity of 1M, so nothing is evicted; even at iteration 9, about 45% of the SAC buffer is data generated by the old models of iterations 0–4. The SAC critic can use data from any policy as long as (s, a, r, s′) is correct, so the problem with old data is mainly the prediction error of the old models. I judged the error from rollout length to be larger than this, but with a single seed and no buffer-clearing experiment, this was not verified.

Length 0 swings widely across iterations and rises to 645 at the end, so at iteration 9 alone it looks similar to length 1 (623), but the mean over the second half is 345 vs 659 in favor of length 1.

## Analysis 2.1: Alternative Simulation Lemma

**Setup** [HW4-2023 p.2]. Tabular discounted MDP $M$, rewards $\in[0,1]$, $\gamma\in(0,1)$. For each $(s,a)$, call the simulator $N$ times and build $\widehat P(s'\mid s,a)=\text{count}(s,a,s')/N$. $\widehat M$ is the MDP obtained from $M$ by replacing only the dynamics with $\widehat P$, and $\widehat Q^\pi,\widehat V^\pi$ are values in $\widehat M$. Vector notation follows the lecture [2023 lec-17 p.8]: $P$ is $\lvert S\rvert\lvert A\rvert\times\lvert S\rvert$, $\Pi$ is $\lvert S\rvert\times\lvert S\rvert\lvert A\rvert$ (entries $\pi(a\mid s)$), $P^\pi=P\Pi$, $V^\pi=\Pi Q^\pi$.

**To show**

$$
Q^\pi-\widehat Q^\pi=\gamma\,(I-\gamma P^\pi)^{-1}(P-\widehat P)\,\widehat V^\pi
$$

**Proof**

$$
\begin{aligned}
Q^\pi-\widehat Q^\pi
&=(I-\gamma P^\pi)^{-1}r-\widehat Q^\pi &&\text{(1) solve the true-MDP Bellman equation } Q^\pi=r+\gamma P^\pi Q^\pi\text{ for } Q^\pi\\
&=(I-\gamma P^\pi)^{-1}r-(I-\gamma P^\pi)^{-1}(I-\gamma P^\pi)\widehat Q^\pi &&\text{(2) insert an identity matrix before } \widehat Q^\pi\\
&=(I-\gamma P^\pi)^{-1}(I-\gamma\widehat P^\pi)\widehat Q^\pi-(I-\gamma P^\pi)^{-1}(I-\gamma P^\pi)\widehat Q^\pi &&\text{(3) model-MDP Bellman equation } r=(I-\gamma\widehat P^\pi)\widehat Q^\pi\\
&=(I-\gamma P^\pi)^{-1}\big[(I-\gamma\widehat P^\pi)-(I-\gamma P^\pi)\big]\widehat Q^\pi &&\text{(4) factor out the common terms}\\
&=\gamma\,(I-\gamma P^\pi)^{-1}(P^\pi-\widehat P^\pi)\widehat Q^\pi &&\text{(5) } I\text{ cancels and } +\gamma(P^\pi-\widehat P^\pi)\text{ remains}\\
&=\gamma\,(I-\gamma P^\pi)^{-1}(P-\widehat P)\,\Pi\,\widehat Q^\pi &&\text{(6) } P^\pi=P\Pi,\ \widehat P^\pi=\widehat P\Pi\\
&=\gamma\,(I-\gamma P^\pi)^{-1}(P-\widehat P)\,\widehat V^\pi &&\text{(7) } \widehat V^\pi=\Pi\widehat Q^\pi
\end{aligned}
$$

- Why the inverse exists ((1), (2)): each row of $P^\pi$ is a probability distribution and sums to 1, so $\Vert P^\pi v\Vert_\infty\le\Vert v\Vert_\infty$ and $\Vert(\gamma P^\pi)^t\Vert_\infty\le\gamma^t$. For $\gamma<1$, $\sum_{t\ge0}(\gamma P^\pi)^t$ converges, and $(I-\gamma P^\pi)\sum_{t\ge0}(\gamma P^\pi)^t=I$, so this sum is the inverse. Entries in $[0,1]$ alone are not enough. A $3\times3$ matrix with all entries 0.9 has eigenvalue 2.7, so the series diverges. What is needed is that the rows sum to 1 and therefore do not enlarge vectors; the same holds for $\widehat P^\pi$.
- Why the same $\Pi$ and $r$ are used ((3), (6), (7)): $\widehat M$ is $M$ with only the dynamics changed [HW4-2023 p.2]. Both Q's are values of the same policy $\pi$, so $\Pi$ is the same, and the reward $r$ is also the same, so it can be substituted in (3).
- Comparison with the lecture version [2023 lec-17 p.9]: the lecture's $\gamma(I-\gamma\widehat P^\pi)^{-1}(P-\widehat P)V^\pi$ writes $\widehat Q^\pi$ with the model-MDP equation in (1) and uses the true-MDP Bellman equation in (3). The homework version swaps the roles of the two MDPs: the evaluation operator belongs to the true MDP, and the value multiplying the probability difference belongs to the model MDP.
- Numerical check: `scripts/check_simulation_lemma.py` computes both sides directly on random MDPs with count-based models. In three settings ($\lvert S\rvert,\lvert A\rvert,\gamma,N$ = (4, 3, 0.9, 5), (10, 4, 0.99, 20), (3, 2, 0.5, 2)), the maximum difference between the two sides was at most $3\times10^{-13}$; flipping $(P-\widehat P)$ to $(\widehat P-P)$ widens the difference to 0.6–3.0.

## Analysis 2.2: Which statements are true

**Answer: 1 and 3 are true; 2 and 4 are false.**

Following PDF Hint 1, a statement counts as true only if the cited inequality is applied correctly and its assumptions hold before it is applied [HW4-2023 p.3]. Hoeffding assumes i.i.d. samples with a fixed range [2023 lec-17 p.6]. For each next state $s'_i$ observed from $(s,a)$, let $X_i=\mathbb{I}_{s'_i}\cdot V=V(s'_i)$; then $\mathbb E[X_i]=P(\cdot\mid s,a)\cdot V$ and $\frac1N\sum_iX_i=\widehat P(\cdot\mid s,a)\cdot V$. The $s'_i$ are independent, but if $V$ is a vector computed from those same samples, the $X_i$ cannot be called independent.

**The four vectors** (hat denotes values of the model MDP $\widehat M$ built from the observed transitions [HW4-2023 p.2]; star only means optimal and has nothing to do with the data)

| Vector | Which MDP | Relation to the observed transitions |
|---|---|---|
| $V^\pi$ | true $M$ | independent |
| $V^\star$ | true $M$ | independent |
| $\widehat V^\pi$ | model $\widehat M$ | dependent |
| $\widehat V^\star$ | model $\widehat M$ | dependent |

**Statement by statement**
1. **True.**
   - The first inequality ($\lvert(P-\widehat P)(\cdot\mid s,a)\cdot V\rvert\le\Vert P(\cdot\mid s,a)-\widehat P(\cdot\mid s,a)\Vert_1\Vert V\Vert_\infty$, Hölder) is deterministic, with no probability involved, so it also holds for the data-dependent $\widehat V^\pi$. Since rewards are in $[0,1]$, $\Vert\widehat V^\pi\Vert_\infty\le1/(1-\gamma)$ also always holds.
   - The left side of the second inequality, $\max_{s,a}\Vert P-\widehat P\Vert_1$, contains no $V$, so the independence problem does not arise.
   - Constant: applying a union bound ($\delta/(\lvert S\rvert\lvert A\rvert)$) to the concentration of discrete distributions [2023 lec-17 p.7] gives $\sqrt{\lvert S\rvert/N}+\sqrt{\lvert S\rvert\log(\lvert S\rvert\lvert A\rvert/\delta)/N}$, and if $\log(\lvert S\rvert\lvert A\rvert/\delta)\ge1$ the two terms combine into $2\sqrt{\cdots}=\sqrt{4\lvert S\rvert\log(\lvert S\rvert\lvert A\rvert/\delta)/N}$.
   - The same bound also follows from "Hoeffding and union bound", which the statement cites. $\Vert x\Vert_1=\max_{u\in\{\pm1\}^{\lvert S\rvert}}u\cdot x$, and the sign vectors $u$ do not depend on the data. Applying Hoeffding with range 2 for each $u$ and a union bound over $2^{\lvert S\rvert}\lvert S\rvert\lvert A\rvert$ events gives $\sqrt{2(\lvert S\rvert\log2+\log(\lvert S\rvert\lvert A\rvert/\delta))/N}$, which is also at most the value above when $\lvert S\rvert\lvert A\rvert/\delta\ge2$. The $\lvert S\rvert$ comes from the union bound over the $2^{\lvert S\rvert}$ sign vectors.
   - This bound does not depend on $\pi$, so it holds for all $\pi$ simultaneously.
2. **False.** $\widehat V^\pi$ is a value of $\widehat M$, which is built from the observed transitions, so Hoeffding's assumption that the $X_i=\widehat V^\pi(s'_i)$ are independent does not hold. This quantity has to be bounded through the 1-norm route as in statement 1, which adds a $\sqrt{\lvert S\rvert}$.
3. **True.** $V^\star$ is the optimal value of the true MDP, a fixed vector independent of the data. So the $X_i$ are independent and $0\le X_i\le\Vert V^\star\Vert_\infty\le1/(1-\gamma)$. In the form of PDF Hint 3, for each $(s,a)$ the bound $\sqrt{2\Vert V^\star\Vert_\infty^2\log(2\lvert S\rvert\lvert A\rvert/\delta)/N}$ holds with probability at least $1-\delta/(\lvert S\rvert\lvert A\rvert)$. The 2 inside the log comes from using both tails, and a union bound over $\lvert S\rvert\lvert A\rvert$ events gives the infinity-norm bound. Taking the range width as $\Vert V\Vert_\infty$ tightens this to $\Vert V\Vert_\infty\sqrt{\log(2\lvert S\rvert\lvert A\rvert/\delta)/(2N)}$; the constant in Hint 3 is a 2× looser upper bound corresponding to width $2\Vert V\Vert_\infty$, so it is still correct.
4. **False.** $\widehat V^\star$ is the optimal value of $\widehat M$ and depends on the data. For the same reason as statement 2, Hoeffding cannot be applied directly, and the 1-norm route gives a bound of the form $\sqrt{4\lvert S\rvert\log(\lvert S\rvert\lvert A\rvert/\delta)/N}$.

For a fixed vector, Hoeffding gives a bound without $\sqrt{\lvert S\rvert}$, but the $\widehat V^\pi$ in the Alternative lemma depends on the data, so the 1-norm route is needed. Chaining the equation from 2.1, the second lemma [2023 lec-17 p.10], and statement 1 gives $\Vert Q^\pi-\widehat Q^\pi\Vert_\infty\le\frac{\gamma}{1-\gamma}\Vert(P-\widehat P)\widehat V^\pi\Vert_\infty\le\frac{\gamma}{(1-\gamma)^2}\sqrt{4\lvert S\rvert\log(\lvert S\rvert\lvert A\rvert/\delta)/N}$, the same order as the lecture version ($1/\sqrt N$ in the number of samples, quadratic in the horizon) [2023 lec-17 p.11–12].

## Implementation notes

- Model: predicts the normalized state change instead of the next state. Input and output statistics are recomputed from the whole replay buffer every iteration, and training and prediction use the same `register_buffer` values. Some dimensions have a standard deviation of exactly 0 (obstacles `obs[2:4]` goal, reacher `obs[17:20]` goal, cheetah `obs[19]` torso y), so a constant 1e-8 is added to the denominator. On random transitions not used in training, the normalized MSE is 0.077 (training loss 0.074).
- Action sequence evaluation: each model in the ensemble is rolled out separately on the states of its own rollout, and the reward sums are averaged over the ensemble. Rewards are computed from the predicted next observation (same as the environment's `step`). The PDF says "discounted", but following the given code, rewards are summed without discount.
- CEM
  - The first iteration evaluates the uniform samples as they are. The elites are the top 5 by reward (the code maximizes reward; the PDF equation minimizes cost).
  - Mean and standard deviation are kept separately for each time step and action dimension (diagonal Gaussian, `(H, ac_dim)`).
  - `cem_alpha` is not defined in the PDF or the code, so I interpreted it as the weight on the new elite statistics: μ ← α·μ̂ + (1 − α)·μ. With the configured value 1, the statistics are replaced by the new elite statistics. The initial values are the mean and standard deviation of all uniform samples (no effect when α = 1).
  - Samples are clipped to the action range at every iteration before evaluation. This avoids evaluating out-of-range actions the model has never seen.
  - Returns the first action of the final elite mean sequence.
- MBPO rollout: the next observation is the mean of the ensemble predictions, as the code comment says. The lecture says to treat ensemble predictions as a probabilistic mixture (the MPC side does this), but I followed the comment so the results are comparable with the homework criteria.
- SAC: `cs285/agents/soft_actor_critic.py` subclasses a byte-identical copy (`cs285/agents/hw3_2026_sac/sac_agent.py`) of the SAC I implemented myself in 2026 HW3. The adapter accepts two arguments from the 2023 configs (`actor_gradient_type` allows only reparametrize, `num_actor_samples` only 1), converts numpy batches to tensors, and makes SAC use the same `pytorch_util` (same device) as HW4.
- Package versions: ran with the shared `.venv` (Python 3.10, torch 2.9.1, gym 0.25.2, mujoco 3.4.0, numpy 1.26.4), which differs from the pinned versions in the homework `requirements.txt` (mujoco 2.2.0, torch 1.13.1). Kaggle also installs the same versions from `uv.lock`.

## Reproduction

Local (from the repository root):

```bash
bash tools/run.sh hw4_2023_model_based_rl cs285/scripts/run_hw4.py -cfg experiments/mpc/halfcheetah_0_iter.yaml       # P1 (same for the _l3, _h128 configs)
bash tools/run.sh hw4_2023_model_based_rl cs285/scripts/run_hw4.py -cfg experiments/mpc/obstacles_1_iter.yaml          # P2
bash tools/run.sh hw4_2023_model_based_rl scripts/plot_hw4.py                                                          # figures
```

Kaggle (GPU, private kernel):

```bash
python3 tools/kaggle_hw4/launch.py push p3 --device gpu --hours 5 --stage 3:1 \
  --job "chee experiments/mpc/halfcheetah_multi_iter.yaml" --job "rea experiments/mpc/reacher_multi_iter.yaml" \
  --job "obs experiments/mpc/obstacles_multi_iter.yaml"
python3 tools/kaggle_hw4/launch.py fetch p3 -o runs/hw4_2023_model_based_rl/kaggle_hw4_p3_20261130
```

Per-job commands and configs for P4–P6 are in `summary.json` and `jobs/<job>/` inside `kaggle_hw4_p4_20261130/`, `kaggle_hw4_p5_20261130/`, `kaggle_hw4_p6_20261201/` under `runs/hw4_2023_model_based_rl/`. The cheetah and reacher reruns for the videos are `kaggle_hw4_p6video_20261216/` and `kaggle_hw4_p3reacher_20261219/` in the same place.

The original assignment (starter code) is the `hw4` folder of [berkeleydeeprlcourse/homework_fall2023](https://github.com/berkeleydeeprlcourse/homework_fall2023).
