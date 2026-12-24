# HW1 (Fall 2023): MuJoCo Imitation Learning (Behavioral Cloning, DAgger)

**English** | [한국어](README.ko.md)

I implemented the core `TODO`s (policy, rollout, minibatch, DAgger) myself; the experiment scripts, figures, and this document were made with Claude. The 2026 HW1 (Push-T, flow matching) is in `../hw1_2026_imitation_learning_flow_matching/`.

## Videos

For Hopper, BC (DAgger iteration 0, left) and DAgger (iteration 9, right) were run side by side from the same initial state. The other three environments show the DAgger iteration 9 policy.

<img src="figures/videos/hopper_bc_vs_dagger.gif" width="736">

*Hopper seed 4: BC falls at step 269 (return 916). DAgger runs the full 1000 steps (return 3718; first 6 s shown).*

| Ant | HalfCheetah | Walker2d |
|---|---|---|
| <img src="figures/videos/ant_dagger.gif" width="240"> | <img src="figures/videos/halfcheetah_dagger.gif" width="240"> | <img src="figures/videos/walker2d_dagger.gif" width="240"> |
| return 4820 (expert 4682) | return 4149 (expert 4035) | return 5464 (expert 5383) |

- The weights were retrained and saved with the same settings as §4 (seed 1, sample action, `--save_params`). For Hopper, the eval return goes from 1038 at iteration 0 to 3716 at iteration 9, the same trend as the §4 table. Ant, HalfCheetah, and Walker2d are extra runs not in §4; their iteration 9 eval returns are 3953, 4112, and 5389 (under 1 min each, laptop CPU).
- Actions were sampled from the policy distribution, as in evaluation, and the seed with the highest DAgger return among seeds 0–4 was used. Ranges over the five seeds: Hopper BC 864–1175 (261–394 steps) and DAgger 3711–3718, Ant 4498–4820, HalfCheetah 4030–4149, Walker2d 2994–5464 (only seed 1 falls, at step 590).
- To regenerate: train with `bash tools/run.sh hw1_2023_imitation_learning_bc_dagger cs285/scripts/run_hw1.py -epf cs285/policies/experts/<Env>.pkl -ed cs285/expert_data/expert_data_<Env>-v4.pkl -env <Env>-v4 -exp dagger_<Env>_video -n 10 --do_dagger --video_log_freq -1 --eval_batch_size 5000 --seed 1 --save_params`, then run `MUJOCO_GL=egl bash tools/run.sh hw1_2023_imitation_learning_bc_dagger scripts/make_videos.py <run folder>` (Hopper comparison video) or `... <run folder> --env <Env>-v4 --single`.

## Environments (gym 0.25.2, MuJoCo 3.4.0)

| Environment | obs / action dim | Termination | expert return (mean of 2 data rollouts) |
|---|---|---|---|
| Ant-v4 | 27 / 8 | torso height outside [0.2, 1.0] | 4682 |
| HalfCheetah-v4 | 17 / 6 | none (1000-step time limit only) | 4035 |
| Hopper-v4 | 11 / 3 | height < 0.7 or torso angle outside ±0.2 rad | 3718 |
| Walker2d-v4 | 17 / 6 | height outside [0.8, 2.0] or angle outside ±1 rad | 5383 |

All action ranges are [−1, 1], and episodes are at most 1000 steps. The expert data is 2 rollouts of 1000 steps per environment (2000 transitions).

## Implementation

- **Policy** (`cs285/policies/MLP_policy.py`): Gaussian policy $\pi_\theta(a|s)=\mathcal N(\mu_\theta(s),\sigma^2)$. The mean is an MLP (2 hidden layers × 64, Tanh), and $\sigma=\exp(\text{logstd})$ is a state-independent learned parameter. `forward` returns `Independent(Normal(μ, σ), 1)`; since the loss is the negative log-likelihood, $\mu$ and $\sigma$ are learned together. `get_action` samples from the distribution (default) or returns the mean (`use_mean`).
- **Rollout** (`cs285/infrastructure/utils.py`): action → `env.step` → termination check (done or max length).
- **Minibatch** (`cs285/scripts/run_hw1.py`): shuffles all buffer indices and takes the first `train_batch_size`, using the same indices for obs and action.
- **DAgger** (`cs285/scripts/run_hw1.py`): from iteration 1 on, collects `batch_size` (1000) env steps with the current policy (`utils.sample_trajectories`), feeds each rollout's obs to the expert policy (`LoadedGaussianPolicy`), replaces `action` with the expert labels, and adds the rollout to the buffer. The policy is not reinitialized each iteration; training continues for 1000 more steps.
- Changes from the original:
  - `ReplayBuffer.__len__`: the original `if self.obs:` asks for the truth value of a numpy array and raises an error, so it was changed to `is not None`.
  - `run_hw1.py`: added `--expert_data_size k` (use only k random expert transitions) and `--act_mean` (mean action). Prints the training loss averaged over 10 segments (`TrainLossCurve`) and the learned σ (`PolicyStd`).

## §3.1 Environments where BC works and where it fails

| Environment | expert | BC seed 1: rollout mean ± std (number of rollouts) | BC seeds 1·2·3: mean ± std across seeds | % of expert |
|---|---|---|---|---|
| **Ant** (works) | 4682 | 4671 ± 123 (5) | 4302 ± 603 (4671, 3606, 4630) | **92%** |
| HalfCheetah | 4035 | 3909 ± 31 (5) | 3920 ± 98 (3909, 3828, 4023) | 97% |
| **Hopper** (fails) | 3718 | 1038 ± 108 (16) | 998 ± 192 (1038, 790, 1167) | **27%** |
| Walker2d | 5383 | 2009 ± 1601 (11) | 1575 ± 393 (2009, 1243, 1473) | 29% |

*Table 1. Common settings: MLP with 2 hidden layers × 64 (Tanh), all 2000 expert transitions, 1000 gradient steps (batch 100, Adam lr 5e-3, about 50 epochs), `n_iter 1`. Evaluation: `eval_batch_size 5000`, `ep_len 1000` (episodes that end early give more rollouts), actions sampled from the distribution. 7~17 s per run on a laptop CPU.*

- The stricter the termination condition, the worse BC does. Hopper falls at around 300 steps on average. Walker2d mixes rollouts that fall right away (return 1, 25) with rollouts that walk for a long time, so its std is as large as its mean. HalfCheetah has no termination condition, so it keeps running after a mistake and recovers.
- This matches the tightrope example from lecture. Once the agent falls it cannot recover, and the states just before a fall are not in the expert data. Ant also had one of 15 rollouts flip over and end early in seed 2 (minimum return 1128).
- Hopper's failure is a result of the 1000-gradient-step setting, and part of it is undertraining. With 10× more steps it reaches 50% (Figure 2).

## §3.2 Hyperparameters: amount of expert data, number of gradient steps (Hopper)

![Amount of data](figures/bc_sweep_data_size_hopper.png)

*Figure 1. Amount of expert data: a random subset of k of the 2000 transitions (fixed by seed), 1000 gradient steps fixed, mean ± std over 3 seeds. Why this choice: to check whether BC fails only because of too little data. Because the subset is random, this measures only the effect of covering the trajectories more sparsely. Since the step count is fixed, smaller k repeats the same data more often (k = 125 is 800 epochs).*

| k | 125 | 250 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|
| return | 248 ± 60 | 633 ± 340 | 873 ± 573 | 844 ± 437 | 1064 ± 123 |

- Less data drops the return sharply (k = 125 gives 7%, falling at 188 steps on average); from 500 up it is flat within seed error. All are below 30%.
- More expert data reduces the error on states the expert visits, but failures happen in states the expert does not visit (just before a fall), and such states never enter the expert data.
- k = 125 has the lowest training loss (−5.70) but the worst return. This is overfitting: the 125 data points were memorized.

![Number of gradient steps](figures/bc_sweep_train_steps_hopper.png)

*Figure 2. Number of gradient steps (steps within 1 iteration, batch 100, all 2000 expert transitions), mean ± std over 3 seeds. Why this choice: at 1000 steps the training loss was still decreasing in the final segment (not converged), so this checks whether the policy is undertrained.*

| step | 100 | 300 | 1000 | 3000 | 10000 |
|---|---|---|---|---|---|
| return | 150 ± 63 | 380 ± 132 | 998 ± 192 | 1349 ± 326 | 1846 ± 464 |

- The return keeps rising up to 10000 steps (50%). Even with 2000 data points and a small network (about 5k parameters), 500 epochs is still undertrained, and the loss at 10000 steps is still decreasing (−6.25 → −6.36).
- Even so, the mean episode length is 683 (seed 1), so the policy still falls early.

## Extra: mean action vs sample action (Hopper)

With the same seed the learned weights are identical (`get_action` is not used in training); only the action at evaluation differs.

| step | sample action | mean action | difference | learned σ |
|---|---|---|---|---|
| 1000 | 998 (1038, 790, 1167) | 1193 (1429, 917, 1233) | +195 (+20%), + in all 3 seeds | about 0.08 |
| 10000 | 1846 (2339, 1781, 1418) | 1967 (2602, 1514, 1786) | +121 (+7%), − in seed 2 | about 0.03 |

- Adding noise with σ ≈ 0.08 at every step, on an action range of [−1, 1], is enough for a 20% difference at 1000 steps. This is compounding error: small errors accumulate.
- With longer training σ shrinks and so does the difference; at 10000 steps it cannot be told apart from seed error.
- Most of the improvement from 1000 → 10000 steps comes from a better mean (the policy itself). With noise-free mean actions it also goes 1193 → 1967.

## §4 DAgger

![DAgger](figures/dagger_curves.png)

*Figure 3. Eval return per DAgger iteration (mean ± std over 3 seeds). Iteration 0 is BC trained on expert data only; each later iteration collects 1000 env steps with the current policy, labels them with the expert, and adds them to the data. Network and training settings are as in Table 1 (1000 gradient steps per iteration, batch 100). Evaluation: `eval_batch_size 5000`, `ep_len 1000`. Blue = sample action for both collection and evaluation, orange = mean action (`--act_mean`), dashed = return of the expert data. 50~90 s per run.*

| iteration | 0 (BC) | 1 | 2 | 3 | 4 | 5 | 6 | 9 |
|---|---|---|---|---|---|---|---|---|
| Hopper, sample | 998 ± 192 | 1822 ± 910 | 3191 ± 383 | 3474 ± 344 | 3033 ± 854 | **3722 ± 10** | 3637 ± 124 | 3717 ± 4 |
| Hopper, mean | 1193 ± 259 | 991 ± 30 | 2359 ± 978 | 3275 ± 202 | 2526 ± 873 | 3250 ± 802 | **3716 ± 9** | 3718 ± 14 |
| Ant, sample | 4302 ± 603 | 4596 ± 89 | 4393 ± 329 | 4688 ± 99 | 4707 ± 65 | 4702 ± 29 | 4609 ± 97 | 4434 ± 418 |
| Ant, mean | 4678 ± 112 | 4702 ± 34 | 4702 ± 37 | 4653 ± 69 | 4470 ± 439 | 4762 ± 30 | 4711 ± 41 | 4664 ± 100 |

- **Hopper**: BC (27~32%) reaches expert level within a few DAgger iterations. With sample actions it reaches 3722 ± 10 at iteration 5 (about 7000 transitions); with mean actions it gets there at iteration 6, fluctuates, and settles at iteration 9. BC stayed flat with 4× more data (Figure 1) and was at 50% with 10× more gradient steps. The difference comes not from collecting more expert data but from getting labels on the states the policy actually visits.
- **Ant**: BC is already at 92% of expert (100% with mean action), so DAgger has little left to gain. The return fluctuates in the 4200~4800 range across iterations (a difference of a few rollouts).
- **Sample vs mean**: in BC evaluation mean action was better (+20% at 1000 steps), but in Hopper DAgger collecting with sample actions rose faster (iteration 1: 1822 vs 991, iteration 5: 3722 vs 3250). I attribute this to the noise: the policy visits states slightly off the path, those states get expert labels, and the recovery data grows. This is the same direction as DART (Laskey et al. 2017, arXiv 1703.09327), which adds noise to demonstrations on purpose. With only 3 seeds and large error bars in the middle iterations, this is left as an observation.
- The iteration 0 values equal the BC results with the same settings (Hopper sample 998 = Table 1, mean 1193 = mean action experiment).

## §1 Analysis: bounds on distribution shift

**Setup** (assignment PDF p.1). Discrete MDP, horizon $T$, deterministic expert $\pi^{\star}$. Let the learned policy's mistake probability be $m(s)=\pi_\theta(a\neq\pi^{\star}(s)\mid s)$ and the mistake rate at time $t$ be $\varepsilon_t=\mathbb E_{p_{\pi^{\star}}(s_t)}[m(s_t)]$. The assumption is then $\frac1T\sum_{t=1}^T\varepsilon_t\le\varepsilon$, i.e. $\sum_t\varepsilon_t\le T\varepsilon$.

This is weaker than the lecture's assumption. The lecture's first analysis assumed $m(s)\le\epsilon$ on every state in the training data, and the second assumed $\varepsilon_t\le\epsilon$ at every time step (2026 Lecture 2 slides p.27–28). The assignment assumes only the time average, so mistakes may concentrate at particular time steps. This average is the mistake rate over states drawn from expert transitions pooled across time steps, which is the same distribution the minibatch used here (random over the whole buffer) draws from.

### Problem 1: $\sum_{s_t}\lvert p_{\pi_\theta}(s_t)-p_{\pi^{\star}}(s_t)\rvert\le 2T\varepsilon$

1. **Walking side by side.** Run the learned policy and the expert together from the same initial state. Until its first mistake the learned policy takes the same actions as the expert, so it passes through the same states; the two split at the first mistake.
2. **Probability of the first mistake.** $E_k$ = "the learned policy makes its first mistake at time $k$". Up to just before the first mistake it is on the expert's path, so
   $$P(E_k)=\sum_{s_{1:k}}p_{\pi^{\star}}(s_{1:k})\Big[\prod_{j<k}(1-m(s_j))\Big]m(s_k)\le\sum_{s_{1:k}}p_{\pi^{\star}}(s_{1:k})\,m(s_k)=\varepsilon_k .$$
   If the event were defined as "makes a mistake at time $k$" (on the learned policy's path), its probability would be an average over $p_{\pi_\theta}(s_k)$ and could not be bounded by $\varepsilon_k$.
3. **Union bound.** $q_t$ = probability of "at least one mistake before $t$" $=\bigcup_{k<t}E_k$.
   $$q_t\le\sum_{k=1}^{t-1}P(E_k)\le\sum_{k=1}^{t-1}\varepsilon_k\le\sum_{k=1}^{T}\varepsilon_k\le T\varepsilon .$$
   (The $E_k$ are disjoint, so the first inequality is an equality.) It cannot be bounded by $\varepsilon t$ per time step. Example: with $T=100,\ \varepsilon=0.01$, a policy that always errs at time 1 and nowhere else ($\varepsilon_1=1$) has average $0.01$ but $q_2=1$.
4. **Cancelling the shared mass.** $A(s)=P(\text{no mistake before }t,\ s_t=s)$ covers the cases where the two are still together, so it appears identically in both distributions ($A\le p_{\pi^{\star}}$, $A\le p_{\pi_\theta}$, $\sum_sA=1-q_t$).
   $$p_{\pi_\theta}=A+B,\quad p_{\pi^{\star}}=A+C,\qquad B,C\ge0,\quad \textstyle\sum_sB=\sum_sC=q_t .$$
   $B$ is where the learned policy is after the split, and $C$ is where the expert is after the split (the expert did not make a mistake). Therefore
   $$\sum_s\lvert p_{\pi_\theta}(s_t)-p_{\pi^{\star}}(s_t)\rvert=\sum_s\lvert B-C\rvert\le\sum_sB+\sum_sC=2q_t\le 2T\varepsilon .$$

**Difference from the lecture's formula.** Writing $p_{\pi_\theta}=(1-q_t)\,p_{\pi^{\star}}+q_t\,p_{\text{mistake}}$ as on lecture slide p.28 assumes that the distribution over mistake-free paths is the expert distribution scaled down uniformly. The assumption breaks when the learned policy is more likely to err in some states. Example: start in $\{A,B\}$ with equal probability; under the expert action $A\to A',\ B\to B'$; the learned policy errs only at $A$, with probability 0.2, and goes to $X$. Then at $t=2$, $p_{\pi_\theta}=(0.4, 0.5, 0.1)$ and $(1-q)p_{\pi^{\star}}=(0.45, 0.45, 0)$, so $p_{\text{mistake}}(A')=-0.5$, which is not a distribution. With the shared mass $A=(0.4, 0.5, 0)$, $B=(0,0,0.1)$ and $C=(0.1,0,0)$, and $\sum\lvert B-C\rvert=0.2=2q_2$, so the bound is tight.

**Mistakes are defined on actions.** If $a\neq\pi^{\star}(s)$, it counts as a mistake even if it leads to the same state. In that case $B=C$, so the distribution difference is 0 while $\varepsilon>0$. $\varepsilon=0$ implies equal distributions, but the converse does not hold; the bound is pessimistic in that it treats every action that differs from the expert's as harmful.

### Problem 2: $J(\pi)=\sum_{t=1}^T\mathbb E_{p_\pi(s_t)}[r(s_t)]$, $\lvert r\rvert\le R_{\max}$

**(a) Reward only at the final state.** All terms with $t<T$ are 0, so
$$\lvert J(\pi^{\star})-J(\pi_\theta)\rvert=\Big\lvert\sum_s\big(p_{\pi^{\star}}(s_T)-p_{\pi_\theta}(s_T)\big)r(s)\Big\rvert\le R_{\max}\sum_s\lvert p_{\pi^{\star}}(s_T)-p_{\pi_\theta}(s_T)\rvert\le 2T\varepsilon R_{\max}=O(T\varepsilon).$$

**(b) Arbitrary reward.** Each time step gets the same bound as in (a), and there are $T$ such terms.
$$\lvert J(\pi^{\star})-J(\pi_\theta)\rvert\le\sum_{t=1}^T R_{\max}\sum_s\lvert p_{\pi^{\star}}(s_t)-p_{\pi_\theta}(s_t)\rvert\le T\cdot 2T\varepsilon R_{\max}=O(T^2\varepsilon).$$

The lecture used $2\epsilon t$ per time step to get $\sum_t 2\epsilon t\approx\epsilon T^2$; because of its weaker assumption, the assignment uses the whole budget $2T\varepsilon$ at every time step. Only the constant differs, by a factor of 2; the order is the same. This order cannot be improved. With states $G_1\to\cdots\to G_T$ (reward $+R$) and an absorbing state $X$ (reward $-R$), if the learned policy errs only at $G_1$, with probability $T\varepsilon$, and falls into $X$, the time-averaged mistake rate is $\varepsilon$ but $J(\pi^{\star})-J(\pi_\theta)=2T(T-1)\varepsilon R$, which is $(T-1)/T$ of the bound.

Numerical check (not a proof): `scripts/analysis_bound_check.py` checks the intermediate steps ($A\le p$, $q_t\le\sum_{k<t}\varepsilon_k$, $\sum\lvert\cdot\rvert\le2q_t$) and the bounds of Problem 1 and 2(b) on 2000 random discrete MDPs (6 states, 3 actions, $T=8$), and computes the tight example above ($T=50,\ \varepsilon=0.01$: gap 49, bound 50).

## Reproduction

Run commands from the repository root. The shared virtual environment and the run wrapper are in `tools/` (`tools/run.sh`: memory cap 1200M, 4 threads). The original conda and `pip install -e .` setup is not used. Original assignment code and instructions: [berkeleydeeprlcourse/homework_fall2023](https://github.com/berkeleydeeprlcourse/homework_fall2023) (`hw1/`).

```bash
# Single run (example from the assignment PDF)
bash tools/run.sh hw1_2023_imitation_learning_bc_dagger cs285/scripts/run_hw1.py \
  --expert_policy_file cs285/policies/experts/Ant.pkl --expert_data cs285/expert_data/expert_data_Ant-v4.pkl \
  --env_name Ant-v4 --exp_name bc_ant --n_iter 1 --video_log_freq -1 --eval_batch_size 5000

# Table 1, Figures 1–3, mean action experiment (run logs in results/logs/)
S=homework/hw1_2023_imitation_learning_bc_dagger/scripts
bash $S/bc_experiments.sh table
bash $S/bc_experiments.sh sweep Hopper expert_data_size 125 250 500 1000 2000
bash $S/bc_experiments.sh sweep Hopper num_agent_train_steps_per_iter 100 300 1000 3000 10000
bash $S/bc_experiments.sh actmean Hopper 1000 10000
bash $S/bc_experiments.sh dagger Hopper
bash $S/bc_experiments.sh dagger Ant
bash tools/run.sh hw1_2023_imitation_learning_bc_dagger scripts/bc_report.py table
bash tools/run.sh hw1_2023_imitation_learning_bc_dagger scripts/bc_report.py sweep Hopper expert_data_size \
  --xlabel "expert transitions used (random subset of 2000; 1000 gradient steps)" --out figures/bc_sweep_data_size_hopper.png
bash tools/run.sh hw1_2023_imitation_learning_bc_dagger scripts/bc_report.py sweep Hopper num_agent_train_steps_per_iter \
  --xlabel "gradient steps (batch 100; all 2000 expert transitions)" --out figures/bc_sweep_train_steps_hopper.png
bash tools/run.sh hw1_2023_imitation_learning_bc_dagger scripts/bc_report.py dagger Ant Hopper --out figures/dagger_curves.png

# §1 Analysis numerical check (numpy only, a few seconds)
.venv/bin/python homework/hw1_2023_imitation_learning_bc_dagger/scripts/analysis_bound_check.py
```
