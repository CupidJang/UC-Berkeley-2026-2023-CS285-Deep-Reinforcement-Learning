# HW5 (Fall 2023): Exploration and Offline RL

**English** | [한국어](README.ko.md)

In the PointMass grid world (easy, medium, hard; 5 discrete actions; action noise std 0.5), data is collected by reward-free exploration (RND), offline RL (DQN, CQL, AWAC, IQL) is trained on that data, and the result is then fine-tuned online. I implemented the core `TODO`s myself (`cs285/agents/random_agent.py`, `dqn_agent.py`, `rnd_agent.py`, `cql_agent.py`, etc.); the experiment scripts, figures, and this document were made with Claude.

Compute
- Exploration and easy/medium offline: laptop CPU (`tools/run.sh`: memory cap 1200MB, 4 threads). An exploration run took about 2 min for 10K steps; an offline run took 6–8 min for 100K steps.
- Hard (200K steps) and fine-tuning: several runs at once in Kaggle CPU sessions (launcher `tools/kaggle_hw5_2023/`, results `runs/hw5_2023_exploration_offline_rl/kaggle_hw5_2023_{s7,s8a,s8b}/`).
- Scalar logs of all runs are in `runs/hw5_2023_exploration_offline_rl/local/<run>/scalars.csv.gz` (values extracted from the tensorboard logs).
- All runs use a single seed.

## §1 Analysis: preventing distribution shift with a reward bonus

With π_β the behavior policy that collected the offline data, the problem imposes the constraint D(π, π_β) ≤ ε through a reward bonus r̄ = r + λ·b(s, a) [HW5-2023 p.1–2]. All three questions were solved the same way.

1. Write the divergence as an expectation under π (s ~ p_π, a ~ π).
2. Choose b as the expression inside that expectation, so that the expected bonus is the negative divergence: $\mathbb{E}_{s\sim p_\pi}\mathbb{E}_{a\sim\pi}[b(s,a)]=-D(\pi,\pi_\beta)$ (a positive constant factor is absorbed into λ).
3. Then $\mathbb{E}_{s,a\sim p_\pi}[r+\lambda b]=\tfrac1H J(\pi)-\lambda D(\pi,\pi_\beta)$, and by Assumption 1 the bonus updates (3)(4) solve the constrained problem (2).

### Question 1: KL

$$
b(s,a)=\log\pi_\beta(a\mid s)-\log\pi(a\mid s)
$$

- Check: $\mathbb{E}_{a\sim\pi}[b]=\mathbb{E}_{a\sim\pi}[\log\pi_\beta-\log\pi]=-D_{KL}[\pi(\cdot\mid s)\,\|\,\pi_\beta(\cdot\mid s)]$.
- Interpretation: $-\log\pi$ is the SAC entropy bonus the PDF gives as an example, and $\log\pi_\beta$ rewards actions that are common in the data, pulling π toward the data. If π_β is uniform, $\log\pi_\beta$ is a constant, so only the entropy term remains and it ties π to random behavior (the lecture's "too pessimistic" [2023 lec-16 p.4]).

### Question 2: general f-divergence

$$
b(s,a)=-\frac{\pi_\beta(a\mid s)}{\pi(a\mid s)}\,f\!\left(\frac{\pi(a\mid s)}{\pi_\beta(a\mid s)}\right)
$$

- Check: the inner expectation of the divergence is under π_β, but the bonus is received on actions chosen by π, so the importance weight π_β/π is needed. $\mathbb{E}_{a\sim\pi}[b]=-\sum_a\pi_\beta f(\pi/\pi_\beta)=-D_f[\pi\,\|\,\pi_\beta]$.
- Plugging in $f(x)=x\log x$ gives $-\log(\pi/\pi_\beta)$, the same as Question 1.
- The weight π_β/π is large for actions that are common in the data but that π chooses less often.
- For an action almost absent from the data (π_β(a) → 0, π(a) = 0.5), the bonus goes to −∞ under KL and stops at −½ under TVD. TVD bounds the penalty on out-of-data actions.

| π_β(a₂) | KL bonus b(a₂) | TVD bonus b(a₂) |
|---|---|---|
| 0.1 | −1.61 | −0.40 |
| 0.01 | −3.91 | −0.49 |
| 0.0001 | −8.52 | −0.50 |

### Question 3: KL of state trajectories

Use the state transition with the action marginalized out, $p_\pi(s'\mid s)=\sum_a\pi(a\mid s)\,p(s'\mid s,a)$. The two trajectory distributions share the initial state distribution, which cancels in the log ratio, leaving a sum over H−1 transitions.

$$
\log\frac{p_\pi(\tau)}{p_{\pi_\beta}(\tau)}=\sum_{t=1}^{H-1}\Big[\log p_\pi(s_{t+1}\mid s_t)-\log p_{\pi_\beta}(s_{t+1}\mid s_t)\Big]
$$

So per transition $b(s,a,s')=\log p_{\pi_\beta}(s'\mid s)-\log p_\pi(s'\mid s)$. The reward r(s, a) is fixed before s′ is observed, so the bonus is averaged over s′ to make it a function of (s, a) (it is a conditional expectation, so the total expected bonus is unchanged).

$$
b(s,a)=\mathbb{E}_{s'\sim p(\cdot\mid s,a)}\Big[\log p_{\pi_\beta}(s'\mid s)-\log p_\pi(s'\mid s)\Big]
$$

- Check: $\mathbb{E}_{a\sim\pi}[b(s,a)]=-D_{KL}[p_\pi(\cdot\mid s)\,\|\,p_{\pi_\beta}(\cdot\mid s)]$, and summing along the trajectory gives $-D_{KL}[p_\pi(\tau)\,\|\,p_{\pi_\beta}(\tau)]$. The bonus at the last time step is set to 0, and constants such as 1/H are absorbed into λ.
- Difference from Question 1: if a different action leads to the same next-state distribution, this bonus is 0 (in Question 1 it is not 0). It is less conservative by that much.

### Computing it with this assignment's data
- The probabilities of π_β are not in the dataset (the buffer stores only observations, actions, rewards, next observations, and terminals). Also, the data is a mixture collected over 10K steps by the changing ε-greedy (ε = 0.3) policy of a DQN being trained on the RND bonus, so π_β has to be estimated with BC. With ε = 0.3, the true mixture gives every action at least 0.06.
- The dynamics are in the environment code. An action is a unit move (including staying in place, `cs285/envs/pointmass.py:230-236`) plus Gaussian noise with std 0.5 (`:414`), carried out over 10 sub-steps; a blocked axis does not move (`:360-371`). Away from walls, s′ ~ N(s + Δ_a, 0.5²I) in pre-normalization coordinates. In a general offline setting a learned model has to be used instead.
- The assignment's CQL, AWAC, and IQL use only data samples, without the probabilities of π_β. The bonuses above are an exercise in the principle ("the best modern offline RL methods do not do either of these things" [2023 lec-16 p.6]).

### Numerical check
`cs285/scripts/check_analysis_bonus.py`: one state, two actions, π = (0.5, 0.5), π_β = (0.9, 0.1). Compares the per-action bonus averaged under π with the divergence computed separately from its definition.

| Item | bonus b (per action) | E_π[b] | −D (definition) |
|---|---|---|---|
| Question 1 (KL) | (0.5878, −1.6094) | −0.5108 | −0.5108 |
| Question 2 (f = x log x) | (0.5878, −1.6094), same as Question 1 | −0.5108 | −0.5108 |
| Question 2 (f = TVD) | (−0.4, −0.4) | −0.4000 | −0.4000 |
| Wrong example: no importance weight | (−0.2222, −2.0) | −1.1111 | −0.4000 |

If π = π_β, both bonuses are 0.

## §3 Exploration: random vs RND

Setup: 10K steps per environment. Random picks actions uniformly (`TimeLimit` 100); RND is a DQN that receives only the RND bonus as reward (environment reward multiplied by 0, `rnd_weight` 1.0, ε-greedy ε = 0.3). The whole buffer is saved as the offline dataset. The figures show state coverage after exploration (the right side of each RND figure is the final RND error map; brighter means larger error).

| Environment | random | RND |
|---|---|---|
| easy | ![](figures/explore_easy_random.png) | ![](figures/explore_easy_rnd.png) |
| medium | ![](figures/explore_medium_random.png) | ![](figures/explore_medium_rnd.png) |
| hard | ![](figures/explore_hard_random.png) | ![](figures/explore_hard_rnd.png) |

Goal reaches in the data (number of transitions with reward 0):

| Environment | random | RND |
|---|---|---|
| easy | 3 | 384 |
| medium | 4 | 44 |
| hard | 0 | 2 |

- Random stays near the start room, and on hard it barely leaves the start room. RND covers easy and medium widely. On hard it covers three rooms but enters the top-right room with the goal only a little, and its error map is also brightest in that room.
- The two methods do not run under exactly the same conditions. The exploration script reuses the training env for evaluation; after evaluation the env's remaining step count is 0 or below, so the next training episode of the DQN-based agent (RND) has no time limit. As a result, RND's first training episodes were long (easy 399, medium 125, hard 407 steps), and all three ended at the goal. Of the 2 goal reaches on hard, 1 came from this episode. Random has its own `TimeLimit`, so it does not have this problem.

### RND bonus normalization
The assignment only says to "normalize the error" and does not specify how. The mean within the batch was subtracted and the result divided by the standard deviation.

$$
b(s')=\begin{cases}0 & \sigma\le10^{-5}\,\bar e\ \ (\text{errors in the batch nearly equal})\\ (e(s')-\bar e)/\sigma & \text{otherwise}\end{cases}
$$

- In a batch containing only the same state, σ is 0 or, due to float32 rounding, about 10⁻⁷ times the mean. So the threshold is proportional to the mean rather than absolute. The saved datasets were made with (e − ē)/(σ + 10⁻⁸), from before this handling was added; the two formulas differ only on degenerate batches.
- The mean must be subtracted. On easy, this was compared with a variant that divides by σ without subtracting the mean (all bonuses positive).

  | Variant | Goal reaches (10K steps) | Per 2.5K-step window | Second half |
  |---|---|---|---|
  | Subtract mean | 384 | 55 · 109 · 114 · 106 | 33% in the horizontal corridor |
  | Divide by σ only | 61 | 21 · 37 · 1 · 2 | 96% in the vertical corridor, 1% in the horizontal corridor, 0.1% near the goal |

  ![std-only RND](figures/explore_easy_rnd_stdonly.png)

  If all bonuses are positive, reward accumulates the longer the agent survives. Reaching the goal ends the episode, so once Q learned this, the agent avoided the goal (final Q: subtract mean 1.7, divide by σ only 10.9). In a task with termination, adding a constant to the reward delays termination if the constant is positive and hastens it if negative.

## §4.1 Offline RL: DQN and CQL

Setup
- Data: 10K steps of RND exploration (`datasets/pointmass_{easy,medium}_rnd.pkl`). Training 100K steps, double Q, MLP 64×2, γ = 0.95, seed 1. The yaml files are the originals in `experiments/offline/`; `pointmass_medium_cql_alpha1.yaml` and `pointmass_medium_cql_alpha10.yaml` were added for the α sweep. α = 0 is the DQN yaml (its default is double Q, so the conditions match CQL).
- Evaluation: 10 episodes every 10K steps, greedy critic actions (ε = 0, `cs285/agents/dqn_agent.py:43`). The reward is −1 per step and 0 only on the step that enters the goal, where the episode ends, so return = −(steps to goal − 1). If the goal is not reached, the episode ends at the step limit: easy −50, medium −150.
- Reference: the return of the noise-free shortest path moving one cell at a time is easy −13, medium −19 (computed by BFS on the wall map). With action noise, the actual best is somewhat worse. The true Q lies between −1/(1 − γ) = −20 and 0.

![DQN vs CQL](figures/offline_dqn_vs_cql.png)

| Environment | run | Eval return (50K–90K mean) | Best | Q of data actions (50K–100K) | CQL term (50K–100K) |
|---|---|---|---|---|---|
| easy | DQN (α = 0) | −14.1 | −12.8 | −6.2 | – |
| easy | CQL (α = 0.1) | −14.0 | −12.9 | −6.1 | 1.29 |
| medium | DQN (α = 0) | −23.0 | −20.6 | −9.7 | – |
| medium | CQL (α = 0.1) | −23.6 | −21.9 | −9.9 | 1.61 |
| medium | CQL (α = 1) | −25.7 | −23.5 | −11.8 | 1.53 |
| medium | CQL (α = 10) | −106.1 | −95.8 | −11.3 | 1.44 |

On both easy and medium, DQN and CQL (α = 0.1) got close to the shortest path, and the difference between them is within evaluation noise.

### Effect of α (medium)

![CQL alpha sweep](figures/offline_medium_alpha_sweep.png)

Left: eval return. Right: Q of data actions (batch mean, averaged over 1K-step windows).
- For α ≤ 1, the return is −23 ~ −26, near the shortest path (−19), and similar across α. At α = 10 it drops to −106, with many episodes that do not reach the goal.
- For every α, Q stays within the true Q range [−20, 0], and there is no overestimation even at α = 0 (DQN). Larger α lowers the Q of data actions slightly (−9.7 → −11.3 ~ −11.8), but the difference is small and not monotonic.
- On this data, α changed action selection more than it lowered Q. With α too large, the policy imitates the exploration policy that collected the data, and performance drops.

Interpretation
- Why DQN did not collapse: the behavior policy is ε-greedy with ε = 0.3, so in any state each action appears with probability at least 0.3/5 = 0.06. Out-of-data actions are rare, so there is little room for the max in the target to pick an action with an erroneously high value. In this assignment the larger risk is not out-of-data actions but states the data never visited.
- CQL term: the assignment's regularizer log Σ_a exp Q(s, a) − Q(s, a_data) is the cross-entropy between the data actions and softmax(Q). It is smallest when softmax(Q) equals the data's action distribution, and its minimum is the entropy of that distribution. Adding the same constant to all of Q(s, ·) leaves it unchanged, so it changes only the differences between actions, not the level of Q.
  - If the Q values of all 5 actions are equal, it is log 5 = 1.609. The 1.61 at α = 0.1 means there is almost no difference between actions (in PointMass the difference from one step is small, about a discounted −1).
  - The 1.44 at α = 10 means softmax(Q) moved toward the data action distribution. If the exploration policy had kept choosing one action greedily, the action distribution in that state would be (0.76, 0.06 × 4), with entropy 0.88. The actual value is higher, probably because the exploration policy's greedy action changed over the 10K steps (inference).
- Why α = 10 failed: evaluation is greedy, so it does not copy the random 30% of exploration. The greedy action is the mode of softmax(Q), i.e., the action the exploration policy chose most often at that position. The exploration policy was trained only on the RND bonus without environment reward, so that action heads toward novel places rather than the goal, and imitating it rarely reaches the goal (inference).

## §4.2 AWAC and IQL

Setup: original yaml files (hard AWAC `temperature` 10, IQL `expectile` 0.99 and `temperature` 10, 200K steps). The temperature divides, as in the assignment formula (weight = min(exp(A/T), 100)); the multiplicative reading (β = 10) was run separately as T = 0.1. Ran on Kaggle CPU (`runs/hw5_2023_exploration_offline_rl/kaggle_hw5_2023_s7`, `…_s8b`).

Evaluation actions: the evaluation in the assignment code calls `agent.get_action`, which exists only in `dqn_agent.py`, so AWAC and IQL also act by the critic's argmax. The actor is trained but not used in evaluation. So the same evaluation was also run with the mode of the actor distribution (dashed lines, `log_actor_eval` in `cs285/infrastructure/utils.py`).

![AWAC vs IQL](figures/offline_awac_iql.png)

| Environment | run | critic argmax: mean over the second half (best) | actor: mean over the second half (best) |
|---|---|---|---|
| hard | DQN | −99.2 (−74.0) | – |
| hard | CQL α 0.1 | −99.7 (−75.4) | – |
| hard | AWAC T 10 | −100.0 (−50.9) | −100.0 (−100.0) |
| hard | AWAC T 0.1 | −100.0 (−55.5) | −100.0 (−58.3) |
| hard | IQL | −100.0 (−95.7) | −100.0 (−100.0) |
| medium | IQL | **−23.8** (−20.0) | **−114.7** (−99.6) |

- On hard, every method failed (episode limit 100 steps, noise-free shortest path −33). With only 2 goal reaches among the 10K transitions in the data, the limit is the data, not the method. The same IQL gets near the shortest path (−24) on medium (44 goal reaches). AWAC reaches the goal once or twice early (best −51) and soon loses it. With a single seed, differences between methods are not interpreted.
- The actor and critic argmax results differ greatly. For medium IQL, critic argmax gives −24 while the actor gives −115. Dividing by T = 10 makes the weight for advantages (roughly 2 or less) 0.97–1.04, so the actor is effectively BC on the data actions, and the data was collected by an exploration policy that sought novelty, not the goal (same reason as α = 10 in §4.1). Critic argmax directly picks IQL's "best action within the data support".
- IQL's `vs_adv` (mean of V − Q) is positive: hard 0.28, medium 0.42. This means V sits in the upper part of the Q distribution at τ = 0.99, so the expectile direction is correct.

## §4.3 Data ablation (medium, CQL α = 0.1)

CQL was trained for 100K steps on datasets saved at 1K, 5K, 10K, and 20K steps of the same RND exploration run (single seed). The 10K row is the CQL 0.1 run from §4.1.

| Data | coverage | Goal reaches | Eval return (50K–90K mean) | Q of data actions (50K–100K) |
|---|---|---|---|---|
| 1K | ![](figures/explore_medium_rnd_1k.png) | 1 | −130.4 (failed until 70K, −95 at 90K) | −6.6 |
| 5K | ![](figures/explore_medium_rnd_5k.png) | 5 | −29.7 | −10.4 |
| 10K | ![](figures/explore_medium_rnd.png) | 44 | −23.6 | −9.9 |
| 20K | ![](figures/explore_medium_rnd_20k.png) | 143 | −24.6 | −8.8 |

![data ablation](figures/offline_medium_data_ablation.png)

- From 5K on, the return gets near the shortest path (−19), and 10K and 20K do not differ. A few paths that lead to the goal in the data were enough.
- With 1K, the agent almost never reaches the goal, yet Q is the highest at −6.6. The true value of a policy that does not reach the goal is close to −20, so this is overestimation. With little data, the conservatism of α = 0.1 seems insufficient (inference). The CQL paper also says that the more data there is, the smaller the α needed.

## §5 Offline → online fine-tuning (hard)

Setup: offline 100K steps (data only) → online 100K steps. The 10K dataset transitions stay at the front of the buffer and online transitions are appended after them (no overwriting). `use_reward: true` was added to the example yaml (CQL α 1) (without it the reward is multiplied by 0, and the CLI `--use_reward` is not read). Online actions are ε-greedy (ε = 0.3); evaluation every 5K steps. Two comparison runs were added to the same figure.
- RLPD-style DQN: online 100K without pretraining, each batch half data and half online transitions (only the half-and-half sampling is taken from the method of Ball et al.; no LayerNorm, ensemble, or high update ratio).
- Online DQN: online 100K without offline data (control).

![finetune](figures/finetune_hard.png)

| run | Online mean over the second half | Best | Goal reaches in training episodes |
|---|---|---|---|
| CQL (α 1) offline → online | −98.4 | −91.1 | 151 / 1031 |
| IQL offline → online (critic argmax) | −74.4 | −44.7 | 686 / 1241 |
| IQL offline → online (actor) | −77.5 | −52.2 | – |
| RLPD-style DQN | −83.7 | −57.5 | 468 / 1129 |
| online DQN (no data) | **−34.7** | **−31.5** | 1399 / 1621 |

- No run reached the PDF's target of "−20 or higher". On the hard map the noise-free shortest path is 34 steps (return −33, computed by BFS), so I take −20 to be impossible in this env. Online DQN got near −33.
- No performance drop appears right after online training starts. The offline phase was already at −100 (failure), so there was no performance to lose. In the Q plot on the right, IQL's Q drops from −12 to −14 after online starts and then slowly rises again as the values are refit.
- CQL (α 1) barely improved online either. The CQL term keeps acting in the online phase and makes the agent imitate the actions in the buffer. This matches the lecture's "too conservative to fine-tune" [2023 lec-16 video Part 4 01:01]. IQL started reaching the goal after 30K online steps.
- The offline data hurt rather than helped. Online DQN, which started without data, was best, followed by the RLPD-style run that mixed in data half and half. Interpretation (inference, single seed):
  1. The Q of a DQN trained from scratch starts near 0. This optimistic initialization, above the true values (around −20), makes the agent try less-visited actions (in the right figure, online DQN's Q starts at −2).
  2. The Q of the pretrained CQL and IQL is already fitted to around −12, so this optimism is absent. The lecture also says that optimistic values are important for exploration in the online phase [2026 lec-18 p.25].
  3. Almost all rewards in the hard data are −1 (2 goal reaches), so the RLPD-style run, which draws half of each batch from the data, lowers Q quickly and loses the optimism (Q drops to −15).
  4. This data is exploration data with almost no goal signal, unlike the "useful offline data" RLPD assumes.

## Implementation notes
- RND (`cs285/agents/rnd_agent.py`): the error is the squared error between the predictor and fixed target outputs, averaged over the output dimension. The bonus is the formula in §3 (subtract mean, divide by σ, 0 for degenerate batches) and is added to the environment reward (in the exploration phase the environment reward is multiplied by 0). `rnd_use_mean: false` selects the variant without mean subtraction (added to the original code for the §3 comparison).
- CQL (`cs285/agents/cql_agent.py`): adds α·mean_i[T·logsumexp(Q(s_i, ·)/T) − Q(s_i, a_i)] to the DQN loss (logsumexp over the action axis). T (`cql_temperature`) multiplies only the logsumexp, so for any T, shifting all of Q by a constant leaves the value unchanged, and T → 0 gives the max. All experiments use the default T = 1, which matches the assignment formula. The CQL term is logged separately as `cql_loss`.
- AWAC (`cs285/agents/awac_agent.py`): critic target = r + γ(1 − d)·Σ_a′ π(a′|s′)·Q_target(s′, a′). PDF Eq. (7) is missing parentheses, which flips the sign of the γ term, so the lecture formula [2023 lec-16 p.8] was followed. advantage = Q(s, a) − Σ_a π(a|s)·Q(s, a) (no gradient). actor loss = −mean[log π(a|s)·min(exp(A/T), 100)]. With 5 actions, expectations are computed exactly as probability-weighted sums, without sampling.
- IQL (`cs285/agents/iql_agent.py`): Q target = r + γ(1 − d)·V_target(s′). V is fitted to Q(s, a) of the data actions with the expectile loss (1 − τ if V > Q, else τ). advantage = Q(s, a) − V(s). The actor inherits `update_actor` from AWAC.
- Fine-tuning (`cs285/scripts/run_hw5_finetune.py`): dataset transitions are inserted into the buffer (capacity `total_steps`) in order, and the env is not stepped before `offline_steps`. Changes outside the TODOs: `epsilon = None` in the offline phase, visualization only when observations exist, and always `env.reset()` after evaluation. Evaluation uses the training env, so without the reset the state of the first online transition is wrong (before the fix, a transition that crossed the map in one step got into the buffer: displacement 0.846, dataset max 0.201). At the end the buffer is saved under the dataset name in `--dataset_dir`, so pass a copied folder to avoid overwriting the original `datasets/` (the Kaggle launcher copies it per job).
- Added to the original code: actor evaluation (`utils.ActorArgmaxPolicy`, `log_actor_eval`), RLPD-style options for fine-tuning (`buffer_capacity`, `use_offline_data`, `symmetric_sampling`), `log_suffix` in `cql_config` (to tell data ablation folders apart), the §1 check `cs285/scripts/check_analysis_bonus.py`, and the figure script `scripts/plot_hw5_offline.py`.

## Reproduction

```bash
# From the repository root. Local runs use tools/run.sh (memory cap 1200MB, 4 threads)
HW=hw5_2023_exploration_offline_rl
# §3 exploration (datasets in datasets/*.pkl; coverage figures exploration_visualization/*.png, copied to figures/explore_*.png)
for y in pointmass_{easy,medium,hard}_{random,rnd} pointmass_medium_rnd_{1k,5k,20k} pointmass_easy_rnd_stdonly; do
  bash tools/run.sh $HW cs285/scripts/run_hw5_explore.py -cfg experiments/exploration/$y.yaml --dataset_dir datasets
done
# §4.1 and §4.3 (local, 6–8 min per run)
for y in pointmass_easy_dqn pointmass_easy_cql pointmass_medium_dqn pointmass_medium_cql \
         pointmass_medium_cql_alpha1 pointmass_medium_cql_alpha10 pointmass_medium_cql_data{1k,5k,20k}; do
  bash tools/run.sh $HW cs285/scripts/run_hw5_offline.py -cfg experiments/offline/$y.yaml --dataset_dir datasets
done
# §4.2 (Kaggle CPU, 4 jobs at once, about 50 min)
python3 tools/kaggle_hw5_2023/launch.py push s8b --hours 2.5 --stage 4:1 \
  --job "hard-awac-t10 offline -cfg experiments/offline/pointmass_hard_awac.yaml" \
  --job "hard-awac-t0.1 offline -cfg experiments/offline/pointmass_hard_awac_temp0.1.yaml" \
  --job "hard-iql offline -cfg experiments/offline/pointmass_hard_iql.yaml" \
  --job "medium-iql offline -cfg experiments/offline/pointmass_medium_iql.yaml"
#   hard DQN and CQL the same way (pointmass_hard_dqn.yaml, pointmass_hard_cql.yaml)
# §5 (Kaggle CPU, 4 jobs at once, about 1.5 h)
python3 tools/kaggle_hw5_2023/launch.py push s8a --hours 2.5 --stage 4:1 \
  --job "ft-cql finetune -cfg experiments/finetuning/pointmass_hard_cql_finetune.yaml -ei 5000" \
  --job "ft-iql finetune -cfg experiments/finetuning/pointmass_hard_iql_finetune.yaml -ei 5000" \
  --job "rlpd-dqn finetune -cfg experiments/finetuning/pointmass_hard_rlpd_dqn.yaml -ei 5000" \
  --job "online-dqn finetune -cfg experiments/finetuning/pointmass_hard_online_dqn.yaml -ei 5000"
python3 tools/kaggle_hw5_2023/launch.py fetch s8a -o runs/$HW/kaggle_hw5_2023_s8a
#   move data/<run>/ from the fetched folder to runs/$HW/local/, then convert the tensorboard logs to csv
bash tools/run.sh $HW ../../tools/tb2csv.py ../../runs/$HW/local
# 6 figures and the tables. Reads runs/$HW/local/<run>/scalars.csv.gz (values extracted from the tensorboard logs). Pass finetune or awac_iql as an argument to make only that figure
bash tools/run.sh $HW scripts/plot_hw5_offline.py
```
