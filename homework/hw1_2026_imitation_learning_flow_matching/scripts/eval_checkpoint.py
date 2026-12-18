"""저장된 체크포인트를 evaluate_policy와 같은 방식(시드 0~99, 청크 개루프)으로 다시 돌려 에피소드별 최대 보상·성공 수를 본다.

    WANDB_MODE=disabled bash tools/run.sh hw1_2026_imitation_learning_flow_matching scripts/eval_checkpoint.py \\
        exp/<실행 이름>/wandb/files/checkpoints/checkpoint_step_70000.pkl
    # flow 정책의 Euler 스텝 수를 바꿔 가며: --steps 1 2 5 10 20
"""
import argparse
from pathlib import Path

import gym_pusht  # noqa: F401
import gymnasium as gym
import numpy as np
import torch

from hw1_imitation.data import Normalizer, download_pusht, load_pusht_zarr

p = argparse.ArgumentParser()
p.add_argument("ckpt", type=Path)
p.add_argument("--steps", type=int, nargs="+", default=[10], help="flow Euler 스텝 수(MSE는 무시됨)")
p.add_argument("--seed", type=int, default=0, help="flow 샘플링 잡음 시드")
args = p.parse_args()

model = torch.load(args.ckpt, weights_only=False)  # 로컬 체크포인트 전용
model.eval()
s, a, _ = load_pusht_zarr(download_pusht(Path("data")))
norm = Normalizer.from_data(s, a)
env = gym.make("gym_pusht/PushT-v0", obs_type="state", render_mode="rgb_array")
lo, hi = env.action_space.low, env.action_space.high
K = model.chunk_size
bins = [0, 0.2, 0.4, 0.6, 0.8, 0.95, 1.01]

for n_steps in args.steps:
    torch.manual_seed(args.seed)
    rows = []
    for ep in range(100):
        obs, _ = env.reset(seed=ep)
        done, i, chunk, best, n = False, K, None, 0.0, 0
        while not done:
            if i >= K:
                st = torch.from_numpy(norm.normalize_state(obs)).float().unsqueeze(0)
                with torch.no_grad():
                    pred = model.sample_actions(st, num_steps=n_steps).numpy()[0]
                chunk = np.clip(norm.denormalize_action(pred), lo, hi)
                i = 0
            obs, r, term, trunc, _ = env.step(chunk[i].astype(np.float32))
            best, n, i = max(best, float(r)), n + 1, i + 1
            done = term or trunc
        rows.append((ep, best, n, term))

    r = np.array([x[1] for x in rows])
    h, _ = np.histogram(r, bins=bins)
    print(f"\n== num_steps={n_steps} (seed {args.seed}) ==")
    print(f"평균 최대 보상: {r.mean():.3f}   성공(terminated): {sum(x[3] for x in rows)}   "
          f"0.8 이상: {(r >= 0.8).sum()}   0.2 미만: {(r < 0.2).sum()}")
    print("영상 에피소드(시드 0~4):", "  ".join(f"ep{e}={b:.2f}({n}스텝{', 성공' if t else ''})" for e, b, n, t in rows[:5]))
    for lo_, hi_, c in zip(bins[:-1], bins[1:], h):
        print(f"  최대 보상 {lo_:.2f}–{min(hi_, 1):.2f}: {c:3d}개 {'#' * c}")
env.close()
