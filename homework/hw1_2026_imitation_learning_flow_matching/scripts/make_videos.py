"""README용 GIF: 같은 시작 상태(seed)에서 MSE 정책(왼쪽)과 flow 정책(오른쪽)을 나란히 돌린다.

    WANDB_MODE=disabled bash tools/run.sh hw1_2026_imitation_learning_flow_matching scripts/make_videos.py --scan
    WANDB_MODE=disabled bash tools/run.sh hw1_2026_imitation_learning_flow_matching scripts/make_videos.py --seeds 3 7
"""
import argparse
import sys
from pathlib import Path

import cv2
import gym_pusht  # noqa: F401
import gymnasium as gym
import numpy as np
import torch

from hw1_imitation.data import Normalizer, download_pusht, load_pusht_zarr

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "tools"))
from make_gif import frames_to_gif  # noqa: E402

CKPT = {
    "MSE": HERE.parents[1] / "runs/hw1_2026_imitation_learning_flow_matching/local/seed_42_20261102_180044/checkpoint_step_70000.pkl",  # 최고 W&B 평가
    "flow": HERE.parents[1] / "runs/hw1_2026_imitation_learning_flow_matching/local/seed_42_20261103_215714/checkpoint_step_75600.pkl",  # 마지막 = 최고
}
OUT = HERE / "figures" / "videos"
SIDE = 360  # 메모리 때문에 받을 때 바로 줄인다


def shot(env):
    return cv2.resize(env.render(), (SIDE, SIDE), interpolation=cv2.INTER_AREA)


def rollout(model, norm, seed, render):
    torch.manual_seed(0)
    env = gym.make("gym_pusht/PushT-v0", obs_type="state", render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    low, high = env.action_space.low, env.action_space.high
    k, i, chunk, frames, best = model.chunk_size, model.chunk_size, None, [], 0.0
    if render:
        frames.append(shot(env))
    while True:
        if i >= k:
            st = torch.from_numpy(norm.normalize_state(obs)).float().unsqueeze(0)
            with torch.no_grad():
                pred = model.sample_actions(st, num_steps=10).numpy()[0]
            chunk, i = np.clip(norm.denormalize_action(pred), low, high), 0
        obs, r, term, trunc, _ = env.step(chunk[i].astype(np.float32))
        i += 1
        best = max(best, float(r))
        if render:
            frames.append(shot(env))
        if term or trunc:
            break
    env.close()
    return best, bool(term), frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    a = ap.parse_args()
    s, act, _ = load_pusht_zarr(download_pusht(HERE / "data"))
    norm = Normalizer.from_data(s, act)
    models = {k: torch.load(p, weights_only=False).eval() for k, p in CKPT.items()}
    if a.scan:
        for seed in range(20):
            res = {k: rollout(m, norm, seed, False)[:2] for k, m in models.items()}
            print(seed, " ".join(f"{k}: max {b:.2f} {'성공' if t else '-'}" for k, (b, t) in res.items()))
    for seed in a.seeds:
        runs = {k: rollout(m, norm, seed, True) for k, m in models.items()}
        n = max(len(f) for _, _, f in runs.values())
        cols = []
        for k in ("MSE", "flow"):
            f = runs[k][2]
            cols.append(f + [f[-1]] * (n - len(f)))  # 먼저 끝난 쪽은 마지막 장면에 멈춰 둔다
        gap = np.full((cols[0][0].shape[0], 16, 3), 255, np.uint8)
        frames = [np.concatenate([l, gap, r], axis=1) for l, r in zip(*cols)]
        frames += [frames[-1]] * 20  # 끝 장면 1초
        p = frames_to_gif(frames, OUT / f"pusht_mse_vs_flow_seed{seed}.gif", fps=20, width=2 * SIDE + 16)
        print(p, p.stat().st_size // 1024, "KB", {k: (round(b, 3), t, len(f)) for k, (b, t, f) in runs.items()})


if __name__ == "__main__":
    main()
