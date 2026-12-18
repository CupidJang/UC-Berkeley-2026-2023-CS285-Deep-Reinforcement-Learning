"""README용 GIF. 기본: Hopper에서 BC(왼쪽, DAgger 반복 0)와 DAgger(오른쪽, 반복 9)를 같은 시작 상태에서 나란히 그린다.
--single: DAgger 반복 9 정책 하나만 그린다(Ant·HalfCheetah·Walker2d). seed 0–4 중 return이 가장 큰 에피소드를 쓴다.

    MUJOCO_GL=egl bash tools/run.sh hw1_2023_imitation_learning_bc_dagger scripts/make_videos.py data/q2_dagger_Hopper_video_<시각>
    MUJOCO_GL=egl bash tools/run.sh hw1_2023_imitation_learning_bc_dagger scripts/make_videos.py data/q2_dagger_Ant_video_<시각> --env Ant-v4 --single
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2  # noqa: E402
import gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from cs285.infrastructure import pytorch_util as ptu  # noqa: E402
from cs285.policies.MLP_policy import MLPPolicySL  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "tools"))
from make_gif import frames_to_gif  # noqa: E402

SIDE, MAX_FRAMES = 360, 150
TOP = {"Hopper-v4": 90}  # 위쪽 빈 하늘을 잘라 파일을 줄인다


def load(path, env):
    pol = MLPPolicySL(env.action_space.shape[0], env.observation_space.shape[0], 2, 64)
    pol.load_state_dict(torch.load(path, map_location="cpu"))
    return pol.eval()


def rollout(pol, env_name, seed, render):
    env = gym.make(env_name, render_mode="single_rgb_array" if render else None)
    skip = max(1, round(0.04 / env.unwrapped.dt))  # 약 25 fps
    torch.manual_seed(seed)
    ob = env.reset(seed=seed)
    ret, frames = 0.0, []
    for t in range(1000):
        if render and t % skip == 0 and len(frames) < MAX_FRAMES:
            frames.append(cv2.resize(env.render(), (SIDE, SIDE), interpolation=cv2.INTER_AREA)[TOP.get(env_name, 0):])
        with torch.no_grad():
            ac = pol.get_action(np.asarray(ob, dtype=np.float32))
        ob, r, done, _ = env.step(ac[0] if ac.ndim > 1 else ac)
        ret += r
        if done:
            break
    fps = 1 / (env.unwrapped.dt * skip)
    env.close()
    return ret, t + 1, frames, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--env", default="Hopper-v4")
    ap.add_argument("--single", action="store_true")
    a = ap.parse_args()
    run = Path(a.run)
    ptu.init_gpu(use_gpu=False)
    probe = gym.make(a.env)
    pols = {"DAgger": load(run / "policy_itr_9.pt", probe)}
    if not a.single:
        pols = {"BC": load(run / "policy_itr_0.pt", probe), **pols}
    probe.close()
    res = {k: [rollout(p, a.env, s, False)[:2] for s in range(5)] for k, p in pols.items()}
    for k, v in res.items():
        print(k, "seed 0–4 (return, 길이):", [(round(r, 1), n) for r, n in v])
    seed = max(range(5), key=lambda s: res["DAgger"][s][0])
    runs = {k: rollout(p, a.env, seed, True) for k, p in pols.items()}
    fps = runs["DAgger"][3]
    n = max(len(r[2]) for r in runs.values())
    cols = [runs[k][2] + [runs[k][2][-1]] * (n - len(runs[k][2])) for k in pols]
    if a.single:
        frames, width = cols[0], SIDE
        name = f"{a.env.split('-')[0].lower()}_dagger.gif"
    else:
        gap = np.full((cols[0][0].shape[0], 16, 3), 255, np.uint8)
        frames, width = [np.concatenate([x, gap, y], axis=1) for x, y in zip(*cols)], 2 * SIDE + 16
        name = "hopper_bc_vs_dagger.gif"
    frames += [frames[-1]] * int(fps)  # 끝 장면 1초
    p = frames_to_gif(frames, HERE / "figures" / "videos" / name, fps=fps, width=width,
                      dither="bayer")  # 바닥 무늬가 움직여 bayer가 훨씬 작다
    print(f"seed {seed}: " + ", ".join(f"{k} return {r[0]:.1f} 길이 {r[1]}" for k, r in runs.items())
          + f" | {len(frames)} frames {fps:.1f} fps → {p.name} {p.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
