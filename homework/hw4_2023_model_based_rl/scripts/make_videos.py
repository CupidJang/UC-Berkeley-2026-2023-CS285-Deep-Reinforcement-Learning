"""README용 GIF. cheetah: MBPO(rollout length 10)의 SAC 정책. obstacles·reacher: P3 설정으로 학습한 dynamics model ensemble + MPC(random shooting).

    MUJOCO_GL=egl bash tools/run.sh hw4_2023_model_based_rl scripts/make_videos.py <actor_agent.pt가 있는 폴더>
    MUJOCO_GL=egl bash tools/run.sh hw4_2023_model_based_rl scripts/make_videos.py <폴더> --env obstacles
    MUJOCO_GL=egl bash tools/run.sh hw4_2023_model_based_rl scripts/make_videos.py <폴더> --env reacher
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "cs285" / "scripts"))
sys.path.insert(0, str(HERE.parents[1] / "tools"))
from scripting_utils import make_config  # noqa: E402
from make_gif import frames_to_gif  # noqa: E402

from cs285 import envs  # noqa: E402
from cs285.agents.model_based_agent import ModelBasedAgent  # noqa: E402
from cs285.agents.soft_actor_critic import SoftActorCritic  # noqa: E402
from cs285.infrastructure import pytorch_util as ptu  # noqa: E402

CFG = {"cheetah": HERE / "experiments/mpc/halfcheetah_mbpo_rollout10.yaml",
       "obstacles": HERE / "experiments/mpc/obstacles_multi_iter.yaml",
       "reacher": HERE / "experiments/mpc/reacher_multi_iter.yaml"}
SAC_CFG = HERE / "experiments/sac/halfcheetah_clipq_rollout10.yaml"
CROP, MAX_FRAMES, GIF_FPS = (150, 470), 160, 20


def obstacles_frame(env, path, step, size=360):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    fig, ax = plt.subplots(figsize=(size / 100, size / 100), dpi=100)
    lo, hi = env.boundary_min, env.boundary_max
    ax.add_patch(Rectangle((lo, lo), hi - lo, hi - lo, fill=False, edgecolor="#52514e", linewidth=1.5))
    for x, y, w, h in env.obstacles:
        ax.add_patch(Rectangle((x, y - h), w, h, facecolor="#8a8984", edgecolor="none"))
    ax.add_patch(Circle(env.end, env.eps, facecolor="#1baf7a", alpha=0.35, edgecolor="#1baf7a"))
    p = np.asarray(path)
    ax.plot(p[:, 0], p[:, 1], color="#2a78d6", linewidth=2)
    ax.plot(p[0, 0], p[0, 1], "o", color="#2a78d6", markersize=5, markerfacecolor="white")
    ax.plot(p[-1, 0], p[-1, 1], "o", color="#2a78d6", markersize=8)
    ax.set_xlim(lo - 0.05, hi + 0.05)
    ax.set_ylim(lo - 0.05, hi + 0.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(lo + 0.03, hi - 0.03, f"step {step}", fontsize=8, color="#52514e", va="top")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def reacher_frame(env):
    # Reacher7DOFEnv.render()는 single_rgb_array에서 첫 행만 돌려주므로 MujocoEnv.render를 직접 부른다
    from gym.envs.mujoco.mujoco_env import MujocoEnv

    u = env.unwrapped
    cam = u._get_viewer("single_rgb_array").cam
    cam.distance, cam.azimuth, cam.elevation = 2.2, 90, -35
    cam.lookat[:] = (0.2, -0.3, 0.0)
    return MujocoEnv.render(u)[60:380]


@torch.no_grad()
def rollout(agent, make_env, ep_len, seed, render=False, kind="cheetah"):
    env = make_env(render=render and kind != "obstacles")
    np.random.seed(seed)
    torch.manual_seed(seed)
    ob = env.reset(seed=seed)
    if isinstance(ob, tuple):
        ob = ob[0]
    dt = getattr(env.unwrapped, "dt", 0.1)
    skip = max(1, round(1 / (dt * GIF_FPS))) if kind != "obstacles" else 1
    ret, frames = 0.0, []
    path = [env.unwrapped.current.copy()] if kind == "obstacles" else None
    for t in range(ep_len):
        if render and t % skip == 0 and len(frames) < MAX_FRAMES:
            if kind == "obstacles":
                frames.append(obstacles_frame(env.unwrapped, path, t))
            elif kind == "reacher":
                frames.append(reacher_frame(env))
            else:
                frames.append(env.render()[CROP[0]:CROP[1]])
        ob, r, done, _ = env.step(agent.get_action(np.asarray(ob, dtype=np.float32)))
        ret += r
        if kind == "obstacles":
            path.append(env.unwrapped.current.copy())
        if done:
            break
    if render and kind == "obstacles":
        frames.append(obstacles_frame(env.unwrapped, path, t + 1))
    success = kind == "obstacles" and np.linalg.norm(env.unwrapped.current - env.unwrapped.end) < env.unwrapped.eps
    env.close()
    fps = 8 if kind == "obstacles" else 1 / (dt * skip)
    return ret, t + 1, frames, fps, success


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--env", default="cheetah", choices=list(CFG))
    a = ap.parse_args()
    run = Path(a.run)
    envs.register_envs()
    ptu.init_gpu(use_gpu=False)
    config = make_config(str(CFG[a.env]))
    probe = config["make_env"]()
    if a.env == "cheetah":
        agent = SoftActorCritic(probe.observation_space.shape, probe.action_space.shape[0],
                                **make_config(str(SAC_CFG))["agent_kwargs"])
    else:
        agent = ModelBasedAgent(probe, **config["agent_kwargs"])
    probe.close()
    agent.load_state_dict(torch.load(run / "actor_agent.pt", map_location="cpu"))
    ep_len = config["ep_len"]
    seeds = range(1, 11) if a.env == "obstacles" else range(5)
    res = [(rollout(agent, config["make_env"], ep_len, s, kind=a.env), s) for s in seeds]
    print("seed: return / length / success", [(s, round(r[0], 1), r[1], r[4]) for r, s in res])
    if a.env == "obstacles":
        # 목표에 도달한 에피소드 중 장애물을 돌아가는 긴 경로(50 step 이하) 셋
        ok = sorted([x for x in res if x[0][4] and x[0][1] <= 50], key=lambda x: x[0][1])[-3:][::-1]
        frames = []
        for _, s in ok:
            f = rollout(agent, config["make_env"], ep_len, s, render=True, kind="obstacles")[2]
            frames += f + [f[-1]] * 4
        fps, picked = 8, [s for _, s in ok]
    else:
        (_, _), seed = max(((r[0], r[1]), s) for r, s in res)
        frames, fps = rollout(agent, config["make_env"], ep_len, seed, render=True, kind=a.env)[2:4]
        picked = [seed]
    name = {"cheetah": "cheetah_mbpo.gif", "obstacles": "obstacles_mpc.gif", "reacher": "reacher_mpc.gif"}[a.env]
    p = frames_to_gif(frames, HERE / "figures" / "videos" / name, fps=fps, width=frames[0].shape[1])
    print(f"seeds {picked} | {len(frames)} frames @ {fps:.1f} fps → {p.name} {p.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
