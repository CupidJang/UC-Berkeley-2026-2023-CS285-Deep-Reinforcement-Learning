"""README용 GIF: 환경마다 대표 run의 마지막 가중치(`runs/hw2_2026_policy_gradients/local/<run>/agent.pt`)로 한 에피소드를 그린다.

    MUJOCO_GL=egl bash tools/run.sh hw2_2026_policy_gradients scripts/make_videos.py
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2  # noqa: E402
import gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from agents.pg_agent import PGAgent  # noqa: E402
from infrastructure import pytorch_util as ptu  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "tools"))
from make_gif import frames_to_gif  # noqa: E402

# (GIF 이름, run 폴더, 프레임 건너뛰기, 최대 프레임(건너뛴 뒤), GIF 폭, 디더링)
RUNS = [
    ("cartpole", "CartPole-v0_cartpole_rtg_na_sd1_20261109_212646", 2, 200, 480, "sierra2_4a"),
    ("lunarlander", "LunarLander-v2_lunar_lander_lambda0.98_sd1_20261111_223717", 2, 400, 480, "sierra2_4a"),
    ("halfcheetah", "HalfCheetah-v4_cheetah_baseline_sd1_20261111_171116", 1, 160, 480, "sierra2_4a"),  # 8초
    ("invertedpendulum", "InvertedPendulum-v4_pendulum_b1000_rtg_na_g0.95_sd3_20261111_235219", 1, 150, 360, "sierra2_4a"),
]
OUT = HERE / "figures" / "videos"
# 세로 자르기 범위(몸이 있는 띠만 남긴다)
CROP = {"halfcheetah": (150, 470)}


def load(run: Path, env):
    f = json.loads((run / "flags.json").read_text())
    discrete = isinstance(env.action_space, gym.spaces.Discrete)
    ac_dim = env.action_space.n if discrete else env.action_space.shape[0]
    agent = PGAgent(env.observation_space.shape[0], ac_dim, discrete, n_layers=f["n_layers"], layer_size=f["layer_size"],
                    gamma=f["discount"], learning_rate=f["learning_rate"], use_baseline=f["use_baseline"],
                    use_reward_to_go=f["use_reward_to_go"], normalize_advantages=f["normalize_advantages"],
                    baseline_learning_rate=f["baseline_learning_rate"],
                    baseline_gradient_steps=f["baseline_gradient_steps"], gae_lambda=f["gae_lambda"])
    agent.load_state_dict(torch.load(run / "agent.pt", map_location="cpu"))
    return agent.actor.eval(), discrete, f["ep_len"] or env.spec.max_episode_steps




def rollout(env_id, actor, discrete, max_len, seed, skip=1, max_frames=0, width=480, crop=None):
    env = gym.make(env_id, render_mode="single_rgb_array" if max_frames else None)
    torch.manual_seed(seed)
    ob = env.reset(seed=seed)
    ret, frames = 0.0, []
    for t in range(max_len):
        if max_frames and t % skip == 0 and len(frames) < max_frames:
            img = env.render()
            if crop:
                img = img[crop[0]:crop[1]]
            h, w = img.shape[:2]
            frames.append(cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA) if w > width else img)
        ob, r, done, _ = env.step(actor.get_action(np.asarray(ob, dtype=np.float32)))
        ret += r
        if done:
            break
    env.close()
    return ret, t + 1, frames


def main():
    ptu.init_gpu(use_gpu=False)
    for name, run_name, skip, max_frames, width, dither in RUNS:
        run = HERE.parents[1] / "runs" / "hw2_2026_policy_gradients" / "local" / run_name
        env_id = run_name.split("_")[0]
        probe = gym.make(env_id)
        actor, discrete, max_len = load(run, probe)
        fps = (1 / probe.dt) if hasattr(probe, "dt") and hasattr(probe.unwrapped, "model") else probe.metadata["render_fps"]
        probe.close()
        results = [(rollout(env_id, actor, discrete, max_len, s)[:2], s) for s in range(5)]
        results.sort(key=lambda x: x[0][0])
        (ret, length), seed = results[-1]
        _, _, frames = rollout(env_id, actor, discrete, max_len, seed, skip, max_frames, width, CROP.get(name))
        p = frames_to_gif(frames, OUT / f"{name}.gif", fps=fps / skip, width=width, dither=dither)
        print(f"{name}: returns {[round(r[0][0], 1) for r in results]} → seed {seed} return {ret:.1f} len {length} | "
              f"{len(frames)} frames @ {fps / skip:g} fps → {p.name} {p.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
