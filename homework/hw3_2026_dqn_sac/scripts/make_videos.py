"""README용 GIF: 환경마다 대표 run의 마지막 가중치(agent.pt)로 에피소드를 그린다.

    MUJOCO_GL=egl bash tools/run.sh hw3_2026_dqn_sac scripts/make_videos.py [이름 ...]
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from agents.dqn_agent import DQNAgent  # noqa: E402
from agents.sac_agent import SoftActorCritic  # noqa: E402
from configs import dqn_config, sac_config  # noqa: E402
from infrastructure import pytorch_util as ptu  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from make_gif import frames_to_gif  # noqa: E402

K = ROOT / "runs" / "hw3_2026_dqn_sac"
# 이름: (알고리즘, config, run 폴더, 프레임 건너뛰기, 최대 프레임(건너뛴 뒤), GIF fps, GIF 폭, 세로 자르기)
RUNS = {
    "cartpole": ("dqn", HERE / "experiments/dqn/cartpole.yaml", ROOT / "runs/hw3_2026_dqn_sac/local/CartPole-v1_dqn_sd1_20261116_233020",
                 2, 250, 25, 480, None),
    "lunarlander": ("dqn", K / "kaggle_hw3_ll_dq_sd1_20261118/jobs/ll_dq_sd1/config.yaml",
                    K / "kaggle_hw3_ll_dq_sd1_20261118/jobs/ll_dq_sd1/exp/LunarLander-v2_dqn_sd1_20261118_065955",
                    2, 400, 25, 480, None),
    "mspacman": ("dqn", K / "kaggle_hw3_pacman_sd1_20261118/jobs/pacman_sd1/config.yaml",
                 K / "kaggle_hw3_pacman_sd1_20261118/jobs/pacman_sd1/exp/MsPacman_dqn_sd1_20261118_070105",
                 1, 450, 15, 320, None),
    "halfcheetah": ("sac", K / "kaggle_hw3_hc_autotune_20261122/jobs/hc_at_sd1/config.yaml",
                    K / "kaggle_hw3_hc_autotune_20261122/jobs/hc_at_sd1/exp/HalfCheetah-v4_sac_autotune_sd1_20261122_081637",
                    1, 160, 20, 480, (150, 470)),
    "hopper": ("sac", K / "kaggle_hw3_hopper_q_20261122/jobs/hop_clip/config.yaml",
               K / "kaggle_hw3_hopper_q_20261122/jobs/hop_clip/exp/Hopper-v4_sac_clipq_sd1_20261122_065608",
               5, 150, 25, 400, (110, 480)),  # 25 fps, 6초, 위쪽 빈 하늘을 잘라 파일을 줄인다
}
OUT = HERE / "figures" / "videos"


def build(alg, cfg_path, run):
    kw = yaml.safe_load(open(cfg_path))
    cfgs = dqn_config.configs if alg == "dqn" else sac_config.configs
    config = cfgs[kw.pop("base_config")](**kw)
    env = config["make_env"](eval=True, render=True)
    if alg == "dqn":
        agent = DQNAgent(env.observation_space.shape, env.action_space.n, **config["agent_kwargs"])
    else:
        agent = SoftActorCritic(env.observation_space.shape, env.action_space.shape[0], **config["agent_kwargs"])
    agent.load_state_dict(torch.load(run / "agent.pt", map_location="cpu"))
    return agent.eval(), config["make_env"]


def frame(env, atari):
    if atari:
        img = env.unwrapped.ale.getScreenRGB()
        return cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    img = env.render()
    return img[-1] if isinstance(img, list) else img


@torch.no_grad()
def rollout(agent, make_env, seed, atari, skip=1, max_frames=0, crop=None, width=480):
    env = make_env(eval=True, render=bool(max_frames))
    torch.manual_seed(seed)
    np.random.seed(seed)
    ob = env.reset(seed=seed)
    ret, frames, t = 0.0, [], 0
    while True:
        ob, r, done, info = env.step(agent.get_action(ob))
        ret += r
        if max_frames and t % skip == 0 and len(frames) < max_frames:
            img = frame(env, atari)
            if crop:
                img = img[crop[0]:crop[1]]
            if img.shape[1] > width:
                img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
            frames.append(img)
        t += 1
        if done:
            break
    if "episode" in info:  # Atari: 생명 하나가 끝나도 done일 수 있어 RecordEpisodeStatistics의 원래 점수를 쓴다
        ret = float(info["episode"]["r"])
    env.close()
    return ret, t, frames


def main():
    ptu.init_gpu(use_gpu=False)
    names = sys.argv[1:] or list(RUNS)
    for name in names:
        alg, cfg, run, skip, max_frames, fps, width, crop = RUNS[name]
        agent, make_env = build(alg, cfg, run)
        atari = name == "mspacman"
        n = 5
        res = sorted(((rollout(agent, make_env, s, atari)[:2], s) for s in range(n)), key=lambda x: x[0][0])
        (ret, length), seed = res[-1]
        _, _, frames = rollout(agent, make_env, seed, atari, skip, max_frames, crop, width)
        frames += [frames[-1]] * int(fps)  # 끝 장면 1초
        dither = "bayer" if name == "hopper" else "sierra2_4a"  # Hopper는 화면 대부분이 움직이는 바닥 무늬라 bayer가 훨씬 작다
        p = frames_to_gif(frames, OUT / f"{name}.gif", fps=fps, width=width, dither=dither)
        print(f"{name}: returns {[round(r[0][0], 1) for r in res]} → seed {seed} return {ret:.1f} len {length} | "
              f"{len(frames)} frames @ {fps:g} fps → {p.name} {p.stat().st_size // 1024} KB", flush=True)


if __name__ == "__main__":
    main()
