"""README용 GIF: 과제마다 FQL(Part 3에서 가장 좋은 방법)의 저장된 에이전트(`exp/q3/<과제>/agent.pt`)로 에피소드를 그린다.

    MUJOCO_GL=egl bash tools/run.sh hw5_2026_offline_rl scripts/make_videos.py [cube antsoccer]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np  # noqa: E402
import ogbench  # noqa: E402
import torch  # noqa: E402

import configs  # noqa: E402
from agents import agents  # noqa: E402
from infrastructure import pytorch_util as ptu  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "tools"))
from make_gif import frames_to_gif  # noqa: E402

# 이름: (run 폴더, 렌더 크기, 프레임 건너뛰기, GIF fps, 찾을 seed 수, 이어 붙일 성공 에피소드 수)
TASKS = {
    "cube": (HERE.parents[1] / "runs/hw5_2026_offline_rl/local/q3/cube-single", 400, 2, 25, 5, 3),  # 한 에피소드가 약 60 step이라 3개를 잇는다
    "antsoccer": (HERE.parents[1] / "runs/hw5_2026_offline_rl/local/q3/antsoccer-arena", 400, 4, 25, 20, 1),
}
OUT = HERE / "figures" / "videos"


def load(run: Path, size: int):
    f = json.loads((run / "flags.json").read_text())
    kw = {k: v for k, v in f["agent_kwargs"].items() if k in ("alpha", "expectile", "flow_steps", "discount",
                                                              "target_update_rate")}
    cfg = configs.configs[f["agent"]](f["env_name"], **kw)
    env = ogbench.make_env_and_datasets(f["env_name"], env_only=True, width=size, height=size)
    agent = agents[f["agent"]](env.observation_space.shape, env.action_space.shape[-1], **cfg["agent_kwargs"])
    agent.load_state_dict(torch.load(run / "agent.pt", map_location="cpu"))
    return agent.eval(), env, f


class Follow:
    """antsoccer: 기본 카메라는 경기장 전체를 위에서 보여 개미·공이 몇 픽셀이다. 개미·공·목표가 다 들어오게
    매 프레임 카메라 중심과 거리를 맞춘다(지수 평균으로 부드럽게, 약간 비스듬히)."""

    def __init__(self, env, rate=0.08):
        self.u, self.rate, self.cam = env.unwrapped, rate, env.unwrapped.custom_camera
        self.cam.elevation, self.center, self.dist = -75, None, None

    def __call__(self):
        agent_xy, ball_xy = self.u.get_agent_ball_xy()
        pts = np.stack([agent_xy, ball_xy, np.asarray(self.u.cur_goal_xy)])
        lo, hi = pts.min(0), pts.max(0)
        center, dist = (lo + hi) / 2, 1.4 * (float((hi - lo).max()) + 5.0)  # fovy 45°: 보이는 폭 ≈ 0.83 × 거리
        if self.center is None:
            self.center, self.dist = center, dist
        self.center = self.center + self.rate * (center - self.center)
        self.dist = self.dist + self.rate * (dist - self.dist)
        self.cam.lookat[:2], self.cam.distance = self.center, self.dist


@torch.no_grad()
def rollout(agent, env, seed, skip=0, follow=False):
    torch.manual_seed(seed)
    ob, _ = env.reset(seed=seed)
    frames, t, success = [], 0, False
    cam = Follow(env) if (skip and follow) else None
    if skip:
        if cam:
            cam()
        frames.append(env.render())
    while True:
        ob, r, term, trunc, info = env.step(agent.get_action(ob))
        t += 1
        success = success or bool(info.get("success", False))
        if cam:
            cam()
        if skip and t % skip == 0:
            frames.append(env.render())
        if term or trunc:
            break
    return success, t, frames


def main():
    ptu.init_gpu(use_gpu=False)
    for name in sys.argv[1:] or list(TASKS):
        run, size, skip, fps, n_seeds, n_show = TASKS[name]
        agent, env, f = load(run, size)
        res = [(s, *rollout(agent, env, s)[:2]) for s in range(n_seeds)]
        print(name, f["agent"], "α", f["agent_kwargs"]["alpha"], "| seed:(성공, 길이)", [(s, int(ok), n) for s, ok, n in res],
              flush=True)
        # 렌더링하며 다시 돌리면 결과가 달라질 수 있어
        # 실제로 성공한 에피소드만 모은다
        frames, shown = [], 0
        for seed in [s for s, ok, _ in res if ok] + [s for s, ok, _ in res if not ok]:
            ok, length, fr = rollout(agent, env, seed, skip, follow=(name == "antsoccer"))
            print(f"{name}: seed {seed} (렌더) 성공 {ok} 길이 {length}", flush=True)
            if ok:
                frames += fr + [fr[-1]] * (fps // 2)  # 에피소드 끝 장면 0.5초
                shown += 1
            del fr
            if shown >= n_show:
                break
        p = frames_to_gif(frames, OUT / f"{name}_fql.gif", fps=fps, width=size)
        print(f"{name}: {len(frames)} frames @ {fps} fps → {p.name} {p.stat().st_size // 1024} KB", flush=True)
        env.close()


if __name__ == "__main__":
    main()
