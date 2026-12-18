"""HW3 2.5 그림: MsPacman double-Q DQN의 train return과 eval return을 한 축에.

    bash tools/run.sh hw3_2026_dqn_sac scripts/plot_dqn_mspacman.py
"""
from __future__ import annotations

import csv
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
TARGET, WINDOW = 1500, 20
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C_EVAL, C_TRAIN = "#2a78d6", "#eb6834"


def main() -> None:
    hits = sorted(glob.glob(str(ROOT / "runs" / "hw3_2026_dqn_sac" / "kaggle_hw3_pacman_sd*" / "jobs" / "*" / "exp" / "MsPacman_dqn_sd*" / "log.csv")))
    if not hits:
        raise SystemExit("no MsPacman log.csv under runs/")
    with open(hits[-1]) as f:
        rows = list(csv.DictReader(f))
    ev = [(int(float(r["step"])), float(r["Eval_AverageReturn"])) for r in rows if r.get("Eval_AverageReturn")]
    tr = [(int(float(r["step"])), float(r["Train_EpisodeReturn"])) for r in rows if r.get("Train_EpisodeReturn")]
    ma = [sum(v for _, v in tr[max(0, i - WINDOW + 1): i + 1]) / len(tr[max(0, i - WINDOW + 1): i + 1]) for i in range(len(tr))]

    fig, ax = plt.subplots(figsize=(8.2, 4.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.set_xlabel("Environment steps", color=INK_2, fontsize=9)
    ax.set_ylabel("Episode return (game score)", color=INK_2, fontsize=9)

    ax.scatter([s for s, _ in tr], [v for _, v in tr], s=5, color=C_TRAIN, alpha=0.18, linewidths=0, zorder=2)
    ax.plot([s for s, _ in tr], ma, color=C_TRAIN, linewidth=2, zorder=3, label=f"train return (ε-greedy, {WINDOW}-episode moving average; dots = episodes)")
    ax.plot([s for s, _ in ev], [v for _, v in ev], color=C_EVAL, linewidth=2, marker="o", markersize=2.5, zorder=4, label="eval return (greedy, mean of 10 episodes)")
    ax.axhline(TARGET, color=INK_2, linewidth=1, linestyle=":", zorder=1)
    for x, txt in ((20000, "ε = 1 until 20k"), (500000, "ε = 0.01 from 500k")):
        ax.axvline(x, color=INK_2, linewidth=1, linestyle=(0, (2, 2)), zorder=1)
        ax.text(x + 8000, ax.get_ylim()[1] * 0.97, txt, color=INK_2, fontsize=8, va="top")
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.9), labelcolor=INK_2)
    ax.set_title("MsPacman double-Q DQN: train vs eval return", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    out = ROOT / "homework" / "hw3_2026_dqn_sac" / "figures" / "dqn_mspacman.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    hit = next((s for s, v in ev if v >= TARGET), None)
    print(f"evals {len(ev)}, train episodes {len(tr)}, first eval mean >= {TARGET} at {hit}, max eval mean {max(v for _, v in ev):.0f} -> {out}")


if __name__ == "__main__":
    main()
