"""HW3 2.4 그림: CartPole-v1 DQN. 왼쪽은 제출물(환경 스텝 대 eval return), 오른쪽은 Q 값 점검.

    bash tools/run.sh hw3_2026_dqn_sac scripts/plot_dqn_cartpole.py [--seed 1]
"""
from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path

RUNS = Path(__file__).resolve().parents[3] / "runs" / "hw3_2026_dqn_sac" / "local"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

GAMMA, TARGET_PERIOD, TARGET_RETURN = 0.99, 1000, 500
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C_1, C_2 = "#2a78d6", "#eb6834"


def load(seed: int) -> tuple[Path, list[dict]]:
    dirs = sorted(glob.glob(f"{RUNS}/CartPole-v1_dqn_sd{seed}_*"))
    if not dirs:
        raise SystemExit(f"no run: exp/CartPole-v1_dqn_sd{seed}_*")
    with open(Path(dirs[-1]) / "log.csv") as f:
        return Path(dirs[-1]), list(csv.DictReader(f))


def style(ax, ylabel: str) -> None:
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
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1)
    run, rows = load(p.parse_args().seed)

    ev = [r for r in rows if r.get("Eval_AverageReturn")]
    x = [int(float(r["step"])) for r in ev]
    avg = [float(r["Eval_AverageReturn"]) for r in ev]
    lo = [float(r["Eval_MinReturn"]) for r in ev]
    hi = [float(r["Eval_MaxReturn"]) for r in ev]
    tr = [r for r in rows if r.get("q_values")]
    xs = [int(float(r["step"])) for r in tr]
    q = [float(r["q_values"]) for r in tr]
    pred = [(1 - GAMMA ** (s // TARGET_PERIOD - 1)) / (1 - GAMMA) for s in xs]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURFACE)
    style(a1, "Eval return")
    a1.fill_between(x, lo, hi, color=C_1, alpha=0.15, linewidth=0)
    a1.plot(x, avg, color=C_1, linewidth=2, marker="o", markersize=4)
    a1.axhline(TARGET_RETURN, color=INK_2, linewidth=1, linestyle=":", zorder=1)
    a1.set_ylim(0, 530)
    a1.set_title("CartPole-v1 DQN: eval return (mean, min–max band)", color=INK, fontsize=10, loc="left")

    style(a2, "Mean Q(s, a) on sampled batch")
    a2.plot(xs, q, color=C_1, linewidth=2, label="logged q_values")
    a2.plot(xs, pred, color=C_2, linewidth=2, linestyle=(0, (4, 2)), label="(1 − γ^k)/(1 − γ), k = target copies")
    a2.axhline(1 / (1 - GAMMA), color=INK_2, linewidth=1, linestyle=":", zorder=1)
    a2.text(xs[0], 1 / (1 - GAMMA) - 6, "1/(1 − γ) = 100", color=INK_2, fontsize=8)
    a2.set_ylim(0, 105)
    a2.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK_2)
    a2.set_title("Q grows like k Bellman backups (one per target copy)", color=INK, fontsize=10, loc="left")

    fig.tight_layout()
    out = Path("figures/dqn_cartpole.png")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    hit = next((s for s, a in zip(x, avg) if a >= TARGET_RETURN), None)
    print(f"{run}: evals {len(x)}, first mean eval >= {TARGET_RETURN} at {hit}, max mean eval {max(avg):.0f} -> {out}")


if __name__ == "__main__":
    main()
