"""HW3 2.5·2.6 그림: LunarLander-v2 double-Q DQN.

    bash tools/run.sh hw3_2026_dqn_sac scripts/plot_dqn_lunarlander.py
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
TARGET = 200
YMIN, YMAX = -400, 320
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
RUNS = {
    1000: ("LunarLander-v2_dqn_sd1_*", "#2a78d6"),
    2000: ("LunarLander-v2_dqn_tup2000_sd1_*", "#eb6834"),
    3000: ("LunarLander-v2_dqn_tup3000_sd1_*", "#1baf7a"),
    4000: ("LunarLander-v2_dqn_tup4000_sd1_*", "#eda100"),
}


def load(pattern: str) -> tuple[list[int], list[float]] | None:
    hits = sorted(glob.glob(str(ROOT / "runs" / "hw3_2026_dqn_sac" / "kaggle_hw3_*" / "jobs" / "*" / "exp" / pattern / "log.csv")))
    if not hits:
        return None
    with open(hits[-1]) as f:
        rows = [r for r in csv.DictReader(f) if r.get("Eval_AverageReturn")]
    return [int(float(r["step"])) for r in rows], [float(r["Eval_AverageReturn"]) for r in rows]


def style(ax) -> None:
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
    ax.set_ylabel("Eval return (mean of 10 episodes)", color=INK_2, fontsize=9)
    ax.axhline(TARGET, color=INK_2, linewidth=1, linestyle=":", zorder=1)
    ax.set_ylim(YMIN, YMAX)


def mark_clipped(ax, x: list[int], y: list[float], color: str, label_values: bool) -> None:
    low = [(s, v) for s, v in zip(x, y) if v < YMIN]
    if not low:
        return
    ax.scatter([s for s, _ in low], [YMIN + 12] * len(low), marker="v", s=28, color=color, zorder=3, clip_on=False)
    if label_values:
        vals = ", ".join(f"{v:.0f}" for _, v in low)
        ax.text(low[-1][0] + 22000, YMIN + 12, f"▼ below axis: {vals}", color=INK_2, fontsize=7.5, va="center")


def summary(period: int, x: list[int], y: list[float]) -> str:
    hit = next((s for s, v in zip(x, y) if v >= TARGET), None)
    last = y[-10:]
    return (f"| {period} | {x[-1]:,} | {f'{hit:,}' if hit is not None else '-'} | {sum(v >= TARGET for v in y)}/{len(y)} | "
            f"{max(y):.0f} | {sum(last) / len(last):.0f} |")


def main() -> None:
    data = {p: load(pat) for p, (pat, _) in RUNS.items()}
    out_dir = ROOT / "homework" / "hw3_2026_dqn_sac" / "figures"
    out_dir.mkdir(exist_ok=True)

    if data[1000] is not None:
        fig, ax = plt.subplots(figsize=(6.4, 4.2), facecolor=SURFACE)
        style(ax)
        ax.plot(*data[1000], color=RUNS[1000][1], linewidth=2, marker="o", markersize=3)
        mark_clipped(ax, *data[1000], RUNS[1000][1], label_values=True)
        ax.set_title("LunarLander-v2 double-Q DQN: eval return", color=INK, fontsize=10, loc="left")
        fig.tight_layout()
        fig.savefig(out_dir / "dqn_lunarlander.png", dpi=150, facecolor=SURFACE)

    have = {p: v for p, v in data.items() if v is not None}
    if len(have) > 1:
        fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor=SURFACE)
        style(ax)
        ends = sorted(((y[-1], p) for p, (x, y) in have.items()))
        label_y, prev = {}, None
        for v, p in ends:
            prev = v if prev is None else max(v, prev + 24)
            label_y[p] = prev
        for p, (x, y) in have.items():
            ax.plot(x, y, color=RUNS[p][1], linewidth=2, label=f"target_update_period = {p}")
            ax.text(x[-1] + 6000, label_y[p], str(p), color=INK_2, fontsize=8, va="center")
            mark_clipped(ax, x, y, RUNS[p][1], label_values=False)
        ax.set_xlim(right=max(v[0][-1] for v in have.values()) * 1.08)
        ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK_2)
        ax.set_title("LunarLander-v2 double-Q DQN: target network update period", color=INK, fontsize=10, loc="left")
        fig.tight_layout()
        fig.savefig(out_dir / "dqn_lunarlander_tup.png", dpi=150, facecolor=SURFACE)

    print(f"| target_update_period | 마지막 스텝 | eval이 처음 {TARGET} 이상인 스텝 | {TARGET} 이상인 평가 수 | eval 최대 | 마지막 10번 평균 |")
    print("|---|---|---|---|---|---|")
    for p, v in have.items():
        print(summary(p, *v))


if __name__ == "__main__":
    main()
