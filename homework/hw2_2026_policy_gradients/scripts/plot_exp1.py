"""HW2 Exp 1 그림: 작은 배치(-b 1000)와 큰 배치(-b 4000)의 학습 곡선. x축은 환경 스텝(Train_EnvstepsSoFar).

    bash tools/run.sh hw2_2026_policy_gradients scripts/plot_exp1.py
"""
from __future__ import annotations

import csv
import glob
from pathlib import Path

RUNS = Path(__file__).resolve().parents[3] / "runs" / "hw2_2026_policy_gradients" / "local"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
CONFIGS = [  # (접미사, 라벨, 색, 선 모양)
    ("", "trajectory return", "#2a78d6", (0, (4, 2))),
    ("_rtg", "reward-to-go", "#eb6834", (0, (4, 2))),
    ("_na", "trajectory return + norm", "#1baf7a", "-"),
    ("_rtg_na", "reward-to-go + norm", "#eda100", "-"),
]
PANELS = [("cartpole", "Small batch (-b 1000)"), ("cartpole_lb", "Large batch (-b 4000)")]


def load(name: str) -> list[dict[str, str]]:
    dirs = sorted(glob.glob(f"{RUNS}/CartPole-v0_{name}_sd1_*"))
    if not dirs:
        raise SystemExit(f"실행 결과가 없다: exp/CartPole-v0_{name}_sd1_*")
    with open(Path(dirs[-1]) / "log.csv") as f:
        return list(csv.DictReader(f))


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, facecolor=SURFACE)
    summary = ["| 실행 | Eval이 처음 200에 닿은 반복 | 그때 환경 스텝 | 마지막 10반복 Eval 평균 | 총 환경 스텝 |", "|---|---|---|---|---|"]
    for ax, (prefix, title) in zip(axes, PANELS):
        style(ax)
        ax.axhline(200, color=INK_2, linewidth=1, linestyle=":", zorder=1)
        for suffix, label, color, ls in CONFIGS:
            rows = load(prefix + suffix)
            x = [int(r["Train_EnvstepsSoFar"]) for r in rows]
            y = [float(r["Eval_AverageReturn"]) for r in rows]
            ax.plot(x, y, color=color, linestyle=ls, linewidth=2, label=label, zorder=2)
            hit = next((i for i, v in enumerate(y) if v >= 200), None)
            summary.append(
                f"| `{prefix + suffix}` | {hit if hit is not None else '-'} | "
                f"{x[hit] if hit is not None else '-'} | {sum(y[-10:]) / 10:.1f} | {x[-1]} |"
            )
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Environment steps (Train_EnvstepsSoFar)", color=INK_2, fontsize=9)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
        ax.text(ax.get_xlim()[1], 203, "max 200", color=INK_2, fontsize=8, ha="right", va="bottom")
    axes[0].set_ylabel("Eval average return", color=INK_2, fontsize=9)
    axes[0].set_ylim(0, 215)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("CartPole-v0 policy gradient, seed 1", color=INK, fontsize=12, x=0.01, ha="left", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    Path("figures").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    fig.savefig("figures/exp1_cartpole.png", dpi=150, facecolor=SURFACE)
    Path("results/exp1_summary.md").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    print("저장: figures/exp1_cartpole.png, results/exp1_summary.md")


if __name__ == "__main__":
    main()
