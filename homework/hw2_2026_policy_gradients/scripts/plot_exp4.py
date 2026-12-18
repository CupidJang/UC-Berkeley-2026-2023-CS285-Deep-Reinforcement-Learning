"""HW2 Exp 4 그림: InvertedPendulum-v4 기본 설정 대 튜닝 설정(씨앗 여러 개). x축은 환경 스텝.

    bash tools/run.sh hw2_2026_policy_gradients scripts/plot_exp4.py
"""
from __future__ import annotations

import csv
import glob
from pathlib import Path

RUNS = Path(__file__).resolve().parents[3] / "runs" / "hw2_2026_policy_gradients" / "local"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TARGET, BUDGET = 1000, 100_000
DEFAULT = ("pendulum", [1], "-n 100 -b 5000 -eb 1000 (HW default)")
TUNED = ("pendulum_b1000_rtg_na_g0.95", [1, 2, 3, 4, 5], "-b 1000 -rtg -na --discount 0.95")
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C_TUNED, C_DEFAULT = "#2a78d6", "#eb6834"


def load(name: str, seed: int) -> tuple[list[int], list[float]] | None:
    dirs = sorted(glob.glob(f"{RUNS}/InvertedPendulum-v4_{name}_sd{seed}_*"))
    if not dirs:
        return None
    with open(Path(dirs[-1]) / "log.csv") as f:
        rows = list(csv.DictReader(f))
    return [int(r["Train_EnvstepsSoFar"]) for r in rows], [float(r["Eval_AverageReturn"]) for r in rows]


def first_hit(x: list[int], y: list[float]) -> int | None:
    return next((x[i] for i, v in enumerate(y) if v >= TARGET), None)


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
    ax.set_xlabel("Environment steps (Train_EnvstepsSoFar)", color=INK_2, fontsize=9)
    ax.axhline(TARGET, color=INK_2, linewidth=1, linestyle=":", zorder=1)
    ax.axvline(BUDGET, color=INK_2, linewidth=1, linestyle=(0, (2, 2)), zorder=1)


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, facecolor=SURFACE)
    summary = [
        f"| 설정 | 씨앗 | 총 환경 스텝 | Eval이 처음 {TARGET}에 닿은 스텝 | {BUDGET // 1000}k 안에서 {TARGET}을 찍은 반복 수 | {BUDGET // 1000}k 안 Eval 최대 | 마지막 10반복 Eval 평균 |",
        "|---|---|---|---|---|---|---|",
    ]
    tuned = {s: load(TUNED[0], s) for s in TUNED[1]}
    tuned = {s: v for s, v in tuned.items() if v is not None}
    hits = {s: first_hit(*v) for s, v in tuned.items()}
    best = min((s for s in hits if hits[s] is not None), key=lambda s: hits[s], default=None)
    for (name, seeds, _), data in ((DEFAULT, {s: load(DEFAULT[0], s) for s in DEFAULT[1]}), (TUNED, tuned)):
        for s, v in data.items():
            if v is None:
                continue
            x, y = v
            hit = first_hit(x, y)
            within = [yy for xx, yy in zip(x, y) if xx <= BUDGET]
            mark = " (최선)" if name == TUNED[0] and s == best else ""
            summary.append(
                f"| `{name}` | {s}{mark} | {x[-1]:,} | {f'{hit:,}' if hit is not None else '-'} | "
                f"{sum(yy >= TARGET for yy in within)} | {max(within):.0f} | {sum(y[-10:]) / len(y[-10:]):.0f} |"
            )
    for ax, xmax in zip(axes, (None, 120_000)):
        style(ax)
        for s, (x, y) in tuned.items():
            if s != best:
                ax.plot(x, y, color=C_TUNED, linewidth=0.9, alpha=0.35, zorder=2)
        if best is not None:
            x, y = tuned[best]
            ax.plot(x, y, color=C_TUNED, linewidth=2, zorder=4, label=f"tuned, best seed ({best}): {TUNED[2]}")
        others = [s for s in tuned if s != best]
        if others:
            ax.plot([], [], color=C_TUNED, linewidth=0.9, alpha=0.35, label=f"tuned, other seeds ({', '.join(map(str, others))})")
        dflt = load(DEFAULT[0], DEFAULT[1][0])
        if dflt is not None:
            ax.plot(*dflt, color=C_DEFAULT, linewidth=2, linestyle=(0, (4, 2)), zorder=3, label=f"default: {DEFAULT[2]}")
        if xmax is not None:
            ax.set_xlim(0, xmax)
    axes[0].set_title("All steps", color=INK, fontsize=11, loc="left")
    axes[1].set_title("Zoom: first 120k steps (vertical line: 100k budget)", color=INK, fontsize=11, loc="left")
    axes[0].set_ylabel("Eval average return", color=INK_2, fontsize=9)
    axes[1].text(2000, TARGET - 15, f"max {TARGET}", color=INK_2, fontsize=8, ha="left", va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("InvertedPendulum-v4: default vs tuned (seed 1 default, 5 seeds tuned)", color=INK, fontsize=12, x=0.01, ha="left", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    Path("figures").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    fig.savefig("figures/exp4_pendulum.png", dpi=150, facecolor=SURFACE)
    Path("results/exp4_summary.md").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    print("저장: figures/exp4_pendulum.png, results/exp4_summary.md")


if __name__ == "__main__":
    main()
