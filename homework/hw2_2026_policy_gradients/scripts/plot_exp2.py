"""HW2 Exp 2 그림: HalfCheetah의 (왼쪽) baseline 손실, (오른쪽) Eval 평균 return. x축은 환경 스텝.

    bash tools/run.sh hw2_2026_policy_gradients scripts/plot_exp2.py            # 씨앗 1
    SEED=2 bash tools/run.sh hw2_2026_policy_gradients scripts/plot_exp2.py
"""
from __future__ import annotations

import csv
import glob
import os
from pathlib import Path

RUNS = Path(__file__).resolve().parents[3] / "runs" / "hw2_2026_policy_gradients" / "local"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = os.environ.get("SEED", "1")
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
RUNS = [  # (exp 이름, 라벨, 색, 선 모양)
    ("cheetah_baseline", "baseline (-blr 0.01 -bgs 5)", "#2a78d6", "-"),
    ("cheetah", "no baseline", "#eb6834", (0, (4, 2))),
    ("cheetah_baseline_bgs1", "baseline, -bgs 1", "#1baf7a", (0, (1, 1.5))),
    ("cheetah_baseline_blr0.001", "baseline, -blr 0.001", "#eda100", (0, (6, 1.5, 1.5, 1.5))),
]


def load(name: str) -> list[dict[str, str]]:
    dirs = sorted(glob.glob(f"{RUNS}/HalfCheetah-v4_{name}_sd{SEED}_*"))
    if not dirs:
        raise SystemExit(f"실행 결과가 없다: exp/HalfCheetah-v4_{name}_sd{SEED}_*")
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
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    ax.set_xlabel("Environment steps (Train_EnvstepsSoFar)", color=INK_2, fontsize=9)


def main() -> None:
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11, 4.6), facecolor=SURFACE)
    style(ax_l)
    style(ax_r)
    summary = [
        "| 실행 | 마지막 Eval return | 마지막 10반복 Eval 평균 | Eval 최대 | baseline 손실 처음 → 마지막 |",
        "|---|---|---|---|---|",
    ]
    for name, label, color, ls in RUNS:
        rows = load(name)
        x = [int(r["Train_EnvstepsSoFar"]) for r in rows]
        ev = [float(r["Eval_AverageReturn"]) for r in rows]
        ax_r.plot(x, ev, color=color, linestyle=ls, linewidth=2, label=label)
        loss = "-"
        if rows[0].get("Baseline Loss"):
            bl = [float(r["Baseline Loss"]) for r in rows]
            ax_l.plot(x, bl, color=color, linestyle=ls, linewidth=2, label=label)
            loss = f"{bl[0]:.1f} → {bl[-1]:.1f}"
        summary.append(f"| `{name}` | {ev[-1]:.1f} | {sum(ev[-10:]) / 10:.1f} | {max(ev):.1f} | {loss} |")
    ax_r.axhline(300, color=INK_2, linewidth=1, linestyle=":", zorder=1)
    ax_r.text(ax_r.get_xlim()[0] + 8000, 310, "HW target 300", color=INK_2, fontsize=8, ha="left", va="bottom")
    ax_l.set_title("Baseline loss (critic MSE, last of -bgs steps)", color=INK, fontsize=11, loc="left")
    ax_r.set_title("Eval average return", color=INK, fontsize=11, loc="left")
    handles, labels = ax_r.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(f"HalfCheetah-v4, -rtg --discount 0.95 -lr 0.01, seed {SEED}", color=INK, fontsize=12, x=0.01, ha="left", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    Path("figures").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    suffix = "" if SEED == "1" else f"_sd{SEED}"
    fig.savefig(f"figures/exp2_cheetah{suffix}.png", dpi=150, facecolor=SURFACE)
    Path(f"results/exp2_summary{suffix}.md").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    print(f"저장: figures/exp2_cheetah{suffix}.png, results/exp2_summary{suffix}.md")


if __name__ == "__main__":
    main()
