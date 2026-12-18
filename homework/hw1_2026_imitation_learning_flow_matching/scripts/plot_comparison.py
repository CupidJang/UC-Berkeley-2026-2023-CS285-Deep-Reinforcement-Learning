"""MSE 대 flow 비교 그림: (왼쪽) 학습 중 평가 보상, (오른쪽) flow 추론 Euler 스텝 수에 따른 보상.

    bash tools/run.sh hw1_2026_imitation_learning_flow_matching scripts/plot_comparison.py
"""
from __future__ import annotations

import csv
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUNS = {"mse": "fuadt0v5", "flow": "55dyjyr9"}
MSE_EVAL = 0.664  # 70k 체크포인트 재평가(결정적이라 W&B 값과 같다)
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLOR = {"mse": "#2a78d6", "flow": "#eb6834"}
MARKER = {"mse": "o", "flow": "s"}  # 색에만 기대지 않게 모양도 다르게
LABEL = {"mse": "MSE", "flow": "Flow matching"}


def eval_curve(run: str) -> tuple[list[int], list[float]]:
    xs, ys = [], []
    with Path(f"results/{run}_history.csv").open() as f:
        for row in csv.DictReader(f):
            if row["eval/mean_reward"]:
                xs.append(int(row["step"])); ys.append(float(row["eval/mean_reward"]))
    return xs, ys


def parse_eval(path: str) -> dict[tuple[int, int], float]:
    """'== num_steps=N (seed S) ==' 다음 줄의 평균 최대 보상을 {(N, S): 값}으로."""
    out, key = {}, None
    for line in Path(path).read_text().splitlines():
        if m := re.match(r"== num_steps=(\d+) \(seed (\d+)\) ==", line):
            key = (int(m[1]), int(m[2]))
        elif key and (m := re.match(r"평균 최대 보상: ([\d.]+)", line)):
            out[key] = float(m[1]); key = None
    return out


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
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, facecolor=SURFACE,
                                 gridspec_kw={"width_ratios": [1.35, 1]})
    for ax in (a1, a2):
        style(ax)

    # 왼쪽: 학습 중 평가 보상
    for pol, run in RUNS.items():
        xs, ys = eval_curve(run)
        a1.plot(xs, ys, color=COLOR[pol], linewidth=2, marker=MARKER[pol], markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=2, label=LABEL[pol])
        a1.annotate(f"{LABEL[pol]} {ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    for tgt, name in ((0.5, "MSE target 0.5"), (0.7, "flow target 0.7")):
        a1.axhline(tgt, color=INK_2, linewidth=1, linestyle="--")
        a1.text(500, tgt + 0.012, name, color=INK_2, fontsize=8.5, va="bottom")
    a1.set_xlim(0, 90_000)
    a1.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    a1.set_xlabel("training step", color=INK_2)
    a1.set_ylabel("mean of per-episode max reward (100 episodes)", color=INK_2)
    a1.set_ylim(0, 1)
    a1.set_title("Eval reward during training (W&B, every 10k steps)", loc="left", fontsize=10, color=INK)
    a1.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK)

    # 오른쪽: flow 추론 스텝 수 (75.6k 체크포인트)
    sweep = parse_eval("results/flow_nsteps_eval.txt")
    seeds = parse_eval("results/flow_seeds_eval.txt")
    ns = sorted(n for n, s in sweep if s == 0)
    a2.plot(ns, [sweep[(n, 0)] for n in ns], color=COLOR["flow"], linewidth=2, marker=MARKER["flow"],
            markersize=7, markeredgecolor=SURFACE, markeredgewidth=2, label="Flow, noise seed 0")
    at10 = [sweep[(10, 0)]] + [v for (n, s), v in seeds.items() if n == 10]
    mu, sd = statistics.mean(at10), statistics.stdev(at10)
    a2.errorbar([10], [mu], yerr=[[mu - min(at10)], [max(at10) - mu]], fmt="none", ecolor=INK_2,
                elinewidth=1.5, capsize=4, label=f"n=10, seeds 0–2: range")
    a2.annotate(f"n=10, {len(at10)} seeds\n{mu:.3f} ± {sd:.3f}", (10, max(at10)), xytext=(0, 10),
                textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    a2.axhline(MSE_EVAL, color=COLOR["mse"], linewidth=1.5, linestyle="--", label="MSE (deterministic)")
    a2.text(1.03, MSE_EVAL + 0.012, f"MSE {MSE_EVAL:.3f}", color=INK_2, fontsize=8.5, va="bottom")
    a2.annotate(f"n=1: {sweep[(1, 0)]:.3f}\n(collapses to the mean)", (1, sweep[(1, 0)]), xytext=(8, -26),
                textcoords="offset points", fontsize=8.5, color=INK)
    a2.set_xscale("log")
    a2.set_xticks(ns)
    a2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    a2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a2.set_xlim(0.85, 26)
    a2.set_xlabel("Euler integration steps n at inference (log scale)", color=INK_2)
    a2.set_title("Flow: inference steps (checkpoint 75.6k)", loc="left", fontsize=10, color=INK)
    a2.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK)

    fig.suptitle("HW1: MSE vs flow matching on Push-T (action chunk K = 8)", x=0.01, ha="left",
                 fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout()
    out = Path("figures/mse_vs_flow.png")
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"saved {out}  (n=10 seeds: {at10}, mean {mu:.3f}, sd {sd:.3f})")


if __name__ == "__main__":
    main()
