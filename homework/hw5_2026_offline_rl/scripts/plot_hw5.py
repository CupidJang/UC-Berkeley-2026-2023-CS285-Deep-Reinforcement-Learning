"""HW5(2026) 결과 그림. Kaggle에서 회수한 runs/hw5_2026_offline_rl/kaggle_hw5_*/exp/<group>/<exp_name>/{eval,train}.csv(저장소 맨 위 기준)를 읽는다.

    bash tools/run.sh hw5_2026_offline_rl scripts/plot_hw5.py
"""
from __future__ import annotations

import csv
import glob
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "homework" / "hw5_2026_offline_rl" / "figures"
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"  # 범주 색 1·2번
RAMPS = {  # α 작음 → 큼 (한 색상, 밝음 → 어두움)
    3: ["#8fbbef", "#2a78d6", "#0c3463"],
    4: ["#6fa6e6", "#2a78d6", "#1b569e", "#0c3463"],
}
N_EVAL = 25

CUBE = "cube-single-play-singletask-task1-v0"
SOC = "antsoccer-arena-navigate-singletask-task1-v0"
SHORT = {CUBE: "cube-single", SOC: "antsoccer-arena"}
# 문제: (agent, 이름, α 뜻, {과제: (α 후보, 가장 좋은 α, PDF 기준)})
# 가장 좋은 α: 1M 성공률이 가장 높은 것, 같으면 50만–100만 평균이 높은 것.
PARTS = {
    "q1": ("sacbc", "SAC+BC", "BC coefficient α", {CUBE: ([30, 100, 300, 1000], 100, 0.75), SOC: ([1, 3, 10, 30], 3, 0.05)}),
    "q2": ("iql", "IQL", "inverse temperature α", {CUBE: ([1, 3, 10], 1, 0.60), SOC: ([1, 3, 10], 10, 0.05)}),
    "q3": ("fql", "FQL", "distillation coefficient α",
           {CUBE: ([30, 100, 300, 1000], 300, 0.80), SOC: ([1, 3, 10, 30], 10, 0.30)}),
}
PART_NO = {"q1": 1, "q2": 2, "q3": 3}
MSE_KEY = {"sacbc": "actor/mse", "iql": "actor/mse", "fql": "onestep_actor/mse"}  # FQL은 one-step 정책의 MSE
TARGET_KIND = {("q3", SOC): "best within 1M"}  # 나머지는 "at 1M"


def ytop(target: float, peak: float) -> float:
    return 1.05 if target > 0.5 or peak > 0.42 else 0.45


def run_dir(group: str, agent: str, env: str, alpha: float) -> Path:
    """같은 run이 여러 세션 폴더에 있으면(끊겨서 이어 돌린 경우) 가장 늦은 세션 것을 쓴다."""
    name = f"sd0_{agent}_{env}_a{float(alpha)}"
    hits = sorted(glob.glob(str(ROOT / "runs" / "hw5_2026_offline_rl" / "kaggle_hw5_*" / "exp" / group / name / "eval.csv")))
    if not hits:
        raise FileNotFoundError(name)
    return Path(hits[-1]).parent


def read_csv(path: Path, key: str) -> tuple[list[int], list[float]]:
    xs, ys = [], []
    for row in csv.DictReader(open(path)):
        if row.get(key) not in (None, ""):
            xs.append(int(float(row["step"])))
            ys.append(float(row[key]))
    return xs, ys


def smooth(ys: list[float], k: int = 5) -> list[float]:
    return [sum(ys[max(0, i - k + 1): i + 1]) / len(ys[max(0, i - k + 1): i + 1]) for i in range(len(ys))]


def late_mean(xs: list[int], ys: list[float], start: int = 500_000) -> float:
    vals = [y for x, y in zip(xs, ys) if x >= start]
    return sum(vals) / len(vals)


def style(ax, ylabel: str, percent: bool = True) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.set_xlabel("Training steps", color=INK_2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else (f"{v / 1e3:g}K" if v else "0"))
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))


def plot_best(part: str) -> None:
    agent, name, _, tasks = PARTS[part]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE)
    for ax, (env, (_, best, target)) in zip(axes, tasks.items()):
        style(ax, f"Success rate ({N_EVAL} eval episodes)")
        xs, ys = read_csv(run_dir(part, agent, env, best) / "eval.csv", "eval/success_rate")
        se = [math.sqrt(p * (1 - p) / N_EVAL) for p in ys]
        ax.fill_between(xs, [max(0, p - s) for p, s in zip(ys, se)], [min(1, p + s) for p, s in zip(ys, se)],
                        color=BLUE, alpha=0.15, linewidth=0, label="±1 binomial SE")
        ax.plot(xs, ys, color=BLUE, linewidth=2, marker="o", markersize=4.5, label=f"{name}, α = {best}")
        kind = TARGET_KIND.get((part, env), "at 1M")
        ax.axhline(target, color=INK_2, linestyle="--", linewidth=1.2, label=f"PDF target {target:.0%} {kind}")
        ax.set_title(f"{SHORT[env]} (α = {best}, seed 0)", color=INK, fontsize=10, loc="left")
        ax.set_ylim(0, ytop(target, max(ys)))
        ax.annotate(f"{ys[-1]:.0%}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(6, 0), va="center",
                    color=INK, fontsize=9)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower right" if target > 0.5 else "upper left")
    fig.suptitle(f"Part {PART_NO[part]}: best {name} agents (training steps vs. success rate)", color=INK, fontsize=11,
                 x=0.01, ha="left")
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{part}_best.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_alpha_sweep(part: str) -> None:
    agent, name, alpha_name, tasks = PARTS[part]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE)
    print(f"\n{name}")
    print("| 과제 | α | 1M 성공률 | 50만–100만 평균(6번) | 최고 | MSE(50만–100만) | Q 평균(50만–100만) |")
    print("|---|---|---|---|---|---|---|")
    for ax, (env, (alphas, best, target)) in zip(axes, tasks.items()):
        style(ax, f"Success rate ({N_EVAL} eval episodes)")
        peak = 0.0
        for alpha, color in zip(alphas, RAMPS[len(alphas)]):
            d = run_dir(part, agent, env, alpha)
            xs, ys = read_csv(d / "eval.csv", "eval/success_rate")
            ax.plot(xs, ys, color=color, linewidth=2.6 if alpha == best else 1.6, marker="o", markersize=4,
                    label=f"{alpha}" + (" (best)" if alpha == best else ""))
            peak = max(peak, max(ys))
            mx, mse = read_csv(d / "train.csv", MSE_KEY[agent])
            qx, q = read_csv(d / "train.csv", "critic/q_mean")
            print(f"| {SHORT[env]} | {alpha} | {ys[-1]:.2f} | {late_mean(xs, ys):.2f} | {max(ys):.2f} | "
                  f"{late_mean(mx, mse):.4f} | {late_mean(qx, q):.1f} |")
        ax.axhline(target, color=INK_2, linestyle="--", linewidth=1.2,
                   label=f"PDF target {target:.0%}" + (" (best)" if (part, env) in TARGET_KIND else ""))
        ax.set_ylim(0, ytop(target, peak))
        ax.set_title(f"{SHORT[env]}: effect of the {alpha_name} (seed 0)", color=INK, fontsize=10, loc="left")
        loc, ncol, anchor = ("lower center", 3, None) if target > 0.5 else ("upper left", 2, None)
        if (part, env) == ("q3", CUBE):  # α = 30 곡선이 아래쪽을 지나서, 비어 있는 가운데(30–80%)로
            loc, ncol, anchor = "center", 2, (0.52, 0.6)
        ax.legend(title="α", frameon=False, fontsize=8, title_fontsize=8, labelcolor=INK_2, loc=loc, ncol=ncol,
                  bbox_to_anchor=anchor)
    fig.suptitle(f"Part {PART_NO[part]}: {name} with different {alpha_name} values", color=INK, fontsize=11,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / f"{part}_alpha_sweep.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_sacbc_vs_iql() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE)
    for ax, env in zip(axes, (CUBE, SOC)):
        style(ax, f"Success rate ({N_EVAL} eval episodes)")
        for part, color in (("q1", BLUE), ("q2", ORANGE)):
            agent, name, _, tasks = PARTS[part]
            best = tasks[env][1]
            xs, ys = read_csv(run_dir(part, agent, env, best) / "eval.csv", "eval/success_rate")
            ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=4.5, label=f"{name} (α = {best})")
        ax.set_ylim(0, 1.05 if env == CUBE else 0.45)
        ax.set_title(f"{SHORT[env]}: best run of each method (seed 0)", color=INK, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower right" if env == CUBE else "upper left")
    fig.suptitle("SAC+BC vs. IQL: best agents on each task", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "q2_sacbc_vs_iql.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_q1_cube_diagnostics() -> None:
    alphas, best, _ = PARTS["q1"][3][CUBE]
    short = SHORT[CUBE]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE)
    panels = [("actor/mse", "Actor MSE to dataset action (5-point mean)", "distance to the data (from 50K)", 50_000),
              ("critic/q_mean", "Mean Q(s, a) on training batch (5-point mean)", "Q value of dataset actions", 0)]
    for ax, (key, ylabel, title, start) in zip(axes, panels):
        style(ax, ylabel, percent=False)
        for alpha, color in zip(alphas, RAMPS[4]):
            xs, ys = read_csv(run_dir("q1", "sacbc", CUBE, alpha) / "train.csv", key)
            ys = smooth(ys)
            keep = [i for i, x in enumerate(xs) if x >= start]
            ax.plot([xs[i] for i in keep], [ys[i] for i in keep], color=color,
                    linewidth=2.6 if alpha == best else 1.6, label=f"{alpha}" + (" (best)" if alpha == best else ""))
        ax.set_title(f"{short}: {title}", color=INK, fontsize=10, loc="left")
    axes[1].legend(title="α", frameon=False, fontsize=8, title_fontsize=8, labelcolor=INK_2, loc="lower right", ncol=2)
    fig.suptitle("Part 1 diagnostics: larger α keeps the policy closer to the data and the Q values lower",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "q1_cube_diagnostics.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    for part in ("q1", "q2", "q3"):
        plot_best(part)
        plot_alpha_sweep(part)
    plot_q1_cube_diagnostics()
    plot_sacbc_vs_iql()
