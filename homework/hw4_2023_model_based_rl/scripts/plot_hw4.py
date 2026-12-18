"""HW4(2023) 결과 그림. Kaggle에서 회수한 runs/hw4_2023_model_based_rl/kaggle_hw4_*/jobs/<job>/scalars.json(저장소 맨 위 기준)을 읽는다.

    bash tools/run.sh hw4_2023_model_based_rl scripts/plot_hw4.py
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "homework" / "hw4_2023_model_based_rl" / "figures"
SURFACE, INK, INK_2, GRID, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#d9d8d3"
BLUE = "#2a78d6"
RAMP = ["#8fbbef", "#2a78d6", "#0c3463"]  # 작음 → 기본 → 큼 (한 색상, 밝음 → 어두움)

P4 = [  # (칸 제목, [(라벨, job)]: 작음 → 기본 → 큼)
    ("Ensemble size", [("1", "ens1"), ("3 (default)", "base"), ("5", "ens5")]),
    ("Candidate action sequences", [("100", "seq100"), ("1000 (default)", "base"), ("3000", "seq3000")]),
    ("Planning horizon", [("5", "h5"), ("10 (default)", "base"), ("20", "h20")]),
]

P3 = [  # (job, 제목, PDF 기대 범위)
    ("obs", "obstacles-cs285-v0", (-25, -20)),
    ("rea", "reacher-cs285-v0", (-300, -250)),
    ("chee", "cheetah-cs285-v0 (horizon 15)", (250, 350)),
]


def load(folder_glob: str, job: str) -> dict | None:
    hits = sorted(glob.glob(str(ROOT / "runs" / "hw4_2023_model_based_rl" / folder_glob / "jobs" / job / "scalars.json")))
    if not hits:
        return None
    d = json.load(open(hits[-1]))
    return next(iter(d.values()))


def series(run: dict, key: str) -> list[float]:
    return [v[1] if isinstance(v, (list, tuple)) else v for v in run.get(key, [])]


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.set_xlabel("Iteration", color=INK_2, fontsize=9)


def plot_p3() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor=SURFACE)
    print("| 환경 | 회차 | 마지막 | 최고 | 뒤 절반 평균 | PDF 기대 |")
    print("|---|---|---|---|---|---|")
    for ax, (job, title, (lo, hi)) in zip(axes, P3):
        style(ax)
        run = load("kaggle_hw4_p3_*", job)
        if run is None:
            continue
        y, s = series(run, "eval_return"), series(run, "eval/return_std")
        x = list(range(len(y)))
        ax.axhspan(lo, hi, color=BAND, alpha=0.6, zorder=0, label="PDF expected range")
        ax.fill_between(x, [a - b for a, b in zip(y, s)], [a + b for a, b in zip(y, s)], color=BLUE, alpha=0.15,
                        linewidth=0, label="±1 std over eval episodes")
        ax.plot(x, y, color=BLUE, linewidth=2, marker="o", markersize=4, label="eval return (mean)")
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_ylabel("Eval return", color=INK_2, fontsize=9)
        half = y[len(y) // 2:]
        print(f"| {title} | {len(y)} | {y[-1]:.1f} | {max(y):.1f} | {sum(half) / len(half):.1f} | {lo}~{hi} |")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower right")
    fig.suptitle("Problem 3: MBRL with on-policy data (random-shooting MPC, ensemble of 3)", color=INK, fontsize=11,
                 x=0.01, ha="left")
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "p3_returns.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_p4() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor=SURFACE, sharey=True)
    print("| 하이퍼파라미터 | 값 | 마지막 | 최고 | 뒤 절반 평균 | 걸린 시간(분) |")
    print("|---|---|---|---|---|---|")
    for ax, (title, runs) in zip(axes, P4):
        style(ax)
        for (label, job), color in zip(runs, RAMP):
            run = load("kaggle_hw4_p4_*", job)
            if run is None:
                continue
            y = series(run, "eval_return")
            ax.plot(range(len(y)), y, color=color, linewidth=2.6 if "default" in label else 1.8, marker="o",
                    markersize=3.5, label=label)
            half = y[len(y) // 2:]
            wall = json.load(open(sorted(glob.glob(str(ROOT / "runs" / "hw4_2023_model_based_rl" / "kaggle_hw4_p4_*" / "summary.json")))[-1]))
            mins = next((j.get("wall_s", 0) / 60 for j in wall.get("jobs", []) if j.get("name") == job), float("nan"))
            print(f"| {title} | {label} | {y[-1]:.1f} | {max(y):.1f} | {sum(half) / len(half):.1f} | {mins:.0f} |")
        ax.set_title(f"Effect of {title.lower()}", color=INK, fontsize=10, loc="left")
        ax.legend(title=title, frameon=False, fontsize=8, title_fontsize=8, labelcolor=INK_2, loc="lower right")
    axes[0].set_ylabel("Eval return (mean of 10 episodes)", color=INK_2, fontsize=9)
    fig.suptitle("Problem 4: reacher-cs285-v0 ablations (random-shooting MPC, 15 iterations, one setting changed per run)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "p4_ablation.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_p5() -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.4), facecolor=SURFACE)
    style(ax)
    runs = [("random shooting (Problem 3)", "kaggle_hw4_p3_*", "chee", "#8a8984", "--"),
            ("CEM, 2 iterations", "kaggle_hw4_p5_*", "cem2", RAMP[0], "-"),
            ("CEM, 4 iterations", "kaggle_hw4_p5_*", "cem4", RAMP[2], "-")]
    print("| 방법 | 회차 0–4 eval_return | 4회차 |")
    print("|---|---|---|")
    for label, folder, job, color, ls in runs:
        run = load(folder, job)
        if run is None:
            continue
        y = series(run, "eval_return")
        ax.plot(range(len(y)), y, color=color, linestyle=ls, linewidth=2, marker="o", markersize=4, label=label)
        print(f"| {label} | {', '.join(f'{v:.0f}' for v in y[:5])} | {y[4]:.1f} |")
    ax.axhline(800, color=INK_2, linewidth=1, linestyle=":", zorder=1)
    ax.text(14, 800, "PDF: around 800 or higher (CEM)", color=INK_2, fontsize=8, va="bottom", ha="right")
    ax.set_ylabel("Eval return (mean of 10 episodes)", color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="center right")
    fig.suptitle("Problem 5: cheetah-cs285-v0, random shooting vs CEM (horizon 15, 1000 sequences, 5 elites)",
                 color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "p5_cem_vs_random.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_p6() -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.4), facecolor=SURFACE)
    style(ax)
    runs = [("rollout 0 (SAC only)", "r0", "#8a8984", "--"), ("rollout 1 (Dyna-style)", "r1", RAMP[0], "-"),
            ("rollout 10 (MBPO)", "r10", RAMP[2], "-")]
    print("| 롤아웃 길이 | eval_return 회차 0–9 | 처음 700 이상 회차 | 뒤 절반 평균 |")
    print("|---|---|---|---|")
    for label, job, color, ls in runs:
        run = load("kaggle_hw4_p6_*", job)
        if run is None:
            continue
        y = series(run, "eval_return")
        ax.plot(range(len(y)), y, color=color, linestyle=ls, linewidth=2, marker="o", markersize=4, label=label)
        hit = next((i for i, v in enumerate(y) if v >= 700), None)
        half = y[len(y) // 2:]
        print(f"| {label} | {', '.join(f'{v:.0f}' for v in y)} | {hit if hit is not None else '-'} | {sum(half) / len(half):.1f} |")
    ax.axhline(700, color=INK_2, linewidth=1, linestyle=":", zorder=1)
    ax.text(0, 700, " PDF: around 700 or higher (rollout 10)", color=INK_2, fontsize=8, va="bottom", ha="left")
    ax.set_xlabel("Iteration (5000 real environment steps each)", color=INK_2, fontsize=9)
    ax.set_ylabel("Eval return (mean of 10 episodes)", color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower right")
    fig.suptitle("Problem 6: cheetah-cs285-v0, MBPO rollout length (SAC: 2 critics, min backup, temperature 0.05)",
                 color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "p6_mbpo.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    plot_p3()
    plot_p4()
    plot_p5()
    plot_p6()
