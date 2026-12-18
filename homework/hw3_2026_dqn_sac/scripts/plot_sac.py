"""HW3 3.4–3.6 그림: SAC 로그 값(eval return 등)을 환경 스텝에 대해.

    bash tools/run.sh hw3_2026_dqn_sac scripts/plot_sac.py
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
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
RETURN = ("Eval_AverageReturn", "Eval return (mean of 10 episodes)")
QVAL = ("q_values", "Mean Q on training batch")
TEMP = ("temperature", "Temperature (alpha)")
HC_FIXED = "kaggle_hw3_hc_sd12_*"
HC_AUTO = "kaggle_hw3_hc_autotune_*"
HC_SWEEP = "kaggle_hw3_hc_temp_sweep_*"
BLUE_RAMP = ["#a9cbf2", "#6fa6e6", "#2a78d6", "#1b569e", "#0c3463"]  # β 작음 → 큼 (한 색상, 밝음 → 어두움)

FIGURES = {
    "sac_halfcheetah.png": {
        "title": "HalfCheetah-v4 SAC (fixed temperature 0.1)",
        "panels": [(*RETURN, 6000)],
        "runs": [("seed 1", HC_FIXED, "hc_sd1"), ("seed 2", HC_FIXED, "hc_sd2")],
    },
    "sac_hopper_q.png": {
        "title": "Hopper-v4 SAC: single-Q vs clipped double-Q (seed 1)",
        "panels": [(*RETURN, 1500), (*QVAL, None)],
        "runs": [("single-Q", "kaggle_hw3_hopper_q_*", "hop_single"),
                 ("clipped double-Q", "kaggle_hw3_hopper_q_*", "hop_clip")],
    },
    "sac_halfcheetah_autotune.png": {
        "title": "HalfCheetah-v4 SAC: fixed temperature 0.1 vs auto-tuned (target entropy -6)",
        "panels": [(*RETURN, 6000), (*TEMP, None)],
        "runs": [("fixed 0.1, seed 1", HC_FIXED, "hc_sd1", 0, "-"), ("fixed 0.1, seed 2", HC_FIXED, "hc_sd2", 0, "--"),
                 ("auto, seed 1", HC_AUTO, "hc_at_sd1", 1, "-"), ("auto, seed 2", HC_AUTO, "hc_at_sd2", 1, "--")],
        "end_labels": False,
    },
    "sac_halfcheetah_temp_sweep.png": {
        "title": "HalfCheetah-v4 SAC: fixed temperature sweep vs auto-tuned (seed 1)",
        "panels": [(*RETURN, 6000)],
        "runs": [("fixed 0.01", HC_SWEEP, "hc_t0.01", BLUE_RAMP[0], "-"), ("fixed 0.05", HC_SWEEP, "hc_t0.05", BLUE_RAMP[1], "-"),
                 ("fixed 0.1", HC_FIXED, "hc_sd1", BLUE_RAMP[2], "-"), ("fixed 0.5", HC_SWEEP, "hc_t0.5", BLUE_RAMP[3], "-"),
                 ("fixed 1.0", HC_SWEEP, "hc_t1.0", BLUE_RAMP[4], "-"), ("auto-tuned", HC_AUTO, "hc_at_sd1", 1, "-")],
        "end_labels": False,
        "legend": {"loc": "upper left", "bbox_to_anchor": (0.02, 0.98)},  # 왼쪽 위(20만 스텝 전, 7000 이상)는 비어 있다
    },
}


def load(folder: str, job: str, col: str) -> tuple[list[int], list[float]] | None:
    hits = sorted(glob.glob(str(ROOT / "runs" / "hw3_2026_dqn_sac" / folder / "jobs" / job / "exp" / "*" / "log.csv")))
    if not hits:
        return None
    with open(hits[-1]) as f:
        rows = [r for r in csv.DictReader(f) if r.get(col)]
    if not rows:
        return None
    return [int(float(r["step"])) for r in rows], [float(r[col]) for r in rows]


def style(ax, ylabel: str, target: float | None) -> None:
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
    if target is not None:
        ax.axhline(target, color=INK_2, linewidth=1, linestyle=":", zorder=1)
        ax.text(0, target, f" {target:,}", color=INK_2, fontsize=8, va="bottom")


def summarize(name: str, label: str, col: str, x: list[int], y: list[float], target: float | None) -> None:
    hit = next((s for s, v in zip(x, y) if target is not None and v >= target), None)
    last = y[-10:]
    n_hit = f"{sum(v >= target for v in y)}/{len(y)}" if target is not None else "-"
    print(f"| {name} | {label} | {col} | {x[-1]:,} | {f'{hit:,}' if hit is not None else '-'} | {n_hit} | "
          f"{fmt(max(y))} | {fmt(sum(last) / len(last))} |")


def fmt(v: float) -> str:
    return f"{v:.0f}" if abs(v) >= 100 else f"{v:.3g}"


def main() -> None:
    out_dir = ROOT / "homework" / "hw3_2026_dqn_sac" / "figures"
    out_dir.mkdir(exist_ok=True)
    print("| 그림 | 실행 | 값 | 마지막 스텝 | 처음 목표 이상 | 목표 이상 기록 수 | 최대 | 마지막 10개 평균 |")
    print("|---|---|---|---|---|---|---|---|")
    for name, spec in FIGURES.items():
        panels = spec["panels"]
        runs = [r if len(r) == 5 else (*r, i, "-") for i, r in enumerate(spec["runs"])]
        data = {col: [(label, load(folder, job, col), (PALETTE[ci] if isinstance(ci, int) else ci, ls))
                      for label, folder, job, ci, ls in runs] for col, _, _ in panels}
        if not any(d is not None for col in data for _, d, _ in data[col]):
            continue
        fig, axes = plt.subplots(1, len(panels), figsize=(7.2 if len(panels) == 1 else 11.5, 4.4),
                                 facecolor=SURFACE, squeeze=False)
        for ax, (col, ylabel, target) in zip(axes[0], panels):
            style(ax, ylabel, target)
            have = [(label, d, c) for label, d, c in data[col] if d is not None]
            for label, (x, y), (color, ls) in have:
                ax.plot(x, y, color=color, linestyle=ls, linewidth=2 if ls == "-" else 1.6, label=label)
                if spec.get("end_labels", True):
                    ax.text(x[-1] + 8000, y[-1], label, color=INK_2, fontsize=8, va="center")
                summarize(name, label, col, x, y, target)
            ax.set_xlim(right=max(d[0][-1] for _, d, _ in have) * (1.22 if spec.get("end_labels", True) else 1.03))
        axes[0][0].legend(frameon=False, fontsize=8, labelcolor=INK_2, **spec.get("legend", {"loc": "lower right"}))
        fig.suptitle(spec["title"], color=INK, fontsize=10, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(out_dir / name, dpi=150, facecolor=SURFACE)
        plt.close(fig)


if __name__ == "__main__":
    main()
