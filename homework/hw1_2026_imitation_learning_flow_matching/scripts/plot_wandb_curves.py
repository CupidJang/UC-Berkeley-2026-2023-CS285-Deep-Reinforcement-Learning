"""W&B 실행 기록으로 보고서용 학습 곡선(학습 스텝 vs 손실·보상)을 그린다.

    bash tools/run.sh hw1_2026_imitation_learning_flow_matching scripts/plot_wandb_curves.py \\
        --run fuadt0v5 --title "MSE policy" --out figures/mse_training_curves.png
    # 이미 받은 CSV로만 그리기: --csv results/fuadt0v5_history.csv
"""
from __future__ import annotations

import argparse
import os
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ENTITY_PROJECT = os.environ.get("WANDB_ENTITY_PROJECT", "<wandb-entity>/hw1-imitation")  # 자기 W&B entity/project
TARGETS = {"mse": 0.5, "flow": 0.7}  # 과제 기준 [HW1-2026 p.2-3]
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
POLICY_COLOR = {"mse": "#2a78d6", "flow": "#eb6834"}


def fetch(run_id: str, out_csv: Path) -> None:
    import wandb

    run = wandb.Api(timeout=30).run(f"{ENTITY_PROJECT}/{run_id}")
    loss = run.history(keys=["train/loss"], pandas=False, samples=100_000)
    rew = run.history(keys=["eval/mean_reward"], pandas=False, samples=100_000)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "train/loss", "eval/mean_reward"])
        for r in loss:
            w.writerow([r["_step"], r["train/loss"], ""])
        for r in rew:
            w.writerow([r["_step"], "", r["eval/mean_reward"]])


def load(csv_path: Path) -> tuple[list, list, list, list]:
    ls, lv, rs, rv = [], [], [], []
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if row["train/loss"]:
                ls.append(int(row["step"])); lv.append(float(row["train/loss"]))
            if row["eval/mean_reward"]:
                rs.append(int(row["step"])); rv.append(float(row["eval/mean_reward"]))
    return ls, lv, rs, rv


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)


def plot(csv_path: Path, out: Path, title: str, policy: str) -> None:
    target, SERIES = TARGETS[policy], POLICY_COLOR[policy]
    ls, lv, rs, rv = load(csv_path)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True, facecolor=SURFACE)
    for ax in (a1, a2):
        style(ax)

    a1.plot(ls, lv, color=SERIES, linewidth=2)
    a1.set_yscale("log")
    ticks = [t for t in (0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5, 10, 20) if min(lv) * 0.8 <= t <= max(lv) * 1.2]
    a1.set_yticks(ticks)
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}"))
    a1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a1.set_ylabel("loss (log scale)", color=INK_2)
    a1.set_title("Training loss  (squared error summed over chunk, mean over batch; every 100 steps)",
                 loc="left", fontsize=10, color=INK)

    a2.plot(rs, rv, color=SERIES, linewidth=2, marker="o", markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=2)
    if target is not None:
        a2.axhline(target, color=INK_2, linewidth=1, linestyle="--")
        a2.text(0, target + 0.015, f"target {target}", color=INK_2, fontsize=9, va="bottom")
    best = max(range(len(rv)), key=rv.__getitem__)
    if best == len(rv) - 1:  # 최고점이 마지막 점이면 라벨 하나로
        a2.annotate(f"best = final {rv[-1]:.3f}", (rs[-1], rv[-1]), xytext=(0, 9),
                    textcoords="offset points", ha="right", fontsize=9, color=INK)
    else:
        a2.annotate(f"best {rv[best]:.3f}", (rs[best], rv[best]), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=9, color=INK)
        a2.annotate(f"final {rv[-1]:.3f}", (rs[-1], rv[-1]), xytext=(0, -16),
                    textcoords="offset points", ha="center", fontsize=9, color=INK)
    a2.set_ylim(0, 1)
    a2.set_ylabel("eval/mean_reward", color=INK_2)
    a2.set_xlabel("training step", color=INK_2)
    a2.set_title("Eval reward  (mean over 100 episodes of per-episode max reward)",
                 loc="left", fontsize=10, color=INK)
    a2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))

    fig.suptitle(title, x=0.02, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"saved {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", help="W&B run id (받아서 results/<run>_history.csv에 저장)")
    p.add_argument("--csv", type=Path, help="이미 받은 기록 CSV")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--title", default="")
    p.add_argument("--policy", choices=list(TARGETS), default="mse", help="기준선 값 선택")
    a = p.parse_args()
    csv_path = a.csv or Path("results") / f"{a.run}_history.csv"
    if a.run:
        fetch(a.run, csv_path)
    plot(csv_path, a.out, a.title, a.policy)


if __name__ == "__main__":
    main()
