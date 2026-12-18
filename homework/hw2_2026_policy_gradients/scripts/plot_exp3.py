"""HW2 Exp 3 그림: LunarLander-v2에서 GAE λ별 Eval 평균 return. x축은 환경 스텝.

    bash tools/run.sh hw2_2026_policy_gradients scripts/plot_exp3.py            # 씨앗 1
    SEED=2 bash tools/run.sh hw2_2026_policy_gradients scripts/plot_exp3.py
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
TARGET = 150  # HW2-2026 p.8: 가장 좋은 실행이 학습 중 한 번 이상 넘어야 하는 평균 return
WINDOW = 10
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
RUNS = [  # (λ 문자열, 색, 선 모양)
    ("0", "#2a78d6", (0, (1, 1.5))),
    ("0.95", "#eb6834", (0, (4, 2))),
    ("0.98", "#1baf7a", "-"),
    ("0.99", "#eda100", (0, (6, 1.5, 1.5, 1.5))),
    ("1", "#e87ba4", (0, (8, 2))),
]


def load(lam: str) -> list[dict[str, str]] | None:
    dirs = sorted(glob.glob(f"{RUNS}/LunarLander-v2_lunar_lander_lambda{lam}_sd{SEED}_*"))
    if not dirs:
        return None
    with open(Path(dirs[-1]) / "log.csv") as f:
        return list(csv.DictReader(f))


def moving_average(y: list[float], w: int) -> list[float]:
    out, s = [], 0.0
    for i, v in enumerate(y):
        s += v
        if i >= w:
            s -= y[i - w]
        out.append(s / min(i + 1, w))
    return out


def main() -> None:
    fig, ax = plt.subplots(figsize=(9, 5), facecolor=SURFACE)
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
    ax.set_ylabel("Eval average return", color=INK_2, fontsize=9)
    summary = [
        f"| λ | 반복 수 | Eval 최대 | 처음 {TARGET}을 넘은 환경 스텝 | {TARGET}을 넘은 반복 수 | 마지막 10반복 Eval 평균 | 마지막 10반복 에피소드 길이 |",
        "|---|---|---|---|---|---|---|",
    ]
    for lam, color, ls in RUNS:
        rows = load(lam)
        if rows is None:
            print(f"[건너뜀] λ={lam}: 실행 결과 없음")
            continue
        x = [int(r["Train_EnvstepsSoFar"]) for r in rows]
        ev = [float(r["Eval_AverageReturn"]) for r in rows]
        ax.plot(x, ev, color=color, linewidth=0.8, alpha=0.3, zorder=2)
        ax.plot(x, moving_average(ev, WINDOW), color=color, linestyle=ls, linewidth=2, label=f"λ = {lam}", zorder=3)
        hit = next((x[i] for i, v in enumerate(ev) if v > TARGET), None)
        ep_len = [float(r["Eval_AverageEpLen"]) for r in rows]
        summary.append(
            f"| {lam} | {len(rows)} | {max(ev):.1f} | {f'{hit:,}' if hit is not None else '-'} | {sum(v > TARGET for v in ev)} | "
            f"{sum(ev[-10:]) / len(ev[-10:]):.1f} | {sum(ep_len[-10:]) / len(ep_len[-10:]):.0f} |"
        )
    ax.axhline(TARGET, color=INK_2, linewidth=1, linestyle=":", zorder=1)
    ax.text(ax.get_xlim()[0] + 8000, TARGET + 6, f"HW target {TARGET}", color=INK_2, fontsize=8, ha="left", va="bottom")
    ax.set_title(f"Bold: {WINDOW}-iteration moving average · faint: per iteration", color=INK_2, fontsize=9, loc="left")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=5, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(f"LunarLander-v2, GAE λ sweep (-rtg --use_baseline --discount 0.99), seed {SEED}", color=INK, fontsize=12, x=0.01, ha="left", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    Path("figures").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    suffix = "" if SEED == "1" else f"_sd{SEED}"
    fig.savefig(f"figures/exp3_lunar_lander{suffix}.png", dpi=150, facecolor=SURFACE)
    Path(f"results/exp3_summary{suffix}.md").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    print(f"저장: figures/exp3_lunar_lander{suffix}.png, results/exp3_summary{suffix}.md")


if __name__ == "__main__":
    main()
