"""HW5(2023) §4·§5 결과 그림. runs/hw5_2023_exploration_offline_rl/local/hw5_{offline,finetune}_*/scalars.csv.gz(tensorboard 로그에서 뽑은 수치)를 읽는다.

    bash tools/run.sh hw5_2023_exploration_offline_rl scripts/plot_hw5_offline.py [finetune] [awac_iql]
"""
from __future__ import annotations

import csv
import glob
import gzip
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HW = Path(__file__).resolve().parents[1]
OUT = HW / "figures"
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"  # 범주 색 1·2번
PURPLE, RASPBERRY = "#5e3c99", "#b8336a"  # 범주 색 3·4번
RAMP4 = ["#6fa6e6", "#2a78d6", "#1b569e", "#0c3463"]  # α 작음 → 큼
N_EVAL = 10
SHORTEST = {"easy": -13, "medium": -19, "hard": -33}
FAIL = {"easy": -50, "medium": -150, "hard": -100}

# (환경, 이름) → 로그 폴더 glob. 같은 이름이 여럿이면 가장 늦은 것.
RUNS = {
    ("easy", "DQN"): "hw5_offline_pointmass_easy_dqn_PointmassEasy-v0_*",
    ("easy", "CQL 0.1"): "hw5_offline_PointmassEasy-v0_cql0.1_*",
    ("medium", "DQN"): "hw5_offline_pointmass_medium_dqn_PointmassMedium-v0_*",
    ("medium", "CQL 0.1"): "hw5_offline_PointmassMedium-v0_cql0.1_[0-9]*",  # data ablation 폴더(_data1k 등)와 섞이지 않게
    ("medium", "CQL 1"): "hw5_offline_PointmassMedium-v0_cql1_*",
    ("medium", "CQL 10"): "hw5_offline_PointmassMedium-v0_cql10_*",
    ("medium", "data 1k"): "hw5_offline_PointmassMedium-v0_cql0.1_data1k_*",
    ("medium", "data 5k"): "hw5_offline_PointmassMedium-v0_cql0.1_data5k_*",
    ("medium", "data 20k"): "hw5_offline_PointmassMedium-v0_cql0.1_data20k_*",
    ("medium", "IQL"): "hw5_offline_PointmassMedium-v0_iql0.99_temp10.0_*",
    ("hard", "DQN"): "hw5_offline_pointmass_hard_dqn_PointmassHard-v0_*",
    ("hard", "CQL 0.1"): "hw5_offline_PointmassHard-v0_cql0.1_*",
    ("hard", "AWAC T10"): "hw5_offline_PointmassHard-v0_awac10.0_*",
    ("hard", "AWAC T0.1"): "hw5_offline_PointmassHard-v0_awac0.1_*",
    ("hard", "IQL"): "hw5_offline_PointmassHard-v0_iql0.99_temp10.0_*",
    ("ft", "CQL"): "hw5_finetune_PointmassHard-v0_cql1.0_*",
    ("ft", "IQL"): "hw5_finetune_PointmassHard-v0_iql0.99_temp10.0_*",
    ("ft", "RLPD"): "hw5_finetune_pointmass_hard_rlpd_dqn_*",
    ("ft", "online DQN"): "hw5_finetune_pointmass_hard_online_dqn_*",
}
SWEEP = [("DQN", 0), ("CQL 0.1", 0.1), ("CQL 1", 1), ("CQL 10", 10)]
# data ablation: 같은 RND 실행을 1k·5k·10k·20k step에서 자른 데이터셋
ABLATION = [("data 1k", "1K", 1), ("data 5k", "5K", 5), ("CQL 0.1", "10K", 44), ("data 20k", "20K", 143)]


TAGS = ("eval_return", "eval/return_std", "eval_return_actor", "eval/return_actor_std", "q_values", "cql_loss")


def load(env: str, name: str) -> dict[str, tuple[list[int], list[float]]]:
    """run 폴더의 scalars.csv.gz(tensorboard 로그에서 뽑은 tag,step,value)에서 필요한 지표만 읽는다."""
    hits = sorted(glob.glob(str(HW.parents[1] / "runs" / "hw5_2023_exploration_offline_rl" / "local" / RUNS[(env, name)])))
    if not hits:
        raise FileNotFoundError(RUNS[(env, name)])
    out: dict = {}
    with gzip.open(hits[-1] + "/scalars.csv.gz", "rt", newline="") as fh:
        for tag, step, value in csv.reader(fh):
            if tag in TAGS:
                xs, ys = out.setdefault(tag, ([], []))
                xs.append(int(step))
                ys.append(float(value))
    out["_dir"] = Path(hits[-1]).name
    return out

def binned(xs: list[int], ys: list[float], width: int = 1000) -> tuple[list[int], list[float]]:
    sums: dict[int, list[float]] = {}
    for x, y in zip(xs, ys):
        sums.setdefault(x // width, []).append(y)
    keys = sorted(sums)
    return [k * width + width // 2 for k in keys], [sum(sums[k]) / len(sums[k]) for k in keys]


def mean_from(xs: list[int], ys: list[float], start: int) -> float:
    vals = [y for x, y in zip(xs, ys) if x >= start]
    return sum(vals) / len(vals)


def style(ax, ylabel: str) -> None:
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
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1e3:g}K" if v else "0")


def plot_eval(ax, run: dict, color: str, label: str, width: float = 2.0) -> None:
    xs, ys = run["eval_return"]
    _, sd = run["eval/return_std"]
    se = [s / math.sqrt(N_EVAL) for s in sd]
    ax.fill_between(xs, [y - s for y, s in zip(ys, se)], [y + s for y, s in zip(ys, se)], color=color, alpha=0.12,
                    linewidth=0)
    ax.plot(xs, ys, color=color, linewidth=width, marker="o", markersize=4, label=label)


def reference_lines(ax, env: str) -> None:
    ax.axhline(SHORTEST[env], color=INK_2, linestyle="--", linewidth=1.1,
               label=f"noise-free shortest path ({SHORTEST[env]})")
    ax.axhline(FAIL[env], color=INK_2, linestyle=":", linewidth=1.1, label=f"never reaches goal ({FAIL[env]})")


def plot_dqn_vs_cql(runs: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE)
    for ax, env in zip(axes, ("easy", "medium")):
        style(ax, f"Eval return (mean of {N_EVAL} episodes)")
        plot_eval(ax, runs[(env, "DQN")], BLUE, "DQN (α = 0)")
        plot_eval(ax, runs[(env, "CQL 0.1")], ORANGE, "CQL (α = 0.1)")
        reference_lines(ax, env)
        ax.set_ylim(FAIL[env] * 1.08, 0)
        ax.set_title(f"Pointmass {env}: offline DQN vs. CQL (RND 10K dataset, seed 1)", color=INK, fontsize=10,
                     loc="left")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="center right")
    fig.suptitle("Offline RL on the RND exploration data (±1 SE band)", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "offline_dqn_vs_cql.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_alpha_sweep(runs: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE)
    style(axes[0], f"Eval return (mean of {N_EVAL} episodes)")
    style(axes[1], "Q(s, a) of dataset actions (1K-step mean)")
    axes[1].axhline(-20, color=INK_2, linestyle="--", linewidth=1.1, label="lowest possible true Q (−20)")
    for (name, alpha), color in zip(SWEEP, RAMP4):
        run = runs[("medium", name)]
        plot_eval(axes[0], run, color, f"{alpha}")
        qx, q = binned(*run["q_values"])
        axes[1].plot(qx, q, color=color, linewidth=1.8, label=f"{alpha}")
    reference_lines(axes[0], "medium")
    axes[0].set_ylim(FAIL["medium"] * 1.06, 0)
    axes[0].set_title("Pointmass medium: eval return", color=INK, fontsize=10, loc="left")
    axes[1].set_title("Pointmass medium: learned Q values", color=INK, fontsize=10, loc="left")
    # 위쪽(α ≤ 1, −20 ~ −30)과 아래쪽(α = 10, −95 ~ −130) 곡선 사이의 빈 띠에 둔다
    axes[0].legend(title="α", frameon=False, fontsize=8, title_fontsize=8, labelcolor=INK_2, loc="center", ncol=2,
                   bbox_to_anchor=(0.6, 0.6))
    axes[1].set_ylim(-21, 0)
    axes[1].legend(title="α", frameon=False, fontsize=8, title_fontsize=8, labelcolor=INK_2, loc="upper right")
    fig.suptitle("CQL on Pointmass medium with α from 0 (DQN) to 10 (RND 10K dataset, seed 1)", color=INK,
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "offline_medium_alpha_sweep.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_ablation(runs: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE)
    style(axes[0], f"Eval return (mean of {N_EVAL} episodes)")
    style(axes[1], "Q(s, a) of dataset actions (1K-step mean)")
    for (key, size, goals), color in zip(ABLATION, RAMP4):
        run = runs[("medium", key)]
        plot_eval(axes[0], run, color, f"{size} ({goals} goal reaches)")
        qx, q = binned(*run["q_values"])
        axes[1].plot(qx, q, color=color, linewidth=1.8, label=size)
    reference_lines(axes[0], "medium")
    axes[0].set_ylim(FAIL["medium"] * 1.06, 0)
    axes[1].axhline(-20, color=INK_2, linestyle="--", linewidth=1.1, label="lowest possible true Q (−20)")
    axes[1].set_ylim(-21, 0)
    axes[0].set_title("Pointmass medium: eval return", color=INK, fontsize=10, loc="left")
    axes[1].set_title("Pointmass medium: learned Q values", color=INK, fontsize=10, loc="left")
    axes[0].legend(title="dataset size", frameon=False, fontsize=8, title_fontsize=8, labelcolor=INK_2, loc="center",
                   bbox_to_anchor=(0.6, 0.55))
    axes[1].legend(title="dataset size", frameon=False, fontsize=8, title_fontsize=8, labelcolor=INK_2, loc="upper right")
    fig.suptitle("CQL (α = 0.1) on RND datasets of different sizes (one RND run cut at 1K–20K steps, seed 1)", color=INK,
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "offline_medium_data_ablation.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_curve(ax, run, color, label, key="eval_return", shift=0, dashed=False, marker="o"):
    xs, ys = run[key]
    std_key = "eval/return_std" if key == "eval_return" else "eval/return_actor_std"
    _, sd = run[std_key]
    xs = [x + shift for x in xs]
    se = [v / math.sqrt(N_EVAL) for v in sd]
    if not dashed:
        ax.fill_between(xs, [y - v for y, v in zip(ys, se)], [y + v for y, v in zip(ys, se)], color=color, alpha=0.10,
                        linewidth=0)
    ax.plot(xs, ys, color=color, linewidth=1.6 if dashed else 2.0, linestyle="--" if dashed else "-", marker=marker,
            markersize=3.5, label=label)


def plot_awac_iql(runs: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), facecolor=SURFACE)
    ax = axes[0]
    style(ax, f"Eval return (mean of {N_EVAL} episodes)")
    plot_curve(ax, runs[("hard", "DQN")], BLUE, "DQN")
    plot_curve(ax, runs[("hard", "CQL 0.1")], ORANGE, "CQL (α = 0.1)")
    for name, marker in (("AWAC T10", "o"), ("AWAC T0.1", "s")):
        plot_curve(ax, runs[("hard", name)], RASPBERRY, f"{name}: critic argmax", marker=marker)
        plot_curve(ax, runs[("hard", name)], RASPBERRY, f"{name}: actor", key="eval_return_actor", dashed=True,
                   marker=marker)
    plot_curve(ax, runs[("hard", "IQL")], PURPLE, "IQL: critic argmax", marker="^")
    plot_curve(ax, runs[("hard", "IQL")], PURPLE, "IQL: actor", key="eval_return_actor", dashed=True, marker="^")
    reference_lines(ax, "hard")
    ax.set_ylim(FAIL["hard"] * 1.06, 0)
    ax.set_title("Pointmass hard (RND 10K data, 2 goal reaches)", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7.5, labelcolor=INK_2, loc="upper left", ncol=2)
    ax = axes[1]
    style(ax, f"Eval return (mean of {N_EVAL} episodes)")
    plot_curve(ax, runs[("medium", "DQN")], BLUE, "DQN")
    plot_curve(ax, runs[("medium", "CQL 0.1")], ORANGE, "CQL (α = 0.1)")
    plot_curve(ax, runs[("medium", "IQL")], PURPLE, "IQL: critic argmax", marker="^")
    plot_curve(ax, runs[("medium", "IQL")], PURPLE, "IQL: actor", key="eval_return_actor", dashed=True, marker="^")
    reference_lines(ax, "medium")
    ax.set_ylim(FAIL["medium"] * 1.06, 0)
    ax.set_title("Pointmass medium (RND 10K data, 44 goal reaches)", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7.5, labelcolor=INK_2, loc="center", bbox_to_anchor=(0.62, 0.55))
    fig.suptitle("§4.2 AWAC vs. IQL (expectile 0.99, temperature 10 = divide; seed 1). Solid: critic argmax, dashed: actor",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "offline_awac_iql.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_finetune(runs: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), facecolor=SURFACE)
    series = [("CQL", ORANGE, "CQL (α = 1): offline 100K → online", -100_000, "o"),
              ("IQL", PURPLE, "IQL: offline 100K → online", -100_000, "^"),
              ("RLPD", RASPBERRY, "RLPD-style DQN: online, batch ½ data", 0, "s"),
              ("online DQN", BLUE, "DQN: online only, no data", 0, "D")]
    ax = axes[0]
    style(ax, f"Eval return (mean of {N_EVAL} episodes)")
    for key, color, label, shift, marker in series:
        plot_curve(ax, runs[("ft", key)], color, label, shift=shift, marker=marker)
    plot_curve(ax, runs[("ft", "IQL")], PURPLE, "IQL: actor", key="eval_return_actor", shift=-100_000, dashed=True,
               marker="^")
    reference_lines(ax, "hard")
    ax.axhline(-20, color=INK_2, linestyle="-.", linewidth=1.0, label="PDF target (−20)")
    ax.set_ylim(FAIL["hard"] * 1.06, 0)
    ax.set_title("Pointmass hard: evaluation", color=INK, fontsize=10, loc="left")
    ax = axes[1]
    style(ax, "Mean Q(s, a) of training batch (1K-step mean)")
    for key, color, label, shift, marker in series:
        qx, q = binned(*runs[("ft", key)]["q_values"])
        ax.plot([x + shift for x in qx], q, color=color, linewidth=1.8, label=label)
    ax.set_ylim(-20, 0)  # 축 아래끝 −20 = 참 Q의 하한 −1/(1 − γ)
    ax.set_title("Pointmass hard: learned Q values (true Q lies in [−20, 0])", color=INK, fontsize=10, loc="left")
    for ax in axes:
        ax.axvline(0, color=INK, linewidth=1.0)
        ax.annotate("online starts", (0, ax.get_ylim()[1]), xytext=(4, -12), textcoords="offset points", color=INK,
                    fontsize=8)
        ax.set_xlabel("Steps relative to the start of online training", color=INK_2, fontsize=9)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1e3:+g}K" if v else "0")
    # offline 단계(−100K–0)는 곡선이 모두 −100 근처라 그 위의 빈 곳에 범례를 둔다
    axes[0].legend(frameon=False, fontsize=7.5, labelcolor=INK_2, loc="center left", bbox_to_anchor=(0.0, 0.42))
    axes[1].legend(frameon=False, fontsize=7.5, labelcolor=INK_2, loc="lower right")
    fig.suptitle("§5 Offline → online fine-tuning on Pointmass hard (seed 1)", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "finetune_hard.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    only = sys.argv[1:]  # 인자로 그림 이름을 주면 그 그림만 그린다
    need = {"finetune": lambda k: k[0] == "ft",
            "awac_iql": lambda k: k[0] == "hard" or k in {("medium", "DQN"), ("medium", "CQL 0.1"), ("medium", "IQL")}}
    keys = [k for k in RUNS if not only or any(need[o](k) for o in only)]
    runs = {key: load(*key) for key in keys}
    # 표: 마지막 평가, 뒤 절반 평균, 최고
    print("| 환경 | run | 평가 마지막 | 평가 뒤 절반 평균 | 최고 | actor 마지막 / 뒤 절반 / 최고 | Q(뒤 절반) | cql_loss(뒤 절반) |")
    print("|---|---|---|---|---|---|---|---|")
    for (env, name), run in runs.items():
        xs, ys = run["eval_return"]
        half = (xs[-1] + 10_000) // 2
        qx, q = run["q_values"]
        cql = f"{mean_from(*run['cql_loss'], half):.3f}" if "cql_loss" in run else "-"
        act = "-"
        if "eval_return_actor" in run:
            ax_, ay = run["eval_return_actor"]
            act = f"{ay[-1]:.1f} / {mean_from(ax_, ay, half):.1f} / {max(ay):.1f}"
        print(f"| {env} | {name} | {ys[-1]:.1f} | {mean_from(xs, ys, half):.1f} | {max(ys):.1f} | {act} | "
              f"{mean_from(qx, q, half):.2f} | {cql} |")
    if not only:
        plot_dqn_vs_cql(runs)
        plot_alpha_sweep(runs)
        plot_ablation(runs)
    if not only or "awac_iql" in only:
        plot_awac_iql(runs)
    if not only or "finetune" in only:
        plot_finetune(runs)


if __name__ == "__main__":
    main()
