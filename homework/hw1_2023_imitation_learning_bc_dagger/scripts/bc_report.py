"""bc_experiments.sh가 남긴 results/logs/*.log를 읽어 §3.1 표와 §3.2 그림을 만든다.

    bash tools/run.sh hw1_2023_imitation_learning_bc_dagger scripts/bc_report.py table
    bash tools/run.sh hw1_2023_imitation_learning_bc_dagger scripts/bc_report.py sweep Ant num_agent_train_steps_per_iter \\
        --xlabel "gradient steps (batch 100)" --out figures/bc_sweep_train_steps.png
"""
from __future__ import annotations

import argparse
import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

LOGS = Path("results/logs")
KEYS = ("Eval_AverageReturn", "Eval_StdReturn", "Eval_AverageEpLen", "Initial_DataCollection_AverageReturn")


def parse(path: Path) -> dict[str, float]:
    out = {}
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"^(\w+) : ([-\d.eE+]+)$", line.strip())
        if m and m[1] in KEYS:
            out[m[1]] = float(m[2])
    missing = [k for k in KEYS if k not in out]
    if missing:
        raise ValueError(f"{path.name}: {missing} 없음 (실행이 끝나지 않았나?)")
    return out


def table() -> None:
    runs = defaultdict(dict)  # env -> seed -> metrics
    for p in sorted(LOGS.glob("table_*_s*.log")):
        _, env, seed = p.stem.split("_")
        runs[env][int(seed[1:])] = parse(p)
    rows = []
    print("| 환경 | 전문가 | BC 시드 1: 롤아웃 평균 ± 표준편차 (롤아웃 수) | BC 시드 1·2·3 평균 ± 시드 간 표준편차 | 전문가 대비 |")
    print("|---|---|---|---|---|")
    for env, by_seed in runs.items():
        expert = by_seed[1]["Initial_DataCollection_AverageReturn"]
        s1 = by_seed[1]
        n_roll = round(5000 / s1["Eval_AverageEpLen"])
        means = [m["Eval_AverageReturn"] for _, m in sorted(by_seed.items())]
        mu, sd = statistics.mean(means), statistics.stdev(means) if len(means) > 1 else 0.0
        print(f"| {env} | {expert:.0f} | {s1['Eval_AverageReturn']:.0f} ± {s1['Eval_StdReturn']:.0f} ({n_roll}) "
              f"| {mu:.0f} ± {sd:.0f} (시드별 {', '.join(f'{v:.0f}' for v in means)}) | {100 * mu / expert:.0f}% |")
        rows.append([env, expert, s1["Eval_AverageReturn"], s1["Eval_StdReturn"], s1["Eval_AverageEpLen"], *means])
    out = Path("results/bc_table.csv")
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["env", "expert_return", "seed1_eval_mean", "seed1_eval_std", "seed1_eval_ep_len", "seed1", "seed2", "seed3"])
        w.writerows(rows)
    print(f"\nsaved {out}")


def sweep(env: str, param: str, xlabel: str, out: Path, logx: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_val = defaultdict(list)
    expert = None
    for p in LOGS.glob(f"sweep_{env}_{param}_*_s*.log"):
        val = p.stem[len(f"sweep_{env}_{param}_"):].rsplit("_s", 1)[0]
        m = parse(p)
        by_val[float(val)].append(m["Eval_AverageReturn"])
        expert = m["Initial_DataCollection_AverageReturn"]
    xs = sorted(by_val)
    mus = [statistics.mean(by_val[x]) for x in xs]
    sds = [statistics.stdev(by_val[x]) if len(by_val[x]) > 1 else 0.0 for x in xs]
    for x, mu, sd in zip(xs, mus, sds):
        print(f"{param}={x:g}: {mu:.0f} ± {sd:.0f} (시드 {len(by_val[x])}개: {', '.join(f'{v:.0f}' for v in by_val[x])})")

    SURFACE, INK, INK_2, GRID, SERIES = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"
    fig, ax = plt.subplots(figsize=(7, 4.2), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.errorbar(xs, mus, yerr=sds, color=SERIES, linewidth=2, marker="o", markersize=7, capsize=4,
                markeredgecolor=SURFACE, markeredgewidth=2)
    for lvl, name in ((expert, f"expert {expert:.0f}"), (0.3 * expert, "30% of expert")):
        ax.axhline(lvl, color=INK_2, linewidth=1, linestyle="--")
        ax.text(xs[0], lvl, f" {name}", color=INK_2, fontsize=8.5, va="bottom")
    if logx:
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel("eval return (mean over seeds 1-3)", color=INK_2)
    ax.set_ylim(bottom=0)
    ax.set_title(f"BC on {env}-v4: effect of {param}", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"saved {out}")


def dagger_curve(path: Path) -> tuple[list[float], float]:
    """DAgger 로그 하나 → 반복별 Eval_AverageReturn 목록, 전문가 return(반복 0의 Initial_DataCollection)."""
    evals, expert = [], None
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"^(Eval_AverageReturn|Initial_DataCollection_AverageReturn) : ([-\d.eE+]+)$", line.strip())
        if m and m[1] == "Eval_AverageReturn":
            evals.append(float(m[2]))
        elif m:
            expert = float(m[2])
    return evals, expert


def dagger(envs: list[str], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    STYLE = {"sample": ("#2a78d6", "o", "sampled actions"), "mean": ("#eb6834", "s", "mean actions")}
    fig, axes = plt.subplots(1, len(envs), figsize=(5.2 * len(envs), 4.2), facecolor=SURFACE, squeeze=False)
    for ax, env in zip(axes[0], envs):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK_2)
        ax.tick_params(colors=INK_2, labelsize=9)
        expert = None
        for mode, (color, marker, label) in STYLE.items():
            curves = []
            for p in sorted(LOGS.glob(f"dagger_{env}_{mode}_s*.log")):
                ev, expert = dagger_curve(p)
                curves.append(ev)
            if not curves:
                continue
            n = min(len(c) for c in curves)
            its = list(range(n))
            mu = [statistics.mean(c[i] for c in curves) for i in its]
            sd = [statistics.stdev([c[i] for c in curves]) if len(curves) > 1 else 0.0 for i in its]
            print(f"{env} {mode} (시드 {len(curves)}개): " + "  ".join(f"{i}:{m:.0f}±{s:.0f}" for i, m, s in zip(its, mu, sd)))
            ax.errorbar(its, mu, yerr=sd, color=color, linewidth=2, marker=marker, markersize=6, capsize=3,
                        markeredgecolor=SURFACE, markeredgewidth=1.5, label=label)
        if expert is not None:
            ax.axhline(expert, color=INK_2, linewidth=1, linestyle="--")
            ax.text(0, expert, f" expert {expert:.0f}", color=INK_2, fontsize=8.5, va="bottom")
        ax.set_title(f"{env}-v4", loc="left", fontsize=11, color=INK)
        ax.set_xlabel("DAgger iteration (0 = BC on expert data)", color=INK_2)
        ax.set_ylabel("eval return (mean ± sd over seeds 1-3)", color=INK_2)
        ax.set_ylim(bottom=0)
        ax.set_xticks(range(0, 10))
        ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"saved {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("table")
    d = sub.add_parser("dagger")
    d.add_argument("envs", nargs="+")
    d.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("sweep")
    s.add_argument("env"); s.add_argument("param")
    s.add_argument("--xlabel", default=None)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--linear-x", action="store_true")
    a = p.parse_args()
    if a.cmd == "table":
        table()
    elif a.cmd == "dagger":
        dagger(a.envs, a.out)
    else:
        sweep(a.env, a.param, a.xlabel or a.param, a.out, not a.linear_x)


if __name__ == "__main__":
    main()
