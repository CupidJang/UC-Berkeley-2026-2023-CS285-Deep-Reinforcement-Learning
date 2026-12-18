#!/usr/bin/env python3
"""HW3(2026) DQN·SAC(src/scripts/run_dqn.py, run_sac.py)를 Kaggle 비공개 커널로 돌린다. 표준 라이브러리만 쓴다.

  python3 tools/kaggle_hw3/launch.py push NAME --device gpu|cpu --hours H [--stage P[:T]] --job "JOB" [--job ...] [--dry-run]
  python3 tools/kaggle_hw3/launch.py status NAME
  python3 tools/kaggle_hw3/launch.py fetch NAME [-o runs/hw3_2026_dqn_sac/<폴더>]

  NAME   커널 slug는 cs285-hw3-dqn-NAME (비공개, 인터넷 켬).
  JOB    "이름 설정.yaml [키=값 ...] [@stop=N] [실행 스크립트 인자 ...]"
         yaml의 base_config가 sac이면 run_sac.py, 아니면 run_dqn.py로 돈다.
         설정 경로는 homework/hw3_2026_dqn_sac 기준. 키=값은 yaml 사본만 고친다. @stop=N은 N스텝에서 SIGINT로 멈춘다.
  --stage P[:T]  뒤따르는 job들을 P개씩 동시에, 프로세스당 스레드 T개로 돌린다(기본 T = CPU 수 / P). stage는 차례로 돈다.
  --hours H      Kaggle 세션 상한. 실행기는 그보다 조금 일찍 job을 멈추고 결과를 저장한다.
  --device gpu   T4(2장) 커널. GPU 할당(주 30시간)을 세션 시간만큼 쓴다.
  --device cpu   CPU 커널(4코어). 할당을 쓰지 않는다.
  환경: 과제 uv.lock 그대로(Python 3.10). GPU에서는 torch만 lock 버전의 PyPI 기본판(CUDA)으로 바꿔 넣는다.

커널 출력(/kaggle/working): summary.json, install.log, env_freeze.txt, gpu_usage.csv(GPU),
  jobs/<job>/{config.yaml, stdout.log, progress.csv, exp/<env>_<exp>_sd<seed>_<time>/, wandb/offline-run-*}
W&B는 offline으로만 기록한다. 올리려면 회수한 뒤 노트북에서 bash tools/kaggle_hw3/wandb_sync.sh <offline-run 폴더>.

예) LunarLander 500k(CPU):  push ll-dq-sd1 --device cpu --hours 3 --stage 1:1 --job "ll_dq_sd1 experiments/dqn/lunarlander.yaml --seed 1"
    MsPacman 1M(GPU):       push pacman-sd1 --device gpu --hours 4.5 --job "pacman_sd1 experiments/dqn/mspacman.yaml --seed 1"
    2.6 sweep(CPU, 4개 동시): push ll-sweep-lr --device cpu --hours 4 --stage 4:1
        --job "lr3e-4 experiments/dqn/lunarlander.yaml learning_rate=0.0003 exp_name=dqn_lr3e-4" --job ...
"""
import argparse, base64, io, json, os, re, shlex, shutil, subprocess, sys, tarfile, time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HW = ROOT / "homework" / "hw3_2026_dqn_sac"
BUILD = HERE / "build"
PREFIX = "cs285-hw3-dqn-"
KAGGLE = shutil.which("kaggle") or str(Path.home() / ".local/bin/kaggle")
KST = timezone(timedelta(hours=9))


def kaggle(*args, check=True):
    p = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    out = "\n".join(l for l in (p.stdout + p.stderr).splitlines() if "outdated" not in l)
    if check and p.returncode != 0:
        sys.exit(f"kaggle {' '.join(args)} 실패:\n{out}")
    return out


def username():
    m = re.search(r"username:\s*(\S+)", kaggle("config", "view"))
    if not m:
        sys.exit("kaggle 사용자 이름을 못 찾았다(kaggle config view)")
    return m.group(1)


def slug_of(name):
    slug = name if name.startswith(PREFIX) else PREFIX + name
    if not re.fullmatch(r"[a-z0-9-]{1,50}", slug):
        sys.exit(f"slug는 영어 소문자·숫자·-만, 50자 이하: {slug}")
    return slug


def yaml_value(v):
    if v in ("true", "false", "null") or re.fullmatch(r"-?\d+", v):
        return v
    try:
        s = repr(float(v))
    except ValueError:
        return v
    mant, _, exp = s.partition("e")
    return (mant if "." in mant else mant + ".0") + ("e" + exp if exp else "")


def parse_job(text):
    tok = shlex.split(text)
    if len(tok) < 2 or not re.fullmatch(r"[A-Za-z0-9_.-]+", tok[0]):
        sys.exit(f'job 형식: "이름 설정.yaml [키=값 ...] [@stop=N] [인자 ...]" — 받은 것: {text}')
    name, cfg, rest = tok[0], Path(tok[1]), tok[2:]
    cfg = cfg if cfg.is_absolute() else HW / cfg
    yaml = cfg.read_text()
    stop, args = None, []
    for i, t in enumerate(rest):
        if t.startswith("-"):
            args = rest[i:]
            break
        if t.startswith("@stop="):
            stop = int(t.split("=", 1)[1])
            continue
        m = re.fullmatch(r"([A-Za-z_]\w*)=(.*)", t)
        if not m:
            sys.exit(f"job {name}: 알 수 없는 토큰 {t!r}")
        key, val = m.group(1), yaml_value(m.group(2))
        line = f"{key}: {val}"
        yaml, n = re.subn(rf"(?m)^{key}:.*$", line, yaml)
        if n == 0:
            yaml = yaml.rstrip("\n") + "\n" + line + "\n"

    def get(key):
        m = re.search(rf"(?m)^{key}:\s*(\S+)", yaml)
        return int(float(m.group(1))) if m else None

    script = "run_sac.py" if re.search(r"(?m)^base_config:\s*sac\s*$", yaml) else "run_dqn.py"
    return {"name": name, "base_cfg": str(cfg.relative_to(HW)) if cfg.is_relative_to(HW) else str(cfg), "yaml": yaml,
            "args": args, "stop_step": stop, "script": script, "total_steps": get("total_steps"),
            "learning_starts": get("learning_starts") if script == "run_dqn.py" else get("training_starts")}


def sac_todo_problems(yaml):
    src = (HW / "src/agents/sac_agent.py").read_text()
    on = lambda key, val="true": re.search(rf"(?m)^{key}:\s*{val}\s*$", yaml)
    probs = []
    if "# replace this with the correct" in src:
        probs.append("3.4 actor_loss_reparametrize의 placeholder가 남아 있다")
    if on("use_entropy_bonus") and re.search(r"def entropy\(.*?\n(?:.*\n)*?\s+return None\n", src):
        probs.append("3.3 entropy()가 None을 돌려준다")
    if on("auto_tune_temperature") and "self.log_alpha = None" in src:
        probs.append("3.5 온도 자동 조정 TODO가 비어 있다")
    if on("target_critic_backup_type", "min") and re.search(r'== "min":\n\s+next_qs = None', src):
        probs.append("3.6 min backup TODO가 비어 있다")
    return probs


class Ordered(argparse.Action):
    def __call__(self, parser, ns, values, option_string=None):
        ns.plan = ns.plan + [(self.dest, values)]


def make_package(pkg):
    shutil.copytree(HW / "src", pkg / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "*.pyc"))
    shutil.copytree(HW / "experiments", pkg / "experiments")
    shutil.copy(HW / "uv.lock", pkg / "uv.lock")
    (pkg / "pyproject.toml").write_text(re.sub(r"(?m)^managed = false\n", "", (HW / "pyproject.toml").read_text()))
    versions = re.findall(r'name = "torch"\nversion = "([^"]+)"', (HW / "uv.lock").read_text())
    return sorted({v.split("+")[0] for v in versions})[-1]


def tar_b64(pkg):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in sorted(pkg.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=str(p.relative_to(pkg)))
    return base64.b64encode(buf.getvalue()).decode()


def cmd_push(a):
    slug = slug_of(a.name)
    stages, jobs = [], []
    for kind, val in a.plan:
        if kind == "stage":
            par, _, thr = val.partition(":")
            stages.append({"parallel": int(par), "threads": int(thr) if thr else None, "jobs": []})
        else:
            if not stages:
                stages.append({"parallel": 1, "threads": None, "jobs": []})
            stages[-1]["jobs"].append(parse_job(val))
            jobs.append(stages[-1]["jobs"][-1])
    stages = [s for s in stages if s["jobs"]]
    if not jobs:
        sys.exit("--job이 하나도 없다")
    names = [j["name"] for j in jobs]
    if len(set(names)) != len(names):
        sys.exit(f"job 이름이 겹친다: {names}")
    todo_empty = "next_action = None" in (HW / "src/agents/dqn_agent.py").read_text()
    for j in jobs:
        if todo_empty and re.search(r"(?m)^use_double_q:\s*true", j["yaml"]) and not a.ignore_checks:
            sys.exit(f"job {j['name']}: use_double_q가 true인데 dqn_agent.py의 double-Q TODO가 비어 있다(next_action = None). "
                     "TODO를 채우거나 use_double_q=false로 돌린다(--ignore-checks로 무시).")
        if j["script"] == "run_sac.py" and not a.ignore_checks:
            probs = sac_todo_problems(j["yaml"])
            if probs:
                sys.exit(f"job {j['name']}: " + "; ".join(probs) + " (--ignore-checks로 무시).")
        if j["stop_step"] is None and j["total_steps"] is None:
            sys.exit(f"job {j['name']}: total_steps를 못 읽었다")

    if not 0 < a.hours <= 12:
        sys.exit("--hours는 0보다 크고 12 이하(Kaggle 세션 최대 12시간)")
    secs = int(a.hours * 3600)
    out = BUILD / slug
    shutil.rmtree(out, ignore_errors=True)
    (out / "pkg").mkdir(parents=True)
    spec = {"slug": slug, "device": a.device, "hours": a.hours, "deadline_s": int(secs - 150 - 0.01 * secs),
            "torch": make_package(out / "pkg"), "tqdm_interval": a.tqdm_interval,
            "built_at_kst": datetime.now(KST).strftime("%Y-%m-%d %H:%M"), "stages": stages}
    spec_json = json.dumps(spec, ensure_ascii=False)
    assert "'''" not in spec_json
    body = (HERE / "kernel_main.py").read_text()
    body = body.replace("r'''__SPEC__'''", f"r'''{spec_json}'''", 1).replace('"__PAYLOAD__"', f'"{tar_b64(out / "pkg")}"', 1)
    (out / "kernel").mkdir()
    (out / "kernel" / f"{slug}.py").write_text(body)
    meta = {"id": f"{username()}/{slug}", "title": slug, "code_file": f"{slug}.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": a.device == "gpu", "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    if a.device == "gpu":
        meta["machine_shape"] = "NvidiaTeslaT4"
    (out / "kernel" / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"[build] {out/'kernel'}  ({len(body) // 1024} KB, device={a.device}, 상한 {a.hours}h, 실행기 마감 {spec['deadline_s']}s)")
    for s in stages:
        for j in s["jobs"]:
            print(f"  stage(par={s['parallel']}, thr={s['threads'] or 'auto'}) {j['name']}: {j['script']} {j['base_cfg']} "
                  f"total={j['total_steps']} ls={j['learning_starts']} stop={j['stop_step']} args={' '.join(j['args'])}")
    if a.dry_run:
        return
    res = kaggle("kernels", "push", "-p", str(out / "kernel"), "-t", str(secs))
    print(res)
    if "error" in res.lower():
        sys.exit("push 실패")
    print(f"[push] {slug}  제출 {datetime.now(KST).strftime('%m/%d %H:%M')} KST")


def cmd_status(a):
    print(kaggle("kernels", "status", f"{username()}/{slug_of(a.name)}"))


def cmd_fetch(a):
    slug = slug_of(a.name)
    dst = Path(a.out) if a.out else ROOT / "runs" / "hw3_2026_dqn_sac" / slug
    dst.mkdir(parents=True, exist_ok=True)
    print(kaggle("kernels", "status", f"{username()}/{slug}"))
    kaggle("kernels", "output", f"{username()}/{slug}", "-p", str(dst), "-o", "-q")
    summ = dst / "summary.json"
    if not summ.exists():
        sys.exit(f"{dst}에 summary.json이 없다(아직 실행 중이거나 실패). 로그: {dst / (slug + '.log')}")
    s = json.loads(summ.read_text())
    print(f"[fetch] {dst}  done={s.get('done')} elapsed={s.get('elapsed_s')}s install={s['install'].get('total_s')}s "
          f"sys_mem_peak={s.get('sys_mem_used_peak_mb')}MB")
    for j in s["jobs"]:
        print(f"  {j['name']}: rc={j['rc']} interrupted={j['interrupted']} last_step={j['last_step']} wall={j['wall_s']}s "
              f"train_steps/s={j['steps_per_s_train']} peak_rss={j['peak_rss_mb']}MB")
        for w in j["wandb_offline"]:
            print(f"    W&B 올리기: bash tools/kaggle_hw3/wandb_sync.sh {dst / w}")


def main():
    p = argparse.ArgumentParser(description="HW3 DQN/SAC Kaggle launcher", formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    pu = sub.add_parser("push")
    pu.add_argument("name")
    pu.add_argument("--device", choices=["gpu", "cpu"], required=True)
    pu.add_argument("--hours", type=float, required=True)
    pu.add_argument("--stage", action=Ordered)
    pu.add_argument("--job", action=Ordered)
    pu.add_argument("--tqdm-interval", type=float, default=30.0)
    pu.add_argument("--dry-run", action="store_true")
    pu.add_argument("--ignore-checks", action="store_true")
    pu.set_defaults(plan=[], func=cmd_push)
    st = sub.add_parser("status")
    st.add_argument("name")
    st.set_defaults(func=cmd_status)
    fe = sub.add_parser("fetch")
    fe.add_argument("name")
    fe.add_argument("-o", "--out")
    fe.set_defaults(func=cmd_fetch)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
