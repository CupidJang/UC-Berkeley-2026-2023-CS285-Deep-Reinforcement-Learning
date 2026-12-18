#!/usr/bin/env python3
"""HW4(2023) 모델 기반 RL(cs285/scripts/run_hw4.py)을 Kaggle 비공개 커널로 돌린다. 표준 라이브러리만 쓴다.

  python3 tools/kaggle_hw4/launch.py push NAME --device gpu|cpu --hours H [--stage P[:T]] --job "JOB" [--job ...] [--dry-run]
  python3 tools/kaggle_hw4/launch.py status NAME
  python3 tools/kaggle_hw4/launch.py fetch NAME [-o runs/hw4_2023_model_based_rl/<폴더>]

  NAME   커널 slug는 cs285-hw4-NAME (비공개, 인터넷 켬).
  JOB    "이름 설정.yaml [키=값 ...] [run_hw4.py 인자 ...]"
         설정 경로는 homework/hw4_2023_model_based_rl 기준. 키=값은 yaml 사본만 고친다(원본은 그대로).
         인자 예: --seed 2, --sac_config_file experiments/sac/halfcheetah_clipq.yaml, -nvid 1
  --stage P[:T]  뒤따르는 job들을 P개씩 동시에, 프로세스당 스레드 T개로 돌린다(기본 T = CPU 수 / P). stage는 차례로 돈다.
                 GPU 커널에서는 동시에 도는 job을 슬롯 번호대로 GPU 0, 1에 나눈다(CUDA_VISIBLE_DEVICES).
                 job 인자에 -g/--which_gpu를 직접 주면 나누지 않고 그 번호를 그대로 쓴다.
  --hours H      Kaggle 세션 상한. 실행기는 그보다 조금 일찍 job을 멈추고 결과를 저장한다(run_hw4.py에는 이어 돌리기가 없다).
  환경: 저장소 맨 위 pyproject.toml·uv.lock 그대로(로컬 .venv와 같은 판, Python 3.10). GPU에서는 torch만 lock 버전의 PyPI 기본판(CUDA)으로 바꾼다.
  학생 TODO 점검: 평가(num_eval_trajectories > 0)·CEM·MBPO가 필요한 job인데 해당 TODO가 비어 있으면 push를 거부한다(--ignore-checks로 무시).

커널 출력(/kaggle/working): summary.json, install.log, env_freeze.txt, mem_usage.csv, gpu_usage.csv(GPU),
  jobs/<job>/{config.yaml, stdout.log, progress.csv, scalars.json, exp/<run_hw4 logdir>/(tfevents, itr_0_loss_curve.png ...)}
run_hw4.py는 실행 파일 기준 ../../data에 기록한다. 그래서 job마다 코드 사본을 따로 두고, 끝나면 그 data/를 exp/로 옮긴다.

예) P1 기본(GPU):   push p1 --device gpu --hours 0.5 --job "p1 experiments/mpc/halfcheetah_0_iter.yaml"
    P3 둘 동시(GPU): push p3 --device gpu --hours 6 --stage 2 --job "obs experiments/mpc/obstacles_multi_iter.yaml" --job "rea experiments/mpc/reacher_multi_iter.yaml"
"""
import argparse, base64, io, json, re, shlex, shutil, subprocess, sys, tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HW = ROOT / "homework" / "hw4_2023_model_based_rl"
BUILD = HERE / "build"
PREFIX = "cs285-hw4-"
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
        sys.exit(f'job 형식: "이름 설정.yaml [키=값 ...] [인자 ...]" — 받은 것: {text}')
    name, cfg, rest = tok[0], Path(tok[1]), tok[2:]
    cfg = cfg if cfg.is_absolute() else HW / cfg
    yaml = cfg.read_text()
    if not yaml.endswith("\n"):
        yaml += "\n"
    args = []
    for i, t in enumerate(rest):
        if t.startswith("-"):
            args = rest[i:]
            break
        m = re.fullmatch(r"([A-Za-z_]\w*)=(.*)", t)
        if not m:
            sys.exit(f"job {name}: 알 수 없는 토큰 {t!r}")
        key, val = m.group(1), yaml_value(m.group(2))
        line = f"{key}: {val}"
        yaml, n = re.subn(rf"(?m)^{key}:.*$", line, yaml)
        if n == 0:
            yaml = yaml.rstrip("\n") + "\n" + line + "\n"

    def get(key, default=None):
        m = re.search(rf"(?m)^{key}:\s*(\S+)", yaml)
        return m.group(1) if m else default

    return {"name": name, "base_cfg": str(cfg.relative_to(HW)) if cfg.is_relative_to(HW) else str(cfg), "yaml": yaml,
            "args": args, "num_iters": int(get("num_iters", 20)),
            "num_eval_trajectories": int(get("num_eval_trajectories", 10)),  # mpc_config.py 기본값 10
            "mpc_strategy": get("mpc_strategy", "random"), "sac": "--sac_config_file" in args}


def todo_problems(job):
    """비어 있는 TODO가 남은 job을 push 전에 막는다."""
    agent = (HW / "cs285/agents/model_based_agent.py").read_text()
    script = (HW / "cs285/scripts/run_hw4.py").read_text()
    probs = []
    if (job["num_eval_trajectories"] > 0 or job["num_iters"] > 1) and re.search(r"for acs in \.\.\.:", agent):
        probs.append("평가·1회차 이후 수집이 MPC를 쓰는데 evaluate_action_sequences TODO가 비어 있다(P2)")
    if job["mpc_strategy"] == "cem" and 'raise NotImplementedError("CEM: Problem 5")' in agent:
        probs.append("CEM TODO가 비어 있다(P5, 임시 raise가 남아 있음)")
    if job["sac"]:
        body = script.split("def collect_mbpo_rollout", 1)[1].split("return {", 1)[0]
        if not re.search(r"(?m)^\s+next_ob\s*=", body):
            probs.append("collect_mbpo_rollout TODO가 비어 있다(P6)")
        if "Copy in your SAC implementation from HW3" in (HW / "cs285/agents/soft_actor_critic.py").read_text():
            probs.append("SoftActorCritic이 아직 자리표시자다(P6)")
    return probs


class Ordered(argparse.Action):
    def __call__(self, parser, ns, values, option_string=None):
        ns.plan = ns.plan + [(self.dest, values)]


def make_package(pkg):
    ign = shutil.ignore_patterns("__pycache__", "*.egg-info", "*.pyc")
    shutil.copytree(HW / "cs285", pkg / "cs285", ignore=ign)
    shutil.copytree(HW / "experiments", pkg / "experiments", ignore=ign)
    shutil.copy(ROOT / "uv.lock", pkg / "uv.lock")
    shutil.copy(ROOT / "pyproject.toml", pkg / "pyproject.toml")
    versions = re.findall(r'name = "torch"\nversion = "([^"]+)"', (ROOT / "uv.lock").read_text())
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
    for j in jobs:
        probs = todo_problems(j)
        if probs and not a.ignore_checks:
            sys.exit(f"job {j['name']}: " + "; ".join(probs) + " (--ignore-checks로 무시).")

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
    print(f"[build] {out/'kernel'}  ({len(body) // 1024} KB, device={a.device}, 상한 {a.hours}h, 실행기 마감 {spec['deadline_s']}s, torch {spec['torch']})")
    for s in stages:
        for j in s["jobs"]:
            print(f"  stage(par={s['parallel']}, thr={s['threads'] or 'auto'}) {j['name']}: {j['base_cfg']} "
                  f"iters={j['num_iters']} eval={j['num_eval_trajectories']} mpc={j['mpc_strategy']} args={' '.join(j['args'])}")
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
    dst = Path(a.out) if a.out else ROOT / "runs" / "hw4_2023_model_based_rl" / slug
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
        print(f"  {j['name']}: rc={j['rc']} interrupted={j['interrupted']} device={j['device_line']} wall={j['wall_s']}s "
              f"iters_done={j['iters_started']} peak_rss={j['peak_rss_mb']}MB last={j['last_scalars']}")


def main():
    p = argparse.ArgumentParser(description="HW4 MBRL Kaggle launcher", formatter_class=argparse.RawDescriptionHelpFormatter,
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
