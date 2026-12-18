#!/usr/bin/env python3
"""HW5(2023) offline·finetune 실행(cs285/scripts/run_hw5_{offline,finetune}.py)을 Kaggle 비공개 CPU 커널로 돌린다. 표준 라이브러리만 쓴다.

  python3 tools/kaggle_hw5_2023/launch.py push NAME --hours H [--stage P[:T]] --job "JOB" [--job ...] [--dry-run] [--ignore-checks]
  python3 tools/kaggle_hw5_2023/launch.py status NAME
  python3 tools/kaggle_hw5_2023/launch.py fetch NAME [-o runs/hw5_2023_exploration_offline_rl/<폴더>]

  NAME   커널 slug는 cs285-hw5-2023-NAME (비공개, 인터넷 켬, CPU).
  JOB    "이름 SCRIPT -cfg experiments/.../x.yaml [그 스크립트의 다른 인자 ...]"
         SCRIPT는 offline 또는 finetune(cs285/scripts/run_hw5_SCRIPT.py). --dataset_dir와 --no_gpu는 실행기가 붙인다.
  --stage P[:T]  뒤따르는 job들을 P개씩 동시에, 프로세스당 스레드 T개로(기본 T = CPU 수 / P, 최소 1).
  --hours H      세션 상한. 실행기는 조금 일찍 job에 SIGINT를 보낸다(이 스크립트들은 이어 돌리기가 없다).
  학생 TODO 점검: yaml의 base_config에 해당하는 에이전트 파일(과 부모 클래스 파일)과 finetune 스크립트에
  비어 있는 TODO(`= ...`, `return ...`)가 있으면 push를 거부한다.

커널 출력(/kaggle/working): summary.json, install.log, env_freeze.txt, mem_usage.csv, data_check.txt,
  jobs/<job>/{stdout.log, progress.csv}, data/<tensorboard 로그 폴더>/ (스크립트가 쓰는 data/ 폴더를 여기로 연결)
"""
import argparse, base64, io, json, re, shlex, shutil, subprocess, sys, tarfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HW = ROOT / "homework" / "hw5_2023_exploration_offline_rl"
BUILD = HERE / "build"
PREFIX = "cs285-hw5-2023-"
KAGGLE = shutil.which("kaggle") or str(Path.home() / ".local/bin/kaggle")
KST = timezone(timedelta(hours=9))
AGENT_FILES = {"dqn": ["dqn_agent.py"], "cql": ["dqn_agent.py", "cql_agent.py"],
               "awac": ["dqn_agent.py", "awac_agent.py"], "iql": ["dqn_agent.py", "awac_agent.py", "iql_agent.py"]}
SCRIPTS = ("offline", "finetune")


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


def read_yaml_keys(path):
    """평평한 yaml(키: 값)만 읽는다. 표준 라이브러리만 쓰려고 직접 파싱한다."""
    keys = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if ":" in line:
            k, _, v = line.partition(":")
            keys[k.strip()] = v.strip().strip('"').strip("'")
    return keys


def parse_job(text):
    tok = shlex.split(text)
    if len(tok) < 4 or not re.fullmatch(r"[A-Za-z0-9_.-]+", tok[0]) or tok[1] not in SCRIPTS:
        sys.exit(f'job 형식: "이름 offline|finetune -cfg experiments/.../x.yaml [인자 ...]" — 받은 것: {text}')
    name, script, args = tok[0], tok[1], tok[2:]
    if "-cfg" not in args and "--config_file" not in args:
        sys.exit(f"job {name}: -cfg가 없다")
    i = args.index("-cfg") if "-cfg" in args else args.index("--config_file")
    cfg = HW / args[i + 1]
    if not cfg.is_file():
        sys.exit(f"job {name}: {cfg}가 없다")
    for bad in ("--dataset_dir", "--no_gpu", "-ngpu"):
        if bad in args:
            sys.exit(f"job {name}: {bad}는 실행기가 정한다")
    keys = read_yaml_keys(cfg)
    if keys.get("base_config") not in AGENT_FILES:
        sys.exit(f"job {name}: base_config {keys.get('base_config')}는 {sorted(AGENT_FILES)} 중 하나여야 한다")
    if not (HW / "datasets" / f"{keys['dataset_name']}.pkl").is_file():
        sys.exit(f"job {name}: 데이터셋 datasets/{keys['dataset_name']}.pkl이 없다")
    return {"name": name, "script": script, "args": args, "cfg": args[i + 1], "base_config": keys["base_config"],
            "dataset": keys["dataset_name"]}


def empty_todos(files):
    bad = []
    for path in files:
        lines = path.read_text().splitlines()
        for n, line in enumerate(lines):
            if "TODO(student)" not in line:
                continue
            for m in range(n + 1, min(n + 14, len(lines))):
                s = lines[m].strip()
                if s.startswith(("def ", "@")) or "TODO(student)" in s:
                    break
                if re.fullmatch(r"(.*=\s*|return\s+)?\.\.\.\s*(#.*)?", s):
                    bad.append(f"{path.name}:{m + 1}")
                    break
    return bad


class Ordered(argparse.Action):
    def __call__(self, parser, ns, values, option_string=None):
        ns.plan = ns.plan + [(self.dest, values)]


def make_package(pkg, jobs):
    ign = shutil.ignore_patterns("__pycache__", "*.egg-info", "*.pyc")
    shutil.copytree(HW / "cs285", pkg / "cs285", ignore=ign)
    shutil.copytree(HW / "experiments", pkg / "experiments", ignore=ign)
    (pkg / "datasets").mkdir()
    for d in sorted({j["dataset"] for j in jobs}):
        shutil.copy(HW / "datasets" / f"{d}.pkl", pkg / "datasets" / f"{d}.pkl")
    shutil.copy(ROOT / "uv.lock", pkg / "uv.lock")
    shutil.copy(ROOT / "pyproject.toml", pkg / "pyproject.toml")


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
        files = [HW / "cs285" / "agents" / f for f in AGENT_FILES[j["base_config"]]]
        if j["script"] == "finetune":
            files.append(HW / "cs285" / "scripts" / "run_hw5_finetune.py")
        bad = empty_todos(files)
        if bad and not a.ignore_checks:
            sys.exit(f"job {j['name']}: 비어 있는 학생 TODO {bad} (--ignore-checks로 무시)")
    if not 0 < a.hours <= 12:
        sys.exit("--hours는 0보다 크고 12 이하")
    secs = int(a.hours * 3600)
    out = BUILD / slug
    shutil.rmtree(out, ignore_errors=True)
    (out / "pkg").mkdir(parents=True)
    make_package(out / "pkg", jobs)
    spec = {"slug": slug, "hours": a.hours, "deadline_s": int(secs - 180 - 0.01 * secs), "tqdm_interval": a.tqdm_interval,
            "datasets": sorted({j["dataset"] for j in jobs}), "built_at_kst": datetime.now(KST).strftime("%Y-%m-%d %H:%M"),
            "stages": stages}
    spec_json = json.dumps(spec, ensure_ascii=False)
    assert "'''" not in spec_json
    body = (HERE / "kernel_main.py").read_text()
    body = body.replace("r'''__SPEC__'''", f"r'''{spec_json}'''", 1).replace('"__PAYLOAD__"', f'"{tar_b64(out / "pkg")}"', 1)
    (out / "kernel").mkdir()
    (out / "kernel" / f"{slug}.py").write_text(body)
    meta = {"id": f"{username()}/{slug}", "title": slug, "code_file": f"{slug}.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    (out / "kernel" / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"[build] {out / 'kernel'}  ({len(body) // 1024} KB, CPU, 상한 {a.hours}h, 실행기 마감 {spec['deadline_s']}s, "
          f"데이터셋 {spec['datasets']})")
    for s in stages:
        for j in s["jobs"]:
            print(f"  stage(par={s['parallel']}, thr={s['threads'] or 'auto'}) {j['name']}: run_hw5_{j['script']}.py "
                  f"{' '.join(j['args'])}")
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
    dst = Path(a.out) if a.out else ROOT / "runs" / "hw5_2023_exploration_offline_rl" / slug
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
        print(f"  {j['name']}: rc={j['rc']} interrupted={j['interrupted']} wall={j['wall_s']}s step={j['last_step']} "
              f"it/s={j['last_it_s']} peak_rss={j['peak_rss_mb']}MB new_logdirs={j['new_logdirs_since_start']}")


def main():
    p = argparse.ArgumentParser(description="HW5(2023) Kaggle launcher", formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    pu = sub.add_parser("push")
    pu.add_argument("name")
    pu.add_argument("--hours", type=float, required=True)
    pu.add_argument("--stage", action=Ordered)
    pu.add_argument("--job", action=Ordered)
    pu.add_argument("--tqdm-interval", type=float, default=60.0)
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
