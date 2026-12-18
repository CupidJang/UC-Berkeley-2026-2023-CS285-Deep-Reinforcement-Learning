#!/usr/bin/env python3
"""HW5(2026) Offline RL(src/scripts/run.py)을 Kaggle 비공개 커널로 돌린다. 표준 라이브러리만 쓴다.

  python3 tools/kaggle_hw5/launch.py push NAME --device gpu|cpu --hours H [--stage P[:T]] --job "JOB" [--job ...]
                                      [--compile on|off] [--resume DATASET] [--check-only] [--dry-run] [--ignore-checks]
  python3 tools/kaggle_hw5/launch.py status NAME
  python3 tools/kaggle_hw5/launch.py fetch NAME [-o runs/hw5_2026_offline_rl/<폴더>]
  python3 tools/kaggle_hw5/launch.py upload-exp NAME --from runs/<폴더>   (이어 돌리기용 비공개 Dataset 만들기)

  NAME   커널 slug는 cs285-hw5-NAME (비공개, 인터넷 켬).
  JOB    "이름 --run_group=G --base_config=sacbc|iql|fql --env_name=ENV --seed=S --alpha=A [run.py 다른 인자 ...] [@gpu=N]"
         ENV는 전체 이름이나 줄임말 cube / antsoccer / antmaze. run.py 인자는 그대로 넘긴다
         (--training_steps, --eval_interval, --log_interval, --num_eval_trajectories, --expectile ...).
         @gpu=N은 그 job이 볼 GPU 번호다. 없으면 stage 안의 슬롯 번호 % GPU 수로 나눈다(CUDA_VISIBLE_DEVICES).
  --stage P[:T]  뒤따르는 job들을 P개씩 동시에, 프로세스당 스레드 T개로 돌린다(기본 T = CPU 수 / P, 최소 1). stage는 차례로 돈다.
  --hours H      Kaggle 세션 상한. 실행기는 그보다 조금 일찍 job에 SIGINT를 보내고 결과를 저장한다.
                 run.py는 eval_interval(기본 10만)마다 checkpoint.pt를 남기므로 끊겨도 그 지점부터 이어 돌릴 수 있다.
  --compile      on이면 TORCH_COMPILE_DISABLE=0(@torch.compile 사용). 기본은 GPU on, CPU off.
  --resume D     비공개 Dataset D(upload-exp로 만든 것)의 exp/를 /kaggle/working/exp에 풀어 놓고 시작한다.
                 같은 run 인자로 다시 돌리면 run.py가 checkpoint.pt에서 이어 간다(wandb_run.json은 지워 새 offline run으로 시작).
  --check-only   job 없이 설치·OGBench 데이터 받기·import·환경 생성 점검만 한다(S0). TODO 점검을 하지 않는다.
  환경: 저장소 맨 위 pyproject.toml·uv.lock 그대로(로컬 .venv와 같은 판, Python 3.10). GPU에서는 torch만 lock 버전의 PyPI 기본판(CUDA)으로 바꾼다.
  학생 TODO 점검: job의 base_config에 해당하는 에이전트 파일에 비어 있는 TODO(`= ...`, `return ...`, `...`)가 있으면 push를 거부한다.

커널 출력(/kaggle/working): summary.json, install.log, env_freeze.txt, mem_usage.csv, gpu_usage.csv(GPU),
  data_check.txt, jobs/<job>/{stdout.log, progress.csv}, exp/<run_group>/<run 이름>/(train.csv, eval.csv, checkpoint.pt, 끝나면 agent.pt·flags.json·log.pkl)
W&B는 offline으로만 기록하고 커널 밖으로 가져오지 않는다(기록은 exp의 csv에 있다).

예) S0(CPU 점검):    push s0 --device cpu --hours 1 --check-only
    q1 본실험(GPU):  push q1 --device gpu --hours 9 --stage 8:1 \\
                       --job "cube-a30 --run_group=q1 --base_config=sacbc --env_name=cube --seed=0 --alpha=30 @gpu=0" ... (8개)
"""
import argparse, base64, io, json, re, shlex, shutil, subprocess, sys, tarfile, tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HW = ROOT / "homework" / "hw5_2026_offline_rl"
BUILD = HERE / "build"
PREFIX = "cs285-hw5-"
KAGGLE = shutil.which("kaggle") or str(Path.home() / ".local/bin/kaggle")
KST = timezone(timedelta(hours=9))
ENV_ALIAS = {"cube": "cube-single-play-singletask-task1-v0",
             "antsoccer": "antsoccer-arena-navigate-singletask-task1-v0",
             "antmaze": "antmaze-medium-navigate-singletask-task1-v0"}
DATASETS = ["cube-single-play-v0", "antsoccer-arena-navigate-v0", "antmaze-medium-navigate-v0"]  # modal_run.py:48과 같다
AGENT_FILE = {"sacbc": "sacbc_agent.py", "iql": "iql_agent.py", "fql": "fql_agent.py"}
RUN_DEFAULTS = {"run_group": "Debug", "base_config": "sacbc", "seed": "0"}  # run.py setup_arguments의 기본값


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


def slug_of(name, prefix=PREFIX):
    slug = name if name.startswith(prefix) else prefix + name
    if not re.fullmatch(r"[a-z0-9-]{1,50}", slug):
        sys.exit(f"slug는 영어 소문자·숫자·-만, 50자 이하: {slug}")
    return slug


def parse_job(text):
    tok = shlex.split(text)
    if len(tok) < 2 or not re.fullmatch(r"[A-Za-z0-9_.-]+", tok[0]):
        sys.exit(f'job 형식: "이름 --run_group=G --base_config=C --env_name=E --seed=S --alpha=A [@gpu=N]" — 받은 것: {text}')
    name, rest, gpu, args, flags = tok[0], tok[1:], None, [], {}
    i = 0
    while i < len(rest):
        t = rest[i]
        m = re.fullmatch(r"@gpu=(\d)", t)
        if m:
            gpu = int(m.group(1))
        elif t.startswith("--"):
            key, eq, val = t[2:].partition("=")
            if not eq:  # "--key value" 꼴
                if key == "no_gpu":
                    val = "1"
                else:
                    i += 1
                    if i >= len(rest):
                        sys.exit(f"job {name}: --{key}에 값이 없다")
                    val = rest[i]
            if key in ("which_gpu", "njobs", "no_gpu"):
                sys.exit(f"job {name}: --{key}는 실행기가 정한다(@gpu=N을 쓴다)")
            if key == "env_name":
                val = ENV_ALIAS.get(val, val)
            flags[key] = val
            args += [f"--{key}={val}"]
        else:
            sys.exit(f"job {name}: 알 수 없는 토큰 {t!r}")
        i += 1
    for need in ("run_group", "base_config", "env_name"):
        if need not in flags:
            sys.exit(f"job {name}: --{need}를 꼭 준다(실수로 기본값 run_group=Debug 등에 섞이지 않게)")
    if flags["base_config"] not in AGENT_FILE:
        sys.exit(f"job {name}: base_config는 {sorted(AGENT_FILE)} 중 하나")
    # run.py get_run_name과 같은 규칙: sd{seed}_{config}_{env}[_a{alpha}][_e{expectile}], float는 "30.0"처럼 붙는다.
    run = flags.get("exp_name") or f"sd{flags.get('seed', RUN_DEFAULTS['seed'])}_{flags['base_config']}_{flags['env_name']}"
    if "exp_name" not in flags:
        if "alpha" in flags:
            run += f"_a{float(flags['alpha'])}"
        if "expectile" in flags:
            run += f"_e{float(flags['expectile'])}"
    return {"name": name, "args": args, "gpu": gpu, "base_config": flags["base_config"],
            "exp_dir": f"exp/{flags['run_group']}/{run}",
            "training_steps": int(flags.get("training_steps", 1000000))}


def empty_todos(base_config):
    """해당 에이전트 파일에서 TODO(student) 뒤 블록에 `= ...`·`return ...`·`...`만 있는 줄이 남았는지 본다(코드는 읽기만)."""
    path = HW / "src" / "agents" / AGENT_FILE[base_config]
    lines = path.read_text().splitlines()
    bad = []
    for n, line in enumerate(lines):
        if "TODO(student)" not in line:
            continue
        for m in range(n + 1, min(n + 14, len(lines))):
            s = lines[m].strip()
            if s.startswith(("def ", "@torch.compile", "@")) or "TODO(student)" in s:
                break
            if re.fullmatch(r"(.*=\s*|return\s+)?\.\.\.\s*(#.*)?", s):
                bad.append(f"{path.name}:{n + 1}")
                break
    return bad


class Ordered(argparse.Action):
    def __call__(self, parser, ns, values, option_string=None):
        ns.plan = ns.plan + [(self.dest, values)]


def make_package(pkg):
    ign = shutil.ignore_patterns("__pycache__", "*.egg-info", "*.pyc", "exp", "wandb", ".venv")
    shutil.copytree(HW / "src", pkg / "src", ignore=ign)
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
    if a.check_only:
        if jobs:
            sys.exit("--check-only에는 --job을 주지 않는다")
    elif not jobs:
        sys.exit("--job이 하나도 없다(점검만 하려면 --check-only)")
    names = [j["name"] for j in jobs]
    if len(set(names)) != len(names):
        sys.exit(f"job 이름이 겹친다: {names}")
    dirs = [j["exp_dir"] for j in jobs]
    if len(set(dirs)) != len(dirs):
        sys.exit(f"두 job이 같은 실행 폴더를 쓴다(run.py가 서로 덮어쓴다): {dirs}")
    for j in jobs:
        if a.device == "cpu" and j["gpu"] is not None:
            sys.exit(f"job {j['name']}: CPU 커널에 @gpu를 줬다")
        bad = empty_todos(j["base_config"])
        if bad and not a.ignore_checks:
            sys.exit(f"job {j['name']}({j['base_config']}): 비어 있는 학생 TODO {bad} (--ignore-checks로 무시).")

    if not 0 < a.hours <= 12:
        sys.exit("--hours는 0보다 크고 12 이하(Kaggle 세션 최대 12시간)")
    secs = int(a.hours * 3600)
    compile_on = (a.compile or ("on" if a.device == "gpu" else "off")) == "on"
    out = BUILD / slug
    shutil.rmtree(out, ignore_errors=True)
    (out / "pkg").mkdir(parents=True)
    spec = {"slug": slug, "device": a.device, "hours": a.hours, "deadline_s": int(secs - 180 - 0.01 * secs),
            "torch": make_package(out / "pkg"), "compile": compile_on, "tqdm_interval": a.tqdm_interval,
            "datasets": DATASETS, "check_envs": list(ENV_ALIAS.values()), "resume": a.resume,
            "built_at_kst": datetime.now(KST).strftime("%Y-%m-%d %H:%M"), "stages": stages}
    spec_json = json.dumps(spec, ensure_ascii=False)
    assert "'''" not in spec_json
    body = (HERE / "kernel_main.py").read_text()
    body = body.replace("r'''__SPEC__'''", f"r'''{spec_json}'''", 1).replace('"__PAYLOAD__"', f'"{tar_b64(out / "pkg")}"', 1)
    (out / "kernel").mkdir()
    (out / "kernel" / f"{slug}.py").write_text(body)
    meta = {"id": f"{username()}/{slug}", "title": slug, "code_file": f"{slug}.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": a.device == "gpu", "enable_internet": True,
            "dataset_sources": [a.resume] if a.resume else [], "competition_sources": [], "kernel_sources": [],
            "model_sources": []}
    if a.device == "gpu":
        meta["machine_shape"] = "NvidiaTeslaT4"
    (out / "kernel" / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"[build] {out/'kernel'}  ({len(body) // 1024} KB, device={a.device}, 상한 {a.hours}h, 실행기 마감 {spec['deadline_s']}s, "
          f"torch {spec['torch']}, compile={'on' if compile_on else 'off'}, resume={a.resume})")
    if a.check_only:
        print("  check-only: 설치·데이터·import·환경 점검만")
    for s in stages:
        for j in s["jobs"]:
            print(f"  stage(par={s['parallel']}, thr={s['threads'] or 'auto'}) {j['name']}: gpu={j['gpu']} → {j['exp_dir']}  {' '.join(j['args'])}")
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
    dst = Path(a.out) if a.out else ROOT / "runs" / "hw5_2026_offline_rl" / slug
    dst.mkdir(parents=True, exist_ok=True)
    print(kaggle("kernels", "status", f"{username()}/{slug}"))
    kaggle("kernels", "output", f"{username()}/{slug}", "-p", str(dst), "-o", "-q")
    summ = dst / "summary.json"
    if not summ.exists():
        sys.exit(f"{dst}에 summary.json이 없다(아직 실행 중이거나 실패). 로그: {dst / (slug + '.log')}")
    s = json.loads(summ.read_text())
    print(f"[fetch] {dst}  done={s.get('done')} elapsed={s.get('elapsed_s')}s install={s['install'].get('total_s')}s "
          f"data={s.get('data', {}).get('s')}s sys_mem_peak={s.get('sys_mem_used_peak_mb')}MB")
    for j in s["jobs"]:
        print(f"  {j['name']}: rc={j['rc']} interrupted={j['interrupted']} device={j['device_line']} wall={j['wall_s']}s "
              f"step={j['last_step']} it/s={j['last_it_s']} peak_rss={j['peak_rss_mb']}MB eval={j['eval_last']}")


def cmd_upload_exp(a):
    """fetch한 폴더의 exp/를 tar.gz 하나로 묶어 비공개 Kaggle Dataset으로 올린다(이어 돌리기용)."""
    src = Path(a.src) / "exp"
    if not src.is_dir():
        sys.exit(f"{src}가 없다")
    slug = slug_of(a.name, PREFIX + "exp-")
    tmp = Path(tempfile.mkdtemp())
    with tarfile.open(tmp / "exp.tar.gz", "w:gz") as tf:
        for p in sorted(src.rglob("*")):
            if p.is_file() and p.name != "wandb_run.json":
                tf.add(p, arcname=str(Path("exp") / p.relative_to(src)))
    meta = {"title": slug, "id": f"{username()}/{slug}", "licenses": [{"name": "CC0-1.0"}]}
    (tmp / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"[upload-exp] {src} → {meta['id']} ({(tmp / 'exp.tar.gz').stat().st_size // 1024} KB)")
    res = kaggle("datasets", "create", "-p", str(tmp), "-q", check=False)  # 기본이 비공개다(--public을 주지 않는다)
    if "already" in res.lower() or "exists" in res.lower():
        res = kaggle("datasets", "version", "-p", str(tmp), "-m", "update", "-q")
    print(res)
    print(f"이어 돌리기: push ... --resume {meta['id']}  (Dataset 처리가 끝난 뒤)")


def main():
    p = argparse.ArgumentParser(description="HW5(2026) offline RL Kaggle launcher", formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    pu = sub.add_parser("push")
    pu.add_argument("name")
    pu.add_argument("--device", choices=["gpu", "cpu"], required=True)
    pu.add_argument("--hours", type=float, required=True)
    pu.add_argument("--stage", action=Ordered)
    pu.add_argument("--job", action=Ordered)
    pu.add_argument("--compile", choices=["on", "off"])
    pu.add_argument("--resume")
    pu.add_argument("--check-only", action="store_true")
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
    up = sub.add_parser("upload-exp")
    up.add_argument("name")
    up.add_argument("--from", dest="src", required=True)
    up.set_defaults(func=cmd_upload_exp)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
