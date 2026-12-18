# Kaggle 커널 안에서 도는 HW5(2026) 실행기. launch.py가 SPEC과 PAYLOAD를 채워 넣는다.
import base64, csv, glob, io, json, os, re, shutil, signal, subprocess, tarfile, threading, time

SPEC = json.loads(r'''__SPEC__''')
PAYLOAD = "__PAYLOAD__"

T0 = time.time()
WORK = "/kaggle/working"
CODE = "/tmp/hw5"
PY = f"{CODE}/.venv/bin/python"
DEADLINE = SPEC["deadline_s"]
OUT = {"spec": {k: v for k, v in SPEC.items() if k != "stages"}, "machine": {}, "install": {}, "data": {}, "checks": {},
       "resume": {}, "jobs": [], "sys_mem_used_peak_mb": 0}
LOCK = threading.Lock()


def save():
    with LOCK:
        OUT["elapsed_s"] = round(time.time() - T0, 1)
        with open(f"{WORK}/summary.json", "w") as f:
            json.dump(OUT, f, indent=1)


def capture(cmd, env=None, timeout=None):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "timeout"
    return (p.stdout + p.stderr).strip()


def step(name, cmd, timeout=1800, env=None):
    t = time.time()
    with open(f"{WORK}/install.log", "a") as log:
        log.write(f"\n$ {cmd}\n")
        log.flush()
        try:
            rc = subprocess.run(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, env=env).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    OUT["install"][name] = {"rc": rc, "s": round(time.time() - t, 1)}
    save()
    return rc == 0


def meminfo_mb():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            info[k] = int(v.split()[0]) // 1024
    return info


def proc_status_mb(pid, field):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def sample_mem(running, first=[True]):
    m = meminfo_mb()
    used = m["MemTotal"] - m["MemAvailable"]
    OUT["sys_mem_used_peak_mb"] = max(OUT["sys_mem_used_peak_mb"], used)
    rss = sum(proc_status_mb(j.proc.pid, "VmRSS") or 0 for j in running)
    with open(f"{WORK}/mem_usage.csv", "a") as f:
        if first[0]:
            f.write("t_s,used_mb,cached_mb,jobs_rss_mb\n")
            first[0] = False
        f.write(f"{round(time.time() - T0)},{used},{m.get('Cached')},{rss}\n")


# tqdm 한 줄: " 12%|█▏  | 120000/1000001 [41:10<5:01:00, 48.6it/s]"
TQDM = re.compile(rb"(\d+)/(\d+) \[[^\]]*?(?:,\s*([\d.]+)(it/s|s/it))?\]")


class Job:
    def __init__(self, spec, slot, threads):
        self.spec, self.slot, self.threads = spec, slot, threads
        self.dir = f"{WORK}/jobs/{spec['name']}"
        self.points, self.peak_mb, self.reason, self.sigint_at, self.device_line = [], 0, None, None, None
        self.last_step, self.last_its, self.resumed_from = None, None, None

    def start(self):
        os.makedirs(self.dir, exist_ok=True)
        env = dict(os.environ, PYTHONPATH=f"{CODE}/src", MUJOCO_GL="egl", PYTHONUNBUFFERED="1", WANDB_MODE="offline",
                   WANDB_SILENT="true", TORCH_COMPILE_DISABLE="0" if SPEC["compile"] else "1",
                   OMP_NUM_THREADS=str(self.threads), MKL_NUM_THREADS=str(self.threads),
                   TQDM_MININTERVAL=str(SPEC["tqdm_interval"]))
        args = list(self.spec["args"])
        if SPEC["device"] == "gpu":
            g = self.spec["gpu"] if self.spec["gpu"] is not None else self.slot % max(SPEC["_ngpu"], 1)
            env["CUDA_VISIBLE_DEVICES"] = str(g)
            args.append("--which_gpu=0")  # 보이는 GPU가 하나뿐이므로 그 안에서 0번
        else:
            args.append("--no_gpu")
        self.cmd = [PY, f"{CODE}/src/scripts/run.py"] + args
        self.cuda_visible = env.get("CUDA_VISIBLE_DEVICES")
        ck = f"{WORK}/{self.spec['exp_dir']}/checkpoint.pt"
        self.resumed_from = os.path.exists(ck)
        self.t_start = time.time()
        self.log = open(f"{self.dir}/stdout.log", "wb")
        # run.py는 exp/<run_group>/<이름>에 쓴다 → /kaggle/working/exp에 남는다
        self.proc = subprocess.Popen(self.cmd, cwd=WORK, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def interrupt(self, reason):
        if self.sigint_at is None:
            self.reason, self.sigint_at = reason, time.time()
            self.proc.send_signal(signal.SIGINT)

    def read(self):
        dev, tail = re.compile(rb"Using (GPU id \S+|CPU)"), b""
        with open(f"{self.dir}/progress.csv", "w") as prog:
            prog.write("t_s,step,total,rate,unit\n")
            while True:
                chunk = self.proc.stdout.read1(65536)
                if not chunk:
                    break
                self.log.write(chunk)
                self.log.flush()
                parts = re.split(rb"[\r\n]", tail + chunk)
                tail = parts.pop()
                now = round(time.time() - self.t_start, 1)
                for seg in parts:
                    m = TQDM.search(seg)
                    if m:
                        self.last_step = int(m.group(1))
                        if m.group(3):
                            self.last_its = float(m.group(3)) if m.group(4) == b"it/s" else round(1 / float(m.group(3)), 3)
                        prog.write(f"{now},{m.group(1).decode()},{m.group(2).decode()},{(m.group(3) or b'').decode()},{(m.group(4) or b'').decode()}\n")
                        prog.flush()
                    m = dev.search(seg)
                    if m and self.device_line is None:
                        self.device_line = m.group(1).decode()

    def poll(self):
        hwm = proc_status_mb(self.proc.pid, "VmHWM")
        if hwm:
            self.peak_mb = max(self.peak_mb, hwm)
        if self.sigint_at and self.proc.poll() is None and time.time() - self.sigint_at > 90:
            self.proc.kill()
        return self.proc.poll()

    def finish(self):
        self.reader.join(timeout=30)
        self.log.close()
        exp = f"{WORK}/{self.spec['exp_dir']}"
        eval_last, ck_status = None, None
        try:
            with open(f"{exp}/eval.csv") as f:
                rows = list(csv.DictReader(f))
            eval_last = {k: rows[-1][k] for k in rows[-1]} if rows else None
        except OSError:
            pass
        ck_status = capture(f"cd /tmp && {PY} -c \"import torch; c=torch.load('{exp}/checkpoint.pt', map_location='cpu', weights_only=False); "
                            f"print(c.get('status'), c.get('next_step'))\" 2>/dev/null", timeout=120) if os.path.exists(f"{exp}/checkpoint.pt") else None
        rec = {"name": self.spec["name"], "cmd": " ".join(self.cmd[1:]), "slot": self.slot, "threads": self.threads,
               "cuda_visible_devices": self.cuda_visible, "device_line": self.device_line, "resumed": self.resumed_from,
               "rc": self.proc.returncode, "interrupted": self.reason, "wall_s": round(time.time() - self.t_start, 1),
               "last_step": self.last_step, "last_it_s": self.last_its, "peak_rss_mb": self.peak_mb,
               "exp_dir": self.spec["exp_dir"], "exp_files": sorted(os.listdir(exp)) if os.path.isdir(exp) else [],
               "checkpoint": ck_status, "eval_last": eval_last}
        with LOCK:
            OUT["jobs"].append(rec)
        save()


def run_stages():
    for stage in SPEC["stages"]:
        par = stage["parallel"]
        threads = stage.get("threads") or max(1, (os.cpu_count() or 4) // par)
        queue, running, free, tick = list(stage["jobs"]), [], list(range(par)), 0
        while queue or running:
            while queue and free and time.time() - T0 < DEADLINE:
                j = Job(queue.pop(0), free.pop(0), threads)
                j.start()
                running.append(j)
                time.sleep(5)  # 컴파일·데이터 적재가 한꺼번에 몰리지 않게 조금씩 띄운다
            if time.time() - T0 >= DEADLINE:
                queue.clear()
                for j in running:
                    j.interrupt("deadline")
            for j in list(running):
                if j.poll() is not None:
                    j.finish()
                    running.remove(j)
                    free.append(j.slot)
            if tick % 5 == 0:
                sample_mem(running)
            tick += 1
            time.sleep(2)


CHECK = r'''
import os, sys, time, warnings, resource
warnings.filterwarnings("ignore")
import numpy, torch, wandb, modal, ogbench, gymnasium, mujoco, dm_control
print("python", sys.version.split()[0], "| torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.is_available())
print("numpy", numpy.__version__, "| ogbench", ogbench.__version__ if hasattr(ogbench, "__version__") else "?",
      "| gymnasium", gymnasium.__version__, "| mujoco", mujoco.__version__, "| wandb", wandb.__version__, "| modal", modal.__version__)
if torch.cuda.is_available():
    print("devices", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    for i in range(torch.cuda.device_count()):
        m = torch.nn.Sequential(torch.nn.Linear(42, 256), torch.nn.GELU(), torch.nn.Linear(256, 8)).to(f"cuda:{i}")
        y = m(torch.randn(256, 42, device=f"cuda:{i}")); torch.cuda.synchronize(i)
        print(f"mlp ok cuda:{i}", tuple(y.shape))
sys.path.insert(0, sys.argv[1] + "/src")
import configs
from agents import agents
print("hw5 imports ok:", sorted(configs.configs), sorted(agents))
for name in sys.argv[2:]:
    t = time.time()
    env, train, val = ogbench.make_env_and_datasets(name)
    ob, _ = env.reset(seed=0)
    r = env.step(env.action_space.sample())
    print(f"{name}: obs {train['observations'].shape} {train['observations'].dtype} act {train['actions'].shape} "
          f"reward_set {sorted(set(numpy.unique(train['rewards']).round(3).tolist()))[:4]} "
          f"max_episode_steps {env.spec.max_episode_steps if env.spec else None} load {time.time() - t:.1f}s "
          f"maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024}MB")
    del env, train, val
'''


def restore_resume():
    """--resume Dataset의 exp를 /kaggle/working/exp에 푼다. wandb_run.json은 지운다(offline이라 새 run으로 시작)."""
    found = glob.glob("/kaggle/input/**/exp.tar.gz", recursive=True)
    dirs = [d for d in glob.glob("/kaggle/input/**/exp", recursive=True) if os.path.isdir(d)]
    OUT["resume"] = {"dataset": SPEC["resume"], "tar": found, "dirs": dirs}
    if found:
        with tarfile.open(found[0]) as tf:
            tf.extractall(WORK, filter="data")
    elif dirs:
        shutil.copytree(dirs[0], f"{WORK}/exp", dirs_exist_ok=True)
    for p in glob.glob(f"{WORK}/exp/**/wandb_run.json", recursive=True):
        os.remove(p)
    OUT["resume"]["restored"] = sorted(os.path.relpath(p, WORK) for p in glob.glob(f"{WORK}/exp/**/*", recursive=True) if os.path.isfile(p))
    save()


def main():
    os.makedirs(WORK, exist_ok=True)
    OUT["machine"] = {"gpus": capture("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true"),
                      "nproc": os.cpu_count(), "mem": capture("free -m | head -2"), "disk": capture(f"df -h {WORK} /tmp | tail -2"),
                      "python_default": capture("python -V")}
    SPEC["_ngpu"] = len([x for x in OUT["machine"]["gpus"].splitlines() if "," in x])
    save()
    os.makedirs(CODE, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD))) as tf:
        tf.extractall(CODE, filter="data")
    env = dict(os.environ, UV_LINK_MODE="copy", UV_PYTHON_PREFERENCE="only-managed")
    step("uv", "command -v uv || pip install -q uv")
    step("swig", "command -v swig || pip install -q swig")
    step("libgl", "(ldconfig -p | grep -q libGL.so.1 && ldconfig -p | grep -q libEGL.so.1) || "
                  "(apt-get update -qq && apt-get install -y -qq libgl1 libegl1 libglib2.0-0)")
    gpu = SPEC["device"] == "gpu"
    # 로컬 .venv와 같은 lock(저장소 맨 위 uv.lock). GPU면 torch만 빼고 깔았다가 같은 판의 CUDA 휠을 PyPI에서 넣는다.
    step("uv_sync", f"cd {CODE} && uv sync --frozen --no-install-project --python 3.10" + (" --no-install-package torch" if gpu else ""), env=env)
    if gpu:
        step("torch_cuda", f"cd /tmp && uv pip install -q --python {PY} --index-url https://pypi.org/simple torch=={SPEC['torch']}", env=env)
    OUT["install"]["total_s"] = round(time.time() - T0, 1)
    with open(f"{WORK}/env_freeze.txt", "w") as f:
        f.write(capture(f"uv pip freeze --python {PY}"))
    save()

    # OGBench 데이터는 띄우기 전에 한 번만 받는다(동시 job이 같은 파일을 받다 겹치지 않게). 기본 위치 ~/.ogbench/data.
    t = time.time()
    dl = capture(f"cd /tmp && {PY} -c \"import ogbench; ogbench.download_datasets({SPEC['datasets']!r})\" 2>&1 | tail -5", timeout=1800)
    OUT["data"] = {"s": round(time.time() - t, 1), "tail": dl[-1500:],
                   "files": capture("ls -la ~/.ogbench/data 2>&1"), "du": capture("du -sh ~/.ogbench/data 2>&1")}
    save()

    with open(f"{CODE}/check.py", "w") as f:
        f.write(CHECK)
    t = time.time()
    chk = capture(f"cd /tmp && MUJOCO_GL=egl {PY} {CODE}/check.py {CODE} " + " ".join(SPEC["check_envs"]) + " 2>&1 | grep -v -i warn",
                  timeout=1800)
    OUT["checks"]["env"] = chk[-4000:]
    OUT["checks"]["env_s"] = round(time.time() - t, 1)
    with open(f"{WORK}/data_check.txt", "w") as f:
        f.write(chk)
    save()

    if SPEC.get("resume"):
        restore_resume()
    sample_mem([])
    gpu_mon = None
    if gpu:
        gpu_mon = subprocess.Popen(f"nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 10 > {WORK}/gpu_usage.csv",
                                   shell=True, start_new_session=True)
    try:
        run_stages()
    finally:
        if gpu_mon:
            os.killpg(gpu_mon.pid, signal.SIGTERM)
        OUT["done"] = True
        save()
        print(json.dumps(OUT, indent=1))


if __name__ == "__main__":
    main()
