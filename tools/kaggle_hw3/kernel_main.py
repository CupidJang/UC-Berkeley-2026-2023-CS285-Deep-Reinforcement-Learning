# Kaggle 커널 안에서 도는 HW3 DQN 실행기. launch.py가 SPEC과 PAYLOAD를 채워 넣는다.
import base64, glob, io, json, os, re, shutil, signal, statistics, subprocess, tarfile, threading, time

SPEC = json.loads(r'''__SPEC__''')
PAYLOAD = "__PAYLOAD__"

T0 = time.time()
WORK = "/kaggle/working"
CODE = "/tmp/hw3"
PY = f"{CODE}/.venv/bin/python"
DEADLINE = SPEC["deadline_s"]
OUT = {"spec": {k: v for k, v in SPEC.items() if k != "stages"}, "machine": {}, "install": {}, "checks": {}, "jobs": [],
       "sys_mem_used_peak_mb": 0}
LOCK = threading.Lock()


def save():
    with LOCK:
        OUT["elapsed_s"] = round(time.time() - T0, 1)
        with open(f"{WORK}/summary.json", "w") as f:
            json.dump(OUT, f, indent=1)


def capture(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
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


def cgroup_mb():
    for path in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        try:
            return int(open(path).read()) // 2 ** 20
        except (OSError, ValueError):
            pass
    return None


def sample_mem(running, first=[True]):
    m = meminfo_mb()
    used = m["MemTotal"] - m["MemAvailable"]
    OUT["sys_mem_used_peak_mb"] = max(OUT["sys_mem_used_peak_mb"], used)
    rss = sum(vm_rss_mb(j.proc.pid) or 0 for j in running)
    with open(f"{WORK}/mem_usage.csv", "a") as f:
        if first[0]:
            f.write("t_s,used_mb,cached_mb,shmem_mb,cgroup_mb,jobs_rss_mb\n")
            first[0] = False
        f.write(f"{round(time.time() - T0)},{used},{m.get('Cached')},{m.get('Shmem')},{cgroup_mb()},{rss}\n")


def proc_status_mb(pid, field):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


def vm_hwm_mb(pid):
    return proc_status_mb(pid, "VmHWM")


def vm_rss_mb(pid):
    return proc_status_mb(pid, "VmRSS")


def rates(points, lo, hi, window=5.0):
    pts = [(t, n) for t, n in points if lo <= n < hi]
    if len(pts) < 2:
        return {"overall": None, "median_5s": None}
    overall = (pts[-1][1] - pts[0][1]) / max(pts[-1][0] - pts[0][0], 1e-9)
    per, (t0, n0) = [], pts[0]
    for t, n in pts[1:]:
        if t - t0 >= window:
            per.append((n - n0) / (t - t0))
            t0, n0 = t, n
    return {"overall": round(overall, 1), "median_5s": round(statistics.median(per), 1) if per else None}


class Job:
    def __init__(self, spec, slot, threads):
        self.spec, self.slot, self.threads = spec, slot, threads
        self.dir = f"{WORK}/jobs/{spec['name']}"
        self.points, self.peak_mb, self.reason, self.sigint_at = [], 0, None, None

    def start(self):
        os.makedirs(f"{self.dir}/wandb_tmp", exist_ok=True)
        with open(f"{self.dir}/config.yaml", "w") as f:
            f.write(self.spec["yaml"])
        env = dict(os.environ, PYTHONPATH=f"{CODE}/src", WANDB_MODE="offline", TMPDIR=f"{self.dir}/wandb_tmp",
                   SDL_VIDEODRIVER="dummy", MPLBACKEND="Agg", TORCH_COMPILE_DISABLE="1", PYTHONUNBUFFERED="1",
                   OMP_NUM_THREADS=str(self.threads), MKL_NUM_THREADS=str(self.threads),
                   TQDM_MININTERVAL=str(SPEC["tqdm_interval"]))
        args = list(self.spec["args"])
        if SPEC["device"] == "gpu":
            env["CUDA_VISIBLE_DEVICES"] = str(self.slot % max(SPEC["_ngpu"], 1))
        elif "--no_gpu" not in args and "-ngpu" not in args:
            args.append("--no_gpu")
        self.cmd = [PY, f"{CODE}/src/scripts/{self.spec.get('script', 'run_dqn.py')}", "-cfg", "config.yaml"] + args
        self.t_start = time.time()
        self.log = open(f"{self.dir}/stdout.log", "wb")
        self.proc = subprocess.Popen(self.cmd, cwd=self.dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def interrupt(self, reason):
        if self.sigint_at is None:
            self.reason, self.sigint_at = reason, time.time()
            self.proc.send_signal(signal.SIGINT)

    def read(self):
        pat, tail, stop = re.compile(rb"(\d+)/(\d+) \["), b"", self.spec.get("stop_step")
        while True:
            chunk = self.proc.stdout.read1(65536)
            if not chunk:
                break
            self.log.write(chunk)
            self.log.flush()
            parts = re.split(rb"[\r\n]", tail + chunk)
            tail = parts.pop()
            now = time.time() - self.t_start
            for seg in parts:
                m = pat.search(seg)
                if m:
                    n = int(m.group(1))
                    self.points.append((round(now, 2), n))
                    if stop and n >= stop:
                        self.interrupt("stop_step")

    def poll(self):
        hwm = vm_hwm_mb(self.proc.pid)
        if hwm:
            self.peak_mb = max(self.peak_mb, hwm)
        if self.sigint_at and self.proc.poll() is None and time.time() - self.sigint_at > 60:
            self.proc.kill()
        return self.proc.poll()

    def finish(self):
        self.reader.join(timeout=30)
        self.log.close()
        d = self.dir
        offline = []
        for run in glob.glob(f"{d}/wandb_tmp/*/wandb/offline-run-*"):
            os.makedirs(f"{d}/wandb", exist_ok=True)
            dst = f"{d}/wandb/{os.path.basename(run)}"
            shutil.move(run, dst)
            offline.append(os.path.relpath(dst, WORK))
        for root, dirs, files in os.walk(d, topdown=False):
            for x in dirs + files:
                p = os.path.join(root, x)
                if os.path.islink(p) or not (os.path.isfile(p) or os.path.isdir(p)):
                    os.unlink(p)
                elif os.path.isdir(p) and not os.listdir(p):
                    os.rmdir(p)
        with open(f"{d}/progress.csv", "w") as f:
            f.write("t_s,step\n" + "".join(f"{t},{n}\n" for t, n in self.points))
        ls = self.spec.get("learning_starts") or 0
        rec = {"name": self.spec["name"], "cmd": " ".join(self.cmd[1:]), "slot": self.slot, "threads": self.threads,
               "rc": self.proc.returncode, "interrupted": self.reason, "wall_s": round(time.time() - self.t_start, 1),
               "last_step": self.points[-1][1] if self.points else None, "learning_starts": ls,
               "steps_per_s_prelearn": rates(self.points, 0, ls), "steps_per_s_train": rates(self.points, ls, float("inf")),
               "peak_rss_mb": self.peak_mb, "exp_dirs": sorted(os.path.relpath(p, WORK) for p in glob.glob(f"{d}/exp/*")),
               "wandb_offline": offline}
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
import sys, torch, gym, cv2, wandb
print("python", sys.version.split()[0], "| torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.is_available())
print("gym", gym.__version__, "| cv2", cv2.__version__, "| wandb", wandb.__version__)
if torch.cuda.is_available():
    print("devices", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], torch.cuda.get_device_capability(0))
    y = torch.nn.Conv2d(4, 32, 8, 4).cuda()(torch.randn(32, 4, 84, 84, device="cuda"))
    torch.cuda.synchronize()
    print("conv ok", tuple(y.shape))
for name in ["LunarLander-v2", "MsPacmanNoFrameskip-v4"]:
    e = gym.make(name, render_mode="rgb_array")
    e.reset()
    r = e.render(mode="rgb_array")
    r = r[0] if isinstance(r, list) else r
    print(name, e.action_space, r.shape)
'''


def main():
    os.makedirs(WORK, exist_ok=True)
    OUT["machine"] = {"gpus": capture("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true"),
                      "nproc": os.cpu_count(), "mem": capture("free -m | head -2"), "python_default": capture("python -V")}
    SPEC["_ngpu"] = len([x for x in OUT["machine"]["gpus"].splitlines() if "," in x])
    save()
    os.makedirs(CODE, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD))) as tf:
        tf.extractall(CODE, filter="data")
    env = dict(os.environ, UV_LINK_MODE="copy", UV_PYTHON_PREFERENCE="only-managed")
    step("uv", "command -v uv || pip install -q uv")
    step("swig", "command -v swig || pip install -q swig")
    step("libgl", "ldconfig -p | grep -q libGL.so.1 || (apt-get update -qq && apt-get install -y -qq libgl1 libglib2.0-0)")
    gpu = SPEC["device"] == "gpu"
    step("uv_sync", f"cd {CODE} && uv sync --frozen --no-install-project --python 3.10" + (" --no-install-package torch" if gpu else ""), env=env)
    if gpu:
        step("torch_cuda", f"cd /tmp && uv pip install -q --python {PY} --index-url https://pypi.org/simple torch=={SPEC['torch']}", env=env)
    OUT["install"]["total_s"] = round(time.time() - T0, 1)
    with open(f"{CODE}/check.py", "w") as f:
        f.write(CHECK)
    OUT["checks"]["env"] = capture(f"cd /tmp && {PY} {CODE}/check.py 2>&1 | grep -v -i warn | tail -20")
    with open(f"{WORK}/env_freeze.txt", "w") as f:
        f.write(capture(f"uv pip freeze --python {PY}"))
    save()
    sample_mem([])
    gpu_mon = None
    if gpu:
        gpu_mon = subprocess.Popen(f"nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5 > {WORK}/gpu_usage.csv",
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
