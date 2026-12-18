# Kaggle 커널 안에서 도는 HW4 실행기. launch.py가 SPEC과 PAYLOAD를 채워 넣는다.
import base64, glob, io, json, os, re, shutil, signal, subprocess, tarfile, threading, time

SPEC = json.loads(r'''__SPEC__''')
PAYLOAD = "__PAYLOAD__"

T0 = time.time()
WORK = "/kaggle/working"
CODE = "/tmp/hw4"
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


def capture(cmd, env=None):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env)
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


# tfevents의 스칼라를 json으로 뽑는다(설치한 .venv의 tensorboard로).
SCALARS = r'''
import glob, json, sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
out = {}
for d in sorted(glob.glob(sys.argv[1] + "/*")):
    ea = EventAccumulator(d, size_guidance={"scalars": 0}); ea.Reload()
    out[d.rsplit("/", 1)[-1]] = {t: [[e.step, e.value] for e in ea.Scalars(t)] for t in ea.Tags()["scalars"]}
json.dump(out, open(sys.argv[2], "w"))
'''


class Job:
    def __init__(self, spec, slot, threads):
        self.spec, self.slot, self.threads = spec, slot, threads
        self.dir = f"{WORK}/jobs/{spec['name']}"
        self.code = f"{self.dir}/code"
        self.points, self.peak_mb, self.reason, self.sigint_at, self.device_line = [], 0, None, None, None

    def start(self):
        # run_hw4.py는 자기 파일 기준 ../../data에 기록하므로 job마다 코드 사본을 둔다(동시 job끼리 섞이지 않게).
        shutil.copytree(f"{CODE}/cs285", f"{self.code}/cs285")
        shutil.copytree(f"{CODE}/experiments", f"{self.code}/experiments")
        with open(f"{self.dir}/config.yaml", "w") as f:
            f.write(self.spec["yaml"])
        shutil.copy(f"{self.dir}/config.yaml", f"{self.code}/config.yaml")
        env = dict(os.environ, PYTHONPATH=self.code, MPLBACKEND="Agg", MUJOCO_GL="egl", PYTHONUNBUFFERED="1",
                   OMP_NUM_THREADS=str(self.threads), MKL_NUM_THREADS=str(self.threads),
                   TQDM_MININTERVAL=str(SPEC["tqdm_interval"]))
        args = list(self.spec["args"])
        if SPEC["device"] == "gpu":
            if not any(a in ("-g", "--which_gpu") for a in args):
                env["CUDA_VISIBLE_DEVICES"] = str(self.slot % max(SPEC["_ngpu"], 1))
        elif "--no_gpu" not in args and "-ngpu" not in args:
            args.append("--no_gpu")
        self.cmd = [PY, f"{self.code}/cs285/scripts/run_hw4.py", "-cfg", "config.yaml"] + args
        self.cuda_visible = env.get("CUDA_VISIBLE_DEVICES")
        self.t_start = time.time()
        self.log = open(f"{self.dir}/stdout.log", "wb")
        self.proc = subprocess.Popen(self.cmd, cwd=self.code, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def interrupt(self, reason):
        if self.sigint_at is None:
            self.reason, self.sigint_at = reason, time.time()
            self.proc.send_signal(signal.SIGINT)

    def read(self):
        it, dev, tail = re.compile(rb"\*+ Iteration (\d+) \*+"), re.compile(rb"Using (GPU id \S+|CPU)"), b""
        while True:
            chunk = self.proc.stdout.read1(65536)
            if not chunk:
                break
            self.log.write(chunk)
            self.log.flush()
            parts = re.split(rb"[\r\n]", tail + chunk)
            tail = parts.pop()
            now = round(time.time() - self.t_start, 2)
            for seg in parts:
                m = it.search(seg)
                if m:
                    self.points.append((now, int(m.group(1))))
                m = dev.search(seg)
                if m and self.device_line is None:
                    self.device_line = m.group(1).decode()

    def poll(self):
        hwm = proc_status_mb(self.proc.pid, "VmHWM")
        if hwm:
            self.peak_mb = max(self.peak_mb, hwm)
        if self.sigint_at and self.proc.poll() is None and time.time() - self.sigint_at > 60:
            self.proc.kill()
        return self.proc.poll()

    def finish(self):
        self.reader.join(timeout=30)
        self.log.close()
        d = self.dir
        os.makedirs(f"{d}/exp", exist_ok=True)
        for run in glob.glob(f"{self.code}/data/*"):
            shutil.move(run, f"{d}/exp/{os.path.basename(run)}")
        shutil.rmtree(self.code, ignore_errors=True)
        capture(f"cd /tmp && {PY} {CODE}/scalars.py {d}/exp {d}/scalars.json")
        last = {}
        try:
            for run in json.load(open(f"{d}/scalars.json")).values():
                last.update({t: round(v[-1][1], 4) for t, v in run.items() if v})
        except (OSError, ValueError):
            pass
        with open(f"{d}/progress.csv", "w") as f:
            f.write("t_s,iteration_started\n" + "".join(f"{t},{n}\n" for t, n in self.points))
        rec = {"name": self.spec["name"], "cmd": " ".join(self.cmd[1:]), "slot": self.slot, "threads": self.threads,
               "cuda_visible_devices": self.cuda_visible, "device_line": self.device_line,
               "rc": self.proc.returncode, "interrupted": self.reason, "wall_s": round(time.time() - self.t_start, 1),
               "iters_started": len(self.points), "iter_start_times_s": [t for t, _ in self.points],
               "peak_rss_mb": self.peak_mb, "exp_dirs": sorted(os.path.relpath(p, WORK) for p in glob.glob(f"{d}/exp/*")),
               "last_scalars": last}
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
import os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy, torch, gym, mujoco, matplotlib, cv2, tensorboardX, yaml, tqdm
print("python", sys.version.split()[0], "| torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.is_available())
print("numpy", numpy.__version__, "| gym", gym.__version__, "| mujoco", mujoco.__version__, "| matplotlib", matplotlib.__version__,
      "| cv2", cv2.__version__, "| tensorboardX", tensorboardX.__version__, "| tqdm", tqdm.__version__)
if torch.cuda.is_available():
    print("devices", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    for i in range(torch.cuda.device_count()):
        m = torch.nn.Sequential(torch.nn.Linear(27, 128), torch.nn.ReLU(), torch.nn.Linear(128, 21)).to(f"cuda:{i}")
        y = m(torch.randn(1000, 27, device=f"cuda:{i}")); torch.cuda.synchronize(i)
        print(f"mlp ok cuda:{i}", tuple(y.shape))
sys.path.insert(0, sys.argv[1])
from cs285.envs import register_envs
register_envs()
for name in ["cheetah-cs285-v0", "obstacles-cs285-v0", "reacher-cs285-v0"]:
    e = gym.make(name)
    o = e.reset()
    r = e.step(e.action_space.sample())
    print(name, "obs", e.observation_space.shape, "act", e.action_space.shape, "reset", getattr(o, "shape", None), "step_len", len(r))
for name in ["cheetah-cs285-v0", "reacher-cs285-v0"]:
    try:
        e = gym.make(name, render_mode="single_rgb_array"); e.reset()
        img = e.render()
        print("render", name, "MUJOCO_GL", os.environ.get("MUJOCO_GL"), type(img).__name__, numpy.asarray(img).shape)
    except Exception as ex:
        print("render FAIL", name, type(ex).__name__, str(ex)[:200])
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
    step("libgl", "(ldconfig -p | grep -q libGL.so.1 && ldconfig -p | grep -q libEGL.so.1) || "
                  "(apt-get update -qq && apt-get install -y -qq libgl1 libegl1 libglib2.0-0)")
    gpu = SPEC["device"] == "gpu"
    # 로컬 .venv와 같은 lock(저장소 맨 위 uv.lock). GPU면 torch만 빼고 깔았다가 같은 판의 CUDA 휠을 PyPI에서 넣는다.
    step("uv_sync", f"cd {CODE} && uv sync --frozen --no-install-project --python 3.10" + (" --no-install-package torch" if gpu else ""), env=env)
    if gpu:
        step("torch_cuda", f"cd /tmp && uv pip install -q --python {PY} --index-url https://pypi.org/simple torch=={SPEC['torch']}", env=env)
    OUT["install"]["total_s"] = round(time.time() - T0, 1)
    with open(f"{CODE}/check.py", "w") as f:
        f.write(CHECK)
    with open(f"{CODE}/scalars.py", "w") as f:
        f.write(SCALARS)
    t = time.time()
    # 종료 때 mujoco EGL 컨텍스트 소멸자가 무해한 EGL_NOT_INITIALIZED traceback을 찍는다. 그 앞까지만 남긴다.
    chk = capture(f"cd /tmp && MUJOCO_GL=egl {PY} {CODE}/check.py {CODE} 2>&1 | grep -v -i warn")
    OUT["checks"]["env"] = chk.split("Exception ignored in: <function GLContext.__del__")[0].strip()
    OUT["checks"]["env_s"] = round(time.time() - t, 1)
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
