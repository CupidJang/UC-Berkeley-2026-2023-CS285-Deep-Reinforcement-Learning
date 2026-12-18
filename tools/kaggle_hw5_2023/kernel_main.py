# Kaggle 커널 안에서 도는 HW5(2023) 실행기(CPU). launch.py가 SPEC과 PAYLOAD를 채워 넣는다.
import base64, io, json, os, re, shutil, signal, subprocess, tarfile, threading, time

SPEC = json.loads(r'''__SPEC__''')
PAYLOAD = "__PAYLOAD__"

T0 = time.time()
WORK = "/kaggle/working"
CODE = "/tmp/hw5_2023"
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


def capture(cmd, env=None, timeout=None, cwd=None):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env, timeout=timeout, cwd=cwd)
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
            f.write("t_s,used_mb,jobs_rss_mb\n")
            first[0] = False
        f.write(f"{round(time.time() - T0)},{used},{rss}\n")


TQDM = re.compile(rb"(\d+)/(\d+) \[[^\]]*?(?:,\s*([\d.]+)(it/s|s/it))?\]")


class Job:
    def __init__(self, spec, slot, threads):
        self.spec, self.slot, self.threads = spec, slot, threads
        self.dir = f"{WORK}/jobs/{spec['name']}"
        self.peak_mb, self.reason, self.sigint_at, self.last_step, self.last_its = 0, None, None, None, None

    def start(self):
        os.makedirs(self.dir, exist_ok=True)
        env = dict(os.environ, PYTHONPATH=CODE, MPLBACKEND="Agg", PYTHONUNBUFFERED="1", WANDB_MODE="disabled",
                   TORCH_COMPILE_DISABLE="1", OMP_NUM_THREADS=str(self.threads), MKL_NUM_THREADS=str(self.threads),
                   TQDM_MININTERVAL=str(SPEC["tqdm_interval"]))
        if self.spec["script"] == "finetune":  # finetune은 데이터셋 파일에 다시 쓴다 → job마다 따로 복사한 폴더
            ds = f"{WORK}/datasets_ft/{self.spec['name']}"
            os.makedirs(ds, exist_ok=True)
            shutil.copy(f"{CODE}/datasets/{self.spec['dataset']}.pkl", ds)
        else:
            ds = f"{CODE}/datasets"
        self.cmd = [PY, f"{CODE}/cs285/scripts/run_hw5_{self.spec['script']}.py"] + self.spec["args"] + ["--dataset_dir", ds, "--no_gpu"]
        self.before = set(os.listdir(f"{WORK}/data"))
        self.t_start = time.time()
        self.log = open(f"{self.dir}/stdout.log", "wb")
        self.proc = subprocess.Popen(self.cmd, cwd=CODE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def interrupt(self, reason):
        if self.sigint_at is None:
            self.reason, self.sigint_at = reason, time.time()
            self.proc.send_signal(signal.SIGINT)

    def read(self):
        tail = b""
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
                        prog.write(f"{now},{m.group(1).decode()},{m.group(2).decode()},{(m.group(3) or b'').decode()},"
                                   f"{(m.group(4) or b'').decode()}\n")
                        prog.flush()

    def poll(self):
        hwm = proc_status_mb(self.proc.pid, "VmHWM")
        if hwm:
            self.peak_mb = max(self.peak_mb, hwm)
        if self.sigint_at and self.proc.poll() is None and time.time() - self.sigint_at > 90:
            self.proc.kill()
        return self.proc.poll()

    def finish(self, logdirs):
        self.reader.join(timeout=30)
        self.log.close()
        rec = {"name": self.spec["name"], "cmd": " ".join(self.cmd[1:]), "threads": self.threads, "rc": self.proc.returncode,
               "interrupted": self.reason, "wall_s": round(time.time() - self.t_start, 1), "last_step": self.last_step,
               "last_it_s": self.last_its, "peak_rss_mb": self.peak_mb, "new_logdirs_since_start": logdirs}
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
                time.sleep(3)  # 로그 폴더 이름(초 단위 시각)이 겹치지 않게 띄운다
            if time.time() - T0 >= DEADLINE:
                queue.clear()
                for j in running:
                    j.interrupt("deadline")
            for j in list(running):
                if j.poll() is not None:
                    # 이 job의 로그 폴더: stdout에 찍힌 경로가 없으므로, 시작 뒤 새로 생긴 폴더 중 yaml의 이름을 포함하는 것
                    new = sorted(set(os.listdir(f"{WORK}/data")) - j.before)
                    j.finish(new)
                    running.remove(j)
                    free.append(j.slot)
            if tick % 5 == 0:
                sample_mem(running)
            tick += 1
            time.sleep(2)


CHECK = r'''
import sys, pickle, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1])
import numpy, torch, gym, networkx
print("python", sys.version.split()[0], "| torch", torch.__version__, "| numpy", numpy.__version__, "| gym", gym.__version__)
import cs285.envs
from cs285.agents import agents
print("agents", sorted(agents))
for name in ("PointmassEasy-v0", "PointmassMedium-v0", "PointmassHard-v0"):
    env = gym.make(name); ob = env.reset(); r = env.step(0)
    print(name, "obs", numpy.asarray(ob).shape, "step ok")
for p in sys.argv[2:]:
    with open(p, "rb") as f:
        b = pickle.load(f)
    n = len(b)
    print(p.split("/")[-1], "size", n, "reward0", int((b.rewards[:n] == 0).sum()), "dones", int(b.dones[:n].sum()))
'''


def main():
    os.makedirs(WORK, exist_ok=True)
    OUT["machine"] = {"nproc": os.cpu_count(), "mem": capture("free -m | head -2"), "python_default": capture("python -V")}
    save()
    os.makedirs(CODE, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD))) as tf:
        tf.extractall(CODE, filter="data")
    for d in ("data", "exploration"):  # 스크립트가 쓰는 폴더를 출력 폴더로 연결
        os.makedirs(f"{WORK}/{d}", exist_ok=True)
        os.symlink(f"{WORK}/{d}", f"{CODE}/{d}")
    env = dict(os.environ, UV_LINK_MODE="copy", UV_PYTHON_PREFERENCE="only-managed")
    step("uv", "command -v uv || pip install -q uv")
    step("swig", "command -v swig || pip install -q swig")
    step("uv_sync", f"cd {CODE} && uv sync --frozen --no-install-project --python 3.10", env=env)
    OUT["install"]["total_s"] = round(time.time() - T0, 1)
    with open(f"{WORK}/env_freeze.txt", "w") as f:
        f.write(capture(f"uv pip freeze --python {PY}"))
    save()

    with open(f"{CODE}/check.py", "w") as f:
        f.write(CHECK)
    pkls = " ".join(f"{CODE}/datasets/{d}.pkl" for d in SPEC["datasets"])
    chk = capture(f"{PY} {CODE}/check.py {CODE} {pkls} 2>&1 | grep -v -i warn", timeout=900, cwd="/tmp")
    OUT["checks"]["env"] = chk[-4000:]
    with open(f"{WORK}/data_check.txt", "w") as f:
        f.write(chk)
    save()

    sample_mem([])
    try:
        run_stages()
    finally:
        OUT["done"] = True
        save()
        print(json.dumps(OUT, indent=1))


if __name__ == "__main__":
    main()
