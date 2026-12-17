"""The Colab side of colab/qpush.py: runs a queue file on the GPU of one Colab
VM. qpush.py uploads /content/qjob.json and runs this file with
`colab exec -s <session> --timeout 0 -f colab/run_queue_fg.py`, two times:

1. Phase `probe`: prints `NEED_BIN=0` if the workspace or the Drive cache
   already holds the binary of the job's tag, else `NEED_BIN=1`.
2. Phase `run`:
   - It unpacks the light payload (scripts, `cfg/`, source runs, `queue.txt`)
     into /content/ws.
   - It installs the binary from the workspace, the Drive cache or the
     uploaded parts (in that order), and puts it into the Drive cache.
   - It restores the text caches of the corpus from Drive. If a cache that
     the queue needs is still missing (CORPUS, plus the probe caches of
     `qsrc.caches`), it downloads the parquet in Python (the Rust HTTPS
     client of the binary gets SIGILL on Colab Xeons).
   - It runs the lines of `queue.txt` one at a time, in order, with
     `bash -c` in the workspace. It logs `start` / `done` / `fail` into
     `qqueue.log`.
   - It packs the new runs, the new `cfg/` directories and `qqueue.log`
     into /content/qout-<batch>.tgz. Then it prints `OUT_ARCHIVE=<path>`
     (and `DRIVE_COPY=<path>` when it copies the archive to Drive).

The Drive cache is used only if Drive is mounted (/content/drive/MyDrive).
Mount it before qpush.py, in an interactive terminal: `colab drivemount -s
<session>`, grant access at the printed URL, then press Enter. With no
terminal (qpush.py --drive), the CLI does not wait for the grant: the mount
fails, but the CLI exits 0. Cache layout (under MyDrive/ai/hnet-1m-b/):
`bin/<tag>/hn-cuda{,.txt}`, `corpus/*.txt`, `out/`.

The process prints a heartbeat line every 60 s while a job runs: a Colab
kernel with no output can go idle, and then Colab takes the VM back.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request

JOB = "/content/qjob.json"
WS = "/content/ws"
DRIVE_ROOT = "/content/drive/MyDrive"
DRIVE = os.path.join(DRIVE_ROOT, "ai", "hnet-1m-b")
CACHE = os.path.expanduser("~/.cache/burn-dataset/tinystories-gpt4-clean")
# The text caches that kaggle/runner.py restores (the screens need them).
CORPUS = ("train-262144-cased.txt", "valid-256-cased.txt", "valid-2048-cased.txt")
PARQUET = "tinystories_gpt4_clean.parquet"
PARQUET_URL = f"https://huggingface.co/datasets/karpathy/tinystories-gpt4-clean/resolve/main/{PARQUET}"
HEARTBEAT = 60


def say(msg):
    print(msg, flush=True)


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())


def drive():
    """The cache directory on Drive, or `None` if Drive is not mounted."""
    return DRIVE if os.path.isdir(DRIVE_ROOT) else None


def tag_of(info):
    """The tag line of a `hn-cuda.txt` (`None` if the file is not there)."""
    if not os.path.exists(info):
        return None
    for line in open(info):
        if line.startswith("tag: "):
            return line[5:].strip()
    return None


def drive_bin(tag):
    """The Drive cache directory of the binary of `tag`, if it is complete."""
    d = drive()
    path = d and os.path.join(d, "bin", tag)
    ok = path and os.path.exists(os.path.join(path, "hn-cuda")) and tag_of(os.path.join(path, "hn-cuda.txt")) == tag
    return path if ok else None


def join_parts(pattern, out):
    """Join the uploaded parts that match `pattern` (in name order) into `out`."""
    parts = sorted(glob.glob(pattern))
    if not parts:
        sys.exit(f"no uploaded parts match {pattern}")
    with open(out, "wb") as f:
        for p in parts:
            with open(p, "rb") as part:
                shutil.copyfileobj(part, f)
    return out


def install_bin(job):
    """Put the binary of the job's tag into WS/bin (see the module header)."""
    tag = job["tag"]
    os.makedirs(os.path.join(WS, "bin"), exist_ok=True)
    if tag_of(os.path.join(WS, "bin", "hn-cuda.txt")) != tag:
        cached = drive_bin(tag)
        if cached:
            for name in ("hn-cuda", "hn-cuda.txt"):
                shutil.copy(os.path.join(cached, name), os.path.join(WS, "bin", name))
            say(f"binary {tag}: from the Drive cache")
        else:
            archive = join_parts(f"/content/qpay-{job['batch']}-bin_*", "/content/qbin.tgz")
            with tarfile.open(archive) as tar:
                tar.extractall(WS, filter="data")
            say(f"binary {tag}: from the uploaded parts")
    os.chmod(os.path.join(WS, "bin", "hn-cuda"), 0o755)
    got = tag_of(os.path.join(WS, "bin", "hn-cuda.txt"))
    if got != tag:
        sys.exit(f"the installed binary has tag {got}, the job wants {tag}")
    d = drive()
    if d and not drive_bin(tag):
        dst = os.path.join(d, "bin", tag)
        os.makedirs(dst, exist_ok=True)
        for name in ("hn-cuda", "hn-cuda.txt"):
            shutil.copy(os.path.join(WS, "bin", name), os.path.join(dst, name))
        say(f"binary {tag}: put into the Drive cache {dst}")


def restore_corpus(lines):
    """Copy the text caches from Drive. Then download the parquet if a cache
    that the queue `lines` needs is still missing and the VM has no parquet.
    The needed caches are CORPUS (the screens) and the caches of the probe
    steps (`qsrc.caches`: `cprobe.sh` without `--chunk-probe-valid 0` and
    `long.sh` read the whole validation split, `ctx.sh -n N` reads N
    stories). With the parquet, the binary builds a missing cache with no
    download (its HTTPS client gets SIGILL on Colab Xeons). save_corpus
    then puts the new cache into the Drive cache."""
    sys.path.insert(0, WS)
    from qsrc import caches  # the copy of the payload

    os.makedirs(CACHE, exist_ok=True)
    d = drive()
    if d:
        for src in glob.glob(os.path.join(d, "corpus", "*.txt")):
            dst = os.path.join(CACHE, os.path.basename(src))
            if not os.path.exists(dst):
                shutil.copy(src, dst)
                say(f"corpus: {os.path.basename(src)} from Drive")
    needed = sorted(set(CORPUS) | set(caches(lines)))
    missing = [name for name in needed if not os.path.exists(os.path.join(CACHE, name))]
    pq = os.path.join(CACHE, PARQUET)
    if missing and (not os.path.exists(pq) or os.path.getsize(pq) < 600_000_000):
        say(f"corpus: {', '.join(missing)} missing, downloading the parquet")
        urllib.request.urlretrieve(PARQUET_URL, pq)
        say(f"corpus: parquet {os.path.getsize(pq) // (1024 * 1024)} MB")


def save_corpus():
    """Copy the text caches that Drive does not hold yet to Drive."""
    d = drive()
    if not d:
        return
    os.makedirs(os.path.join(d, "corpus"), exist_ok=True)
    for src in glob.glob(os.path.join(CACHE, "*.txt")):
        dst = os.path.join(d, "corpus", os.path.basename(src))
        if not os.path.exists(dst):
            shutil.copy(src, dst)
            say(f"corpus: {os.path.basename(src)} put into the Drive cache")


def latest_log_line():
    """The last line of the newest `stdout.log` under WS/runs."""
    logs = [(os.path.getmtime(p), p) for p in glob.glob(os.path.join(WS, "runs", "*", "stdout.log"))]
    if not logs:
        return ""
    _, latest = max(logs)
    lines = [line for line in open(latest).read().splitlines() if line.strip()]
    return f" [{os.path.basename(os.path.dirname(latest))}] {lines[-1][:140]}" if lines else ""


def run_job(line, log):
    """Run one queue line with `bash -c` in WS. Print a heartbeat each
    HEARTBEAT seconds. Returns the exit code."""
    t0 = time.time()
    log(f"start {now()} {line}")
    proc = subprocess.Popen(["bash", "-c", line], cwd=WS)
    while True:
        try:
            rc = proc.wait(timeout=HEARTBEAT)
            break
        except subprocess.TimeoutExpired:
            say(f"  [hb {(time.time() - t0) / 60:.1f}m]{latest_log_line()}")
    log(f"{'done' if rc == 0 else f'fail rc={rc}'} {now()} ({(time.time() - t0) / 60:.1f} min) {line}")
    return rc


def machine():
    """The system RAM, the CPU count and the free disk of /content."""
    kib = next((int(line.split()[1]) for line in open("/proc/meminfo") if line.startswith("MemTotal:")), 0)
    disk = shutil.disk_usage("/content")
    return f"ram: {kib // 1024} MiB, cpus: {os.cpu_count()}, disk free: {disk.free // 2**30} GiB of {disk.total // 2**30} GiB"


def host():
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True).stdout.strip().replace("\n", "; ")
    return f"host: colab\ngpu: {gpu}\n{machine()}\nstarted: {now()}\n"


def run(job):
    batch = job["batch"]
    archive = join_parts(f"/content/qpay-{batch}-light_*", "/content/qlight.tgz")
    os.makedirs(WS, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(WS, filter="data")
    for path in glob.glob(os.path.join(WS, "*.sh")) + glob.glob(os.path.join(WS, "*.py")):
        os.chmod(path, 0o755)
    install_bin(job)
    lines = [line for line in open(os.path.join(WS, "queue.txt")).read().splitlines() if line.strip()]
    restore_corpus(lines)
    os.makedirs(os.path.join(WS, "runs"), exist_ok=True)
    runs_before = set(os.listdir(os.path.join(WS, "runs")))
    cfg_before = set(os.listdir(os.path.join(WS, "cfg")))
    host_txt = host()
    log_path = os.path.join(WS, "qqueue.log")

    def log(msg):
        say(msg)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    log(f"batch {batch} {host_txt.splitlines()[1]} | {host_txt.splitlines()[2]}")
    for line in lines:
        run_job(line, log)
    log(f"empty {now()}")
    save_corpus()

    new_runs = sorted(set(os.listdir(os.path.join(WS, "runs"))) - runs_before)
    new_cfg = sorted(set(os.listdir(os.path.join(WS, "cfg"))) - cfg_before)
    out = f"/content/qout-{batch}.tgz"
    with tarfile.open(out, "w:gz") as tar:
        for name in new_runs:
            with open(os.path.join(WS, "runs", name, "host.txt"), "w") as f:
                f.write(host_txt)
            tar.add(os.path.join(WS, "runs", name), arcname=f"runs/{name}")
        for name in new_cfg:
            tar.add(os.path.join(WS, "cfg", name), arcname=f"cfg/{name}")
        tar.add(log_path, arcname="qqueue.log")
    say(f"packed {len(new_runs)} runs and {len(new_cfg)} cfg dirs: {os.path.getsize(out) // (1024 * 1024)} MB")
    say(f"OUT_ARCHIVE={out}")
    d = drive()
    if d:
        os.makedirs(os.path.join(d, "out"), exist_ok=True)
        dst = os.path.join(d, "out", os.path.basename(out))
        shutil.copy(out, dst)
        say(f"DRIVE_COPY={dst}")


def main():
    job = json.load(open(JOB))
    if job["phase"] == "probe":
        have = tag_of(os.path.join(WS, "bin", "hn-cuda.txt")) == job["tag"] or drive_bin(job["tag"])
        say(f"drive: {drive() or 'not mounted'}")
        say(f"NEED_BIN={0 if have else 1}")
    elif job["phase"] == "run":
        run(job)
    else:
        sys.exit(f"unknown phase {job['phase']!r}")


# `colab exec -f` runs this file in the kernel's `__main__`. An import (a
# test) runs nothing.
if __name__ == "__main__":
    main()
