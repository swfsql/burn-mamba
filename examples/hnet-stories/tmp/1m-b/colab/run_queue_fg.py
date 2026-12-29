"""The Colab side of colab/qpush.py: runs a queue file on the GPU of one Colab
VM. qpush.py uploads /content/qjob.json and runs this file with
`colab exec -s <session> --timeout 0 -f colab/run_queue_fg.py`, two times:

1. Phase `probe`: with `drive` in the job, it installs the Drive client and
   checks the access (`DRIVE_OK=1` or `DRIVE_OK=0`). It prints `NEED_BIN=0`
   if the workspace or the Drive cache already holds the binary of the
   job's tag, else `NEED_BIN=1`.
2. Phase `run`:
   - It unpacks the light payload (scripts, `cfg/`, source runs, `queue.txt`)
     into /content/ws.
   - It installs the binary from the workspace, the Drive cache or the
     uploaded parts (in that order), and puts it into the Drive cache.
   - It gets the text caches of the corpus that the queue needs (CORPUS,
     plus the probe caches of `qsrc.caches`) from Drive. If a cache is still
     missing and the VM has no parquet, it gets the parquet from Drive, else
     from the network, in Python (the Rust HTTPS client of the binary gets
     SIGILL on Colab Xeons). With the parquet, the binary builds a missing
     cache.
   - It runs the lines of `queue.txt` one at a time, in order, with
     `bash -c` in the workspace. It logs `start` / `done` / `fail` into
     `qqueue.log`.
   - It puts the new text caches and the parquet into the Drive cache.
   - It packs the new runs, the new `cfg/` directories and `qqueue.log`
     into /content/qout-<batch>.tgz, and prints `OUT_ARCHIVE=<path>`.
   - With Drive, it uploads the archive to `hnet-1m-b/out/<batch>.tgz`, then
     the manifest `hnet-1m-b/out/<batch>.done` (JSON), and prints
     `DRIVE_COPY=<path>`. colab/qpull.py finds the batches by their
     manifests. If the upload fails, it tries again each RETRY_EVERY
     seconds (2 min) for RETRY_WINDOW seconds (30 min).
   - It deletes the Drive credentials from the VM.
   - With `unassign` in the job (Drive mode, no --keep), it releases the VM
     (`google.colab.runtime.unassign()`) as its last step: after the Drive
     upload, or, if the upload still fails after RETRY_WINDOW, with a
     `DISCARDED` line. Then the outputs are lost with the VM. This bounds
     the cost when Drive fails and this host is gone too. With no
     `unassign` (no Drive, or --keep), the VM stays up for qpush.py.

Drive. The client is colab/gdrive.py (scope `drive.file`: the app sees only
its own files, under its app root `hnet-cache`). qpush.py uploads it with
its credentials (flat names /content/gdrive-*), and the probe moves them to
GDRIVE (mode 700). The Drive layout, under the app root:
- `dataset/tiny-stories/`: the corpus text caches (`*.txt`) and the parquet.
- `hnet-1m-b/bin/<tag>/hn-cuda{,.txt}`: the binaries.
- `hnet-1m-b/out/`: the output archives and their manifests.
gdrive.py uploads under a temporary name, checks the MD5, then renames, so a
parallel session never reads a partial file. `hn-cuda.txt` goes last: a
binary counts only when its `hn-cuda.txt` names the tag. A failed Drive call
never stops the run: it prints `drive: … failed` and the run goes on with
no cache.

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
GDRIVE = "/content/.gdrive"
DATASET = "dataset/tiny-stories"
BIN = "hnet-1m-b/bin"
OUT = "hnet-1m-b/out"
CACHE = os.path.expanduser("~/.cache/burn-dataset/tinystories-gpt4-clean")
# The text caches that kaggle/runner.py restores (the screens need them).
CORPUS = ("train-262144-cased.txt", "valid-256-cased.txt", "valid-2048-cased.txt")
PARQUET = "tinystories_gpt4_clean.parquet"
PARQUET_URL = f"https://huggingface.co/datasets/karpathy/tinystories-gpt4-clean/resolve/main/{PARQUET}"
HEARTBEAT = 60
# After the queue, a failed upload of the outputs to Drive is tried again
# each RETRY_EVERY seconds, for RETRY_WINDOW seconds in total.
RETRY_EVERY = 120
RETRY_WINDOW = 1800

_drive = None  # the gdrive module when Drive works, else None
_queue_started = False


def say(msg):
    print(msg, flush=True)


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())


def setup_drive():
    """Move the uploaded client and credentials into GDRIVE, import the
    client and check the access (a token refresh and the app root). Sets
    `_drive`. Returns True if Drive works."""
    global _drive
    os.makedirs(GDRIVE, mode=0o700, exist_ok=True)
    for name in ("client.json", "token.json", "state.json", "gdrive.py"):
        src = f"/content/gdrive-{name}"
        if os.path.exists(src):
            os.replace(src, os.path.join(GDRIVE, name))
            os.chmod(os.path.join(GDRIVE, name), 0o600)
    if not os.path.exists(os.path.join(GDRIVE, "gdrive.py")):
        say("drive: no client uploaded")
        return False
    os.environ["GDRIVE_DIR"] = GDRIVE
    sys.path.insert(0, GDRIVE)
    try:
        import gdrive

        gdrive.root_id()
        _drive = gdrive
    except BaseException as e:  # gdrive stops with SystemExit on an error
        say(f"drive: the access check failed: {e}")
        _drive = None
    return _drive is not None


def dcall(what, fn, *args):
    """Call a gdrive function. On a failure, print it and return None: a
    Drive problem never stops the run."""
    if _drive is None:
        return None
    try:
        return fn(*args)
    except BaseException as e:
        say(f"drive: {what} failed: {e}")
        return None


def wipe_drive_credentials():
    """Delete the credentials from the VM (at the end of each run)."""
    shutil.rmtree(GDRIVE, ignore_errors=True)
    for path in glob.glob("/content/gdrive-*"):
        os.remove(path)


def tag_of(info):
    """The tag line of a `hn-cuda.txt` (`None` if the file is not there)."""
    if not os.path.exists(info):
        return None
    for line in open(info):
        if line.startswith("tag: "):
            return line[5:].strip()
    return None


def drive_has_bin(tag):
    """True if the Drive cache holds the binary of `tag` (both files, and the
    `hn-cuda.txt` names the tag)."""
    if _drive is None:
        return False
    if not dcall("find bin", _drive.find, f"{BIN}/{tag}/hn-cuda"):
        return False
    probe = f"/content/qprobe-{os.getpid()}.txt"
    if dcall("get hn-cuda.txt", _drive.get, f"{BIN}/{tag}/hn-cuda.txt", probe) is None and not os.path.exists(probe):
        return False
    ok = tag_of(probe) == tag
    os.remove(probe)
    return ok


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
    dst = os.path.join(WS, "bin")
    os.makedirs(dst, exist_ok=True)
    if tag_of(os.path.join(dst, "hn-cuda.txt")) != tag:
        got = drive_has_bin(tag) and all(
            dcall(f"get {name}", _drive.get, f"{BIN}/{tag}/{name}", os.path.join(dst, name)) is not None
            or os.path.exists(os.path.join(dst, name))
            for name in ("hn-cuda", "hn-cuda.txt"))
        if got and tag_of(os.path.join(dst, "hn-cuda.txt")) == tag:
            say(f"binary {tag}: from the Drive cache")
        else:
            archive = join_parts(f"/content/qpay-{job['batch']}-bin_*", "/content/qbin.tgz")
            with tarfile.open(archive) as tar:
                tar.extractall(WS, filter="data")
            say(f"binary {tag}: from the uploaded parts")
    os.chmod(os.path.join(dst, "hn-cuda"), 0o755)
    got = tag_of(os.path.join(dst, "hn-cuda.txt"))
    if got != tag:
        sys.exit(f"the installed binary has tag {got}, the job wants {tag}")
    if _drive is not None and not drive_has_bin(tag):
        for name in ("hn-cuda", "hn-cuda.txt"):  # hn-cuda.txt last (see the header)
            dcall(f"put {name}", _drive.put, os.path.join(dst, name), f"{BIN}/{tag}/{name}", True)
        say(f"binary {tag}: put into the Drive cache")


def restore_corpus(lines):
    """Get the needed text caches from Drive, then the parquet if a cache is
    still missing (see the module header)."""
    sys.path.insert(0, WS)
    from qsrc import caches  # the copy of the payload

    os.makedirs(CACHE, exist_ok=True)
    needed = sorted(set(CORPUS) | set(caches(lines)))
    for name in needed:
        dst = os.path.join(CACHE, name)
        if not os.path.exists(dst) and dcall(f"find {name}", _drive.find if _drive else None, f"{DATASET}/{name}"):
            if dcall(f"get {name}", _drive.get, f"{DATASET}/{name}", dst) is not None or os.path.exists(dst):
                say(f"corpus: {name} from Drive")
    missing = [name for name in needed if not os.path.exists(os.path.join(CACHE, name))]
    pq = os.path.join(CACHE, PARQUET)
    if missing and (not os.path.exists(pq) or os.path.getsize(pq) < 600_000_000):
        if _drive and dcall("find parquet", _drive.find, f"{DATASET}/{PARQUET}"):
            dcall("get parquet", _drive.get, f"{DATASET}/{PARQUET}", pq)
        if os.path.exists(pq) and os.path.getsize(pq) >= 600_000_000:
            say(f"corpus: {', '.join(missing)} missing, the parquet from Drive")
        else:
            say(f"corpus: {', '.join(missing)} missing, downloading the parquet")
            urllib.request.urlretrieve(PARQUET_URL, pq)
        say(f"corpus: parquet {os.path.getsize(pq) // (1024 * 1024)} MB")


def restore_sources(job):
    """Extract the source runs that qpush.py left out of the payload
    (`drive_sources`: run -> Drive archive of the batch that made it) into
    WS/runs. One download per archive. The runs exist before the queue
    starts, so they are not packed as new runs."""
    by_archive = {}
    for run_name, archive in (job.get("drive_sources") or {}).items():
        by_archive.setdefault(archive, []).append(run_name)
    for archive, names in by_archive.items():
        local = "/content/src-" + os.path.basename(archive)
        dcall(f"get {archive}", _drive.get, archive, local)
        if not os.path.exists(local):
            raise SystemExit(f"source runs {names}: could not get {archive} from Drive")
        with tarfile.open(local) as tar:
            members = [m for m in tar.getmembers()
                       if any(m.name == f"runs/{n}" or m.name.startswith(f"runs/{n}/") for n in names)]
            tar.extractall(WS, members=members, filter="data")
        os.remove(local)
        for n in names:
            if not os.path.isdir(os.path.join(WS, "runs", n)):
                raise SystemExit(f"source run {n} is not in {archive}")
            say(f"source: runs/{n} from Drive ({archive})")


def save_corpus():
    """Put the text caches and the parquet that the Drive cache does not hold
    yet into it."""
    if _drive is None:
        return
    pq = os.path.join(CACHE, PARQUET)
    srcs = glob.glob(os.path.join(CACHE, "*.txt")) + ([pq] if os.path.exists(pq) else [])
    for src in srcs:
        name = os.path.basename(src)
        if not dcall(f"find {name}", _drive.find, f"{DATASET}/{name}"):
            dcall(f"put {name}", _drive.put, src, f"{DATASET}/{name}", True)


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
    r = subprocess.run(
        ["bash", "-c", "nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total --format=csv,noheader"],
        capture_output=True, text=True)
    gpu = r.stdout.strip().replace("\n", "; ") or "none"
    return f"host: colab\ngpu: {gpu}\n{machine()}\nstarted: {now()}\n"


def upload_outputs(job, out, new_runs, new_cfg, lines, host_txt):
    """Upload the archive, then its manifest. Returns the Drive path of the
    archive, or None."""
    if _drive is None and not setup_drive():
        return None
    batch = job["batch"]
    name = os.path.basename(out)
    if dcall("put archive", _drive.put, out, f"{OUT}/{name}", True) is None:
        return None
    manifest = {
        "batch": batch, "tag": job["tag"], "archive": f"{OUT}/{name}",
        "bytes": os.path.getsize(out), "runs": new_runs, "cfg": new_cfg,
        "queue": lines, "host": host_txt, "finished": now(),
    }
    local = os.path.join(os.path.dirname(out), f"{batch}.done")
    with open(local, "w") as f:
        json.dump(manifest, f, indent=1)
    if dcall("put manifest", _drive.put, local, f"{OUT}/{batch}.done", True) is None:
        return None
    return f"{OUT}/{name}"


def upload_outputs_retrying(job, out, new_runs, new_cfg, lines, host_txt):
    """upload_outputs, tried again each RETRY_EVERY seconds until it works or
    RETRY_WINDOW seconds pass (a heartbeat line each HEARTBEAT seconds keeps
    the kernel busy). Returns the Drive path of the archive, or None."""
    deadline = time.time() + RETRY_WINDOW
    tries = 1
    while True:
        copied = upload_outputs(job, out, new_runs, new_cfg, lines, host_txt)
        if copied or time.time() + RETRY_EVERY > deadline:
            return copied
        left = (deadline - time.time()) / 60
        say(f"drive: the upload of the outputs failed (try {tries}). Next try in {RETRY_EVERY} s "
            f"({left:.0f} min left)")
        waited = 0
        while waited < RETRY_EVERY:
            step = min(HEARTBEAT, RETRY_EVERY - waited)
            time.sleep(step)
            waited += step
            say(f"  [hb] waiting to try the upload again ({RETRY_EVERY - waited} s)")
        tries += 1


def run(job):
    batch = job["batch"]
    if job.get("drive") and _drive is None:
        setup_drive()  # a new kernel (the probe ran in another one)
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
    restore_sources(job)
    runs_before = set(os.listdir(os.path.join(WS, "runs")))
    cfg_before = set(os.listdir(os.path.join(WS, "cfg")))
    host_txt = host()
    log_path = os.path.join(WS, "qqueue.log")

    def log(msg):
        say(msg)
        with open(log_path, "a") as f:
            f.write(msg + "\n")

    log(f"batch {batch} {host_txt.splitlines()[1]} | {host_txt.splitlines()[2]}")
    global _queue_started
    _queue_started = True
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
    copied = upload_outputs_retrying(job, out, new_runs, new_cfg, lines, host_txt) if job.get("drive") else None
    if copied:
        say(f"DRIVE_COPY={copied}")
    wipe_drive_credentials()
    if not job.get("unassign"):
        return  # no Drive, or --keep: the VM stays up, qpush.py downloads if needed
    from google.colab import runtime

    if copied:
        say("UNASSIGN: the outputs are on Drive, releasing the VM")
    else:
        say(f"DISCARDED: the outputs did not reach Drive in {RETRY_WINDOW // 60} min. "
            f"They are lost with the VM ({out}). UNASSIGN: releasing the VM")
    runtime.unassign()


def main():
    job = json.load(open(JOB))
    if job["phase"] == "probe":
        ok = setup_drive() if job.get("drive") else False
        have = tag_of(os.path.join(WS, "bin", "hn-cuda.txt")) == job["tag"] or drive_has_bin(job["tag"])
        if job.get("drive") and not ok:
            wipe_drive_credentials()
        say(f"DRIVE_OK={1 if ok else 0}")
        say(f"NEED_BIN={0 if have else 1}")
    elif job["phase"] == "run":
        try:
            run(job)
        except BaseException:
            wipe_drive_credentials()
            # A failure in the setup (no queue line started) leaves nothing
            # to save: release the VM. After the queue started, keep the VM,
            # so that its runs can still be downloaded.
            if job.get("unassign") and not _queue_started:
                say("UNASSIGN: the setup failed before the queue, releasing the VM")
                from google.colab import runtime

                runtime.unassign()
            raise
    else:
        sys.exit(f"unknown phase {job['phase']!r}")


# `colab exec -f` runs this file in the kernel's `__main__`. An import (a
# test) runs nothing.
if __name__ == "__main__":
    main()
