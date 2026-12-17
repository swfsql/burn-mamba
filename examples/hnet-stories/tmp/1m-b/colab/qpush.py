#!/usr/bin/env python3
"""Run a queue file (kaggle/kqueue.txt style, see qsrc.py) on one Colab GPU
VM, then merge its new runs here.

usage: colab/qpush.py [--drive] [--keep] <session> <queue-file>

A foreground script: launch it in the background on this host (nohup … &),
because it holds the `colab exec` of the whole queue. The session must exist
(a GPU runtime).

The Drive path (`--drive`). The user makes the session and mounts Drive by
hand, in an interactive terminal (`colab new -s <session> --gpu L4`, then
`colab drivemount -s <session>`: grant access at the URL, press Enter). This
script does not mount Drive (with no terminal, `colab drivemount` does not
wait for the grant and fails). With `--drive`:
- The probe checks the mount. With no mount, the script stops before any
  binary upload.
- The VM uses the Drive caches (see run_queue_fg.py), copies its output
  archive and a manifest to MyDrive/ai/hnet-1m-b/out/, and releases itself
  (`runtime.unassign()`). Nothing is downloaded here. colab/qpull.py, on a
  CPU session with Drive, pulls the batch later.
- If this host stops during the run, the VM still runs the queue, copies
  the outputs to Drive and releases itself.
- If the copy to Drive fails, the VM stays up and this script downloads the
  outputs and stops the session (as with no `--drive`).
- `--keep`: the VM does not release itself (for a next queue on the same
  mounted VM). Stop it with `colab stop -s <session>`.

With no `--drive`, Drive is used only if it is mounted, and this script
downloads the outputs and stops the session (`--keep`: no stop). The
steps:

1. It packs the light payload: the scripts, `cfg/`, the source runs of the
   queue (qsrc.py) and the queue as `queue.txt`. It uploads the payload in
   4 MB parts (a large upload times out on a slow uplink).
2. It runs colab/run_queue_fg.py in phase `probe`. If the VM or the Drive
   cache has no binary of the tag of bin/hn-cuda.txt, it uploads bin/ in
   parts too.
3. It runs colab/run_queue_fg.py in phase `run` (the whole queue, with
   heartbeats) and streams its output.
4. It downloads the output archive into colab/out/<batch>/ and merges each
   run (and each `cfg/` directory) that does not exist here, as
   kaggle/kpull.sh does.
5. It stops the session if the outputs are safe: downloaded, or copied to
   Drive (`DRIVE_COPY=`). Else the session stays up, so that the outputs are
   not lost: download them, then `colab stop -s <session>`. With `--keep`,
   it never stops the session: it prints a reminder that the session is up
   (and spends compute units) until `colab stop -s <session>`. The next
   qpush.py call on the same session finds the binary on the VM
   (`NEED_BIN=0`) and the corpus caches on its disk, so it uploads no binary
   and builds no corpus.

The batch name is `<YYYYmmdd-HHMMSS>-<session>`, so parallel pushes to
several sessions do not collide. It appends `== <batch> <session> <tag>` and
the queue lines to colab/qbatches.txt.
"""
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
sys.path.insert(0, WS)
from qsrc import jobs, sources  # noqa: E402

CHUNK = 4 * 1024 * 1024


def say(msg):
    print(msg, flush=True)


def colab(*args, capture=True):
    return subprocess.run(["colab", *args], capture_output=capture, text=True)


def upload(session, local, remote):
    """Upload one file, with 3 tries."""
    for attempt in range(3):
        r = colab("upload", "-s", session, local, remote)
        if r.returncode == 0:
            return
        say(f"retry {remote} ({attempt + 1}): {r.stderr.strip() or r.stdout.strip()}")
    sys.exit(f"upload failed: {local} -> {remote}")


def upload_parts(session, archive, remote_prefix):
    """Upload `archive` in CHUNK parts as `<remote_prefix>_NNN`. The parts go
    straight into /content (a flat path), so the upload does not need a remote
    directory that does not exist yet."""
    n = 0
    with open(archive, "rb") as f:
        while buf := f.read(CHUNK):
            part = f"{archive}.part{n:03d}"
            with open(part, "wb") as p:
                p.write(buf)
            upload(session, part, f"{remote_prefix}_{n:03d}")
            say(f"uploaded {remote_prefix}_{n:03d} ({len(buf) // 1024} KB)")
            n += 1


def exec_job(session, stage, job, stream):
    """Upload the job (`phase` = `stage`) and run run_queue_fg.py. Returns
    the output lines and the exit code."""
    path = os.path.join(stage, "qjob.json")
    with open(path, "w") as f:
        json.dump(job, f)
    upload(session, path, "/content/qjob.json")
    cmd = ["colab", "exec", "-s", session, "--timeout", "0", "-f", os.path.join(HERE, "run_queue_fg.py")]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in proc.stdout:
        lines.append(line.rstrip("\n"))
        if stream:
            print(line, end="", flush=True)
    return lines, proc.wait()


def marker(lines, key):
    """The value of the last `key=value` line of `lines`, or `None`."""
    values = [line.split("=", 1)[1].strip() for line in lines if line.startswith(key + "=")]
    return values[-1] if values else None


def merge(out_dir):
    """Merge the runs and `cfg/` directories of `out_dir` that do not exist
    in the workspace. Returns the merged run names."""
    merged = []
    for kind in ("runs", "cfg"):
        src = os.path.join(out_dir, kind)
        if not os.path.isdir(src):
            continue
        for name in sorted(os.listdir(src)):
            dst = os.path.join(WS, kind, name)
            if os.path.exists(dst):
                say(f"exists: {kind}/{name} (kept in {src}/{name})")
                continue
            shutil.copytree(os.path.join(src, name), dst)
            if kind == "runs":
                merged.append(name)
    return merged


def main():
    args = sys.argv[1:]
    flags = set()
    while args and args[0] in ("--drive", "--keep"):
        flags.add(args.pop(0))
    require_drive, keep = "--drive" in flags, "--keep" in flags
    if len(args) != 2:
        sys.exit("usage: colab/qpush.py [--drive] [--keep] <session> <queue-file>")
    session, queue = args
    lines = jobs(queue)
    if not lines:
        sys.exit(f"{queue} has no job lines")
    srcs = sources(lines)
    for s in srcs:
        if not os.path.isdir(os.path.join(WS, "runs", s)):
            sys.exit(f"missing source run: runs/{s}")
    tag = next(line[5:].strip() for line in open(os.path.join(WS, "bin", "hn-cuda.txt")) if line.startswith("tag: "))
    batch = f"{time.strftime('%Y%m%d-%H%M%S')}-{session}"
    stage = f"/tmp/colab-push-{batch}"
    os.makedirs(stage)
    with open(os.path.join(stage, "queue.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    light = os.path.join(stage, "light.tgz")
    with tarfile.open(light, "w:gz") as tar:
        for name in sorted(os.listdir(WS)):
            if name.endswith((".sh", ".py")):
                tar.add(os.path.join(WS, name), arcname=name)
        tar.add(os.path.join(WS, "cfg"), arcname="cfg")
        for s in srcs:
            tar.add(os.path.join(WS, "runs", s), arcname=f"runs/{s}")
        tar.add(os.path.join(stage, "queue.txt"), arcname="queue.txt")
    say(f"batch {batch}, tag {tag}, light payload {os.path.getsize(light) // 1024} KB, sources: {srcs or 'none'}")
    upload_parts(session, light, f"/content/qpay-{batch}-light")

    job = {"batch": batch, "tag": tag, "phase": "probe", "unassign": require_drive and not keep}
    probe, rc = exec_job(session, stage, job, stream=True)
    need = marker(probe, "NEED_BIN")
    if rc != 0 or need is None:
        sys.exit(f"the probe failed (rc={rc})")
    if require_drive and marker(probe, "DRIVE_OK") != "1":
        sys.exit(f"--drive: Drive is not mounted on {session} (run `colab drivemount -s {session}` "
                 f"in an interactive terminal). Nothing ran: the session is still up.")
    if need == "1":
        binary = os.path.join(stage, "bin.tgz")
        with tarfile.open(binary, "w:gz") as tar:
            for name in ("hn-cuda", "hn-cuda.txt"):
                tar.add(os.path.join(WS, "bin", name), arcname=f"bin/{name}")
        upload_parts(session, binary, f"/content/qpay-{batch}-bin")

    with open(os.path.join(HERE, "qbatches.txt"), "a") as f:
        f.write(f"== {batch} {session} {tag}\n" + "\n".join(lines) + "\n")
    out_lines, rc = exec_job(session, stage, dict(job, phase="run"), stream=True)
    remote = marker(out_lines, "OUT_ARCHIVE")
    drive_copy = marker(out_lines, "DRIVE_COPY")
    if rc != 0 or remote is None:
        if any(line.startswith("UNASSIGN:") for line in out_lines):
            sys.exit(f"the run failed (rc={rc}) in its setup: the VM released itself")
        sys.exit(f"the run failed (rc={rc}): the session {session} stays up")
    if require_drive and drive_copy:
        if keep:
            say(f"--keep: the session {session} is STILL RUNNING and spends compute units "
                f"until you run: colab stop -s {session}")
        else:
            say(f"the VM released itself (UNASSIGN: {any(line.startswith('UNASSIGN:') for line in out_lines)})")
        say(f"outputs on Drive: {drive_copy}. Pull them with colab/qpull.py <cpu-session-with-Drive>.")
        return

    out_dir = os.path.join(HERE, "out", batch)
    os.makedirs(out_dir, exist_ok=True)
    local = os.path.join(out_dir, os.path.basename(remote))
    r = colab("download", "-s", session, remote, local)
    downloaded = r.returncode == 0 and os.path.exists(local)
    if downloaded:
        with tarfile.open(local) as tar:
            tar.extractall(out_dir, filter="data")
        merged = merge(out_dir)
        say(f"merged {len(merged)} runs from {out_dir}")
        if merged:
            subprocess.run(["python3", "summ.py", *merged], cwd=WS)
    else:
        say(f"download failed: {r.stderr.strip() or r.stdout.strip()}")
    if keep:
        say(f"--keep: the session {session} is STILL RUNNING and spends compute units "
            f"until you run: colab stop -s {session}")
    elif downloaded or drive_copy:
        colab("stop", "-s", session, capture=False)
        say(f"stopped {session}" + ("" if downloaded else f" (the outputs are on Drive: {drive_copy})"))
    else:
        say(f"the session {session} stays up: download {remote}, then colab stop -s {session}")


if __name__ == "__main__":
    main()
