#!/usr/bin/env python3
"""Run a queue file (kaggle/kqueue.txt style, see qsrc.py) on one Colab GPU
VM, then merge its new runs here.

usage: colab/qpush.py [--no-drive] [--keep] <session> <queue-file>

A foreground script: launch it in the background on this host (nohup … &),
because it holds the `colab exec` of the whole queue. The session must exist
(`colab new -s <session> --gpu L4`). Several pushes to several sessions can
run in parallel.

Two modes:
- Drive (the default). The VM uses the Drive cache of colab/gdrive.py (the
  binary, the corpus and the parquet: see run_queue_fg.py), uploads its
  output archive and a manifest to Drive, and releases itself
  (`runtime.unassign()`). Then this script pulls the batch from Drive
  directly (colab/qpull.py). No Drive grant is needed per session: the VM
  gets the client and the refresh token of `.gdrive/` (scope `drive.file`)
  in a separate upload, and deletes them at the end of the run. If this host
  stops during the run, the VM still finishes, uploads and releases itself:
  then pull the batch later with `colab/qpull.py`.
- No Drive (`--no-drive`, only when asked). The binary goes up in parts
  when the VM has none, the VM downloads the parquet, and this script
  downloads the output archive (`colab download`) and stops the session.
  The outputs are only on the VM until this script downloads them: if this
  host stops during the run, nothing stops the VM. So use this mode only
  when Drive does not work, and with no `--keep` (the script refuses
  `--no-drive --keep`).

No automatic fallback. In the Drive mode, if Drive does not work here (no
`.gdrive/token.json`, or the token refresh fails), the script stops before
any upload. If Drive does not work on the VM (the probe prints
`DRIVE_OK=0`), the script stops the session and stops. Fix Drive (for
example `colab/gdrive.py auth`), or push again with `--no-drive`.

A failed output upload. If the upload of the outputs to Drive fails at the
end of the run, the VM tries again every 2 min for 30 min. If it still
fails, the VM prints `DISCARDED`, releases itself, and the outputs are lost
(this bounds the cost when Drive fails and this host is gone too). This
script then stops with the `DISCARDED` message. With `--keep`, the VM stays
up instead, and this script downloads the archive from it.

`--keep` (Drive mode only): the session stays up at the end (no release, no
stop), for a next queue on the same VM (its binary and corpus caches are
still on its disk). Stop it with `colab stop -s <session>`.

The steps:
1. It packs the light payload: the scripts, `cfg/`, the source runs of the
   queue (qsrc.py) and the queue as `queue.txt`. It uploads the payload in
   4 MB parts (a large upload times out on a slow uplink). In the Drive mode
   it also uploads colab/gdrive.py and the files of `.gdrive/` (by path:
   this script never prints them).
2. It runs colab/run_queue_fg.py in phase `probe`. If neither the VM nor
   the Drive cache has the binary of the tag of bin/hn-cuda.txt, it uploads
   bin/ in parts too.
3. It runs colab/run_queue_fg.py in phase `run` (the whole queue, with
   heartbeats) and streams its output.
4. Drive mode: it pulls the batch from Drive (colab/qpull.py). No-Drive
   mode: it downloads the output archive into colab/out/<batch>/, merges
   each run (and each `cfg/` directory) that does not exist here, as
   kaggle/kpull.sh does, and stops the session.

The batch name is `<YYYYmmdd-HHMMSS>-<session>`, so parallel pushes to
several sessions do not collide. It appends `== <batch> <session> <tag>
<mode>` and the queue lines to colab/qbatches.txt.
"""
import json
import os
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
sys.path.insert(0, WS)
sys.path.insert(0, HERE)
from qsrc import jobs, sources  # noqa: E402

CHUNK = 4 * 1024 * 1024
USAGE = "usage: colab/qpush.py [--no-drive] [--keep] <session> <queue-file>"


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


def drive_sources(srcs):
    """{run: Drive archive} for each source run that a pulled batch made:
    colab/out/<batch>/runs/<run> with the manifest of that batch. The latest
    such batch wins."""
    import glob

    found = {}
    for s in srcs:
        for d in sorted(glob.glob(os.path.join(HERE, "out", "*", "runs", s))):
            manifest = os.path.join(os.path.dirname(os.path.dirname(d)), "manifest.json")
            if os.path.exists(manifest):
                found[s] = json.load(open(manifest))["archive"]
    return found


def drive_here():
    """Stop unless Drive works from this host (a token refresh and the app
    root)."""
    try:
        import gdrive

        gdrive.root_id()
    except BaseException as e:  # gdrive stops with SystemExit on an error
        sys.exit(f"Drive does not work here ({e}). Nothing was uploaded. Fix Drive "
                 "(colab/gdrive.py status, colab/gdrive.py auth), or push with --no-drive.")


def upload_drive_client(session):
    """Upload gdrive.py and the files of `.gdrive/` to flat /content names
    (run_queue_fg.py moves them into place)."""
    import gdrive

    files = [(os.path.join(HERE, "gdrive.py"), "gdrive.py")] + [
        (os.path.join(gdrive.creds_dir(), name), name) for name in ("client.json", "token.json", "state.json")]
    for local, name in files:
        upload(session, local, f"/content/gdrive-{name}")
    say("uploaded the Drive client and its credentials")


def download_and_stop(session, batch, remote, keep):
    """The no-Drive end: download the archive, merge it, stop the session."""
    from qpull import merge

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
    elif downloaded:
        colab("stop", "-s", session, capture=False)
        say(f"stopped {session}")
    else:
        say(f"the session {session} stays up: download {remote}, then colab stop -s {session}")


def main():
    args = sys.argv[1:]
    flags = set()
    while args and args[0] in ("--no-drive", "--keep"):
        flags.add(args.pop(0))
    if len(args) != 2:
        sys.exit(USAGE)
    keep = "--keep" in flags
    use_drive = "--no-drive" not in flags
    if keep and not use_drive:
        sys.exit("--no-drive --keep: refused. With no Drive, the outputs are only on the VM, "
                 "and a kept VM has nothing that stops it. Use one of the two flags.")
    session, queue = args
    lines = jobs(queue)
    if not lines:
        sys.exit(f"{queue} has no job lines")
    srcs = sources(lines)
    for s in srcs:
        if not os.path.isdir(os.path.join(WS, "runs", s)):
            sys.exit(f"missing source run: runs/{s}")
    if use_drive:
        drive_here()
    # A source run that a pulled Drive batch holds stays out of the payload:
    # the VM extracts it from that batch archive (fast inside Google), so a
    # 100 MB checkpoint does not go up in 4 MB parts.
    drive_srcs = drive_sources(srcs) if use_drive else {}
    packed = [s for s in srcs if s not in drive_srcs]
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
        for s in packed:
            tar.add(os.path.join(WS, "runs", s), arcname=f"runs/{s}")
        tar.add(os.path.join(stage, "queue.txt"), arcname="queue.txt")
    say(f"batch {batch}, tag {tag}, light payload {os.path.getsize(light) // 1024} KB, sources: {srcs or 'none'}"
        + (f" (from Drive: {', '.join(sorted(drive_srcs))})" if drive_srcs else ""))
    upload_parts(session, light, f"/content/qpay-{batch}-light")
    if use_drive:
        upload_drive_client(session)

    job = {"batch": batch, "tag": tag, "phase": "probe", "drive": use_drive, "drive_sources": drive_srcs}
    probe, rc = exec_job(session, stage, job, stream=True)
    need = marker(probe, "NEED_BIN")
    if rc != 0 or need is None:
        sys.exit(f"the probe failed (rc={rc}): the session {session} is still up")
    if use_drive and marker(probe, "DRIVE_OK") != "1":
        colab("stop", "-s", session, capture=False)
        sys.exit(f"Drive does not work on the VM (DRIVE_OK=0): stopped {session}, nothing ran. "
                 "Fix Drive, or push again (a new session) with --no-drive.")
    job.update(unassign=use_drive and not keep)
    if need == "1":
        binary = os.path.join(stage, "bin.tgz")
        with tarfile.open(binary, "w:gz") as tar:
            for name in ("hn-cuda", "hn-cuda.txt"):
                tar.add(os.path.join(WS, "bin", name), arcname=f"bin/{name}")
        upload_parts(session, binary, f"/content/qpay-{batch}-bin")

    mode = "drive" if use_drive else "no-drive"
    with open(os.path.join(HERE, "qbatches.txt"), "a") as f:
        f.write(f"== {batch} {session} {tag} {mode}\n" + "\n".join(lines) + "\n")
    out_lines, rc = exec_job(session, stage, dict(job, phase="run"), stream=True)
    remote = marker(out_lines, "OUT_ARCHIVE")
    drive_copy = marker(out_lines, "DRIVE_COPY")
    released = any(line.startswith("UNASSIGN:") for line in out_lines)
    if rc != 0 or remote is None:
        if released:
            sys.exit(f"the run failed (rc={rc}) in its setup: the VM released itself")
        sys.exit(f"the run failed (rc={rc}): the session {session} stays up")
    if not drive_copy:
        if any(line.startswith("DISCARDED:") for line in out_lines):
            sys.exit(f"DISCARDED: the outputs of {batch} did not reach Drive in 30 min of tries. "
                     "The VM released itself and its outputs are lost.")
        if use_drive:  # --keep: the VM is still up with the outputs
            say("WARNING: the outputs did not reach Drive: downloading them from the kept VM")
        download_and_stop(session, batch, remote, keep)
        return
    if keep:
        say(f"--keep: the session {session} is STILL RUNNING and spends compute units "
            f"until you run: colab stop -s {session}")
    else:
        say(f"the VM released itself: {released}")
    try:
        from qpull import pull

        pull([batch])
    except BaseException as e:
        say(f"the pull from Drive failed ({e}): the batch is safe on Drive ({drive_copy}). "
            f"Pull it later: colab/qpull.py {batch}")


if __name__ == "__main__":
    main()
