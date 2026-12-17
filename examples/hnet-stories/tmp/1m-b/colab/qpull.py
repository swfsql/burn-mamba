#!/usr/bin/env python3
"""Pull the finished Colab batches from Drive and merge their runs here.

usage: colab/qpull.py [--keep] <session>

The Drive path of colab/qpush.py ends with the outputs on Drive
(MyDrive/ai/hnet-1m-b/out/<batch>.tgz plus the manifest <batch>.done) and
the VM released. To pull them, the user makes a session and mounts Drive by
hand (a CPU session is enough):

    colab new -s pull && colab drivemount -s pull   # interactive grant

Then this script:
1. Runs colab/pull_list_fg.py on the session: the manifests on Drive.
2. For each batch that colab/pulled.txt does not list: downloads its
   archive into colab/out/<batch>/, checks the size against the manifest,
   unpacks it, merges each run and `cfg/` directory that does not exist
   here (as qpush.py does), runs summ.py on the merged runs, and appends
   the batch to colab/pulled.txt.
3. Stops the session (`--keep`: no stop).

It never deletes a file on Drive.
"""
import json
import os
import subprocess
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from qpush import colab, merge, say  # noqa: E402

PULLED = os.path.join(HERE, "pulled.txt")


def main():
    args = sys.argv[1:]
    keep = args[:1] == ["--keep"]
    if keep:
        args = args[1:]
    if len(args) != 1:
        sys.exit("usage: colab/qpull.py [--keep] <session>")
    session = args[0]
    r = subprocess.run(["colab", "exec", "-s", session, "-f", os.path.join(HERE, "pull_list_fg.py")],
                       capture_output=True, text=True)
    lines = r.stdout.splitlines()
    if "DRIVE_OK=1" not in lines:
        sys.exit(f"Drive is not mounted on {session} (rc={r.returncode}): run "
                 f"`colab drivemount -s {session}` in an interactive terminal. {r.stderr.strip()[-500:]}")
    manifests = [json.loads(line[5:]) for line in lines if line.startswith("DONE ")]
    pulled = set(open(PULLED).read().split()) if os.path.exists(PULLED) else set()
    todo = [m for m in manifests if m["batch"] not in pulled]
    say(f"{len(manifests)} batches on Drive, {len(todo)} to pull")
    for m in todo:
        out_dir = os.path.join(HERE, "out", m["batch"])
        os.makedirs(out_dir, exist_ok=True)
        local = os.path.join(out_dir, os.path.basename(m["archive"]))
        d = colab("download", "-s", session, m["archive"], local)
        size = os.path.getsize(local) if os.path.exists(local) else -1
        if d.returncode != 0 or size != m["bytes"]:
            say(f"{m['batch']}: download failed ({size} of {m['bytes']} bytes): "
                f"{d.stderr.strip() or d.stdout.strip()}")
            continue
        with tarfile.open(local) as tar:
            tar.extractall(out_dir, filter="data")
        with open(os.path.join(out_dir, "manifest.json"), "w") as f:
            json.dump(m, f, indent=1)
        merged = merge(out_dir)
        say(f"{m['batch']}: merged {len(merged)} runs ({', '.join(merged) or 'none'})")
        if merged:
            subprocess.run(["python3", "summ.py", *merged], cwd=WS)
        with open(PULLED, "a") as f:
            f.write(m["batch"] + "\n")
    if keep:
        say(f"--keep: the session {session} is STILL RUNNING until you run: colab stop -s {session}")
    else:
        colab("stop", "-s", session, capture=False)
        say(f"stopped {session}")


if __name__ == "__main__":
    main()
