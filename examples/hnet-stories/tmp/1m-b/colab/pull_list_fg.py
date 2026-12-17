"""The Colab side of colab/qpull.py: lists the finished batches on Drive.

qpull.py runs it with `colab exec -s <session> -f colab/pull_list_fg.py` on a
session with Drive mounted (a CPU session is enough). It prints `DRIVE_OK=1`
or `DRIVE_OK=0`, then one `DONE <json>` line per manifest
`MyDrive/ai/hnet-1m-b/out/<batch>.done` (written by run_queue_fg.py after
the archive). The check of the mount runs in a subprocess with a timeout, so
a hung mount does not block the kernel.
"""
import glob
import json
import os
import subprocess

DRIVE_ROOT = "/content/drive/MyDrive"
OUT = os.path.join(DRIVE_ROOT, "ai", "hnet-1m-b", "out")


def main():
    try:
        ok = subprocess.run(["test", "-d", DRIVE_ROOT], timeout=30).returncode == 0
    except subprocess.TimeoutExpired:
        ok = False
    print(f"DRIVE_OK={1 if ok else 0}", flush=True)
    if not ok:
        return
    for path in sorted(glob.glob(os.path.join(OUT, "*.done"))):
        with open(path) as f:
            manifest = json.load(f)
        print("DONE " + json.dumps(manifest, separators=(",", ":")), flush=True)


# `colab exec -f` runs this file in the kernel's `__main__`.
if __name__ == "__main__":
    main()
