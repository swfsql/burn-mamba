#!/usr/bin/env python3
"""Pull the finished Colab batches from Drive to this host and merge their runs.

usage: colab/qpull.py [<batch> ...]   (default: every batch not pulled yet)

A Colab run with Drive (colab/qpush.py, see run_queue_fg.py) ends with its
archive and its manifest on Drive (`hnet-1m-b/out/<batch>.tgz` and
`<batch>.done`, under the app root of colab/gdrive.py) and the VM released.
qpush.py pulls its own batch at the end. This script pulls the batches that
were not pulled (for example after this host stopped during a run). It needs
no Colab session: it reads Drive directly with colab/gdrive.py.

For each batch that colab/pulled.txt does not list (or each <batch> given):
it downloads the manifest and the archive (MD5 checked) into
colab/out/<batch>/, checks the size against the manifest, unpacks it, merges
each run and `cfg/` directory that does not exist here (as kaggle/kpull.sh
does), runs summ.py on the merged runs, and appends the batch to
colab/pulled.txt. It never deletes a file on Drive.
"""
import json
import os
import subprocess
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import gdrive  # noqa: E402

OUT = "hnet-1m-b/out"
PULLED = os.path.join(HERE, "pulled.txt")


def say(msg):
    print(msg, flush=True)


def merge(out_dir):
    """Merge the runs and `cfg/` directories of `out_dir` that do not exist
    in the workspace. Returns the merged run names."""
    import shutil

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


def pulled():
    return set(open(PULLED).read().split()) if os.path.exists(PULLED) else set()


def pull(only=None):
    """Pull the batches `only` (a list), or every batch not pulled yet.
    Returns the pulled batch names. Stops (SystemExit) on a Drive error."""
    folder = gdrive.resolve(OUT)
    if folder is None:
        say(f"no {OUT} on Drive yet")
        return []
    done = sorted(f["name"][: -len(".done")] for f in gdrive.children(folder) if f["name"].endswith(".done"))
    todo = [b for b in done if (b in only if only else b not in pulled())]
    if only:
        for b in only:
            if b not in done:
                say(f"{b}: no manifest on Drive")
    say(f"{len(done)} batches on Drive, {len(todo)} to pull")
    out = []
    for batch in todo:
        out_dir = os.path.join(HERE, "out", batch)
        os.makedirs(out_dir, exist_ok=True)
        manifest_path = os.path.join(out_dir, "manifest.json")
        gdrive.get(f"{OUT}/{batch}.done", manifest_path)
        m = json.load(open(manifest_path))
        local = os.path.join(out_dir, os.path.basename(m["archive"]))
        gdrive.get(m["archive"], local)
        if os.path.getsize(local) != m["bytes"]:
            say(f"{batch}: the archive has {os.path.getsize(local)} bytes, the manifest says {m['bytes']}")
            continue
        with tarfile.open(local) as tar:
            tar.extractall(out_dir, filter="data")
        merged = merge(out_dir)
        say(f"{batch}: merged {len(merged)} runs ({', '.join(merged) or 'none'})")
        if merged:
            subprocess.run(["python3", "summ.py", *merged], cwd=WS)
        with open(PULLED, "a") as f:
            f.write(batch + "\n")
        out.append(batch)
    return out


def main():
    args = sys.argv[1:]
    if any(a.startswith("-") for a in args):
        sys.exit(__doc__)
    pull(args or None)


if __name__ == "__main__":
    main()
