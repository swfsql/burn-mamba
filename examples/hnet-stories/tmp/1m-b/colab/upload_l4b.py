import glob
import os
import subprocess
import sys
import tarfile

base = "/shared/projects/burn-mamba/examples/hnet-stories/tmp/1m-b"
out = "/tmp/colab-payload-b.tar.gz"
items = [
    "bin/hn-cuda",
    "bin/hn-cuda.txt",
    "cfg/s2-cartesia-mlp-v2",
    "cfg/s1-r128-q0625",
    "cfg/s1-r128-mr80-c2d",
]
items += [
    os.path.basename(p)
    for p in glob.glob(os.path.join(base, "*.sh")) + glob.glob(os.path.join(base, "*.py"))
]
with tarfile.open(out, "w:gz") as tf:
    for rel in sorted(set(items)):
        tf.add(os.path.join(base, rel), arcname=rel)
print("packed:", out, os.path.getsize(out) // (1024 * 1024), "MB", flush=True)

parts_dir = "/tmp/colab-parts-b"
os.makedirs(parts_dir, exist_ok=True)
chunk = 4 * 1024 * 1024
parts = []
with open(out, "rb") as f:
    idx = 0
    while True:
        buf = f.read(chunk)
        if not buf:
            break
        p = os.path.join(parts_dir, f"part_{idx:02d}")
        with open(p, "wb") as pf:
            pf.write(buf)
        parts.append((idx, p, len(buf)))
        idx += 1
print(f"Split into {len(parts)} parts", flush=True)

for idx, p, sz in parts:
    for attempt in range(3):
        r = subprocess.run(
            ["colab", "upload", "-s", "hnet-l4b", p, f"/content/part_{idx:02d}"],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0:
            print(f"uploaded part_{idx:02d} ({sz // 1024} KB)", flush=True)
            break
        print(f"retry part_{idx:02d} attempt {attempt + 1}: {r.stderr.strip() or r.stdout.strip()}", flush=True)
    else:
        sys.exit(f"failed part_{idx:02d}")
