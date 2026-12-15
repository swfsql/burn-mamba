import os
import subprocess
import tarfile

ws = "/content/ws"
target = "s1-r128-q0625-mgr1-14400-d"
print(f"=== Running long.sh on {target} ===", flush=True)
r1 = subprocess.run(["./long.sh", target], cwd=ws, capture_output=True, text=True)
print(r1.stdout.strip(), flush=True)
if r1.returncode != 0:
    print("long.sh stderr:", r1.stderr[-500:], flush=True)

print(f"=== Running ctx.sh on {target} 2048 ===", flush=True)
r2 = subprocess.run(["./ctx.sh", target, "2048"], cwd=ws, capture_output=True, text=True)
print(r2.stdout.strip(), flush=True)
if r2.returncode != 0:
    print("ctx.sh stderr:", r2.stderr[-500:], flush=True)

out_tgz = "/content/l4b_export.tar.gz"
keep_runs = [
    "s1-r128-q0625-d",
    "s1-r128-q0625-mgr1-d",
    "s1-r128-q0625-mgr1-5630-d",
    "s1-r128-q0625-mgr1-9600-d",
    "s1-r128-q0625-mgr1-14400-d",
    "s2-cartesia-mlp-v2-d",
    "s2-cartesia-mlp-v2-5630-d",
    "s2-cartesia-mlp-v2-9600-d",
    "s2-cartesia-mlp-v2-14400-d",
]
with tarfile.open(out_tgz, "w:gz") as tf:
    for rname in keep_runs:
        rdir = os.path.join(ws, "runs", rname)
        if not os.path.isdir(rdir):
            continue
        for fn in os.listdir(rdir):
            if fn == "optim.bpk":
                continue
            tf.add(os.path.join(rdir, fn), arcname=f"runs/{rname}/{fn}")
    # Also grab early collapse logs from trunk s2-cartesia-mlp-v2
    for trunk in ("s2-cartesia-mlp-v2", "s1-r128-q0625-mgr1-14400"):
        p = os.path.join(ws, "runs", trunk, "stdout.log")
        if os.path.exists(p):
            tf.add(p, arcname=f"runs/{trunk}/stdout.log")
    for sub in ("long", "ctx"):
        sdir = os.path.join(ws, sub)
        if os.path.isdir(sdir):
            for root, _, files in os.walk(sdir):
                for fn in files:
                    if fn.endswith(".bpk"):
                        continue
                    full = os.path.join(root, fn)
                    tf.add(full, arcname=os.path.relpath(full, ws))

print("Exported:", out_tgz, os.path.getsize(out_tgz) // (1024 * 1024), "MB", flush=True)
