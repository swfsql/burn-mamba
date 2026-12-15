import glob
import os
import subprocess
import sys
import tarfile
import time
import urllib.request

ws = "/content/ws"
os.makedirs(ws, exist_ok=True)

# 1. Reassemble and unpack payload
tgz = "/content/payload.tar.gz"
if not os.path.exists(f"{ws}/bin/hn-cuda"):
    with open(tgz, "wb") as out:
        for p in sorted(glob.glob("/content/part_*")):
            with open(p, "rb") as f:
                out.write(f.read())
    with tarfile.open(tgz, "r:gz") as tf:
        tf.extractall(ws)
    for p in glob.glob(f"{ws}/*.sh") + glob.glob(f"{ws}/*.py") + [f"{ws}/bin/hn-cuda"]:
        os.chmod(p, 0o755)
    print("Unpacked OK", flush=True)

# 2. Download TinyStories parquet directly via Python (fast gigabit, avoids Xeon SIGILL in Rust TLS)
cache = os.path.expanduser("~/.cache/burn-dataset/tinystories-gpt4-clean")
os.makedirs(cache, exist_ok=True)
pq = os.path.join(cache, "tinystories_gpt4_clean.parquet")
if not os.path.exists(pq) or os.path.getsize(pq) < 600_000_000:
    url = "https://huggingface.co/datasets/karpathy/tinystories-gpt4-clean/resolve/main/tinystories_gpt4_clean.parquet"
    print("Downloading TinyStories parquet...", flush=True)
    urllib.request.urlretrieve(url, pq)
print("Parquet ready:", os.path.getsize(pq) // (1024 * 1024), "MB", flush=True)


def run_step(label, cmd):
    """Run cmd in ws while emitting periodic heartbeat lines so Colab never idles out."""
    t0 = time.time()
    print(f"\n=== START {label} ({time.strftime('%H:%M:%S')}) ===", flush=True)
    proc = subprocess.Popen(cmd, cwd=ws)
    while True:
        rc = proc.poll()
        if rc is not None:
            dt = (time.time() - t0) / 60.0
            print(f"=== END {label} rc={rc} ({dt:.1f} min) ===", flush=True)
            return rc
        time.sleep(60)
        dt = (time.time() - t0) / 60.0
        # Find latest stdout.log to print one status line
        logs = []
        for root, _, files in os.walk(f"{ws}/runs"):
            if "stdout.log" in files:
                p = os.path.join(root, "stdout.log")
                logs.append((os.path.getmtime(p), p))
        tail = ""
        if logs:
            _, latest = max(logs)
            lines = [l for l in open(latest).read().splitlines() if l.strip()]
            if lines:
                tail = f" [{os.path.basename(os.path.dirname(latest))}] {lines[-1][:140]}"
        print(f"  [hb {dt:.1f}m]{tail}", flush=True)


def summarize(name, base_name=None, probe=False):
    r = subprocess.run(["python3", "summ.py", name], cwd=ws, capture_output=True, text=True)
    print(r.stdout.strip(), flush=True)
    if base_name:
        log = f"{ws}/runs/{base_name}/stdout.log"
        if os.path.exists(log):
            profs = [l for l in open(log).read().splitlines() if l.startswith("prof n=")]
            for l in profs[-2:]:
                print(" ", l, flush=True)
    if probe:
        rp = subprocess.run(["./cprobe.sh", name], cwd=ws, capture_output=True, text=True)
        with open(f"{ws}/runs/{name}/cprobe.txt", "w") as f:
            f.write(rp.stdout + "\n" + rp.stderr)
        print(f"--- chunk-probe {name} ---", flush=True)
        for l in rp.stdout.splitlines()[:45]:
            print(l, flush=True)


# 1. Screen s1-r128-q0625 (998.3k, s0.r=128 untied + Q4D 0.0625 + gd=1 + DeltaMlp)
rc1 = run_step("screen s1-r128-q0625", [
    "./screen.sh", "s1-r128-q0625", "s1-r128-q0625", "2630", "600",
    "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32", "--profile", "500", "--chunk-log", "50",
])
if rc1 == 0:
    summarize("s1-r128-q0625-d", "s1-r128-q0625")

# 2. Screen s1-r128-mr80-c2d (997.1k, s0.r=128 untied + mr=76 C2D + gd=1 + DeltaMlp)
rc2 = run_step("screen s1-r128-mr80-c2d", [
    "./screen.sh", "s1-r128-mr80-c2d", "s1-r128-mr80-c2d", "2630", "600",
    "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32", "--profile", "500", "--chunk-log", "50",
])
if rc2 == 0:
    summarize("s1-r128-mr80-c2d-d", "s1-r128-mr80-c2d")

# 3. Full 14,400-step Cartesia 2-stage MlpPredictor ladder
rc3 = run_step("screen s2-cartesia-mlp-v2 (3230)", [
    "./screen.sh", "s2-cartesia-mlp-v2", "s2-cartesia-mlp-v2", "2630", "600",
    "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32", "--profile", "500", "--chunk-log", "10",
])
if rc3 == 0:
    summarize("s2-cartesia-mlp-v2-d", "s2-cartesia-mlp-v2", probe=True)
    if run_step("extend s2-cartesia-mlp-v2 (5630)", [
        "./extend.sh", "s2-cartesia-mlp-v2", "s2-cartesia-mlp-v2-5630", "2000", "1000",
        "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32", "--profile", "500", "--chunk-log", "50",
    ]) == 0:
        summarize("s2-cartesia-mlp-v2-5630-d", "s2-cartesia-mlp-v2-5630", probe=True)
        if run_step("extend s2-cartesia-mlp-v2 (9600)", [
            "./extend.sh", "s2-cartesia-mlp-v2-5630", "s2-cartesia-mlp-v2-9600", "3370", "1600",
            "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32", "--profile", "500", "--chunk-log", "50",
        ]) == 0:
            summarize("s2-cartesia-mlp-v2-9600-d", "s2-cartesia-mlp-v2-9600", probe=True)
            if run_step("extend s2-cartesia-mlp-v2 (14400)", [
                "./extend.sh", "s2-cartesia-mlp-v2-9600", "s2-cartesia-mlp-v2-14400", "4000", "2400",
                "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32", "--profile", "500", "--chunk-log", "50",
            ]) == 0:
                summarize("s2-cartesia-mlp-v2-14400-d", "s2-cartesia-mlp-v2-14400", probe=True)

print("\n=== ALL L4B JOBS COMPLETE ===", flush=True)
