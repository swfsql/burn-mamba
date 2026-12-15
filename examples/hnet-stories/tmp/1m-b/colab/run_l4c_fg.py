import os
import shutil
import subprocess
import time

ws = "/content/ws"
for name in ("s2-heavy-s0", "s1-r128-q0625-mgr1"):
    os.makedirs(f"{ws}/cfg/{name}", exist_ok=True)
    for fn in ("model_config.json", "training_config.json"):
        src = f"/content/{name}_{fn}"
        if os.path.exists(src):
            shutil.move(src, f"{ws}/cfg/{name}/{fn}")


def run_step(label, cmd):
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
        for l in rp.stdout.splitlines()[:55]:
            print(l, flush=True)
    # Return final valid bits if present
    for l in reversed(r.stdout.splitlines()):
        if "valid@" in l and "n=28" in l:
            parts = l.split()
            for i, p in enumerate(parts):
                if p == "bits" and i > 0:
                    try:
                        return float(parts[i - 1])
                    except ValueError:
                        pass
    return None


# 1. Screen s1-r128-q0625-mgr1 (998.8k, s0.r=128 untied + mgr_depth=1 + Q4D 0.0625 + gd=1)
rc1 = run_step("screen s1-r128-q0625-mgr1 (3230)", [
    "./screen.sh", "s1-r128-q0625-mgr1", "s1-r128-q0625-mgr1", "2630", "600",
    "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32", "--profile", "500", "--chunk-log", "50",
])
val1 = summarize("s1-r128-q0625-mgr1-d", "s1-r128-q0625-mgr1") if rc1 == 0 else None
print(f"s1-r128-q0625-mgr1 valid@3230 = {val1}", flush=True)

# 2. Full 2-stage s2-heavy-s0 (all-Q4D, Stage 0 eV=3 dV=3 r=80, N=2/2, DeltaMlp, gd=1)
rc2 = run_step("screen s2-heavy-s0 (3230)", [
    "./screen.sh", "s2-heavy-s0", "s2-heavy-s0", "2630", "600",
    "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32", "--profile", "500", "--chunk-log", "10",
])
if rc2 == 0:
    summarize("s2-heavy-s0-d", "s2-heavy-s0", probe=True)
    # Print early collapse trajectory
    log = f"{ws}/runs/s2-heavy-s0/stdout.log"
    if os.path.exists(log):
        chunks = [l for l in open(log).read().splitlines() if l.startswith("chunks@")][:15]
        print("--- s2-heavy-s0 early collapse ---", flush=True)
        for l in chunks:
            print(" ", l, flush=True)
    if run_step("extend s2-heavy-s0 (5630)", [
        "./extend.sh", "s2-heavy-s0", "s2-heavy-s0-5630", "2000", "1000",
        "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32", "--profile", "500", "--chunk-log", "50",
    ]) == 0:
        summarize("s2-heavy-s0-5630-d", "s2-heavy-s0-5630", probe=True)
        if run_step("extend s2-heavy-s0 (9600)", [
            "./extend.sh", "s2-heavy-s0-5630", "s2-heavy-s0-9600", "3370", "1600",
            "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32", "--profile", "500", "--chunk-log", "50",
        ]) == 0:
            summarize("s2-heavy-s0-9600-d", "s2-heavy-s0-9600", probe=True)
            if run_step("extend s2-heavy-s0 (14400)", [
                "./extend.sh", "s2-heavy-s0-9600", "s2-heavy-s0-14400", "4000", "2400",
                "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32", "--profile", "500", "--chunk-log", "50",
            ]) == 0:
                summarize("s2-heavy-s0-14400-d", "s2-heavy-s0-14400", probe=True)

# 3. If s1-r128-q0625-mgr1 beat 0.8603, also extend it through 14400!
if val1 is not None and val1 < 0.8603:
    print(f"\n>>> NEW 1-STAGE CHAMPION ({val1} < 0.8603)! Extending to 14400! <<<", flush=True)
    if run_step("extend s1-r128-q0625-mgr1 (5630)", [
        "./extend.sh", "s1-r128-q0625-mgr1", "s1-r128-q0625-mgr1-5630", "2000", "1000",
        "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32", "--profile", "500", "--chunk-log", "50",
    ]) == 0:
        summarize("s1-r128-q0625-mgr1-5630-d", "s1-r128-q0625-mgr1-5630")
        if run_step("extend s1-r128-q0625-mgr1 (9600)", [
            "./extend.sh", "s1-r128-q0625-mgr1-5630", "s1-r128-q0625-mgr1-9600", "3370", "1600",
            "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32", "--profile", "500", "--chunk-log", "50",
        ]) == 0:
            summarize("s1-r128-q0625-mgr1-9600-d", "s1-r128-q0625-mgr1-9600")
            if run_step("extend s1-r128-q0625-mgr1 (14400)", [
                "./extend.sh", "s1-r128-q0625-mgr1-9600", "s1-r128-q0625-mgr1-14400", "4000", "2400",
                "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32", "--profile", "500", "--chunk-log", "50",
            ]) == 0:
                summarize("s1-r128-q0625-mgr1-14400-d", "s1-r128-q0625-mgr1-14400")

print("\n=== ALL L4C JOBS COMPLETE ===", flush=True)
