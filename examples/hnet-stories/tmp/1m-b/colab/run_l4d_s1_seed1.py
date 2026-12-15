import os
import shutil
import subprocess
import time

ws = "/content/ws"
name = "s1-r128-q0625-mgr1-s1"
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


def summarize(run_name, base_name=None):
    r = subprocess.run(["python3", "summ.py", run_name], cwd=ws, capture_output=True, text=True)
    print(r.stdout.strip(), flush=True)
    if base_name:
        log = f"{ws}/runs/{base_name}/stdout.log"
        if os.path.exists(log):
            profs = [l for l in open(log).read().splitlines() if l.startswith("prof n=")]
            for l in profs[-2:]:
                print(" ", l, flush=True)


if run_step("screen s1-r128-q0625-mgr1-s1 (3230)", [
    "./screen.sh", name, name, "2630", "600",
    "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32", "--profile", "500", "--chunk-log", "50",
]) == 0:
    summarize(f"{name}-d", name)
    if run_step("extend s1-r128-q0625-mgr1-s1 (5630)", [
        "./extend.sh", name, f"{name}-5630", "2000", "1000",
        "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32", "--profile", "500", "--chunk-log", "50",
    ]) == 0:
        summarize(f"{name}-5630-d", f"{name}-5630")
        if run_step("extend s1-r128-q0625-mgr1-s1 (9600)", [
            "./extend.sh", f"{name}-5630", f"{name}-9600", "3370", "1600",
            "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32", "--profile", "500", "--chunk-log", "50",
        ]) == 0:
            summarize(f"{name}-9600-d", f"{name}-9600")
            if run_step("extend s1-r128-q0625-mgr1-s1 (14400)", [
                "./extend.sh", f"{name}-9600", f"{name}-14400", "4000", "2400",
                "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32", "--profile", "500", "--chunk-log", "50",
            ]) == 0:
                summarize(f"{name}-14400-d", f"{name}-14400")

# Also run --long-stories and --context-use 2048 on BOTH seed 0 and seed 1 of s1-r128-q0625-mgr1-14400-d!
for target in ("s1-r128-q0625-mgr1-14400-d", f"{name}-14400-d"):
    if os.path.isdir(f"{ws}/runs/{target}"):
        run_step(f"long.sh {target}", ["./long.sh", target])
        run_step(f"ctx.sh {target}", ["./ctx.sh", target, "2048"])

print("\n=== ALL L4D JOBS COMPLETE ===", flush=True)
