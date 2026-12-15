import os
import subprocess

ws = "/content/ws"
pid_file = f"{ws}/l4_master.pid"
pid = open(pid_file).read().strip() if os.path.exists(pid_file) else "?"
alive = os.path.exists(f"/proc/{pid}") if pid.isdigit() else False
print(f"L4 master pid={pid} alive={alive}")
print(subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"]).decode().strip())
if os.path.exists(f"{ws}/l4_master.log"):
    lines = open(f"{ws}/l4_master.log").read().splitlines()
    print("--- l4_master.log (last 25) ---")
    print("\n".join(lines[-25:]))
# Show last 5 lines of most recently modified stdout.log under runs/
logs = []
for root, _, files in os.walk(f"{ws}/runs"):
    if "stdout.log" in files:
        p = os.path.join(root, "stdout.log")
        logs.append((os.path.getmtime(p), p))
if logs:
    _, latest = max(logs)
    print(f"--- latest {os.path.relpath(latest, ws)} (last 8) ---")
    print("\n".join(open(latest).read().splitlines()[-8:]))
