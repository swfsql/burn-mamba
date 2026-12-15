import os
import subprocess

ws = "/content/ws"
print("GPU:", subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"]).decode().strip())
print("PS:", subprocess.check_output("ps aux | grep -E 'hn-cuda|screen.sh|extend.sh' | grep -v grep || true", shell=True).decode().strip())
print("RUNS:", sorted(os.listdir(f"{ws}/runs")))
for d in sorted(os.listdir(f"{ws}/runs")):
    if "mgr1-s1" in d:
        log = f"{ws}/runs/{d}/stdout.log"
        if os.path.exists(log):
            lines = open(log).read().splitlines()
            print(f"  {d}: {lines[-1] if lines else '(empty)'}")
