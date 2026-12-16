"""Print the machine of a Colab session: GPU, system RAM, CPUs and disk.

usage: colab exec -s <session> -f colab/hostinfo.py
"""
import os
import shutil
import subprocess

gpu = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total", "--format=csv,noheader"],
    capture_output=True, text=True).stdout.strip() or "none"
kib = next((int(line.split()[1]) for line in open("/proc/meminfo") if line.startswith("MemTotal:")), 0)
avail = next((int(line.split()[1]) for line in open("/proc/meminfo") if line.startswith("MemAvailable:")), 0)
disk = shutil.disk_usage("/content")
model = next((line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")), "?")
print(f"gpu: {gpu}")
print(f"ram: {kib // 1024} MiB total, {avail // 1024} MiB available")
print(f"cpus: {os.cpu_count()} ({model})")
print(f"disk: {disk.free // 2**30} GiB free of {disk.total // 2**30} GiB (/content)")
