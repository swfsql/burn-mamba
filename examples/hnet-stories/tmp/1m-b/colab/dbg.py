import subprocess
ws = "/content/ws"
cmd = [
    f"{ws}/bin/hn-cuda", "--training",
    "-a", f"{ws}/runs/chk-dbg",
    "-c", f"{ws}/cfg/s2-cartesia-mlp/training_config.json",
    "-m", f"{ws}/cfg/s2-cartesia-mlp/model_config.json",
    "-b", "2", "--valid-every", "0", "--checkpoint-every", "0", "--valid-batches", "1",
    "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32",
    "--grad-checkpointing", "--max-vram", "3750", "--vram-cleanup-every", "1",
]
r = subprocess.run(cmd, cwd=ws, capture_output=True, text=True)
print("RC:", r.returncode)
print("STDOUT tail:\n", "\n".join(r.stdout.splitlines()[-25:]))
print("STDERR tail:\n", "\n".join(r.stderr.splitlines()[-25:]))
print("CPU:", subprocess.check_output("grep -m1 'model name\\|flags' /proc/cpuinfo", shell=True).decode())
