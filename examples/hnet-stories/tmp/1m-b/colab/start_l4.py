import os
import shutil
import subprocess

ws = "/content/ws"
os.makedirs(f"{ws}/cfg/s2-cartesia-mlp-v2", exist_ok=True)
shutil.move("/content/s2_model_config.json", f"{ws}/cfg/s2-cartesia-mlp-v2/model_config.json")
shutil.move("/content/s2_training_config.json", f"{ws}/cfg/s2-cartesia-mlp-v2/training_config.json")
shutil.move("/content/run_l4.sh", f"{ws}/run_l4.sh")
os.chmod(f"{ws}/run_l4.sh", 0o755)

# Quick 25-step VRAM check on s2-cartesia-mlp-v2 first
out_dir = f"{ws}/runs/chk2-s2-cartesia-mlp-v2"
cmd = [
    f"{ws}/bin/hn-cuda", "--training",
    "-a", out_dir,
    "-c", f"{ws}/cfg/s2-cartesia-mlp-v2/training_config.json",
    "-m", f"{ws}/cfg/s2-cartesia-mlp-v2/model_config.json",
    "-b", "25", "--valid-every", "0", "--checkpoint-every", "0", "--valid-batches", "1",
    "--", "--ssd-path", "recalc", "--ssd-chunk-len", "32",
    "--grad-checkpointing", "--max-vram", "3750", "--vram-cleanup-every", "1",
    "--profile", "25", "--chunk-log", "10",
]
r = subprocess.run(cmd, cwd=ws, capture_output=True, text=True)
lines = [
    l for l in (r.stdout + "\n" + r.stderr).splitlines()
    if any(k in l for k in ("total params", "prof n=", "chunks@", "Batch 0025", "VRAM", "OOM", "panic", "error"))
]
print(f"=== s2-cartesia-mlp-v2 rc={r.returncode} ===", flush=True)
for l in lines[-12:]:
    print(" ", l, flush=True)

if r.returncode == 0:
    log_f = open(f"{ws}/l4_master.log", "a")
    proc = subprocess.Popen(
        ["bash", f"{ws}/run_l4.sh"],
        cwd=ws,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    with open(f"{ws}/l4_master.pid", "w") as f:
        f.write(str(proc.pid))
    print(f"Launched run_l4.sh in background, pid={proc.pid}", flush=True)
