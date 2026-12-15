import os
import subprocess
import urllib.request

cache = os.path.expanduser("~/.cache/burn-dataset/tinystories-gpt4-clean")
os.makedirs(cache, exist_ok=True)
pq = os.path.join(cache, "tinystories_gpt4_clean.parquet")
if not os.path.exists(pq) or os.path.getsize(pq) < 600_000_000:
    url = "https://huggingface.co/datasets/karpathy/tinystories-gpt4-clean/resolve/main/tinystories_gpt4_clean.parquet"
    print("Downloading parquet...", flush=True)
    urllib.request.urlretrieve(url, pq)
print("Parquet ready:", os.path.getsize(pq) // (1024 * 1024), "MB", flush=True)

ws = "/content/ws"
for cfg in ["s2-cartesia-mlp", "s1-d128-q125-s0q", "s1-d128-n14-V7"]:
    out_dir = f"{ws}/runs/chk2-{cfg}"
    cmd = [
        f"{ws}/bin/hn-cuda", "--training",
        "-a", out_dir,
        "-c", f"{ws}/cfg/{cfg}/training_config.json",
        "-m", f"{ws}/cfg/{cfg}/model_config.json",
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
    print(f"=== {cfg} rc={r.returncode} ===", flush=True)
    for l in lines[-12:]:
        print(" ", l, flush=True)
