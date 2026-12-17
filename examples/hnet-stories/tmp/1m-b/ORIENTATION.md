# Orientation: Cartesia H-Net ≤1M Search (`1m-b`)

This file orients any fresh or compacted session on the exact goals, constraints, code changes, workspace tooling, key empirical findings, and active compute fleet for `examples/hnet-stories/tmp/1m-b/`.

---

## 1. Mission & Reference Reading

Read this file first for **goals, constraints, code layout, and tooling**, then read `notes.md` for **exact baseline numbers, experiment tables, and active runs**.

### Primary References
- **Cartesia H-Net blog posts** (the core design inspiration):
  - `/shared/projects/papers/hnet/cartesia/README.md`
  - `/shared/projects/papers/hnet/cartesia/md/part-1.md` (eager vs lookahead chunking, non-cosine routing, end-to-end vs proxy supervision)
  - `/shared/projects/papers/hnet/cartesia/md/part-2.md` (2-stage hierarchy, Fig 9 early Stage-1 collapse-and-recovery, Fig 11 in-context repeated-name tokenization)
- **Original H-Net paper**: `/shared/projects/papers/hnet/sections/`
- **Prior router research**: `/shared/projects/burn-stack/.scratch/hnet-causal-router/research.md`
- **Glossaries**: `GLOSSARY.md` in both `/shared/projects/burn-stack/` and `/shared/projects/burn-mamba/`
- **Prior ≤1M baselines** *(caveat: built on older `burn-stack`/`burn-mamba` revisions with outdated config schemas & CLI flags; use their scores as baselines, but treat their architectural directions skeptically)*:
  - `/shared/projects/burn-mamba/examples/hnet-stories/tmp/1m-a/ORIENTATION.md` (and `notes.md` §1)
  - `/shared/projects/burn-mamba/examples/tiny-stories/tmp/1m-cased/ORIENTATION.md`

### Two Core Goals (Full design & code-breaking power across `burn-stack` and `burn-mamba`)
1. **Goal (1) — Validation performance (`wv`, whole valid 256 cased stories = 207,187 chars, `bits = primary + case`)**: beat flat non-H-Net `tiny-stories` (`h16-V7u`) and old LH-Net (`1m-a` leader `R-N125`) across milestones (see `notes.md` for exact two-seed targets).
2. **Goal (2) — Cartesia emergent behaviors on a 2-stage H-Net** (not just loss — must be verified directly in logs & `--chunk-probe`):
   - **Early Stage-1 collapse & recovery (Part 2, Fig 9)**: early in training, Stage 1 collapses to very few tokens (down to ~0–1 chunk per story, `kept/row ≈ 0..1`) while Stage 0 stays active, then recovers smoothly.
   - **Eager tokenization + in-context repeated-name grouping (Part 1 & Part 2, Fig 11)**:
     - **Eager word boundaries** with trailing space included (`word␣│`, Cartesia `Ever␣` style) — NOT lookahead (`w│as`, `p│lay`). Note: switching `Start → End` downsampling alone does *not* guarantee eager boundaries; router choice (`MlpPredictor` vs `DeltaMlp`), Stage-0 decoder capacity, and dechunk gating determine whether boundaries stay eager or drift to lookahead!
     - **In-context name merging**: as a story progresses and a novel multi-syllable name repeats (e.g., `Borvexila`, `Mipralune`, `Velnorith`, `Krixel`, `Bartholomew`), Stage 1 learns to group later occurrences into fewer chunks / a single token.

---

## 2. Hard Constraints & Safety Rules

- **Parameter ceiling**: Strictly **< 1,000,000 params** (target ~985k–999k). Check with `./params.sh <cfg>` on `flex`.
- **VRAM ceiling**: **< 3.6 GiB preferred / < 3.8 GiB max** measured *inside the process* (`prof` line `peak` + ~140 MiB CUDA context; never judge by `nvidia-smi`). Always run with `--max-vram 3750 --vram-cleanup-every 1 --grad-checkpointing` (wired automatically by `args.sh`).
- **Backend**: CUDA built with `--features default,backend-cuda` (**NO fusion, NO autotune**). Accounting and `--chunk-probe` run on `BURN_DEVICE=flex`.
- **Training recipe**: Bucketed cased TinyStories (`buckets: [1024,1536,2048,3072,4160]`, `batch_chars: 7450`, `--ssd-path recalc --ssd-chunk-len 32`), trunk LR `4e-3` (0..4630) → `1e-3` (4630..8000) → cosine `1e-3→5e-4` (8000..12000), with cosine decay leaves at `2630+600`, `4630+1000`, `8000+1600`, `12000+2400`.
- **Compute hygiene**:
  - One local GPU job at a time (RTX 2060, 6 GiB); avoid heavy host `cargo` builds while local GPU trains.
  - **NEVER read or print `/shared/projects/burn-mamba/.kaggle/access_token`** — only pass by path via `kaggle/kg.sh`.
  - **NEVER read or print the files in `/shared/projects/burn-mamba/.gdrive/`** (`client.json`: the OAuth client and its secret; `token.json`: the Drive refresh token). Only `colab/gdrive.py` reads them, by path. The directory is gitignored (mode 700, files 600).
  - Always `colab stop -s <name>` after downloading Colab outputs so compute units are not burned idle.
  - Never `rm` training run directories; use `>>` instead of `>` for shell logs (`dcg` safety hook); write scripts with Write/Edit tools instead of heredocs.

---

## 3. Code Changes Made (Both Repos)

`/shared/projects/burn-mamba/Cargo.toml` patches `burn-stack` to local `../burn-stack`.

- **`/shared/projects/burn-stack/src/modules/hnet/`**:
  - `routing.rs`: Added `RouterKind::DeltaMlp` (2-layer SiLU MLP over `[x̂ₜ, x̂ₜ − x̂ₜ₋₁]`, final `bias = -0.4`), `ScaledCosine` (`scale=4.0, bias=-4.2`), `LinearPredictor` (`bias=-0.4`), and `MlpPredictor` (`d → max(d/2,16) → 1`, SiLU, final `bias=-0.4`).
  - `mod.rs`, `shape.rs`, `src/reference/tests/forward_only.rs`:
    - Added MGR-inspired `gated_dechunk: bool` (`dechunk_gate: Option<Linear>` `d → 2`, zero-init so `2·σ(0) = 1.0` at init, 258 params, scales `(up, residual)` before `confident()`).
    - Added zero-init residual `width_proj: bool` (`up_proj`/`down_proj`, preserving extra channels instead of `narrow_last` truncation).
    - Zero-initialized `residual_proj.bias`.
  - `tests.rs`: **60/60 unit tests pass** (`cargo test --manifest-path /shared/projects/burn-stack/Cargo.toml --lib hnet -- --test-threads=1`), covering `forward == step` (Masked & Gathered), windowed forward, padded-row isolation, and gradient parity for all new routers, `gated_dechunk`, and `width_proj`.
- **`/shared/projects/burn-mamba/src/mamba3/`**:
  - `mamba3.rs`: Relaxed `rotation_fraction` assert from `[0.5, 1.0]` to `(0.0, 1.0]` (unlocking cheap fractional `Quaternion4D` / `Rotor4D` at `0.0625` / `0.125` / `0.25`!).
  - `rotation/tests.rs`: Added quarter-rotation (`0.25`) forward==step parity tests for `Quaternion4D` and `Rotor4D` (**8/8 pass**).
- **`/shared/projects/burn-mamba/examples/hnet-stories/`**:
  - `cli.rs`, `model.rs`, `training.rs`, `inference.rs`, `main.rs`:
    - Added `--router-kind` variants (`scaled-cosine`, `linear-predictor`, `mlp-predictor`, `delta-mlp`), per-stage `ratio_weights: Option<Vec<f64>>`, optional `cab_weight: f64` (default `0.0`), `chunks@<w>` with `kept/row` in `--chunk-log`, and `--chunk-probe`. The probe prints `┆`/`│` boundaries on 6 built-in repeated-name stories (per-occurrence `sN_splits` and probabilities) and 2 repeated-phrase texts (Cartesia order numbers, a TinyStories refrain: per-unit `sN_chunks`). It also prints `--chunk-probe-valid <N>` (default 5) validation stories with a name of 5+ mentions.
  - Installed CUDA binary: `bin/hn-cuda` (`v0.94.0-bb145daf-dirty-f267c9c4`).

---

## 4. Workspace Structure (`/shared/projects/burn-mamba/examples/hnet-stories/tmp/1m-b/`)

- `notes.md` — Chronological experiment tables (`ab1`–`ab5`, `scr1`, `scr2`, long milestones).
- `gen.py` — Config generator (`key=val` CLI). Supports `untie=light` (unties `Norm, DtBias, D, BNorm, CNorm, OutNorm` while keeping `InProjTail` tied), `gd=1`, `wproj=1`, `alphas=a0/a1`, `cab`, `rkind=DeltaMlp|MlpPredictor|ScaledCosine|...`.
- `params.sh <cfg>` — Fast `flex` parameter count check.
- `screen.sh <run> <cfg> <T1> <T2> -- <args>` — Runs phase-1 trunk (`T1`) + cosine decay leaf (`T2`, saved in `runs/<run>-d`).
- `extend.sh <src> <dst> <T1> <T2> -- <args>` — Extends an existing trunk (`runs/<src>`) for `T1` more steps + decay leaf `T2` (`runs/<dst>-d`).
- `summ.py <run>` — Summarizes `metrics.jsonl` (train curve, all `valid@step` bit scores, wall time).
- `cprobe.sh <run> [flags]` — Runs `--chunk-probe` on `BURN_DEVICE=flex` against a trained checkpoint. The flags go to `--chunk-probe` (e.g. `--chunk-probe-valid 0` on an offline host).
- Queue files (one job per line, steps joined by `&&` or `;`; `qsrc.py` finds the source runs) go to any GPU host: this host (`nohup ./lqueue.sh <queue-file> &`), Kaggle (`kaggle/kqueue.txt` + `kaggle/kpush.sh`) or Colab (`nohup colab/qpush.py [--no-drive] [--keep] <session> <queue-file> &`, which runs `colab/run_queue_fg.py` on the VM). Call the `colab` CLI through `PATH` (`colab <cmd> --help` lists the arguments).
- **Colab and Drive.** `colab/gdrive.py` is a Drive API client with the scope `drive.file`: it sees only the files that it made, under its app root `hnet-cache` (now in the user's `ai/` folder). Its credentials are in `.gdrive/` (see §2). The user approved it once (device flow). No grant is needed per session.
  1. The agent makes the session (`colab new -s <s> --gpu L4`) and runs `nohup colab/qpush.py <s> <queue-file> &` (several sessions can run in parallel).
  2. The VM gets the client and the refresh token in a separate upload, takes the binary, the corpus caches and the parquet from Drive when they are there, runs the queue, uploads `<batch>.tgz` and `<batch>.done` to `hnet-1m-b/out/`, deletes the credentials and releases itself (`runtime.unassign()`).
  3. `qpush.py` then pulls the batch from Drive to this host (`colab/qpull.py`: download, MD5 check, merge into `runs/`, `summ.py`, `colab/pulled.txt`). If this host stopped during the run, `colab/qpull.py` pulls the missing batches later. No Colab session is needed for a pull.
  - Drive layout, under `hnet-cache/`: `dataset/tiny-stories/` (corpus text caches and the parquet), `hnet-1m-b/bin/<tag>/`, `hnet-1m-b/out/`.
  - No automatic fallback: if Drive does not work here, `qpush.py` stops before any upload. If Drive does not work on the VM, it stops the session and stops. If the upload of the outputs fails at the end, the VM tries again every 2 min for 30 min. If it still fails, the VM prints `DISCARDED`, releases itself, and the outputs are lost (the cost stays bounded even if this host is gone too). With `--keep`, the VM stays up instead and `qpush.py` downloads the archive from it.
  - No Drive only when asked: `--no-drive` (refused with `--keep`). The binary goes up in parts, the VM downloads the parquet, and `qpush.py` downloads the archive and stops the session. The outputs are only on the VM until that download, so if this host stops during the run, nothing stops the VM. Use it only when Drive does not work.
- `long.sh <run>` / `ctx.sh <run>` — Evaluates `--long-stories` and `--context-use -n 2048` for final comparisons.
- `kaggle/` — Private Kaggle `T4 × 2` runner (`kg.sh`, `kpush.sh`, `kpull.sh`, `runner.py`, `kbatches.txt`, kernel `swfsql/hnet-1m-b-runner`, corpus dataset `swfsql/hnet-corpus`). When the CLI endpoint `SaveKernel` answers 404, `kpush.sh` pushes the same body through the REST endpoint `www.kaggle.com/api/v1/kernels/push` (`push_rest.py`, run as `kg.sh --exec`, so the token stays in `kg.sh`).
- `colab/` — Google Colab L4 runner scripts: the generic queue runner (`qpush.py` here, `run_queue_fg.py` on the VM) and the older one-off scripts (`upload_l4b.py`, `run_l4b_fg.py`, `status_l4.py`). Three Colab-specific gotchas solved here (`run_queue_fg.py` handles all three):
  1. **Keep the Jupyter kernel busy**: NEVER run a detached background daemon on Colab and leave the kernel idle (Colab's idle detector reclaims the VM). Always run via foreground `colab exec -s <name> --timeout 0 -f colab/run_l4b_fg.py` (backgrounded on the *local* side), emitting periodic stdout heartbeats (every 60s) so the session stays alive.
  2. **Avoid Rust TLS on Xeon**: download TinyStories parquet directly in Python (`urllib.request`) into `~/.cache/burn-dataset/tinystories-gpt4-clean/tinystories_gpt4_clean.parquet` before invoking `hn-cuda` (prevents SIGILL in `hn-cuda`'s HTTPS downloader on Colab Xeons).
  3. **Chunked uploads**: split large binaries/archives into 4 MB parts for `colab upload` (avoids HTTP write timeout on ~220 KB/s host uplink).

---

## 5. Key Design Principles (see `notes.md` for all numbers & runs)

1. **`End` mode over `Start` mode**: eliminates early training spikes and improves val across both 1-stage and 2-stage setups.
2. **Pure end-to-end routing**: LM + ratio loss beats proxy/CAB supervision; `DeltaMlp` is strongest for raw val loss, while pure unary `MlpPredictor` (`f(xₜ)`) has zero `xₜ − xₜ₋₁` lookahead term.
3. **Equal-width + `light` untying + `gated_dechunk` + fractional `Quaternion4D`**:
   - Avoids `narrow_last` channel loss and Stage-0 lookahead drift (`w│as`, `p│lay`).
   - Word-level compression (`N=2.5/2`, ~5×) produces Cartesia `word␣│` space-included tokens, whereas `N=1.5/1.5` splits spaces separately.
4. **In-context name grouping dataflow**: `Router₁` only sees `Encoder₁` (never Main), so `Encoder₁` needs genuine recurrent memory (`r=64..96`, `eV=2..3`, `Q4D`) plus long training (`9600–14400` steps).

---

## 6. How to Check Compute Hosts

- **Local RTX 2060**: `tail -n 15 runs/<active>/stdout.log`
- **Kaggle `T4 × 2`**: `./kaggle/kg.sh kernels status swfsql/hnet-1m-b-runner` and pull with `./kaggle/kpull.sh` (`kaggle/kbatches.txt` lists pushed batches).
- **Colab L4**: inspect the local background task log for `colab exec -s <name> --timeout 0 -f colab/run_l4b_fg.py` (do NOT detach with an idle kernel); always `colab stop -s <name>` after downloading outputs.

For active runs, milestone tables, and next decisions, see `notes.md`.
