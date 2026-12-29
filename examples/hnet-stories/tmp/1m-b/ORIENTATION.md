# Orientation: Cartesia H-Net ≤1M Search (`1m-b`)

This file orients any fresh or compacted session on the goals, constraints, codebase state, workspace tooling, and key findings for `examples/hnet-stories/tmp/1m-b/`.

> **Local setup note:** If a gitignored `LOCAL.md` exists alongside this file, read it for local offline paper mirrors and host/cloud specifics.

---

## 1. Mission & Reference Reading

Read this file first for **goals, constraints, code layout, and tooling**, then read `handoff.md` (current end-of-season state and next experiments) and `notes.md` (full experiment tables and closing remarks).

### Primary References
- **Cartesia H-Net blog posts** (the core design inspiration):
  - Part 1 — *From Tokens to Bytes I: Scaling Hierarchical Networks*: <https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1> (scaling ladders, eager vs. lookahead LH-Net chunking, 2-stage hierarchy, **Fig 9** early Stage-1 collapse-and-recovery, **Fig 11** in-context tokenization of repeated new words/phrases/motifs).
  - Part 2 — *From Tokens to Bytes II: Learning from Raw Data*: <https://www.cartesia.ai/blog/from-tokens-to-bytes-part-2> (pretokenization, loss-to-loss scaling laws, end-to-end H-Net vs. BLT entropy proxy).
- **Original H-Net paper**: Hwang, Wang, & Gu (2025), *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling* (<https://arxiv.org/abs/2507.07955>).
- **Glossary**: `GLOSSARY.md` at the repo root (and in `burn-stack`).
- **Prior ≤1M baselines in this repo** *(caveat: built on older `burn-stack`/`burn-mamba` revisions with older config schemas & CLI flags; use their scores as baselines, but treat their architectural directions skeptically)*:
  - `../1m-a/ORIENTATION.md` and `../1m-a/notes.md` §1 (1-stage LH-Net `R-N125`)
  - `../../../tiny-stories/tmp/1m-cased/ORIENTATION.md` (flat Mamba-3 `h16-V7u`)

### Two Core Goals (Full design power across `burn-stack` and `burn-mamba`)
1. **Goal (1) — Validation performance (`wv`, whole valid 256 cased stories = 207,187 chars, `bits = primary + case`)**: beat flat non-H-Net `tiny-stories` (`h16-V7u`) and old LH-Net (`1m-a` leader `R-N125`) across milestones (see `notes.md` for exact two-seed targets).
2. **Goal (2) — Cartesia emergent behaviors on a 2-stage H-Net** (verified directly in `--chunk-log` and `--chunk-probe`, not just loss):
   - **Early Stage-1 collapse & recovery (Part 1, Fig 9)**: early in training, Stage 1 collapses to very few chunks per story (`kept/row ≈ 0..1`) while Stage 0 is active, then recovers smoothly.
   - **Eager word boundaries (Part 1, Fig 10a)**: trailing-space-included boundaries (`word␣│`, Cartesia `Ever␣` style) — NOT lookahead (`w│as`, `p│lay`). Note: switching `Start → End` downsampling alone does *not* guarantee eager boundaries; router kind (`MlpPredictor` vs. `DeltaMlp`), `Encoder₁` depth, `Decoder₀` depth, and compression rate jointly decide whether cuts are eager, pre-space (`word│␣`), or lookahead.
   - **Context-based, not whitespace-based, boundaries (Part 1, Fig 10a and Fig 11 "New concepts")**: the eager share alone does not pass this goal. Cartesia's H-Net splits a new word into several chunks at its first mention, as a tokenizer splits an unknown string (`borv│ex┆ila`), and merges it over the next mentions. A model that keeps a new word whole from its first mention learned a whitespace rule. It fails this goal even with ~97% eager cuts, and Fig 11 cannot appear in it. Check the lowercase `cartesia_borvexila` probe (first mention must have cuts inside the word) and the router probabilities inside a name over its mentions (`pgrade.py <cprobe.txt>`: a flat row means the router ignores the repetition).
   - **In-context tokenization (Part 1, Fig 11)**: as a story or sequence progresses and a novel multi-syllable name or repeated phrase recurs (e.g., `Borvexila`, `Mipralune`, `Velnorith`, `Krixel`, `Bartholomew`, repeated order-number lines, refrains), later occurrences merge into fewer chunks.

---

## 2. Hard Constraints & Safety Rules

- **Parameter ceiling**: Strictly **< 1,000,000 params** (target ~980k–999k) for `< 1M` search arms. Check with `./params.sh <cfg>` on `flex`.
- **VRAM ceiling**: **< 3.6 GiB preferred / < 3.8 GiB max** measured *inside the process* (`prof` line `peak` + ~140 MiB CUDA context; never judge by `nvidia-smi`). Always run with `--max-vram 3750 --vram-cleanup-every 1 --grad-checkpointing` (wired automatically by `args.sh`).
- **Backend**: CUDA built with `--features default,backend-cuda` (**NO fusion, NO autotune**). Accounting and `--chunk-probe` run on `BURN_DEVICE=flex`.
- **Training recipe**: Bucketed cased TinyStories (`buckets: [1024,1536,2048,3072,4160]`, `batch_chars: 7450`, `--ssd-path recalc --ssd-chunk-len 32`), trunk LR `4e-3` (0..4630) → `1e-3` (4630..8000) → cosine `1e-3→5e-4` (8000..12000), with cosine decay leaves at `2630+600` (3230), `4630+1000` (5630), `8000+1600` (9600), and `12000+2400` (14400).
- **Compute & safety hygiene**:
  - One local GPU job at a time; avoid heavy host `cargo` builds while a local GPU trains.
  - **NEVER read or print credentials** (`.kaggle/access_token`, `.gdrive/*`) — only pass them by path via the helper scripts (`kaggle/kg.sh`, `colab/gdrive.py`).
  - Always `colab stop -s <name>` after downloading Colab outputs (when using `--keep` or `--no-drive`) so compute units are not burned idle.
  - Never `rm` training run directories; use `>>` instead of `>` for shell logs; edit hand-written files directly rather than via shell redirection.

---

## 3. Code State (Both Repos)

`Cargo.toml` pins `burn-stack` at commit `61fc8e3` (for local development against a sibling `../burn-stack` checkout, uncomment the `[patch]` block at the bottom of `Cargo.toml`).

- **`burn-stack` (`src/modules/hnet/`)**:
  - `routing.rs`: `RouterKind::{Cosine, Predictor, ScaledCosine, LinearPredictor, MlpPredictor, DeltaMlp}`. `MlpPredictor` (`d → max(d/2,16) → 1`, SiLU, final `bias = -0.4`) is unary (`f(x̂ₜ)`); `DeltaMlp` reads `[x̂ₜ, x̂ₜ − x̂ₜ₋₁]`.
  - `mod.rs`, `shape.rs`:
    - `gated_dechunk: bool` (zero-init `d → 2` gate scaling `(up, residual)` via `2·σ(...)`, identity at init).
    - `width_proj: bool` (zero-init residual `up_proj`/`down_proj` across width changes instead of `narrow_last`).
    - Zero-initialized `residual_proj.bias`.
    - Per-stage `ChunkCap` and `force_keep_all` support.
  - Unit tests (`cargo test --lib hnet -- --test-threads=1` in `burn-stack`) cover `forward == step` (Masked & Gathered), windowed forward, padded-row isolation, and gradient parity.
- **`burn-mamba` (`src/mamba3/`)**:
  - Unified mixed `RotationConfig` across all four rotation kinds (`Real1D`, `Complex2D`, `Quaternion4D`, `Rotor4D`), supporting small fractional slices (e.g., 1 `Quaternion4D` block at `0.0625`).
- **`examples/hnet-stories/`**:
  - Default model is now `s2-n32-a003-mlp-s1enc2-dec2` (2 stages, 984,479 params, 97.1% eager Stage-1 `word␣│` cuts by a whitespace rule: it keeps a new word whole from its first mention, so it fails the context-based goal of §1), and `--stages 1` selects `s1-r128-q0625-mgr1` (998,776 params). See `examples/hnet-stories/README.md` for standalone usage.
  - CLI & config additions: `--router-kind`, per-stage `ratio_weights`, optional cosine ratio-weight annealing (`ratio_weights_end`, `ratio_anneal_steps`), optional `cab_weight` (default `0.0`), `chunks@<w>` with `kept/row` in `--chunk-log`, and `--chunk-probe` (6 repeated-name stories, 2 repeated-phrase probes, and `--chunk-probe-valid <N>` held-out validation stories with 5+ name mentions).

---

## 4. Workspace Structure (`examples/hnet-stories/tmp/1m-b/`)

All paths below are relative to `examples/hnet-stories/tmp/1m-b/`.

- `handoff.md` — End-of-season summary and concrete next experiments (for `hybrid` / SWA / attention and follow-up controls).
- `notes.md` — Complete chronological experiment log (`ab1`–`ab5`, `scr1`–`scr2`, 14.4k ladders, `m15`, Batches 1–5, and Season Closing Remarks).
- `gen.py` — Config generator (`key=val` CLI). Supports `untie=light`, `gd=1`, `wproj=1`, `alphas=a0/a1`, `alphas_end=…`, `anneal=<start>:<end>`, `cab`, `rkind=DeltaMlp|MlpPredictor|ScaledCosine|...`.
- `params.sh <cfg>` — Fast `flex` parameter count check (`PARAMS_TIMEOUT` seconds, default 15).
- `smoke.sh <cfg> <steps> [-- <args>]` — Generic GPU smoke runner (checks VRAM peak and early `chunks@` collapse).
- `screen.sh <run> <cfg> <T1> <T2> -- <args>` — Runs phase-1 trunk (`T1`) + cosine decay leaf (`T2`, saved in `runs/<run>-d`).
- `extend.sh <src> <dst> <T1> <T2> -- <args>` — Extends an existing trunk (`runs/<src>`) for `T1` more steps + decay leaf `T2` (`runs/<dst>-d`).
- `summ.py <run>` — Summarizes `metrics.jsonl` (train curve, all `valid@step` bit scores, wall time).
- `cprobe.sh <run> [flags]` — Runs `--chunk-probe` on `BURN_DEVICE=flex` against a trained checkpoint (pass `--chunk-probe-valid 0` on offline hosts).
- `bclass.py <cprobe.txt> [--s1]` — Classifies every boundary in a chunk-probe log into eager (`word␣│`), pre-space (`word│␣`), lookahead (`␣w│ord`), and mid-word.
- `pgrade.py <cprobe.txt>...` — For each repeated name, the mean Stage-0 boundary probability inside each mention. A flat row means the router ignores the repetition (the champion and both season-3 attention arms are flat).
- `long.sh <run>` / `ctx.sh <run>` / `infer.sh <run> <dir> [temp]` — Final evaluations (`--long-stories`, `--context-use -n 2048`, and prompted/unprompted sampling on `flex`).
- **Queue execution across GPU hosts** (one queue format: one job per line, steps joined by `&&` or `;`; `qsrc.py` discovers source runs):
  - Local GPU: `nohup ./lqueue.sh <queue-file> &`
  - Kaggle `T4 × 2`: `kaggle/` (`kg.sh`, `kpush.sh`, `kpull.sh`, `runner.py`, `push_rest.py` REST fallback when CLI `SaveKernel` returns 404). Set your own Kaggle username in gitignored `kaggle/owner.txt` and token in `.kaggle/access_token`.
  - Colab GPU VM: `colab/` (`qpush.py`, `qpull.py`, `run_queue_fg.py`, `gdrive.py`).
    - Default mode uses Drive via `colab/gdrive.py` (`drive.file` scope, caching the binary, corpus caches, and parquet under `hnet-cache/`, uploading `<batch>.tgz` + `<batch>.done`, and calling `runtime.unassign()` so the VM releases itself). Use `--keep` to leave the VM warm or `--no-drive` if Drive is unavailable.
    - Three Colab gotchas handled by `run_queue_fg.py`: (1) keep the Jupyter kernel busy via foreground `colab exec --timeout 0` with 60s stdout heartbeats (never detach an idle kernel); (2) download the TinyStories parquet in Python (`urllib.request`) before invoking `hn-cuda` (avoids Rust TLS SIGILL on Colab Xeons); (3) split large uploads into 4 MB chunks.

---

## 5. Key Empirical Principles (Season 2: Pure Mamba-3 `< 1M`)

See `notes.md` ("Season closing remarks") for the complete scoreboard and ablation evidence.

1. **`End` mode + pure end-to-end routing**: `End` eliminates early `Start`-mode spikes and beats `Start` on both 1-stage and 2-stage runs. Auxiliary surprisal/CAB losses hurt (`+0.045` bits).
2. **`MlpPredictor` kills lookahead drift**: `DeltaMlp` (`[x̂ₜ, x̂ₜ − x̂ₜ₋₁]`) is best for raw loss at low compression (`N=1.25`), but at `N=4/2` it fires on the sharp `␣ → w` transition (`47.3%` S1 lookahead). Unary `MlpPredictor` drops lookahead to `0–12%` and saves `-0.060` bits at `N=4/2`.
3. **2-layer `Encoder₁` flips pre-space (`word│␣`) to eager (`word␣│`)**: `Router₁` reads only `Encoder₁`. Adding a second real layer in `Encoder₁` (`enc=1/2`) moved Stage-1 cuts from `0%` eager (`word│␣`) to **`97.1%` eager / `0.2%` lookahead** at `N=3/2` (`n32-s1enc2-dec2`, holding flat from 3230 to 9600 steps). These eager cuts follow the spaces, not the context: the router keeps a new word whole from its first mention (lowercase `borvexila`: 0 cuts at all 5 mentions; Cartesia: `borv│ex┆ila` at mention 1) and makes 0 Stage-1 cuts on text with no spaces. So `MlpPredictor` + `enc=1/2` gives the eager shape of Cartesia's cuts but fails the context-based goal (§1).
4. **`Decoder₀` × compression interaction & cheap budget via Main `me=1`**: A 2-layer `Decoder₀` saves `-0.020` to `-0.065` bits, keeps `97.1%` eager cuts at `N=3/2`, but undoes eager cuts at `N=4/2`. Cutting Main inner width (`me=2 → 1`) frees ~113k params cheaply and funds deeper outer stages.
5. **Fig 9 vs. Fig 11 on pure Mamba-3**: Short Fig-9 Stage-1 collapse-and-recovery appears reliably with `α₀=0.03` and `bias=-0.4`. However, **Fig-11 in-context merging did not emerge** on any pure-Mamba-3 run up to 14.4k steps or even on a `17.8M` Colab diagnostic (`m15`), pointing to attention/SWA in `Encoder₁` (induction-head lookup) as the primary next lever. Principle 3 gives a more basic cause: the router never splits a new word at its first mention, so there is nothing to merge. A model must first pass the context-based goal of §1 before a Fig-11 test means anything.

---

## 6. How to Check Compute Hosts

- **Local GPU**: `tail -n 15 runs/<active>/stdout.log` (or `tail -n 20 lqueue.log`).
- **Kaggle `T4 × 2`**: `./kaggle/kg.sh kernels status <owner>/hnet-1m-b-runner` and pull with `./kaggle/kpull.sh`.
- **Colab**: inspect the local background task log for `colab/qpush.py`; when not using Drive auto-unassign, always run `colab stop -s <name>` after downloading outputs.
