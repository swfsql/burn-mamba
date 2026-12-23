# Handoff: End of Season 2 (Pure Mamba-3 `< 1M`) → Season 3 (`hybrid` / Attention)

Read `ORIENTATION.md` (goals, constraints, tooling) and `notes.md` (full experiment tables and closing remarks) first.

---

## 1. Where Season 2 Ended (Committed & Verified)

- **Code state**:
  - `burn-stack` pinned at `61fc8e3` in `Cargo.toml`: `RouterKind::{Cosine, Predictor, ScaledCosine, LinearPredictor, MlpPredictor, DeltaMlp}`, `gated_dechunk`, `width_proj`, per-stage `ChunkCap`, `force_keep_all`.
  - `burn-mamba` (`main`): unified mixed `RotationConfig` (`Real1D`, `Complex2D`, `Quaternion4D`, `Rotor4D`), optional cosine annealing of `ratio_weights`, `--chunk-probe` (6 repeated-name stories, 2 repeated-phrase probes, held-out validation stories), and `examples/hnet-stories` defaults updated to the Season 2 winners.
- **Goal (1) — Loss Leader (`s1-r128-q0625-mgr1`, 1 stage, 998,776 params, 3095–3192 MB peak)**:
  - Exposed via `cargo run --example hnet-stories -- --stages 1`.
  - 2-seed mean valid bpc (whole valid 256 cased stories, `primary + case`): `0.8605` (3230) → `0.8009` (5630) → `0.7441` (9600) → **`0.7169`** (14,400).
  - Beats flat Mamba-3 `h16-V7u` (`0.7197`) by **`-0.0028`** and matches old LH-Net `R-N125` (`0.7169`) at **`-387 MB` less VRAM**.
- **Goal (2) — 2-Stage Eager Leader (`s2-n32-a003-mlp-s1enc2-dec2`, 2 stages, 984,479 params, 2333 MB peak)**:
  - Now the default of `cargo run --example hnet-stories`.
  - Valid bpc (seed 0): `0.9232` (3230) → `0.8441` (5630) → **`0.7792`** (9600) — `+0.035` behind the 1-stage leader, `+0.017` behind the best-loss 2-stage `s2-heavy-s0-v3` (`0.7620` @9600 / `0.7320` @14.4k).
  - **Fig 9 (early Stage-1 collapse & recovery)**: reproduced (short 10–40 step window across `α₀=0.03` arms and `m15`).
  - **Eager `word␣│` boundaries**: **reproduced** — `97.1%` Stage-1 eager, `0.2%` lookahead, `0.7%` mid-word at 9600 (holding flat from 3230).
  - **Fig 11 (in-context merging of repeated novel names / phrases)**: **not reproduced** on any pure-Mamba-3 run (1 or 2 stages, up to 14.4k steps, or on the `17.8M`-param Colab diagnostic `m15-s2-n42-a003-mlp`, which reached `0.7886` @3230 with zero in-context merging).

---

## 2. What Season 2 Ruled Out

Before designing Season 3 experiments, do not re-test hypotheses already settled by Batches 1–5 and `m15`:

- **Not just `< 1M` capacity**: `m15-s2-n42-a003-mlp` (`17.8M` params, 4-layer outer stages, 512d Main + SwiGLU) showed zero Fig-11 merging and drifted into lookahead cuts at `N=4/2`, `α₀=0.03`.
- **Not just training horizon at `< 1M`**: `asymdec` to `14,400` steps and `n32-s1enc2-dec2` to `9,600` steps showed flat per-mention splits with no emerging downward trend.
- **Not just `Start` vs. `End` or proxy supervision**: `End` + pure end-to-end training decisively beat `Start` and CAB/surprisal proxy losses, while `MlpPredictor` + 2-layer `Encoder₁` (`enc=1/2`) cleanly solved eager boundaries without any auxiliary loss.
- **Not `Encoder₀` depth alone**: adding a 2nd real layer to `Encoder₀` (`s0enc2`, `enc2dec2`) improved loss (`0.8998` @3230 on `n32-enc2dec2`) but did not trigger eager cuts or Fig-11 merging.

---

## 3. Recommended Next Experiments (Season 3 / `hybrid` Branch)

### Track A — Cracking Fig-11 In-Context Tokenization (Highest Priority)
1. **Fix probe saturation at `N=3/2` first**:
   - Because `n32-s1enc2-dec2` produces `97.1%` word-level Stage-1 cuts, single-word novel names (`Borvexila`, `Mipralune`, `Krixel`, `Bartholomew`) are *already* 1 Stage-1 chunk on mention #1 (`s1_splits = 0`).
   - Add multi-word repeated entities / compound phrases guaranteed to span `≥ 3` Stage-1 chunks on first mention to `--chunk-probe`, and track both Stage-0 sub-word splits (`B┆orvexila`) and Stage-1 phrase chunks across mentions.
2. **Attention / SWA layer in `Encoder₁` (and/or `Encoder₀`) once `hybrid` lands**:
   - `Router₁` reads *only* `Encoder₁`; recognizing that a novel string appeared 100+ chars earlier and suppressing internal cuts is an exact-match induction-head lookup (classic weakness of pure fixed-state SSMs, and why Cartesia's 2-stage model includes sliding-window attention in Stage 1).
   - **Controlled test**: keep `s2-n32-a003-mlp-s1enc2-dec2` as the exact `< 1M` control arm, and replace one layer of `Encoder₁` with SWA/attention (keeping `MlpPredictor`, `N=3/2`, `α = 0.03/0.01`, `me=1`).
   - Follow up by testing an SWA/attention layer in `Encoder₀` as well, since Cartesia's Fig-11 "New words" example merges `borv│ex┆ila` → `borvexila │` at Stage 0 itself.

### Track B — Closing the 2-Stage Loss Gap to Flat (`0.7459` @9600 / `0.7197` @14.4k)
1. **Hybrid / Attention Main stack (Cartesia layout)**:
   - Swap Main layers of `n32-s1enc2-dec2` (and `n32-enc2dec2`) to attention/hybrid blocks, funded from Main width (`me=1`) and virtual layers to stay `< 1M` params and `< 3.6 GiB` VRAM.
   - Target: beat 2-stage `v3` (`0.7620` @9600 / `0.7320` @14.4k) and approach or beat flat (`0.7459` / `0.7197`) *without* losing the `97%` eager Stage-1 cuts.
2. **1-stage headroom & mixed-algebra follow-up** (no new `hybrid` code needed):
   - `s1-r128-q0625-mgr1` has ~387 MB VRAM headroom (`3095` vs `3482 MB`) and uses `RotationConfig`; testing a mixed `Rotor4D`/`Quaternion4D`/`Complex2D` state or extra virtual pass (`mV=6`) could push 1-stage below `0.7169` at 14.4k.

### Track C — Medium-Scale Control (`~15–20M`, Colab L4 / T4)
- Re-run a clean `m15` v2 using the **`n32-s1enc2-dec2` shape** (`N=3/2`, deeper `Encoder₁`, shallower `Decoder₀`, stronger `α₁ = 0.03` since `α₁ = 0.01` drifted to `L2/L1 ≈ 0.69` at 17.8M) — both pure Mamba-3 (separating shape from scale on `m15`'s lookahead drift) and with SWA/attention once `hybrid` is ready.
- Optional cheap `< 1M` completion without new code: extend `s2-n32-a003-mlp-s1enc2-dec2` from its 8000-step trunk to `14,400` (`4000 2400`, est. `~0.748` bpc) + seed 1.

---

## 4. Operational Workflow (Proven in Batches 1–5)

1. **Always run a 150-step local smoke first** (`./smoke.sh <cfg> 150`): verifies `< 3600 MiB` process peak (`prof` peak + ~140 MiB), `chunks@` Fig-9 dynamics, and sane LR multipliers before spending cloud time.
2. **Screen at `3,230` steps (`2630 + 600`) before extending**: every ranking at 3230 in Season 2 held cleanly at 5630 and 9600.
3. **Measure every leaf with `cprobe.sh` + `bclass.py [--s1]`**: never judge boundary quality by eyeballing a single line; track eager / pre-space / lookahead / mid-word percentages and per-mention split trends across all 13 probe texts.
4. **Keep cloud queues balanced**: on Kaggle `T4 × 2`, pack equal-length lines (e.g., 4 screens in ~2.2 h, or two 9600 ladders in ~2.85 h); on Colab, use `colab/qpush.py` (with Drive auto-unassign, or `colab stop` immediately after download).
