# Handoff Plan: Cracking Cartesia Fig-11 & Pushing Past `0.7169` (Kaggle + Colab)

Read `ORIENTATION.md` (rules, code layout, Kaggle/Colab gotchas) and `notes.md` (full results table) first.

---

## 1. Current Baseline State (all committed & verified)

- **Repos**:
  - `burn-stack` @ `480da53` (pushed to `origin/main`): `RouterKind::{DeltaMlp, ScaledCosine, LinearPredictor, MlpPredictor}`, `gated_dechunk`, `width_proj`, 60/60 `hnet` unit tests passing.
  - `burn-mamba` @ `1743a8e7` (+ Cargo.toml updated to `burn-stack` `480da53`, local patch removed): fractional `rotation_fraction ∈ (0.0, 1.0]` (`Quaternion4D` / `Rotor4D` at `0.0625..0.25`), `--chunk-probe`, `kept/row` in `--chunk-log`, per-stage `ratio_weights`, `--router-kind` CLI flags.
- **Goal (1) — 1-Stage Leader (`s1-r128-q0625-mgr1`, `998.8k` params, `3095 MB` VRAM)**:
  - Two-seed mean: `0.8605` (3230) → `0.8009` (5630) → `0.7441` (9600) → **`0.7169`** (14,400).
  - Beats flat `tiny-stories` (`0.7197`) by **`-0.0028`**, ties old LH-Net `R-N125` (`0.7169`) at **`-387 MB` less VRAM** (`3095` vs `3482 MB`).
- **Goal (2) — 2-Stage Leader (`s2-heavy-s0-v3`, `996.7k` params, `2525 MB` VRAM)**:
  - Val: `0.8979` (3230) → `0.8267` (5630) → `0.7620` (9600) → **`0.7320`** (14,400).
  - **Done**: Fig-9 early Stage-1 collapse & recovery (`kept/row = 0.8` @0, dip `L2/L1 = 0.020` @40 while Stage 0 held `0.546`, recovery @60) + **100% eager `word␣│` boundaries** (` :1.00/1.00`, zero lookahead drift through 14,400 steps).
  - **Open**: Full Cartesia Fig-11 Stage-0 merging of novel repeated names into 1 chunk (currently Stage-1 splits drop `Krixel 1→0`, `Mipralune 3→2→1`, `Borvexila 3→2`, `Bartholomew 2→1`, while Stage 0 still splits `Borvexila` / `Mipralune` across occurrences).

---

## 2. Why Stage-0 Fig-11 Merging Hasn't Popped Yet (Hypotheses to Test)

In Cartesia's actual `in-context.md` / `in-context.jsonl` (`Here ┆is │the ┆borv│ex┆ila.│ ... a ┆borvexila │`), **Stage 0 itself** merges `borvexila` into 1 chunk by occurrence #4. Four concrete reasons our `<1M` 2-stage model hasn't done that yet — ordered from highest to lowest expected leverage:

### Track A — Architectural / Dataflow Levers for Stage-0 In-Context Merging (Highest Priority!)
1. **Top-down feedback / cross-window memory into `Encoder₀` (or deeper `Encoder₀`)**:
   - Right now `Router₀` ONLY sees `Encoder₀` (`1` real layer × `eV=2`, `r=96`, 1 quat block) — it NEVER sees `Main` or `Decoder₀`!
   - Meanwhile, our `--context-use` probe proved the *full model* DOES strongly recall repeated names (`letters` gain `+0.84` bits!), meaning **`Main` remembers the name, while `Encoder₀` is too shallow to do full associative recall on its own**!
   - **Experiment A1 (no code change, immediate on Colab L4 / Kaggle)**: Asymmetric Stage-0 (`enc=2` real layers or `eV=4` with untied `InProjTail`, `r=96`, `2` quat blocks, leaner `dec` `dV=2`, `Main mL=2 mV=6`) — spend real depth on `Encoder₀` specifically so `Encoder₀` can form multi-layer induction heads! (Watch VRAM `< 3550 MB`!)
   - **Experiment A2 (small `burn-stack` change — Cartesia-inspired sliding-window attention / local attention layer in `Encoder₀` or `Encoder₁`)**: Remember Cartesia Part 2 explicitly puts **attention layers inside the outer stages** (Mamba + SWA), because attention does 1-step exact associative lookup over recent tokens (`"I saw Borvexila 40 chars ago"`), whereas a 1-real-layer SSM needs 2–3 untied layers to approximate an induction head! Adding a tiny causal RoPE/linear/sliding-window attention block (or 1 attention head in `Encoder₀`, ~16–32k params!) could be the exact unlock for Fig-11!
   - **Experiment A3 (surprisal / causal feedback from `Decoder₀` at `t-1` → `Router₀` at `t`)**: Note that at step `t`, `Decoder₀(t-1)`'s hidden state (or predicted entropy / surprisal of `x_t` given `x_{<t}`!) is **100% causal** — it already incorporates `Main`'s memory of `"Borvexila"`! Feeding `sg(decoder_out[t-1])` (stop-grad or small projection) or `surprisal(x_t | x_{<t})` into `Router₀(t)` would let `Router₀` *directly know* when `Main` already predicted `"orvexila"` with near-0 bits of surprisal — making in-context merging almost automatic! (Check `forward == step` parity carefully if implemented!)

### Track B — Pushing Goal (1) Even Further Below `0.7169` (Beats Old LH-Net on 2-Seed Mean Too!)
1. **Mixed-algebra state subspaces in `Mamba3Config`** (e.g. `[rotor4d_blocks, quat4d_blocks, complex2d_pairs]` + remainder `Real1D`, zero-sized skipped):
   - We already proved a **tiny 6.25% `Quaternion4D` slice** (`1` block out of 64 dims) beat `50% Complex2D` (`-387 MB` VRAM, tied/beat `0.7169`).
   - Testing `1 Rotor4D` (full `SO(4)`) or `1 Quaternion4D + 4 Complex2D + 52 Real1D` inside `s1-r128-q0625-mgr1` could push 1-stage past `0.714–0.715` under `<1M` params and `<3.2 GiB` VRAM!
2. **Use our `387 MB` VRAM headroom on `s1-r128-q0625-mgr1`**:
   - `s1-r128-q0625-mgr1` only peaks at `3095 MB` (vs `3482 MB` for `1m-a` and `3600 MB` preferred ceiling).
   - That leaves ~450 MB of VRAM headroom to test `mV=6` (`mL=5` with 1 extra virtual pass in Main, untied norms) or `eV=3` on Stage 0 while staying `<1M` params and `<3550 MB` VRAM!

### Track C — Diagnostic Check Before Training (Fast, CPU/Flex Only)
- Run `--chunk-probe` on **real held-out TinyStories validation stories** that repeat character names 6–10× (in addition to our synthetic `Borvexila`/`Mipralune` probes) to check whether `s2-heavy-s0-v3-14400-d` merges in-distribution names (`Barnaby`, `Clementine`, `Whiskers`) more strongly than OOD synthetic names.

---

## 3. Execution Order for Kaggle + Colab (Local GPU is Busy)

1. **Colab L4** (`175.28` CU remaining; remember foreground `colab exec --timeout 0` with 60s heartbeats, Python parquet download, 4 MB chunk uploads, and `colab stop` when done!):
   - Fast 3230-step screens (~35–40 min each on L4!) for Track A (`A1` heavy `Encoder₀`, `A2` SWA/attention in `Encoder₀`, or `A3` causal `Decoder₀(t-1)` feedback into `Router₀`) + Track B (`s1` VRAM-headroom / mixed-algebra upgrades).
   - Immediately check `--chunk-probe` at 3230 — if a Track A arm shows **clear Stage-0 monotonic drop in splits across occurrences #1 → #5 on `Borvexila`/`Mipralune`** while staying 100% eager `word␣│`, extend it to `5630 → 9600 → 14400`!
2. **Kaggle `T4 × 2`** (`swfsql/hnet-1m-b-runner`, 2 GPUs in parallel):
   - Use for long 2-seed confirmations (`0 → 14400`, ~6.5h/GPU) of the winning Track A (2-stage Fig-11 champion) and Track B (1-stage val champion).
   - Note: run `kaggle/kg.sh` and `kaggle/kpull.sh` from inside `1m-b/kaggle/` (or ensure `kaggle` CLI in PATH isn't shadowed by the `./kaggle` directory name!).
