# Notes: Cartesia H-Net ≤1M-param search (1m-b)

Workspace: `examples/hnet-stories/tmp/1m-b/`
Repos: `burn-mamba` and `burn-stack` (originally developed with a local `../burn-stack` patch; now pinned in `Cargo.toml`).

**Authorship.** Each `##` heading ends with the model that wrote its section, in parentheses (for example `(Gemini 4 Neon)` or `(Claude Opus 5.5)`). A model that adds a section, or a part of a section, puts its own name there.

> **TL;DR & Quick Index (Season 2 Complete — Pure Mamba-3 `< 1M`):**
> - **1-stage loss leader (`--stages 1`)**: `s1-r128-q0625-mgr1` (998.8k params, 3095–3192 MB) — **0.7169** bpc @14.4k (2-seed mean), beating flat `h16-V7u` (`0.7197`) by `-0.0028` and tying old LH-Net `R-N125` (`0.7169`) at `-387 MB` less VRAM.
> - **2-stage eager leader (example default)**: `s2-n32-a003-mlp-s1enc2-dec2` (984.5k params, 2333 MB) — **0.7792** bpc @9600, **97.1% eager `word␣│` Stage-1 cuts** (`0.2%` lookahead, `0.7%` mid-word), with short Fig-9 Stage-1 collapse-and-recovery.
> - **Fig 11 (in-context merging)**: **not observed** on any pure-Mamba-3 run (up to 14.4k steps or at 17.8M params in `m15`), pointing to attention/SWA in `Encoder₁` as the next test.
> - Jump straight to [Season closing remarks](#season-closing-remarks-claude-opus-55) (final scoreboard & transferable lessons) or [Research Strategy & Handshake](#season-closing-remarks--research-strategy--handshake-gemini) (mechanistic picture & `hybrid` roadmap); the full chronological lab notebook follows below.

## Goals (Gemini 4 Neon)
1. **Great val score (`wv`, whole valid 256 cased stories = 207,187 chars)** on `hnet-stories`, beating non-H-Net flat `tiny-stories` (`h16-V7u`) and old LH-Net `1m-a` leader (`R-N125-r128s11V2-m5-mg4`).
2. **Observe Cartesia emergent behaviors on a 2-stage H-Net**:
   - Early training collapse of Stage 1 to few / 1 chunk per story (`kept/row ≈ 0..1`) and recovery.
   - In-context tokenization: repeated names (e.g., `Borvexila`, `Mipralune`, `Velnorith`, `Krixel`, `Bartholomew`) progressively grouping from multiple chunks down to a single token as the story progresses.

## Baselines to beat (from `1m-a/notes.md` §1, two-seed means, <1M params, <3.6 GiB VRAM) (Gemini 4 Neon)
| Milestone | Flat `h16-V7u` (996k, 3455 MB) | Old LH-Net `R-N125` (993k, 3482 MB) |
|---|---|---|
| 600 (train) | 1.268 | 1.292 (our repro `ab4-r125-start`: 1.3060 valid) |
| **3230** (2630+600) | **0.8602** (0.8644 / 0.8559) | **0.8589** (0.8625 / 0.8552) |
| **5630** (4630+1000) | **0.8022** (0.8037 / 0.8006) | **0.8009** (0.8040 / 0.7978) |
| **9600** (8000+1600) | **0.7459** (0.7487 / 0.7430) | **0.7441** (0.7455 / 0.7426) |
| **14400** (12000+2400) | **0.7197** (0.7220 / 0.7173) | **0.7169** (0.7174 / 0.7164) |

## Code changes made so far (Gemini 4 Neon)
- **`burn-stack/src/modules/hnet/routing.rs` & `mod.rs` & `shape.rs`**:
  - Added `RouterKind::ScaledCosine` (`sigmoid(scale * (1 - cos(W_q x_{t-1}, W_k x_t)) + bias)`, tuned init `scale=4.0, bias=-4.2`).
  - Added `RouterKind::LinearPredictor` (default linear weight init + `bias=-0.4`, fixing `Predictor`'s `w=0, b=0` step-1 100% VRAM OOM).
  - Added `RouterKind::MlpPredictor` (`d -> max(d/2, 16) -> 1`, SiLU, final `bias=-0.4`).
  - Added `RouterKind::DeltaMlp` (2-position SiLU MLP over `[x̂ₜ, x̂ₜ − x̂ₜ₋₁]`, final `bias=-0.4`).
  - Zero-initialized `residual_proj.bias` in `shape.rs`.
  - All 57 `burn-stack` hnet unit tests pass.
- **`burn-mamba/examples/hnet-stories/`**:
  - Enhanced `--chunk-log` with `chunks@<window>` and `kept/row` per stage.
  - Added `--chunk-probe` (`inference.rs`, `cli.rs`, `main.rs`) and `1m-b/cprobe.sh` to inspect Stage-0/Stage-1 segmentation and per-occurrence repeated-name grouping.
  - Added per-stage `ratio_weights` (`Option<Vec<f64>>`) and optional SOMBRERO-style next-char surprisal auxiliary loss `cab_weight` (`0.0` default).
  - Patched `burn-mamba/Cargo.toml` to local `../burn-stack`.

## Controlled 600-step Diagnostics (`ab1`–`ab4`) (Gemini 4 Neon)
All runs: CUDA (`default,backend-cuda`, no fusion, no autotune), `--ssd-path recalc --ssd-chunk-len 32 --grad-checkpointing --max-vram 3750 --vram-cleanup-every 1`, buckets `1024,1536,2048,3072,4160` (`batch_chars=7450`).

| Run | Shape / Settings | Params | Valid@600 | Peak MB | ms/step | Key findings |
|---|---|---:|---:|---:|---:|---|
| `ab1-start-cos` | S2 d=64/96 md=144 mL4V8 N=4/2 Start Cosine init=ref lrm=2/1.4/1 a=0.3 | 977k | 2.0696 | 2477 | 869 | Spiked at step ~230 |
| `ab1-end-cos` | Same, **End** Cosine | 977k | 1.6995 | 2477 | 878 | **-0.370** vs Start! No spike |
| `ab1-end-pred` | Same, End Predictor (w=0,b=0) | 951k | OOM@2 | >3750 | - | 0% step 0 → 100% step 1 OOM bug |
| `ab1-end-cos-a003` | Same, End Cosine a=0.03 | 977k | 1.9989 | 2670 | 893 | Ratio oscillated 0.23↔0.82 |
| `ab2-burn-d64` | Same, End Cosine **init=burn lrm=1.41/1.19/1** | 977k | 1.5492 | 2334 | 876 | **-0.150** vs init=ref |
| `ab2-burn-d96` | S2 d=96/112 md=144 mL3V8 End Cosine | 995k | OOM@0 | 4100 | - | Unbiased Cosine passes 53%×72% at step 0 |
| `ab3-scos` | S2 d=64/96 md=144 mL4V8 End **ScaledCosine** | 977k | 1.6467 | 2430 | 879 | `bias=-4.8` too neg (4% at step 0), showed s1 collapse (4.2) + early Borvexila merge |
| `ab3-lpred` | Same, End **LinearPredictor** | 951k | 1.8136 | 2430 | 888 | Linear-only much worse (+0.26) |
| `ab3-mlppred` | Same, End **MlpPredictor** | 958k | 1.6527 | 2478 | 934 | Beat LinearPredictor by -0.161 |
| `ab3-d96-mlppred` | S2 **d=96/112** md=144 mL3V8 End **MlpPredictor** | 962k | 1.5628 | 3298 | 1022 | **-0.090** vs d=64! No step-0 OOM! Showed Stage-1 collapse (`kept=0.3` @step 60) + `Borvexila` merge (`B:0.71 -> 0.02`)! |
| `ab4-r125-start` | Exact `1m-a` leader (S1 d=128 N=1.25 Start Cosine) | 993k | 1.3060 | 3482 | 1332 | Exact reproduction of `1m-a` (zero regression!) |
| `ab4-r125-end` | Exact `1m-a` leader flipped to **End** | 993k | **1.3008** | 3482 | 1379 | **-0.0052** vs Start already at step 600! |
| `ab4-s1-n3-end` | S1 d=128 md=144 mL4V8 N=3.0 End Cosine | 993k | 1.4334 | 2912 | 1186 | Clean, Cosine splits mid-word (`borve┆xi┆la`) |
| `ab4-s2-d112-end` | S2 d=112/112 md=144 mL3V6 N=3/2 End MlpPredictor | 999k | 1.5336 | 3105 | 1205 | Strong space boundaries (`p0=0.93-0.96`), dead steps 0-20 (`L1=0`), Main only 48% params |

## Completed `ab5` 600-step Cartesia-balanced + Router/Q4D/CAB Diagnostic (Gemini 4 Neon)
All 6 arms dosed at 981k–997k params (`End`, `ismooth=1`, `fstart=1`, `mgr_depth=1`, `mgr_pvl=1`, `init=burn`, `muntie=0`), Cartesia-style ~70% params in Main (`md=160..176 mL=3 mV=12`), lean Stage 0 (`d=80 eV=2 dV=3` Bolmo asymmetric decoder) + Stage 1 (`d=96 eV=2 dV=2`), per-stage `alphas=0.3/0.05`:

| Run | Shape / Settings | Params | Valid@600 | Peak MB | ms/step | Key findings |
|---|---|---:|---:|---:|---:|---|
| **`ab5-s1-n2-wide`** | S1 `N=2.0`, `DeltaMlp`, `S0 d=96 eV=2 dV=3 r=32`, `md=160 mL=4 mV=8 Q4D` | 996k | **1.3787** | 2564 | 1092 | **-0.055 vs `ab4-s1-n3-end`**, fast, 986 MB VRAM headroom! |
| **`ab5-s2c-n22`** | S2C `N=2/2` (4x total), `DeltaMlp`, `Q4D` | 981k | **1.4458** | 2946 | 1347 | **Best 2-stage @600 (-0.088 vs `ab4`)**, 600 MB VRAM headroom! |
| **`ab5-s2c-dmlp`** | S2C `N=2.5/2` (5x total), `DeltaMlp`, `Q4D` (`md=160 mL=3 mV=12 mr=64 mp=32`) | 981k | **1.4546** | 2642 | 1248 | Razor-sharp Stage-1 word ends (`p0/p1=0.99-1.00`), 900 MB VRAM headroom! |
| `ab5-s2c-dmlp-c2d` | S2C `N=2.5/2`, `DeltaMlp`, `Complex2D` (`md=176 mL=3 mV=12 mr=64 mp=22`) | 991k | 1.4718 | 2581 | 1193 | `Q4D` beat `C2D` by **-0.0172** at 10k fewer params (+4.5% step time)! |
| `ab5-s2c-dmlp-cab` | S2C `N=2.5/2`, `DeltaMlp`, `Q4D` + `cab=0.05` (SOMBRERO surprisal) | 981k | 1.4996 | 2642 | 1275 | CAB hurt by +0.0450 → pure end-to-end wins! |
| `ab5-s2c-scos` | S2C `N=2.5/2`, `ScaledCosine` (`bias=-4.2`), `Q4D` | 997k | 1.5286 | 2672 | 1251 | `DeltaMlp` beat `ScaledCosine` by **-0.0740**! |

## Completed `scr1` 3230-step Screens (`2630 + 600` decay leaf, seed 0) (Gemini 4 Neon)
Baselines (seed 0 / 2-seed mean): flat `h16-V7u` = **`0.8644` / `0.8602`**; old LH-Net `R-N125` = **`0.8625` / `0.8589`**; old 2-stage `S2a2-B5` = `0.8965`.

| Run | Shape / Settings | Params | Valid@2630 | **Valid@3230** | Peak MB | ms/step | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **`scr1-s1-n125-end-d`** | S1 `d=128/128`, `mL=5 C2D`, `N=1.25`, `End`, `DeltaMlp`, `mgr_depth/pvl`, `ismooth/fstart` | 978k | 0.9790 | **0.8606** | 3482 | 1340 | **BEATS flat `0.8644` (-0.0038) & old LH-Net `0.8625` (-0.0019) on seed 0** w/ 18k spare params! |
| `scr1-s1-q4-n15-d` | S1 `d=96 → md=160 mL=4 mV=8 Q4D`, `light` untie, `N=1.5` | 987k | 1.0253 | 0.8990 | 2934 | 1310 | Narrow `d_0=96` + `narrow_last` hurt vs equal-width `128/128` |
| `scr1-s2-q4-n22-d` | S2 `d=96/96 → md=160 mL=3 mV=12 Q4D`, `light` untie, `N=2/2` | 993k | 1.1386 | 0.9908 | 2971 | 1312 | Drifted to lookahead (`w│as`, `p│lay`) by step 3230 due to thin `d=96` decoder + `DeltaMlp` |
| `scr1-s2-q4-n252-d` | S2 `d=96/96 → md=160 mL=3 mV=12 Q4D`, tied norms, `N=2.5/2` | 996k | 1.1869 | 1.0159 | 3403 | 1333 | Tied norms + 5x compression |

## Code Upgrades Added Before `scr2` (Gemini 4 Neon)
- **`burn-mamba/src/mamba3/mamba3.rs`**: Relaxed `rotation_fraction` assert from `[0.5, 1.0]` to `(0.0, 1.0]`, unlocking `Quaternion4D` at `0.125` / `0.25` (fewer params & faster than `Complex2D` at `0.5`!).
- **`burn-stack/src/modules/hnet/{mod.rs,shape.rs}`**:
  - Added MGR-inspired `gated_dechunk` (`d → 2` zero-init gate scaling `(up, residual)` via `2·σ(...)`, 258 params, identity at init).
  - Added zero-init residual `width_proj` (`up_proj` / `down_proj`, preserving all extra channels instead of `narrow_last` truncation).
  - All 57 `burn-stack` H-Net unit tests pass.

## `scr2` 3230-step Screens (`2630 + 600` decay leaf, seed 0) (Gemini 4 Neon)
Baselines (seed 0 / 2-seed mean): flat `h16-V7u` = **`0.8644` / `0.8602`**; old LH-Net `R-N125` = **`0.8625` / `0.8589`**; old 2-stage `S2a2-B5` = `0.8965`.

| Run | Shape / Settings | Params | Valid@2630 | **Valid@3230** | Peak MB | Notes |
|---|---|---:|---:|---:|---:|---|
| **`scr2-s1-d128-q125-d`** | S1 `d=128/128`, `mL=5 mV=0 Q4D(0.125)`, `gd=1`, `DeltaMlp`, `N=1.25`, `End` | 998.5k | 0.9823 | **0.8603** | 3482 | **NEW 1-stage seed-0 best! -0.0041 vs flat (`0.8644`), -0.0022 vs old LH-Net (`0.8625`), -0.0003 vs `scr1` C2D!** |
| **`scr2-s2-d128-q125-n15-d`** | S2 `d=128/128/128`, `Q4D(0.0625/0.125)`, `gd=1`, `DeltaMlp`, `N=1.5/1.5`, `alphas=0.3/0.01` | 995.5k | 1.0634 | **0.9168** | 3298 | **-0.0740 vs `scr1-s2-q4-n22`!** Clean Fig-9 collapse (`kept/row=0.5` @step 20), **100% eager space-ending (` :1.00/1.00`, zero lookahead drift!)**. |
| `scr2-s2-d112-wproj-n22` | S2 `d=112/112 → md=144`, `wproj=1 + gd=1 + MlpPredictor`, `N=2/2` | 986.8k | OOM@65 | - | 3789 | Exceeded 3750 MiB cap during brief `L2/L1=0.789` overshoot on Kaggle. |
| `scr2-s1-d144-q125-V7` | S1 `d=144/144`, `mL=4 mV=7 Q4D(0.125)`, `gd=1`, `DeltaMlp`, `N=1.35`, `End` | 997.4k | 1.0095 | 0.8816 | 3146 | Clean, fast (`1551 ms/step`), confirms `d=128 mL=5` (`0.8603`) is superior by `-0.0213`. |

## Long-Milestone Ladder (`3230 / 5630 / 9600 / 14400`, all `<1M` params, `<3.6 GiB` VRAM) (Gemini 4 Neon)

| Model | Params | Peak MB | **3230** | **5630** | **9600** | **14400** | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Flat `h16-V7u` (baseline, s0 / s1 → **mean**) | 995.9k | 3455 | 0.8644 / 0.8559 → **0.8602** | 0.8037 / 0.8006 → **0.8022** | 0.7487 / 0.7430 → **0.7459** | 0.7220 / 0.7173 → **0.7197** | `1m-a/notes.md` §1 |
| Old LH-Net `R-N125` (baseline, s0 / s1 → **mean**) | 993.5k | 3482 | 0.8625 / 0.8552 → **0.8589** | 0.8040 / 0.7978 → **0.8009** | 0.7455 / 0.7426 → **0.7441** | 0.7174 / 0.7164 → **0.7169** | `1m-a/notes.md` §1 |
| **1-stage `s1-champ` (`scr2-s1-d128-q125`, s0 / s1 → mean)** | **998.5k** | **3482** | 0.8603 / 0.8704 → 0.8654 | 0.8020 / 0.8076 → 0.8048 | 0.7447 / 0.7481 → 0.7464 | 0.7172 / 0.7200 → **0.7186** | **Beats flat `0.7197` on 2-seed mean at 14400** (`-0.0011`), and beats BOTH flat & old LH-Net on seed 0 at all 4 milestones! |
| **1-stage `s1-r128-q0625-mgr1` (s0 / s1 → mean)** | **998.8k** | **3095–3192** | 0.8597 / 0.8613 → 0.8605 | 0.8000 / 0.8017 → **0.8009** | 0.7444 / 0.7438 → **0.7441** | 0.7164 / 0.7174 → **0.7169** | **1-STAGE CHAMPION!** `s0.r=128` untied + `End + DeltaMlp + gd=1 + mgr_depth=1 + Q4D(0.0625)`. Beats flat `0.7197` by **`-0.0028`** on 2-seed mean, matches old LH-Net `0.7169` at **`-387 MB` less VRAM** (`3095` vs `3482 MB`), and hits `2048.. = 0.8069` / `past 1024 = 0.7795` on `--long-stories`! |
| 1-stage `s1-r128-q0625` (s0, Colab L4) | 998.3k | 3097 | 0.8639 | - | - | - | `mgr_depth=0, mgr_pvl=0`; confirms `mgr_depth=1` gives `-0.0042` at 3230. |
| **2-stage `s2-d128-n252`** (`DeltaMlp`, `N=2.5/2`, s0) | **995.5k** | **2525** | **0.9588** | **0.8695** | **0.7999** | **0.7644** | Clean Fig-9 collapse (`kept/row = 2.1` @step 20 → recovery); drifted partially to lookahead at `5×` (`B│or┆v`). |
| **2-stage `s2-cartesia-mlp-v2`** (`MlpPredictor`, `N=2.5/2`, s0) | **994.9k** | **3152** | **0.9675** | **0.8707** | **0.7999** | **0.7660** | Clean Fig-9 collapse (`kept/row = 0.0 → 0.1 → 11.5`); `DeltaMlp` (`0.7644`) edged `MlpPredictor` (`0.7660`) by `-0.0016` at 627 MB less VRAM. |
| **2-stage `s2-heavy-s0-v3`** (untied S0/S1 `InProjTail` + all-Q4D, `N=2/2`, `DeltaMlp`, `gd=1`, s0) | **996.7k** | **2525** | **0.8979** | **0.8267** | **0.7620** | **0.7320** | **2-STAGE LOSS LEADER!** **`-0.0324`** vs `s2-d128-n252` @14.4k! Clean Fig-9 collapse (`kept/row=0.8` @0, dip `0.020` @40 → recovery @60), space-ending `word␣│` chunks (` :1.00/1.00`, zero lookahead drift through 14,400 steps), and early Fig-11 hints (`Krixel` `1→0` S1 splits, `Mipralune` `3→2→1`, `Borvexila` `3→2`, `Bartholomew` `2→1`). *(Later re-probed with `bclass.py` across all probe texts: Stage-1 eager share is 61–65% rather than 100%, and the early Fig-11 trends did not hold on re-probing — see Session 2 Batch 1 & Season Closing Remarks.)* |

### Final Evaluation Details (`--long-stories` & `--context-use -n 2048`)
- **`s1-r128-q0625-mgr1-14400-d`** (s0, `0.7164`, `3095 MB`):
  - `--long-stories`: `0..1024 = 0.8207`, `1024..2048 = 0.8282`, **`2048.. = 0.8069`** (`later − first = -0.0391 ± 0.0148`), `all = 0.8215`; whole valid 256: `0.7164` (`0..1024 = 0.7107`, **`past 1024 = 0.7795`**).
  - `--context-use 2048`: `far = 0.7425`, `use = +0.2727 ± 0.0080`; name `letters = 0.5890` (`+1.2857 ± 0.0473` use); name `first = 1.9562` (`+2.4144 ± 0.0999` use).
- **`s1-champ-14400-d`** (`scr2-s1-d128-q125` s0, `0.7172`, `3482 MB`):
  - `--long-stories`: `0..1024 = 0.8223`, `1024..2048 = 0.8351`, `2048.. = 0.8114` (`all = 0.8258`); whole valid `past 1024 = 0.7885`.
  - `--context-use 2048`: `far = 0.7417`, `use = +0.2777 ± 0.0083`; name `letters = 0.5970` (`+1.3367` use); name `first = 1.9546` (`+2.4888` use).

### Key Emergent-Behavior Diagnosis from 14,400-step 2-Stage Runs
- Both `s2-d128-n252` (`DeltaMlp`) and `s2-cartesia-mlp-v2` (`MlpPredictor`) show textbook **Fig-9 Stage-1 collapse & recovery**, and reach **`0.7644`** (sub-0.77!) at 14,400 steps under `<1M` params & `2525 MB` VRAM.
- **Why both drifted to lookahead (`w│as`, `B│orv`) and didn't show Cartesia Stage-0 Fig-11 merging**:
  1. In `burn-stack`, `RoutingMode::End` and `RoutingMode::Start` have identical causal flow after `t=0` (`z_up[t]` feeds `Decoder[t]` predicting `x[t+1]`), so when `Decoder₀` is tiny (`dV=2, r=48, Real1D`), putting `b=1` on `'g'` (letting Main see `"little g"`) has lower LM loss than putting `b=1` on `' '` (forcing tiny `Decoder₀` to spell `"girl"` alone).
  2. In Cartesia's [Part 1 Fig 11 ("New words")](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1), **Stage 0 itself** merges `borvexila` into 1 chunk by occ #4 (`borv│ex┆ila` → `b│orvexila` → `borvexila │`), which requires genuine associative memory in **`Encoder₀`** (our `r=48 Real1D` Stage 0 was too thin; next test: heavy Stage 0 `eV=3 dV=3 r=96 Q4D`!).

## External compute available (optional) (Gemini 4 Neon)
- Kaggle CLI (`kaggle/kg.sh`), token path `.kaggle/access_token` at repo root (gitignored — NEVER read/print!).
- `colab` CLI in `PATH` (`hnet-l4` & `hnet-l4b` both stopped).
- Local RTX 2060 (6 GiB, process ceiling < 3.6 GiB / peak < 3550 MB) is primary when free.

## Session 2026-12-12 evening (resumed after the cancel) (Gemini 4 Neon)

- Commits: burn-mamba `1743a8e7`, burn-stack `480da53` (the router kinds, `gated_dechunk`, `width_proj`, the CLI flags, `--chunk-probe`).
- **Kaggle batch 20261212-044119 pulled** (`kaggle/out/20261212-193918`, 9 runs merged):
  - `s1-r128-q0625-mgr1-s1` (gpu0, done): wv 0.8613 / 0.8017 / 0.7438 / **0.7174** (3230 / 5630 / 9600 / 14400).
  - `s2-heavy-s0-v2` (gpu1, **failed** rc=3 at step ~43): `VRAM LIMIT: the memory pools reserve 3881 MiB > --max-vram 3750` (the early Stage-1 collapse overshoot). Superseded by `s2-heavy-s0-v3` (local, 2525 MB).
- **The 1-stage leader `s1-r128-q0625-mgr1`, two seeds** (998.8k params, 3095 MB; s0 here, s1 on Kaggle T4):

  | milestone | s0 / s1 (mean) | flat h16-V7u | old LH-Net R-N125 | Δ vs flat | Δ vs LH-Net |
  |---|---|---|---|---|---|
  | 3230 | 0.8597 / 0.8613 (0.8605) | 0.8602 | 0.8589 | +0.0003 | +0.0016 |
  | 5630 | 0.8000 / 0.8017 (0.8009) | 0.8022 | 0.8009 | −0.0013 | 0.0000 |
  | 9600 | 0.7444 / 0.7438 (0.7441) | 0.7459 | 0.7441 | −0.0018 | 0.0000 |
  | 14400 | 0.7164 / 0.7174 (0.7169) | 0.7197 | 0.7169 | **−0.0028** | 0.0000 |

  It ties the old LH-Net leader at every milestone (two-seed means) and leads the flat by 0.0028 at 14400, at 387 MB less VRAM. Seed gap is only 0.001: a stable result. Long-stories / recall probes (`long.sh`, `ctx.sh`) are not run yet for the s1 leaves.
- **Colab**: both sessions (`hnet-l4`, `hnet-l4b`) are terminated; `hnet-l4b` was exported and unpacked at 07:50 (its runs are in `runs/`). No session is left running, so no compute units burn.
- **Local `s2-heavy-s0-v3`**: the cancel hit the 5630 leaf (step 5053/5630; the `-5630-d` dir has no usable result, only the 4630 trunk valid 0.9626). Resumed with `run_s2_heavy_s0_v3_resume.sh` (log `resume_v3.log`): redo the 5630 leaf as `runs/s2-heavy-s0-v3-5630-d2` (decay config `cfg/dec-s2-heavy-s0-v3-5630`), then the 9600 and 14400 pieces from the 4630 trunk. Same binary `v0.94.0-5adda257-dirty-f5d63829`. Started 2026-12-12 19:44 UTC.
- **`s2-heavy-s0-v3` 5630 leaf** (`runs/s2-heavy-s0-v3-5630-d2`, redone; finished ~20:02 UTC): wv **0.8267** (primary 0.8151 + case 0.0116). Against s0 of the flat (0.8037) +0.0230, against the 1-stage leader s0 (0.8000) +0.0267. The gap narrows from +0.037 at 3230 (0.8979 vs 0.8605) and from +0.045 at the trunk. Against the older 2-stage `s2-d128-n252` (0.8695 at 5630) −0.043. Chunk probe at 5630: Stage 0 keeps eager space boundaries (` :1.00/1.00`), but names split at s0 as `Bo┆rv┆exi┆la` (3 splits per name) and Stage 1 splits per name only fall to 0–1 on some occurrences (Borvexila occ #1/#4/#6 0, others 1–2); no clean merge to one token yet. The 9600 piece started 20:02 (3370 + 1600 steps).
- **`s2-heavy-s0-v3` ladder finished** (2026-12-13 00:26 UTC; s0, 996.7k params, 2525 MB): wv **0.8267 / 0.7620 / 0.7320** at 5630 / 9600 / 14400 (0.8979 at 3230). Against the flat s0 (0.8037 / 0.7487 / 0.7220): +0.023 / +0.013 / +0.010. Against the 1-stage leader s0 (0.8000 / 0.7444 / 0.7164): +0.027 / +0.018 / +0.0156. The gap shrinks every milestone but does not close: the 2-stage `v3` is at 14400 0.0156 behind the 1-stage leader, with ~570 MB less VRAM (2525 vs 3095 MB). It beats the earlier 2-stage runs (`s2-d128-n252` 0.7644, `s2-cartesia-mlp-v2` 0.7660) by −0.033 / −0.034. Chunk probe at 14400: Stage 0 keeps eager space boundaries (`:1.00`), but the repeated-name merging did not appear (Borvexila 3–4 Stage-0 splits and 2–3 Stage-1 splits on all 6 occurrences; Mipralune 5 / 1–3), so the Fig-11 behaviour is still not seen. Next: `run_probes_14400.sh` (long + ctx for the s1 seed-1 leaf and the v3 leaf), then a decision on the next 2-stage change (the notes suggest a heavier Stage 0 for name merging).
- **Probes at 14400** (`run_probes_14400.sh`, done 00:49 UTC; watchdog stopped by the user). Long stories (157, paired against the 1-stage leader s0 `s1-r128-q0625-mgr1-14400-d`): leader s1 −0.0036 ± 0.0012 (0..1024 −0.0025, 1024..2048 −0.0048, 2048.. +0.0037 ± 0.0079); `s2-heavy-s0-v3` **+0.0166 ± 0.0015** (+0.0143 / +0.0194 / +0.0130). Recall (`ctx.sh -g -n 2048`, 1968 stories; the leader s0's old probe has 244 stories, so the pairing is off for the re-mention letters): far own 0.7236 (leader s1) / 0.7350 (v3) against 0.7425 (leader s0, 244 stories); gain 0.1685 / 0.1632 / 0.1607; re-mention-letter gain 0.857 / 0.843 / 0.839. So the 2-stage `v3` loses on all of 0..1024, 1024..2048 and the tail, and its recall gain matches the leader's: no sign of an in-context advantage from the compression yet. The two seeds of the leader agree within 0.004.

## Session 2, batch 1 (2026-12-16): Fig-11 probe of `s2-heavy-s0-v3-14400-d` and the `N=4/2`, `α₀=0.03` arms (Claude Opus 5.5)

### Upgraded `--chunk-probe` on `s2-heavy-s0-v3-14400-d` (flex)
Binary `v0.94.0-bb145daf-dirty-f267c9c4`. Output: `runs/s2-heavy-s0-v3-14400-d/cprobe-b1.txt`. New parts of the probe: 2 phrase probes (`sN_chunks` per unit), and 5 validation stories with a name of 5+ mentions (`--chunk-probe-valid`, longest names first). Every probe text also prints a trend line of the per-mention splits.

- **Repeated phrases: no collapse.** Stage 1 does not merge a repeated phrase. Its chunk count stays the same or rises.
  - `cartesia_order_numbers` (8 lines, 55 chars each): `s0_chunks = [26, 25, 25, 26, 26, 25, 25, 26]`, `s1_chunks = [11, 11, 13, 13, 13, 12, 13, 13]`. Cartesia's stage 1 falls from about 7 marks on line 1 to 1–2 marks on each line from line 4 on (17.1 bytes per stage-1 chunk). Our model keeps about 4.4 chars per stage-1 chunk on every line: `The │order┆ │nu┆mber │tha┆t │i┆s │rea┆dy┆ │for │colle┆c┆ti│on┆ │i┆s │10┆0┆2│.│⏎│`.
  - `ts_blue_bird_refrain` (8 refrains): `s0_chunks = [37, 37, 37, 36, 33, 36, 34, 36]` and `s1_chunks = [14, 17, 18, 17, 18, 17, 16, 17]`. Stage 1 cuts more after the first refrain (`gree│n│`, `s┆on┆g│`, `bl│u│e`).
- **Validation names (in distribution): the same as the synthetic names.** Stage 0 splits each mention as much as the first. Stage 1 keeps 1–2 inner splits, with no trend over the story.

  | story | name (mentions) | `s0_splits` | `s1_splits` |
  |---|---|---|---|
  | `valid#4000` | Hurricane (7) | 3 3 3 3 3 3 3 | 2 2 2 2 2 2 2 |
  | `valid#9966` | Elizabeth (5) | 6 6 5 5 5 | 2 2 2 2 2 |
  | `valid#49` | Whiskers (11) | 4 3 3 3 3 2 2 3 2 3 3 | 1 1 1 1 2 1 0 1 1 1 2 |
  | `valid#998` | Isabella (11) | 4 ×11 | 2 2 2 2 1 1 1 2 1 2 2 |
  | `valid#2919` | Bullseye (9) | 3 3 3 4 4 3 3 3 4 | 2 1 2 2 2 1 1 2 2 |

- Synthetic names (no change from the 14400 probe above): Borvexila `s0 = 4 3 3 3 3 3`, `s1 = 3 2 2 2 3 2`. Mipralune `s0 = 5 ×6`, `s1 = 3 2 2 2 2 1`. Krixel `s1 = 1 0 0 0 0`. Bartholomew `s0 = 5 5 4 5 5 4`, `s1 = 2 1 1 1 2 1`. Lily is one chunk at stage 1 (`s1 = 0`).
- **Reading.** Stage 0 cuts about every 2 chars (`1.76–2.16 ch/chk` over the 13 texts) and stage 1 about every 4 chars (`3.56–4.44`), on all texts, predictable or not. Stage-1 cuts fall on spaces (`word␣│`). Stage-0 chunks are sub-word (`li┆tt┆l┆e │`). The `N=2/2` targets with the strong `α₀=0.3` hold each stage near its mean rate on every text. This leaves no room to spend fewer chunks on a predictable span. Cartesia's in-context run has 3.8 (new words) and 4.7 (repeated formats) bytes per stage-0 chunk. This is the reason for the batch-1 arms: `N=4/2` and a weak `α₀=0.03`, so that the ratio loss allows local variation.

### Batch-1 arms (150-step smoke done, 3230-step screens done: see "Batch-1 results")
All from `cfg/s2-heavy-s0-v3/args.txt`. `lrm=1.2/1.1/1.0` is kept. Stage 0 and Stage 1 are identical to `v3` in all 3 arms (no stage trims). Params from `./params.sh` (flex).

| cfg | change from `v3` | params |
|---|---|---:|
| `s2-heavy-s0-v3` (baseline) | (none) | 996,683 |
| `s2-n42-a003` | `N=4/2 alphas=0.03/0.01` | 996,683 |
| `s2-n42-a003-beefmain` | also Main `mV=5→15 mr=48→64 mp=16→32 mrf=0.084→0.0625` | 994,755 |
| `s2-n32-a003-beefmain` | the same with `N=3/2` | 994,755 |

- `mV=15` is an exact 5× cycle of `mL=3`. `mrf=0.0625` keeps one Q4D block (`64 · 0.0625 = 4`). `mp=32` (8 Main heads of 32, as in the stages) pays for `mr=64`. Each +16 of `mr` costs ~14k params, and each virtual pass ~0.56k.
- Scripts:
  - `run_b1_smoke.sh`: 150 steps per arm, `--profile 50 --chunk-log 10`, to `runs/<cfg>-smoke`. It prints the max `prof` peak. Run it first. If a beefmain arm peaks near `--max-vram 3750`, regenerate it with `mV=12`.
  - `run_b1_screen.sh`: `2630 + 600` per arm, with `--chunk-log 10` on the trunk and on the leaf, then `summ.py` and `cprobe.sh` on each `-d` leaf. A failed arm does not stop the next arm.

### Batch-1 VRAM smoke (local RTX 2060, 150 steps per arm, `run_b1_smoke.sh`, log `smoke_b1.log`)
Binary `v0.94.0-bb145daf-dirty-f267c9c4`. All 3 arms finished (rc 0), with no `VRAM LIMIT`.

| cfg | max `prof` peak | + ~140 MiB context | ms/step (steps 101–150) |
|---|---:|---:|---:|
| `s2-n42-a003` | 2333 MB | ~2473 MB | 1319 |
| `s2-n42-a003-beefmain` | 2293 MB | ~2433 MB | 2172 |
| `s2-n32-a003-beefmain` | 2535 MB | ~2675 MB | 2082 |

- **VRAM: pass.** The highest peak is ~2675 MB, ~900 MB below the 3600 MiB limit. `mV=15` stays. No arm needs `mV=12`. The beefmain arms do not use more VRAM than the plain arm at `N=4/2`.
- **Speed.** In this window the beefmain arms are ~60% slower than `s2-n42-a003` (`mV=15` against `mV=5`). The early windows hold JIT time and moving ratios, so the 3230-step `prof` lines give the true cost. For comparison, `v3` ran at 1683 ms/step at step 1000.
- **Early collapse and recovery (Goal 2, Fig 9): present in all 3 arms, and deeper than in `v3`.** Both stages collapse, not only Stage 1. With `α₀=0.03`, Stage 0 also falls to ~1 kept position per row at steps 10–20 (`L1/L0 = 0.002`). In Cartesia Fig 9 and in `v3` (`α₀=0.3`), Stage 0 stayed active.
  - `s2-n42-a003`: Stage 0 comes back at step 30 (`L1/L0 = 0.28`, overshoot to 0.42 at step 50). Stage 1 stays collapsed from step 30 to step 70 (`L2/L1 ≤ 0.015`, `kept/row ≈ 1`) and comes back at steps 80–110 (`0.195 → 0.542`).
  - `s2-n42-a003-beefmain`: Stage 0 comes back at steps 30–40. Stage 1 is at 0 at steps 20–30 and comes back at step 40 (`0.337`), so its collapse is shorter.
  - `s2-n32-a003-beefmain`: the same shape. Stage 0 comes back at steps 40–50 (overshoot to 0.45 at step 60).
  - At step 140 all arms are near their targets: `L1/L0 = 0.327 / 0.283 / 0.375` (targets 0.25 / 0.25 / 0.333) and `L2/L1 = 0.490 / 0.508 / 0.546` (target 0.5).

### Batch-1 screens on Kaggle T4 × 2 (batch `20261216-061606`, pushed 06:16 UTC)
Binary `v0.94.0-0b128751` (clean build of commit `0b128751`). A 4th arm keeps the two lanes balanced:

| cfg | change from `v3` | params |
|---|---|---:|
| `s2-n42-a01` | `N=4/2 alphas=0.1/0.01` (how does `α₀=0.1` change the early collapse of `α₀=0.03`, with the Fig-11 slack kept?) | 996,683 |

- gpu lane A: `s2-n42-a003`, then `s2-n32-a003-beefmain`. gpu lane B: `s2-n42-a01`, then `s2-n42-a003-beefmain` (the runner gives each line to the next free GPU). Each arm is `screen.sh <cfg> <cfg> 2630 600 -- --ssd-path recalc --ssd-chunk-len 32 --profile 500 --chunk-log 10`.
- The two arms of a lane are joined with `;`, not `&&`, so a failed arm does not skip the next arm. The runner logs `done` / `fail` from the last arm of the line only. The `runs/` of each arm hold its own result.
- `cprobe.sh` does not run on Kaggle (no internet, and the validation probe needs the whole validation split). After `kaggle/kpull.sh`, run `summ.py` and `./cprobe.sh <cfg>-d >> runs/<cfg>-d/cprobe.txt` here on flex for the 4 `-d` leaves.

### Batch-1 results (pulled 2026-12-17, `kaggle/out/20261217-012040`, both lanes `done`; probes `runs/<cfg>-d/cprobe.txt`, flex)
**Summary at 3230 steps (an early screen, ~2.6k trunk steps):**
- All 4 arms are 0.07–0.12 bits behind `v3` at this point.
- All 4 arms show the early collapse and recovery (Goal 2, Fig 9), deeper than `v3`: both stages collapse.
- At `N=4/2` the boundaries drift to lookahead.
- No arm shows Fig-11 merging of names or phrases yet.

| cfg | valid@2630 | **valid@3230** | Δ vs `v3` (0.8979) | max peak (T4) | ms/step (T4) |
|---|---:|---:|---:|---:|---:|
| `s2-heavy-s0-v3` (`N=2/2`, `α₀=0.3`, baseline) | 1.0371 | **0.8979** | 0 | 2525 (2060) | 1683 (2060) |
| `s2-n32-a003-beefmain` | 1.1089 | **0.9693** | +0.071 | 2535 | 1672 |
| `s2-n42-a01` | 1.1421 | **1.0112** | +0.113 | 2189 | 1122 |
| `s2-n42-a003-beefmain` | 1.1407 | **1.0117** | +0.114 | 2407 | 1695 |
| `s2-n42-a003` | 1.1534 | **1.0165** | +0.119 | 2237 | 1126 |

- **Compression has the largest effect on the 3230 score.** `N=3/2` (6×) is ahead of `N=4/2` (8×) by 0.042 with the same beefier Main. At `N=4/2`, the beefier Main (`mV=15 mr=64 mp=32`) and `α₀=0.1` give only −0.005 each, inside the noise of one seed, at +50% step time for the beefier Main.
- **Early collapse and recovery (Goal 2, Fig 9): in all 4 arms.** All 4 arms drop Stage 0 to ~1–3 kept positions per row at steps 10–20 (`v3` kept Stage 0 active), and both stages recover. `α₀=0.1` keeps the collapse but makes it shorter.

  | cfg | Stage 0 back by step | Stage 1 back by step |
  |---|---:|---:|
  | `s2-n42-a01` (`α₀=0.1`) | 30 | 80 |
  | `s2-n42-a003` | 40–50 | ~80 |
  | `s2-n42-a003-beefmain` | 40–50 | ~70 |
  | `s2-n32-a003-beefmain` (Stage 1 at 0 at steps 10–30) | 50 | 70 |

  From ~step 100 on, every arm stays near its targets (Stage 0 keeps 0.24–0.28, 0.35 for `N=3/2`, and Stage 1 keeps ~0.5).
- **Lookahead drift at `N=4/2`.** `v3` (`N=2/2`) kept 100% eager `word␣│` chunks. With a 4-char Stage-0 target, the cuts land after the first letter of the next word: `l│ittle`, `g│irl`, `n│amed`, `B│orvexila`, `o│rder` (all 3 `N=4/2` arms). `N=3/2` drifts in part (`The│ ord┆er`, `B│orve┆xi│la`). This matches the earlier diagnosis (ORIENTATION §1): a tiny Stage-0 decoder makes a lookahead cut cheaper than an eager one. Longer chunks make it worse.
- **No in-context merging.** The per-mention splits are flat or alternate. The `s2-n42-a01` Borvexila pattern `s0 = 0 1 0 1 0 1` is not merging. The 0-split mentions sit mid-sentence inside one coarse lookahead chunk (`n│amed Borvexila. ┆`), and the 1-split mentions start a sentence (`B│orvexila`). The validation names (Hurricane, Elizabeth, Whiskers, Isabella, Bullseye) also show no downward trend in any arm.
- **No phrase collapse.** Stage-1 chunks per order-number line: `a003` 5 → 8, `a01` 9 → 8 (flat), `n42-beefmain` 7 → 9, `n32-beefmain` 7 → 9. Blue-bird refrain: `n42-beefmain` keeps 4–5 Stage-1 chunks per 59-char refrain (~10 ch/chk) from the first refrain on, so it is coarse everywhere, not learned in context. `a01` rises 7 → 10.
- **`v3` at the same horizon** (its 3230 leaf, upgraded probe in `runs/s2-heavy-s0-v3-d/cprobe-b1.txt`):
  - **Early curve.** `v3` has no Stage-0 collapse: `L1/L0` goes 0.022 → 0.159 → 0.686 (overshoot) at steps 0–20. Its Stage-1 dip is short and shallow: `L2/L1 = 0.020` (8.7 kept/row) at step 40, back to 0.544 at step 60. The batch-1 arms collapse both stages to ~1 kept/row for 20–40 steps, so they show the Fig-9 collapse more strongly than `v3`.
  - **Boundaries.** `v3` at 3230 is eager on Stage 1 (`The │`, `for │`, `upon │`, `the │`), with sub-word Stage-0 cuts (`li┆tt┆le┆ │`). The batch-1 `N=4/2` arms are lookahead at the same step.
  - **Merging.** `v3` at 3230 has no Fig-11 trend either, the same as at 14400. Its Stage-1 splits stay flat: Borvexila `2 2 2 2 1 1`, Bartholomew `1 0 1 0 0 0`, Whiskers and Bullseye 0 on every mention. Its phrases do not collapse: order numbers `s1 = 13 → 15`, refrain `13 → 14`. So no arm, `v3` included, shows Fig 11 at this horizon.
  - **Gap over the trunk** (train bits on the same batches, seed 0, `arm − v3`, at steps 656 / 984 / 1312 / 1640 / 1968 / 2296 / 2624):

    | cfg | 656 | 984 | 1312 | 1640 | 1968 | 2296 | 2624 |
    |---|---:|---:|---:|---:|---:|---:|---:|
    | `s2-n42-a003` | +0.047 | +0.061 | +0.075 | +0.093 | +0.093 | +0.102 | +0.109 |
    | `s2-n42-a01` | +0.047 | +0.061 | +0.074 | +0.086 | +0.093 | +0.104 | +0.105 |
    | `s2-n42-a003-beefmain` | +0.035 | +0.051 | +0.066 | +0.078 | +0.083 | +0.094 | +0.100 |
    | `s2-n32-a003-beefmain` | +0.036 | +0.048 | +0.055 | +0.059 | +0.058 | +0.066 | +0.066 |

    In this constant-LR trunk (`4e-3`), the `N=4/2` gap grows, and the `N=3/2` gap levels off at ~0.06 from step ~1600. These are single training rows, so each value is noisy. The later LR steps can change the gap: `v3` itself went from +0.037 behind the 1-stage leader at 3230 to +0.016 at 14400.
- **Reading.** At 3230 steps, 8× total compression is ~0.11 bits behind `v3`. The 3230 gap does not decide the long-run score: these arms have only ~2.6k trunk steps. The lookahead drift at `N=4/2` is the open problem for Goal 2: Fig 11 needs eager `word␣│` boundaries. The coarser chunks hold whole names, but only because they are coarse, not from in-context merging.

### GPU hosts for a queue (one queue format, three hosts)
A queue file has one job per line, with steps joined by `&&` or `;` (`qsrc.py` finds the source runs). The same file goes to any host:
- This host: `nohup ./lqueue.sh <queue-file> &` (one job at a time, pending jobs in `lqueue.txt`, log `lqueue.log`).
- Kaggle T4 × 2: copy the lines to `kaggle/kqueue.txt`, then `./kaggle/kpush.sh` (two lanes, one per GPU).
- Colab (one GPU VM): `nohup colab/qpush.py [--no-drive] [--keep] <session> <queue-file> &` runs `colab/run_queue_fg.py` on the VM. By default it uses Drive through the API client `colab/gdrive.py` (no per-session grant, ORIENTATION §4): the VM caches the binary (by tag) and the corpus text caches and the parquet under the app root `hnet-cache/`, uploads its outputs, and releases itself, and `qpush.py` pulls the batch from Drive. So the next VM skips the binary upload and the parquet. If the queue needs a cache that Drive does not hold (`qsrc.py --caches`: `cprobe.sh` without `--chunk-probe-valid 0` and `long.sh` read `valid-10000-cased.txt`, `ctx.sh -n N` reads `valid-N-cased.txt`), the VM downloads the parquet in Python first. The CLI calls (`upload`, `exec -f --timeout 0`, `download`, `stop`) match `colab <cmd> --help` (call `colab` through `PATH`). If the outputs are not on Drive and the download fails, the session stays up so that the outputs are not lost.
- **Colab roundtrip check (2026-12-16, batch `20261216-064059`, session `hnet-rt`, T4, no Drive): pass.** Queue `colab/rt-queue.txt`: a 20 + 10-step screen `rt-colab1` (config `s2-n42-a003`), then a flex chunk probe of its leaf and of the source run `s2-n42-a003-smoke`, both with `--chunk-probe-valid 0`. Every step worked: the light upload (7.9 MB, 2 parts), the probe (`NEED_BIN=1`), the binary upload (12 parts), the parquet download and corpus build, the GPU screen (peak 1709 MB), both probes, the pack (15 MB), the download, the merge (`runs/rt-colab1`, `runs/rt-colab1-d`) and `colab stop`. The whole roundtrip took ~10 min (the binary upload ~4 min, the queue 2.4 min) and cost 0.17 CU.
- **Colab T4, Standard shape** (`colab/hostinfo.py`): Tesla T4 15,360 MiB, RAM 12,975 MiB (11,872 MiB available), 2 vCPUs (Xeon @ 2.00 GHz), 235 GiB of disk. The runner writes the RAM, the CPUs and the disk into `host.txt` of each run. A CLI session is a bare runtime: it is not in the Colab "Recents" list. `colab url -s <session>` prints a browser link that attaches a notebook to it.
- `cprobe.sh <run> [flags]` passes the flags to `--chunk-probe` (for example `--chunk-probe-valid 0` on a host with no validation split).

## Session 2, batch 2 (2026-12-17): eager `word␣│` boundaries at `N=4/2`, `α₀=0.03` (Claude Opus 5.5)

**Goal of batch 2.** Batch 1 got the Fig-9 collapse at `N=4/2` (8×) with a low `α₀`, but the Stage-0 cuts drift to lookahead (`l│ittle`, `B│orvexila`). Batch 2 tries to get eager `word␣│` cuts at `N=4/2`, `α₀=0.03`, and keep the early collapse. The 14.4k loss comes second. All arms stay pure Mamba-3 + H-Net: the `hybrid` (attention / SWA) block is not implemented.

### Code: optional cosine anneal of the ratio weights (commit `c083c350`, binary `v0.94.0-c083c350`)
- `HNetStoriesConfig` has two new `Option` fields: `ratio_weights_end` and `ratio_anneal_steps = [start, end]`. A config without them loads unchanged (test `config_json_without_anneal_keys_loads_with_no_anneal`). `gen.py` writes the keys only for `alphas_end=… anneal=<start>:<end>`, and `cfg/s2-n42-a003` comes out byte-identical.
- The weights go from `ratio_weights` to `ratio_weights_end` with a half-cosine over `[start, end)`. The step is the saved step count plus the window count of the call, so a resumed decay leaf continues the anneal. With an anneal, each `chunks@` line ends with `α = [α₀, α₁]`.
- Resume check (a throwaway 20 + 20-step `screen.sh` with `anneal=10:40`): the trunk logs `α₀ = 0.3` at steps 0 and 10. The leaf logs `0.2325` at step 20 and `0.0975` at step 30. These are the exact cosine values.

### Arms (all from `s2-n42-a003` = `v3` with `N=4/2 alphas=0.03/0.01`)
Every arm uses `rkind=MlpPredictor` on both stages (the unary `f(x̂ₜ)`, with no `x̂ₜ − x̂ₜ₋₁` term). This saves 16,384 params against `DeltaMlp`. Arms 2 and 3 pay for the extra stage layer with Main `mL=3 mV=5 → mL=2 mV=6`. That puts them at 980,831, within 532 params of arm 1. I kept them matched to arm 1, so the comparison isolates the extra Stage-0 layer. I did not fill the budget to 985k+.

| cfg | change from `s2-n42-a003` | params |
|---|---|---:|
| `s2-n42-a003-mlp` | `rkind=MlpPredictor` | 980,299 |
| `s2-n42-a003-mlp-asymdec` | also `dec=2/1`, Main `mL=2 mV=6` | 980,831 |
| `s2-n42-a003-mlp-s0enc2` | also `enc=2/1`, Main `mL=2 mV=6` | 980,831 |
| `s2-n42-a03to003-mlp` | `MlpPredictor`, `alphas=0.3/0.01 alphas_end=0.03/0.01 anneal=300:1500` | 980,299 |

### Batch-2 VRAM smoke (local RTX 2060, 150 steps per arm, `run_b2_smoke.sh`, log `smoke_b2.log`)
All 4 arms finished (rc 0), with no `VRAM LIMIT`.

| cfg | max `prof` peak | + ~140 MiB context | ms/step (`prof n=150`) |
|---|---:|---:|---:|
| `s2-n42-a003-mlp` | 2381 MB | ~2521 MB | 1017 |
| `s2-n42-a003-mlp-asymdec` | 2333 MB | ~2473 MB | 1121 |
| `s2-n42-a003-mlp-s0enc2` | 2478 MB | ~2618 MB | 1077 |
| `s2-n42-a03to003-mlp` | 2381 MB | ~2521 MB | 1018 |

- **VRAM: pass.** The highest process peak is ~2618 MB, ~980 MB below 3600 MiB. The `s2-n42-a003` smoke of batch 1 ran at 1319 ms/step on an older binary, so the speed values do not compare directly.
- **Early collapse and recovery (Fig 9), `kept/row` from `chunks@`:**

  Stage 1 is also at 0–1 kept/row while Stage 0 is low. The fourth column gives only the steps where Stage 1 is low (≤4 kept/row) and Stage 0 is up (the Fig-9 shape).

  | cfg | Stage 0 low (≤3 kept/row) | Stage 0 back | Stage 1 low, Stage 0 up | Stage 1 back |
  |---|---|---:|---|---:|
  | `s2-n42-a003` (batch 1, `DeltaMlp`) | 10–20 | 30 | 30–70 | 80 |
  | `s2-n42-a003-mlp` | 0–20 | 30–40 (overshoot 0.444) | 40–60 | 70 |
  | `s2-n42-a003-mlp-asymdec` | 0–10 | **20** | **20–50** (14 at 60) | 70 |
  | `s2-n42-a003-mlp-s0enc2` | 10 | 20–40 (0.07 → 0.52) | 20–30 (0 kept) | 40 |
  | `s2-n42-a03to003-mlp` (`α₀=0.3` here) | 0–10 | 20 | 30 (0 kept), dip 60 (15) | 40–50, 70 |

  - `asymdec` gives the closest Fig-9 shape of batch 2: Stage 0 is active from step 20, and Stage 1 stays at ~1 kept/row for steps 20–50 before it comes back at 70.
  - `α₀=0.3` with `MlpPredictor` does not keep Stage 0 alive at steps 0–10 (`kept/row 1.1–1.2`). `v3` (`DeltaMlp`, `α₀=0.3`) did. The anneal arm still collapses both stages first, and its Stage-1 collapse is short.
  - At step 140, every arm is near its targets (`L1/L0 0.22–0.30`, `L2/L1 0.40–0.55`).
- Boundary eagerness is not measured at 150 steps. The 3230-step `cprobe.txt` of each `-d` leaf measures it.

### Batch-2 screens on Kaggle T4 × 2 (batch `20261217-043907`, kernel version 5)
The queue is `kaggle/kqueue-b2.txt`. The CLI push failed with a bare 404 from `SaveKernel`, so `kpush.sh` pushed the same body through the REST fallback (`kaggle/push_rest.py`). Each arm runs `screen.sh <cfg> <cfg> 2630 600 -- --ssd-path recalc --ssd-chunk-len 32 --profile 500 --chunk-log 10`. The two arms of a lane are joined with `;`.
- gpu lane A: `s2-n42-a003-mlp`, then `s2-n42-a003-mlp-asymdec`.
- gpu lane B: `s2-n42-a03to003-mlp`, then `s2-n42-a003-mlp-s0enc2`.
- After `kaggle/kpull.sh`: run `summ.py` and `./cprobe.sh <cfg>-d >> runs/<cfg>-d/cprobe.txt` on flex for the 4 `-d` leaves. Then report valid@2630, valid@3230, the change from `v3` (0.8979), the T4 peak, ms/step, the Fig-9 windows, `word␣│` against lookahead cuts, and the Fig-11 trends.

### Batch-2 results (pulled 2026-12-17, `kaggle/out/20261217-071206` = batch `20261217-043907`, binary `v0.94.0-c083c350`; probes `runs/<cfg>-d/cprobe.txt`, flex)
Both lanes `done` (04:43 → 06:52 / 06:54 UTC on T4 × 2).

| cfg | params | valid@2630 | **valid@3230** | Δ vs `v3` (0.8979) | max peak (T4) | ms/step (T4, trunk) |
|---|---:|---:|---:|---:|---:|---:|
| `s2-n42-a003` (batch 1, `DeltaMlp`) | 996,683 | 1.1534 | 1.0165 | +0.119 | 2237 | 1126 |
| `s2-n42-a003-mlp` | 980,299 | 1.0967 | **0.9566** | +0.059 | 2285 | 1140 |
| `s2-n42-a003-mlp-asymdec` | 980,831 | 1.0777 | **0.9371** | +0.039 | 2430 | 1156 |
| `s2-n42-a003-mlp-s0enc2` | 980,831 | 1.0926 | **0.9467** | +0.049 | 2237 | 1184 |
| `s2-n42-a03to003-mlp` | 980,299 | 1.1197 | **0.9732** | +0.075 | 2285 | 1169 |

- **Loss.** `MlpPredictor` alone takes `N=4/2`, `α₀=0.03` from 1.0165 to 0.9566 (−0.060, with 16k fewer params). A 2-layer Stage-0 decoder (`asymdec`) gains a further −0.020, and a 2-layer Stage-0 encoder (`s0enc2`) gains −0.010. The `α₀` anneal costs +0.017. All arms are still behind `v3` at 3230 (one seed each).
- **VRAM.** The highest peak is 2430 MB (~2570 MB with the context). All arms are far below 3600 MiB.
- **Early collapse and recovery (Fig 9), T4 trunks, `kept/row` from `chunks@` (Stage 0 / Stage 1):**

  | cfg | Stage 0 low | Stage 0 back | Stage 1 low, Stage 0 up | Stage 1 back |
  |---|---|---:|---|---:|
  | `mlp` | 0–30 (≤3.8) | 40 | 40–50 (≤1.8) | 60 |
  | `asymdec` | 0–10 (2.0) | 20 | 20–30 (≤1) | 40 |
  | `s0enc2` | 10 (3.0), partial at 20–30 (83) | 40 | **20–50** (≤8.4) | 60 |
  | `a03to003` | 0–10 | 20 (overshoot 418) | 30–50 (≤2.5), after a short return at 20 | 60 |

  From ~step 600 on, all arms hold their targets (`L1/L0 0.23–0.28`, `L2/L1 0.42–0.54`). The anneal arm logs `α₀ = 0.2629` at step 590, `0.0721` at 1190 and `0.0300` from 1500 on (the cosine values).
- **Boundaries: no lookahead with `MlpPredictor`, but the cut falls before the space, not after it.** Classes of the cuts in the 14 probe texts (`bclass.py <cprobe.txt>`, `--s1` for the Stage-1 cuts only). Eager = `word␣│` (the cut follows a space), pre-space = `word│␣` (the cut follows the last letter), lookahead = `␣w│ord` (the cut follows the first letter of a word).

  | run | Stage-1 eager | Stage-1 pre-space | Stage-1 lookahead | Stage-1 mid-word | Stage-0 lookahead |
  |---|---:|---:|---:|---:|---:|
  | `v3` (`N=2/2`, `DeltaMlp`, `α₀=0.3`) | **67.9%** | 18.2% | 0.1% | 10.5% | 3.0% |
  | `s2-n42-a003` (`DeltaMlp`) | 1.6% | 16.6% | **47.3%** | 33.8% | 32.9% |
  | `mlp` | 0.0% | 69.6% | 12.0% | 11.1% | 9.5% |
  | `asymdec` | 0.0% | 60.5% | 0.6% | 31.4% | 5.5% |
  | `s0enc2` | 0.0% | **80.5%** | **0.0%** | 10.4% | 3.3% |
  | `a03to003` | 0.7% | 70.7% | 0.0% | 21.4% | 8.1% |
  | m15 (17.8M, `MlpPredictor`) | 0.0% | 42.2% | 25.5% | 25.0% | 37.7% |

  - `DeltaMlp` (the `x̂ₜ − x̂ₜ₋₁` term) causes the lookahead drift at `N=4/2`: Stage-1 lookahead falls from 47.3% to 0–12% with `MlpPredictor`.
  - With `MlpPredictor`, the cuts fall on word ends, and the space opens the next chunk (`␣word`, as in GPT-2 tokens): `a time┆,┆ there w│as`, `a shiny┆ blue┆ ball`, `the little blue bird sang│ a sweet so┆ng`. There are no `word␣│` cuts at all (0–0.7%). A pre-space cut does not wait for the space, so it is not a lookahead cut. It is one char away from the Cartesia `word␣` form.
  - `s0enc2` gives the cleanest word cuts (80.5% pre-space, 0% lookahead, 10.4% mid-word). `asymdec` has the most mid-word cuts (31.4%).
  - The 17.8M m15, also with `MlpPredictor`, has 25.5% Stage-1 lookahead. So `MlpPredictor` alone does not remove the lookahead at a larger size (m15 also has other changes: `lrm`, widths, 4-layer stages).
  - Many chunks hold several words (`a little girl nam┆ed│`, `the little blue bird sang│`). This is the `N=4/2` slack at work.
- **In-context merging (Fig 11): none clear.** Most per-mention splits are flat or alternate. Two weak hints, one seed each:
  - `asymdec`: Mipralune `s0_splits = 1 1 0 0 0 0` (the name is one Stage-0 chunk from mention 3 on). Order numbers `s1_chunks = 13 → 10 10 11 11 10 10 10` (fewer Stage-1 chunks after line 1).
  - `s0enc2`: the blue-bird refrain `s1_chunks = 3 → 2` from refrain 2 on (but `s0_chunks` is only 3–5 per 59-char refrain, so this text is coarse from the start).
  - The others: `mlp` Borvexila `s0 = 1 2 1 2 1 2`, Bartholomew `2 2 1 3 1 4`, order numbers `s1 = 6 7 5 5 6 5 5 6`, refrain `s1 = 2 → 3–4`. `a03to003` keeps 0 splits on almost all names (whole-name chunks from the first mention), so there is nothing to merge. Validation names (Hurricane, Elizabeth, Whiskers, Isabella, Bullseye) are flat in all arms.
- **Reading.**
  - The batch-2 goal (eager `word␣│` at `N=4/2`, `α₀=0.03`) is half met. The lookahead drift is gone with `MlpPredictor` (with a 2-layer Stage-0 encoder or the anneal, Stage-1 lookahead is 0%), but the cuts are `word│␣`, not `word␣│`.
  - Fig 9 holds in all arms. `s0enc2` has the longest Stage-1-only collapse (steps 20–50).
  - The best loss is `asymdec` (0.9371), and the cleanest word cuts are `s0enc2`.
  - Next candidates: `asymdec` + `s0enc2` together (`enc=2/1 dec=2/1`, paid from Main), and a look at why the unary router prefers `word│␣` to `word␣│` in `End` mode.

## Mini-Cartesia `m15` diagnostic (~15M, Colab): step 1 smoke, planned (Claude Opus 5.5)

**Purpose.** A 2-stage H-Net at ~15M params (budget `< 20M` params, `< 14 GiB` process VRAM), shaped like Cartesia Part 1: 4-layer outer stages and a wide Main with a SwiGLU MLP. It checks whether the Fig-9 and Fig-11 behaviors appear when capacity is not the limit. It uses the same cased TinyStories buckets (`1024..4160`, `bchars=7450`), so its `valid` bits compare directly with the `< 1M` runs. It is a diagnostic, not a `< 1M` candidate.

**Harness changes (commit `0b596869`).** `colab/qpush.py --keep` leaves the session up at the end and prints a reminder (a warm session skips the binary upload and the corpus build). `params.sh` waits `PARAMS_TIMEOUT` seconds (default 15, was 2). Also new: `smoke.sh <cfg> <steps> [-- <args>]`, a generic GPU smoke. `SMOKE_MOVE_WEIGHTS=<dir>` moves `model.bpk` and `optim.bpk` out of the run directory after the run (the binary always saves them at the end, ~150 MB at 15M), so the Colab output archive stays small.

**Config `cfg/m15-s2-n42-a003-mlp`** (`args.txt`):

`S=2 d=160/256 enc=4/3 dec=4/3 eV=0/0 dV=0/0 r=64/64 p=32/32 e=2/2 srot=Quaternion4D srf=0.0625/0.0625 smlp=0/0 md=512 mL=4 mV=0 mr=64 mp=32 me=2 mrot=Quaternion4D mrf=0.0625 mmlp=1024 mmgr=4 mgr_depth=1 rmode=End rkind=MlpPredictor N=4/2 alphas=0.03/0.01 gd=1 wproj=1 ismooth=1 fstart=1 init=burn lr=1.5e-3 warm=256 lrm=1.5/1.2/1.0 start=4 stages=4630:4e-4,8000-12000:2e-4 wd=0.1 muon=1 buckets=1024,1536,2048,3072,4160 bchars=7450`

- Estimate (arithmetic, not measured): Main ~13M (4 × (Mamba-3 ~1.7M + SwiGLU ~1.6M)), Stage 1 ~2.6M, Stage 0 ~1.4M, total ~17.5M. Colab measures the true count (`params.sh`, not run on this host).
- Review fixes (before the smoke): `lrm=1.5/1.2/1.0`, not `auto`. `auto` gives `λ = [5.06, 2.0, 1.0]`, so Stage 0 would train at ~7.6e-3. With 1.5, Stage 0 trains at 2.25e-3. `start=4`, as in the `< 1M` family (the `gen.py` default is 2).

**Step-1 queue `colab/m15-smoke-queue.txt`** (one line): `PARAMS_TIMEOUT=30 ./params.sh m15-s2-n42-a003-mlp`, then `SMOKE_MOVE_WEIGHTS=/content/smoke-weights ./smoke.sh m15-s2-n42-a003-mlp 100 -- --max-vram 13800 --vram-cleanup-every 1 --grad-checkpointing --ssd-path recalc --ssd-chunk-len 32 --profile 50 --chunk-log 10`. No source runs, no extra corpus caches (`qsrc.py`).

**Launch (after review):** `colab new -s m15 --gpu L4`, then `nohup colab/qpush.py --drive --keep m15 colab/m15-smoke-queue.txt >> colab/m15-smoke.log 2>&1 &`. Checks: the Drive mount and the caches `MyDrive/hnet-1m-b/bin/<tag>/` and `MyDrive/hnet-1m-b/corpus/*.txt`; params `< 20,000,000` (else `mmlp=768` or `mL=3` on the same warm session); process peak (`prof` peak + ~140 MiB) `< 14,000 MiB`; ms/step; `chunks@0..100`. Then `colab stop -s m15`.

### m15 step-1 smoke results (Colab L4, batch `20261217-052733`, binary `v0.94.0-c083c350`, run `runs/m15-s2-n42-a003-mlp-smoke`)
Host: NVIDIA L4 (23,034 MiB), 12 vCPUs, 54 GiB RAM. The whole step (session start to `colab stop`) cost 0.53 CU.

| check | result | limit |
|---|---:|---:|
| params | **17,811,543** | < 20,000,000 |
| max `prof` peak | 3834 MB (~3974 MB with the CUDA context) | < 14,000 MiB |
| ms/step (`prof n=100`, steps 51–100) | 1162 | |
| train bits @100 / valid@100 | 3.62 / 3.5949 | |

- **Params: pass**, with ~2.2M of margin. No `mmlp` or `mL` trim is necessary.
- **VRAM: pass**, ~10 GB below the limit. Grad checkpointing and `bchars=7450` keep the activations small, so a T4 (15 GiB) also has room.
- **Time.** At 1162 ms/step, a 2630 + 600 screen is ~63 min of training on an L4, plus the setup (~8 min with no Drive cache: the binary upload and the parquet download).
- **Early collapse and recovery (Fig 9): present.** Stage 0 holds ~1 kept/row at steps 0–20 and comes back at step 30 (`L1/L0 = 0.201`). It is near its target from step 40 (0.29, overshoot 0.357 at 50). Stage 1 stays at 0–8 kept/row at steps 30–50 while Stage 0 is up, comes back at step 60 (0.394), dips at 70 (0.186), and is near its target at 80–90 (0.546, 0.378). This is the Fig-9 shape: only Stage 1 is down while Stage 0 is active, for ~20–30 steps.
- **Drive cache: fail.** `colab drivemount` returned 0, and the session log shows `drive_auth_needed` → `drive_auth_success` (05:27:49). But `run_queue_fg.py` saw no `/content/drive/MyDrive` in the probe (05:28) or at the end. So the binary came from the uploaded parts, the parquet came from the network, and nothing went to Drive (`MyDrive/hnet-1m-b/bin/<tag>/` and `corpus/*.txt` are not made). A later check on the warm session (`colab exec` of a script that lists `/content/drive`) printed nothing in 4+ min. I stopped it and the session. The cause is not known. Step 2 must assume no Drive cache (~8 min of setup) until a cheap CPU session isolates the `drivemount` problem.
- **Drive mount, root cause (CPU session `drv-dbg`, 2026-12-17 ~05:53 UTC, stopped after the check).** `colab drivemount` runs `google.colab.drive.mount('/content/drive')` in the kernel. The CLI prints an OAuth consent URL and waits for Enter. With no terminal (`nohup`, a script), it reads EOF and continues at once ("Credentials propagated"), but nobody granted access. DriveFS then asks the VM metadata server for the account (`172.28.0.1:8009/computeMetadata/v1/instance/guest-attributes/auth/user-id`), gets HTTP 404, and stops (`CANNOT_START_CORE`). `drive.mount` raises `ValueError: mount failed`, but the CLI exits 0. So `qpush.py` printed `drive: mounted` (it checks only the exit code), and `/content/drive` never existed. Fix: run `colab drivemount -s <session>` in an interactive terminal, grant access in the browser, press Enter, then start `qpush.py` without `--drive`. Tested on CPU session `drv-test` (~06:01 UTC): `/content/drive` is a `fuse.drive` mount and `MyDrive` lists its folders. It is not known if the grant holds for a later session. The mount gives the VM the whole Drive (no folder scope). (Later replaced by the scoped `colab/gdrive.py` API flow described in `ORIENTATION.md` §4.) `qpush.py --drive` still checks only the exit code of the CLI.
- **The grant holds for one VM only** (checked: a new session asked again). The Colab rate: 2.73 CU/h for an L4, ~0.08 CU/h for a CPU session, billed for all the time that a VM is assigned, busy or idle.
- **`runtime.unassign()` from `colab exec` works** (CPU session `unassign-test`, 06:49 UTC). The call returns at once, the `colab exec` ends with rc 0, and the session is gone within 20 s (`colab usage`: 1 assignment left). This is the base of the Colab Drive path (ORIENTATION §4): the VM copies its outputs to Drive and releases itself, and `colab/qpull.py` pulls them later on a CPU session with Drive.
- `colab exec` streams only the prints of `run_queue_fg.py`, not the output of the queue steps. So the `params.sh` line did not reach `colab/m15-smoke.log`, and `params/` is not in the output archive. The count above is from the smoke `stdout.log` (the same model init).

### m15 step-2 screen (Colab L4, batch `20261217-055124`, session `m15-s2`, no Drive; probe on the VM: `runs/m15-s2-n42-a003-mlp-d/cprobe.txt`)
Queue `colab/m15-screen-queue.txt`: `screen.sh … 2630 600` with `--max-vram 13800`, then `cprobe.sh` (full validation split, built from the parquet on the VM). The queue took 61.9 min. `qpush.py` downloaded the 258 MB archive and stopped the session. The session cost ~3.0 CU.

| cfg | params | valid@2630 | **valid@3230** | Δ vs `v3` (0.8979) | max peak (+~140 MiB) | ms/step (L4) |
|---|---:|---:|---:|---:|---:|---:|
| `m15-s2-n42-a003-mlp` | 17,811,543 | 0.8929 | **0.7886** | −0.109 | 3834 MB (~3974) | 1130 |

- **Loss.** At 3230 steps, m15 is 0.109 below `v3` and ~0.07 below the `< 1M` leaders at the same horizon (flat `h16-V7u` 0.8602, `s1-r128-q0625-mgr1` 0.8605). It is a diagnostic at 18× the params, not a `< 1M` result.
- **VRAM and speed.** The peak (~3.97 GB with the context) is the same as in the smoke. The trunk runs at 1130 ms/step from step 500 on.
- **Early collapse and recovery (Fig 9): present.** Stage 0 holds 1 kept/row at steps 0–20 and comes back at step 30 (0.201). Stage 1 is low at steps 30–50 (`L2/L1` 0.000–0.068, ≤21 kept/row) while Stage 0 is up, and it comes back at step 60 (0.406).
- **Stage 1 does not reach its target.** Stage 1 overshoots to ~0.8 at steps 90–150, and then it stays at `L2/L1 ≈ 0.69` for the whole run (target 0.5). Stage 0 stays at its target (`L1/L0 0.26–0.28`, ~4.0 ch/chk in the probe). So the total compression is ~5.8×, not 8×. Most Stage-0 cuts are also Stage-1 cuts (`│`) in the probe. `α₁ = 0.01` is too weak to hold Stage 1 at this size.
- **Boundaries: lookahead, not eager.** The Stage-0 cut falls after the first letter of the next word: `Once upon┆ a t┆im┆e`, `there w│as┆ a little g│irl nam│ed│`, `blue bird│ s┆ang│ a s┆w│eet s┆ong│`, `M│ipralune`, `V│elnorith`, `K│rix│el`. This is the batch-1 drift at `N=4/2` (`l│ittle`, `g│irl`), with `MlpPredictor` and at 18× the params. So capacity alone does not give eager `word␣│` cuts at `N=4/2`, `α₀ = 0.03`.
- **No in-context merging (Fig 11).** All splits are flat over the mentions:
  - Synthetic names: Borvexila `s0 = s1 = 2` ×6 (`Borv│ex│ila`), Mipralune `1` ×6, Velnorith `1` ×5, Krixel `2` ×5, Bartholomew `s0 = 1 1 1 2 1 1`, `s1 = 1` ×6. Lily is one chunk.
  - Validation names: Hurricane and Elizabeth `0` on every mention (the name is inside one chunk from the first mention), Whiskers `2` ×11, Isabella `s0 = 1`, `s1 = 0` ×11, Bullseye `1` (one `2`).
  - Phrases: order numbers `s0_chunks = 13–14`, `s1_chunks = 7–8` on every line. Blue-bird refrain `s0 = 12` (one 11), `s1 = 6` on every refrain. The first refrain already holds `little blue bird` in one Stage-0 chunk, so this is not learned in context.
- **Reading.** At 3230 steps, m15 gives the Fig-9 collapse and a much better loss, but not the two other targets: the cuts are lookahead, and there is no in-context merging. At `N=4/2`, `α₀ = 0.03`, the boundary drift does not come from a lack of capacity. The batch-2 arms (`DeltaMlp` → `MlpPredictor`, a 2-layer Stage-0 decoder or encoder, the `α₀` anneal) test the other causes at `< 1M`.

## Session 2, batch 3 (2026-12-17): Option B, `asymdec` to 14.4k and 4 new `MlpPredictor` arms (Claude Opus 5.5)

**Goal of batch 3.** Two lanes on Kaggle T4 × 2. Lane A runs the batch-2 loss leader `s2-n42-a003-mlp-asymdec` to the full horizon (`5630 / 9600 / 14400`). It checks the long loss against `v3` and the Fig-11 merging that the 3230-step leaves did not show. Lane B screens 4 new `< 1M` arms at 3230 steps. The binary is the same (`v0.94.0-c083c350`), with no code changes.

### Arms (`gen.py`, from the batch-2 configs; all `rkind=MlpPredictor`, `alphas=0.03/0.01`, `lrm=1.2/1.1/1.0`)
The counts come from `params.sh` (flex). Measured layer costs (from temporary trial configs): a Main real layer is 124,716 params, a Stage-0 layer (`d=128 r=96`) 125,248, a Stage-1 layer (`d=128 r=64`) 116,480, and `smlp=128` on Stage 0 (enc + dec) 98,816.

| cfg | base | change | params |
|---|---|---|---:|
| `s2-n42-a003-mlp-enc2dec2` | `asymdec` | `enc=2/1` (so `enc=2/1 dec=2/1`), Main `me=2 → 1` | 993,247 |
| `s2-n32-a003-mlp-asymdec` | `asymdec` | `N=4/2 → 3/2` (6×, not 8×) | 980,831 |
| `s2-n42-a003-mlp-s1enc2` | `mlp` | `enc=1/2`, Main `mL=3 mV=5 → mL=2 mV=6` | 972,063 |
| `s2-n42-a003-mlp-s0mlp` | `mlp` | `smlp=160/0` (a SwiGLU on Stage 0), Main `mL=2 mV=6` | 978,975 |

- `enc2dec2`: `asymdec` + `enc=2/1` is 1,106,079. With Main kept at `mL=2 mV=6`, a cut of ~110k must come from one Main layer's width. `mr` alone cannot do it: `mr=48 → 16` shrinks only the B/C projections (~16k over 2 layers), and `Quaternion4D` refuses `mr=16` (`0.084·16` rotates nothing) and `mr=32` with `mrf=0.084` (2 is not a multiple of 4). `me=1` (Main inner width 256 → 128, 8 heads of 16) gives 993,247. The stage `d`, `r` and `p` stay the same. This arm is therefore 2 changes from `asymdec`: the extra Stage-0 encoder layer and a narrower Main.
- `n32`: the model JSON differs from `asymdec` only in `ratio_targets` (`[3.0, 2.0]`), and the training JSON is identical. The family uses the explicit `lrm=1.2/1.1/1.0`, not `auto`, so the `lr_multipliers` stay `[1.2, 1.1, 1.0]` (sane, the same as all batch-2 arms). With `auto`, they would be `[2.45, 1.41, 1.0]` here and `[2.83, 1.41, 1.0]` at `N=4/2`, which is a second change.
- `s1enc2`: in range at `mL=2 mV=6`, so no further trim.
- `s0mlp`: `smlp=128/0` gives 954,399 (below 970k). `smlp=160/0` fills the budget to 978,975.

### Batch-3 VRAM smoke (local RTX 2060, 150 steps per arm, `run_b2_smoke.sh <4 arms>`, log `smoke_b3.log`)
All 4 arms finished (rc 0), with no `VRAM LIMIT`.

| cfg | max `prof` peak | + ~140 MiB context | ms/step (`prof n=150`) |
|---|---:|---:|---:|
| `s2-n42-a003-mlp-enc2dec2` | 2100 MB | ~2240 MB | 1118 |
| `s2-n32-a003-mlp-asymdec` | 2478 MB | ~2618 MB | 1092 |
| `s2-n42-a003-mlp-s1enc2` | 2333 MB | ~2473 MB | 1062 |
| `s2-n42-a003-mlp-s0mlp` | 2381 MB | ~2521 MB | 1063 |

- **VRAM: pass.** The highest process peak is ~2618 MB, ~980 MB below 3600 MiB.
- **Early collapse and recovery (Fig 9), `kept/row` (Stage 0 / Stage 1) from `chunks@`:**

  | cfg | Stage 0 low | Stage 0 back | Stage 1 low, Stage 0 up | Stage 1 back |
  |---|---|---:|---|---:|
  | `asymdec` (batch 2, smoke) | 0–10 | 20 | 20–50 | 70 |
  | `enc2dec2` | 0 and 20 (1.0), a short return at 10 (48.5) | 30 | **none** (54 kept/row at 30) | 30 |
  | `n32` | 0–10 (2.0) | 20 (0.448, target 0.333) | **20–50** (≤9.5) | 60 |
  | `s1enc2` | 0–10 | 20 (113, partial), 30 | 20–40 (0–10.3) | 50 |
  | `s0mlp` | 0–10 | 20 (63, partial), 30–40 | 20–30 (≤1.1) | 40–50 |

  - `n32` repeats the `asymdec` Fig-9 shape (Stage 1 at ~1 kept/row for steps 20–50 while Stage 0 is up).
  - `enc2dec2` collapses both stages together and brings both back at step 30. In this smoke there is no Stage-1-only window. The T4 trunk logs every 10 steps, so it will show if this holds.
  - At steps 130–140, all arms are near their targets.

### Batch-3 Kaggle queue (`kaggle/kqueue-b3.txt`; batch `20261217-094403`, kernel version 6, pushed 09:44 UTC after review)
The CLI push failed again with a 404 from `SaveKernel`, so `kpush.sh` pushed through the REST fallback. The kernel was `RUNNING` at 09:49 and still at 09:52 UTC (so no step failed at its start). Expected end: ~14:40 UTC (Lane A).
`python3 qsrc.py kaggle/kqueue.txt` lists one source run: `s2-n42-a003-mlp-asymdec` (the 2630-step trunk, its LR chain holds the `4630 / 8000–12000` protocol). No new run name is in `runs/`. The lanes take the next free line, so line 1 holds one GPU and lines 2–5 run in order on the other.
- Line 1 (~4.7 h at the T4 `asymdec` 1156 ms/step: 14,370 steps): `extend.sh` `asymdec → -5630` (`2000 1000`) `&& -5630 → -9600` (`3370 1600`) `&& -9600 → -14400` (`4000 2400`), with `--profile 500 --chunk-log 50`. This is the `s2-heavy-s0-v3` step ladder.
- Lines 2–5 (4 × ~65 min ≈ 4.3 h): `screen.sh <cfg> <cfg> 2630 600 -- --ssd-path recalc --ssd-chunk-len 32 --profile 500 --chunk-log 10` for `enc2dec2`, `n32`, `s1enc2`, `s0mlp`.
- After `kaggle/kpull.sh`: `summ.py`, `./cprobe.sh <run> >> runs/<run>/cprobe.txt` and `bclass.py` (plus `--s1`) on the 7 `-d` leaves (`asymdec-{5630,9600,14400}-d` and the 4 Lane-B leaves). Compare the `asymdec` ladder with `v3` (`3230 / 5630 / 9600 / 14400`), and the Lane-B leaves with `asymdec` (0.9371 at 3230).

### Batch-3 results (pulled 2026-12-18, `kaggle/out/20261218-012611` = batch `20261217-094403`, binary `v0.94.0-c083c350`; probes `runs/<run>/cprobe.txt`, flex)
All 5 lines `done`, with no `VRAM LIMIT`. GPU 1 (Lane B) ran 09:49 → 14:14 UTC (64–67 min per screen). GPU 0 (Lane A) ran 09:49 → 14:32 UTC. The pull took ~10 min for ~160 MB (14 run directories with `model.bpk` and `optim.bpk`): Kaggle's `kernels output` gave ~300 KiB/s, so the limit is on Kaggle's side, not this host's link.

**Lane A: `s2-n42-a003-mlp-asymdec` ladder** (980,831 params, T4 peak 2430 MB, 1155–1179 ms/step):

| run | 3230 | 5630 | 9600 | 14400 |
|---|---:|---:|---:|---:|
| `asymdec` (`N=4/2`, `MlpPredictor`) | 0.9371 | 0.8640 | 0.7987 | **0.7664** |
| `v3` (`N=2/2`, `DeltaMlp`, `α₀=0.3`) | 0.8979 | 0.8267 | 0.7620 | 0.7320 |
| Δ `asymdec − v3` | +0.039 | +0.037 | +0.037 | +0.034 |
| `s2-d128-n252` (`N=2.5/2`, `DeltaMlp`) | 0.9588 | 0.8695 | 0.7999 | 0.7644 |
| flat `h16-V7u` (2-seed mean) | 0.8602 | 0.8022 | 0.7459 | 0.7197 |

- The gap to `v3` stays at +0.034–0.039 over the whole ladder (it closes by only 0.005). At 8× compression, `asymdec` matches `s2-d128-n252` (5×) at 14.4k (+0.002). It is +0.047 behind flat.
- Stage ratios hold their targets to the end (`L1/L0 0.24–0.26`, `L2/L1 0.51–0.53` in the last `chunks@` lines of each rung).

**Lane B: 3230-step screens**

| cfg | params | valid@2630 | **valid@3230** | Δ vs base | max peak (T4) | ms/step (T4, trunk) |
|---|---:|---:|---:|---:|---:|---:|
| `asymdec` (batch 2) | 980,831 | 1.0777 | 0.9371 | | 2430 | 1156 |
| `mlp` (batch 2) | 980,299 | 1.0967 | 0.9566 | | 2285 | 1140 |
| `enc2dec2` (Main `me=1`) | 993,247 | 1.0368 | **0.9076** | −0.030 vs `asymdec` | 2197 | 1213 |
| `n32` (`N=3/2`) | 980,831 | 1.0539 | **0.9027** | −0.034 vs `asymdec` | 2478 | 1183 |
| `s1enc2` | 972,063 | 1.1658 | 1.0081 | +0.052 vs `mlp` | 2333 | 1143 |
| `s0mlp` (`smlp=160/0`) | 978,975 | 1.1189 | 0.9842 | +0.028 vs `mlp` | 2381 | 1192 |

- **Loss.** `n32` is the best batch-3 screen (0.9027), and it is the first `MlpPredictor` arm within 0.005 of `v3` at 3230 (0.8979). But it buys this with less compression (6×, not 8×). `enc2dec2` (0.9076) shows that the second Stage-0 layer is worth more than half of the Main width: `me=2 → 1` freed 112,832 params, and the arm still beats `asymdec` by 0.030. `s1enc2` and `s0mlp` are behind `mlp`: a second Stage-1 encoder layer or a Stage-0 SwiGLU is worth less than the third Main layer that pays for it. In batch 2, a Stage-0 layer paid for the same way gained (`asymdec` −0.020, `s0enc2` −0.010).
- **VRAM.** The highest T4 peak is 2478 MB (~2618 MB with the context).
- **Early collapse and recovery (Fig 9), T4 trunks, `kept/row` (Stage 0 / Stage 1):**

  | cfg | Stage 0 low | Stage 0 back | Stage 1 low, Stage 0 up | Stage 1 back |
  |---|---|---:|---|---:|
  | `asymdec` (batch 2) | 0–10 | 20 | 20–30 (≤1) | 40 |
  | `enc2dec2` | 0–30 (≤4.5, a short return at 10) | 40 | **none** (74 kept/row at 40) | 40 |
  | `n32` | 0–10 (2.0) | 20 | 20–40 (≤1) | 50 |
  | `s1enc2` | 0–10 | 20 | 20–40 (≤0.5), dip at 60 (26.5) | 50, 70 |
  | `s0mlp` | 0–10, partial at 20 (52) | 30 | **30–60** (≤5.1) | 70 |

  `enc2dec2` again has no Stage-1-only window, as in the smoke: the two stages collapse and come back together. `s0mlp` has the longest Stage-1-only collapse of the `< 1M` arms so far (4 log points). All arms hold their targets from ~step 600 on (`n32`: `L1/L0 0.31–0.33`, target 0.333).
- **Boundaries (`bclass.py`, 13 probe texts; S1 = `--s1`, the Stage-1 cuts only).** `v3` is reprobed here with the current `bclass.py`. Its `-d` and `-14400-d` probe files are from the older 6-text probe, so they do not match the 67.9% of the batch-2 table.

  | run | S1 eager | S1 pre-space | S1 lookahead | S1 mid-word | S0 eager | S0 lookahead |
  |---|---:|---:|---:|---:|---:|---:|
  | `v3-d` / `v3-14400-d` (6 texts) | 64.6% / 60.9% | 19.0% / 18.4% | 0.0% / 0.0% | 13.0% / 17.2% | 33.3% / 32.6% | 2.3% / 3.5% |
  | `asymdec-d` (3230) | 0.0% | 60.5% | 0.6% | 31.4% | 6.4% | 5.5% |
  | `asymdec-5630-d` | 0.0% | 67.9% | 0.0% | 21.3% | 2.7% | 4.2% |
  | `asymdec-9600-d` | 0.0% | 70.7% | 0.0% | 17.4% | 2.5% | 2.1% |
  | `asymdec-14400-d` | 0.0% | 71.0% | 0.0% | 16.7% | 3.4% | 2.2% |
  | `enc2dec2-d` | 0.0% | 54.1% | 0.3% | 37.2% | 3.6% | 9.2% |
  | `n32-d` | 16.0% | 59.8% | 1.0% | 16.6% | 16.2% | 9.4% |
  | **`s1enc2-d`** | **69.5%** | 20.4% | 1.1% | **3.4%** | **58.2%** | 3.3% |
  | `s0mlp-d` | 3.3% | 41.4% | **21.0%** | 30.6% | 5.8% | 20.4% |

  - **`s1enc2` gives eager `word␣│` cuts at `N=4/2`, `α₀=0.03`.** This is the batch-2 goal. Stage-1 eager is 69.5%, above `v3` (61–65% at `N=2/2`), with 1.1% lookahead and only 3.4% mid-word. Stage 0 is also eager (58.2%). Examples: `was a │little ┆girl │named`, `Bor┆vexila │loved ┆to │play ┆in the ┆sunny`, `The │or│der┆ │num┆ber┆ │that │is ready ┆for │collec┆t┆ion`, `little ┆blue │bird │sang ┆a │sweet ┆song`. So the second real layer in `Encoder₁` (the input of `Router₁`) moves the Stage-1 cut from the word end to after the space. A deeper Stage-0 decoder or encoder (`asymdec`, `enc2dec2`, `s0enc2`) does not.
  - Longer training does not move `asymdec` to eager. From 3230 to 14400 its Stage-1 cuts become cleaner pre-space cuts (60.5% → 71.0%, mid-word 31.4% → 16.7%, lookahead 0%), but the eager share stays 0%.
  - `s0mlp` brings back the lookahead (21% at both stages: `little b┆lue b┆ird`, `t│he`). A Stage-0 SwiGLU acts like the `DeltaMlp` term.
  - `n32` is between the two: 16% eager, mostly pre-space.
- **In-context merging (Fig 11): none clear, on any run.** Most per-mention splits are flat or alternate:
  - `asymdec` ladder: the splits become flat as training goes on (14400: Borvexila `s0 = 1` ×6, Mipralune `0` ×6, Velnorith `1` ×5, Bartholomew `2 3 2 2 2 2`, all `s1 = 0`). Stage 1 gets coarser with training (order numbers `s1_chunks` per line: 10–13 at 3230, 12–13 at 5630, 8 at 9600, 6 at 14400), but it does not change within a text. Validation names (Hurricane `0 1 0 1 0 1 1`, Isabella 2–4) do not merge.
  - `s1enc2`, weak hints only (one seed): the blue-bird refrain `s1_chunks = 7 6 6 5` and `s0 = 14 14 14 13`, Bartholomew `s0 = 4 2 3 2 2 2`, order numbers `s1 = 11 → 10`, Isabella `s1 = 1 → 0` from mention 2 on. Against that: Mipralune alternates `4 3 4 3 4 3`, and Bullseye `s1` goes up `0 → 1`.
  - The other arms have trends in the wrong direction (`s0mlp` Borvexila `s1 = 0 1 0 2 2 2`, order numbers `s1 = 6 → 10–12`; `enc2dec2` refrain `s1 = 2 → 3`) or flat splits (`n32`: most names are one chunk from the first mention).
- **Reading.**
  - Goal (1): no batch-3 arm closes the gap to `v3` at 8×. The best `N=4/2` screen is `enc2dec2` (0.9076, +0.010 vs `v3`), and `n32` at 6× is 0.9027. Main width (`me`) is a cheap place to take params from.
  - Goal (2): `s1enc2` is the first `N=4/2` arm with Cartesia-style eager `word␣│` cuts at both stages, and it keeps the Fig-9 shape. Its loss (+0.052 vs `mlp`) is the open problem.
  - Next candidates: `s1enc2` funded from Main width (`me=1`) instead of a Main layer, so it keeps `mL=3` (or adds `dec=2/1`), possibly at `N=3/2`. Then a ladder of the best one to check whether the eager cuts and the Fig-11 hints hold to 14.4k.

## Session 2, batch 4 (2026-12-18): Option A, combine the batch-3 winners (Claude Opus 5.5)

**Goal of batch 4.** Four 3230-step screens (2 per GPU, ~2.2 h) combine the batch-3 winners before the next 14.4k ladder: the 2-layer `Encoder₁` of `s1enc2` (eager `word␣│` cuts), the 2-layer `Decoder₀` of `asymdec`, `N=3/2` (`n32`), and Main width as the budget source (`me=1`, from `enc2dec2`). The binary is the same (`v0.94.0-c083c350`), with no code changes.

### Arms (`gen.py`; all `rkind=MlpPredictor`, `alphas=0.03/0.01`, `lrm=1.2/1.1/1.0`, Main `me=1`)

| cfg | base | change | Main | params |
|---|---|---|---|---:|
| `s2-n42-a003-mlp-s1enc2-dec2` | `asymdec` | `enc=1/2`, `me=1` (so `enc=1/2 dec=2/1`) | `mL=2 mV=6` | 984,479 |
| `s2-n32-a003-mlp-s1enc2-dec2` | the arm above | `N=3/2` | `mL=2 mV=6` | 984,479 |
| `s2-n42-a003-mlp-s1enc2-me1` | `s1enc2` | `me=1`, `mL=2 mV=6 → mL=4 mV=4` | `mL=4 mV=4` | 995,959 |
| `s2-n32-a003-mlp-enc2dec2` | `enc2dec2` | `N=3/2` | `mL=2 mV=6` | 993,247 |

- At `me=1`, a Main real layer costs ~68.3k params (124,716 at `me=2`). `mL=4 mV=4` fits (995,959), so `s1enc2-me1` uses it, not the `mL=3 mV=5` fallback.
- `s1enc2-me1` is not a pure depth ablation. Against `s1enc2` it has 4 real Main layers instead of 2, but 4 applied layers instead of 6 (no shared weights, `mV = mL`), and half the Main width. Against `mlp` (`mL=3 mV=5`, `me=2`) it has 1 more real layer, 1 fewer applied layer, and half the width.

### Batch-4 VRAM smoke (local RTX 2060, 150 steps per arm, `run_b2_smoke.sh <4 arms>`, log `smoke_b4.log`)
All 4 arms finished (rc 0), with no `VRAM LIMIT`.

| cfg | max `prof` peak | + ~140 MiB context | ms/step (`prof n=150`) |
|---|---:|---:|---:|
| `s2-n42-a003-mlp-s1enc2-dec2` | 2189 MB | ~2329 MB | 1116 |
| `s2-n32-a003-mlp-s1enc2-dec2` | 2285 MB | ~2425 MB | 1231 |
| `s2-n42-a003-mlp-s1enc2-me1` | 2044 MB | ~2184 MB | 992 |
| `s2-n32-a003-mlp-enc2dec2` | 2333 MB | ~2473 MB | 1104 |

- **VRAM: pass.** The highest process peak is ~2473 MB, ~1.1 GB below 3600 MiB.
- **Early collapse and recovery (Fig 9), `kept/row` (Stage 0 / Stage 1) from `chunks@`:**

  | cfg | Stage 0 low | Stage 0 back | Stage 1 low, Stage 0 up | Stage 1 back |
  |---|---|---:|---|---:|
  | `s1enc2-dec2` | 0, partial at 10–20 (93, 51) | 30 | 30–40 (≤8.6), after a short return at 20 (30.5) | 50 |
  | `n32-s1enc2-dec2` | 0 and 20 (≤3.1), partial at 10 (113) | 30 | 30–40 (≤22.4) | 50–60 |
  | `s1enc2-me1` | 0–10 | 20 | **20–40** (0 kept) | 50–60 (dip at 100: 37.5) |
  | `n32-enc2dec2` | 0–10 | 20 | **20–50** (≤1.7) | 60 |

  - All 4 arms have a Stage-1-only collapse window. `n32-enc2dec2` has the longest (4 log points), while `enc2dec2` at `N=4/2` had none (batch 3, smoke and T4).
  - At step 140, all arms are near their targets.

### Batch-4 Kaggle queue (`kaggle/kqueue-b4.txt`; batch `20261218-022330`, kernel version 7, pushed ~02:33 UTC after review)
This time the CLI push worked (no `SaveKernel` 404, no REST fallback). The push took ~10 min (48 MB payload). The kernel was `RUNNING` at 02:33 and still at 02:36 UTC (so no step failed at its start). Expected end: ~04:50 UTC.
4 lines, one `screen.sh <cfg> <cfg> 2630 600 -- --ssd-path recalc --ssd-chunk-len 32 --profile 500 --chunk-log 10` per arm, in the table order. `qsrc.py` lists no source runs, and no run name exists in `runs/`. The lanes take the next free line, so each GPU runs 2 screens (~2.2 h).

### Batch-4 results (pulled 2026-12-18, `kaggle/out/20261218-052746` = batch `20261218-022330`, binary `v0.94.0-c083c350`; probes `runs/<cfg>-d/cprobe.txt`, flex)
All 4 screens `done`, with no `VRAM LIMIT`. GPU 0 ran `s1enc2-dec2` then `s1enc2-me1` (02:33 → 04:45 UTC). GPU 1 ran `n32-s1enc2-dec2` then `n32-enc2dec2` (02:33 → 04:52 UTC).

| cfg | params | valid@2630 | **valid@3230** | Δ vs nearest base | Δ vs `v3` (0.8979) | max peak (T4) | ms/step (T4, trunk) |
|---|---:|---:|---:|---|---:|---:|---:|
| `s1enc2-dec2` (`N=4/2`) | 984,479 | 1.0741 | 0.9435 | +0.006 vs `asymdec`, −0.065 vs `s1enc2` | +0.046 | 2189 | 1208 |
| `n32-s1enc2-dec2` | 984,479 | 1.0589 | 0.9232 | +0.021 vs `n32` | +0.025 | 2333 | 1237 |
| `s1enc2-me1` (`mL=4 mV=4`) | 995,959 | 1.1415 | 1.0042 | −0.004 vs `s1enc2` | +0.106 | 2092 | 1122 |
| **`n32-enc2dec2`** | 993,247 | 1.0360 | **0.8998** | −0.003 vs `n32`, −0.008 vs `enc2dec2` | **+0.002** | 2285 | 1251 |

- **Loss.**
  - `n32-enc2dec2` (0.8998) is the best `MlpPredictor` screen so far and ties `v3` at 3230 (+0.002, one seed each), at 6× compression with `α₀=0.03`.
  - The `s1enc2` penalty does not come from Main depth. With 4 real Main layers (`s1enc2-me1`), the arm gains only 0.004. The second `Encoder₁` layer is worth much less than the second `Encoder₀` layer: at about the same budget, `s1enc2-dec2` (0.9435) is +0.036 behind `enc2dec2` (0.9076).
  - Adding `dec=2/1` to `s1enc2` recovers most of the loss (−0.065), but it also removes the eager cuts at `N=4/2` (next table).
- **Early collapse and recovery (Fig 9), T4 trunks, `kept/row` (Stage 0 / Stage 1):**

  | cfg | Stage 0 low | Stage 0 back | Stage 1 low, Stage 0 up | Stage 1 back |
  |---|---|---:|---|---:|
  | `s1enc2-dec2` | 0 and 20 (≤1.9), partial at 10 (105) | 30 | 40 (0.4), after a short return at 30 (76) | 50 |
  | `n32-s1enc2-dec2` | 0, partial at 10–20 (69–72) | 30 | 30 (2.3), after a short return at 20 (39) | 40 |
  | `s1enc2-me1` | 0–10 | 20 | **20–50** (≤2.5) | 60–70 |
  | `n32-enc2dec2` | 0, partial at 10–20 (47–60) | 30 | 30–40 (≤0.6), after a short return at 10–20 (22–32) | 50 |

  All arms collapse Stage 1 alone for at least one log point. `s1enc2-me1` has the cleanest Fig-9 shape (4 log points). Unlike in the smoke, `n32-enc2dec2` has a short window (2 points). All arms hold their targets from ~step 600 on.
- **Boundaries (`bclass.py`, 13 probe texts):**

  | run | S1 eager | S1 pre-space | S1 lookahead | S1 mid-word | S0 eager | S0 lookahead | S0 mid-word |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | `s1enc2-d` (batch 3) | 69.5% | 20.4% | 1.1% | 3.4% | 58.2% | 3.3% | 16.3% |
  | `s1enc2-dec2-d` | 0.0% | 58.7% | 0.0% | 29.3% | 0.0% | 3.7% | 42.3% |
  | **`n32-s1enc2-dec2-d`** | **96.8%** | 1.4% | 1.6% | **0.0%** | 61.3% | 7.2% | 16.0% |
  | **`s1enc2-me1-d`** | **88.3%** | 8.0% | 0.0% | 0.0% | **81.9%** | 5.0% | 3.1% |
  | `n32-enc2dec2-d` | 4.5% | 36.8% | 8.6% | 43.3% | 3.1% | 10.7% | 51.4% |

  - **Two arms have Cartesia-clean eager cuts.** `n32-s1enc2-dec2` has 96.8% eager Stage-1 cuts with 0% mid-word (`there │was │a ┆little ┆girl │named │B┆orvexila`). `s1enc2-me1` is eager at both stages (88.3% / 81.9%: `Once ┆upon ┆a ┆time, ┆there ┆was │a │little ┆girl ┆named`). Both split the first capital letter of a name from the rest (`B┆orvexila`, `B│orvexila`).
  - At `N=4/2`, the second `Decoder₀` layer turns the `s1enc2` cuts back to pre-space and mid-word (0% eager, as in `asymdec`). At `N=3/2`, the same arm stays eager. So at 8× the deeper `Decoder₀` lets `Router₀` cut early, and at 6× it does not.
  - `n32-enc2dec2` gets its loss with mid-word cuts. Stage 0 cuts rare words into 1–2 char pieces (`li┆tt┆l┆e┆ g┆i┆r┆l`, `B┆or┆v┆e│x│ila`: 4–6 Stage-0 splits per name).
- **In-context merging (Fig 11): none clear.** The per-mention splits are flat or alternate in all 4 arms (`n32-s1enc2-dec2`: Borvexila `s0 = 1` ×6, Mipralune `1` ×6, Krixel `1` ×5, order numbers `s1 = 9` ×7 then 10; `s1enc2-me1`: Borvexila `1 0 1 0 1 0`, Krixel `s0 = 0 → 1`, refrain `s1 = 5` ×8). The only drop is `n32-enc2dec2` Elizabeth `s1 = 3 0 1 0 0`, but Whiskers `s1` there goes up (`0 → 2–3`), so this is noise.
- **Reading.**
  - The loss and the eager cuts still pull against each other at `< 1M`. The two eager arms are +0.025 (`n32-s1enc2-dec2`) and +0.106 (`s1enc2-me1`) behind `v3`. The best-loss arm (`n32-enc2dec2`) has mid-word cuts.
  - Goal (1) candidate for a 14.4k ladder: `n32-enc2dec2` (ties `v3` at 3230).
  - Goal (2) candidate: `n32-s1enc2-dec2` (96.8% eager Stage-1 cuts, a short Fig-9 window, the best loss of the eager arms).
  - No arm shows Fig-11 merging at 3230. In batch 3, the `asymdec` ladder did not show it at 14.4k either.

## Session 2, batch 5 (2026-12-18): the 2 batch-4 winners to 5630 and 9600 (Claude Opus 5.5)

**Goal of batch 5.** Extend `n32-enc2dec2` (Goal 1: loss) and `n32-s1enc2-dec2` (Goal 2: eager cuts) from their 2630-step trunks to `5630` and `9600`, one per T4. The run stops at 9600 to save Kaggle quota. Checks: loss against `v3` (0.8267 / 0.7620) and `asymdec` (0.8640 / 0.7987), whether the 96.8% eager Stage-1 cuts of `n32-s1enc2-dec2` hold, and whether Fig-11 merging appears by 9600. No new configs, no code changes, no local smoke (the binary is the same, `v0.94.0-c083c350`).

### Batch-5 Kaggle queue (`kaggle/kqueue-b5.txt`; batch `20261218-073255`, kernel version 8, pushed ~07:42 UTC, `kpush.sh 4`)
- Line 1: `extend.sh` `n32-enc2dec2 → -5630` (`2000 1000`) `&& -5630 → -9600` (`3370 1600`), with `--ssd-path recalc --ssd-chunk-len 32 --profile 500 --chunk-log 50`.
- Line 2: the same 2 rungs for `n32-s1enc2-dec2`.
- `qsrc.py` lists the 2 source trunks: `s2-n32-a003-mlp-enc2dec2` and `s2-n32-a003-mlp-s1enc2-dec2` (both at step 2630, with the `4630 / 8000–12000` LR chain). None of the 4 new run names is in `runs/`.
- The CLI push worked (no REST fallback), with a 63 MB payload and a budget of 4.0 h (a line that would start after 4 h is skipped; both lines start at once). The kernel was `RUNNING` at 07:42 and still at 07:45 UTC. Expected end: ~10:35 UTC (7,970 steps per line at ~1.25 s/step).
- After `kaggle/kpull.sh`: `summ.py`, `./cprobe.sh <run> >> runs/<run>/cprobe.txt` and `bclass.py` (plus `--s1`) on `n32-enc2dec2-{5630,9600}-d` and `n32-s1enc2-dec2-{5630,9600}-d`.

### Batch-5 results (pulled 2026-12-18, `kaggle/out/20261218-104929` = batch `20261218-073255`, binary `v0.94.0-c083c350`; probes `runs/<run>/cprobe.txt`, flex)
Both lines `done` (07:42 → 10:33 / 10:34 UTC, ~2.85 h), with no `VRAM LIMIT`. T4 peak 2285 MB (`n32-enc2dec2`) and 2333 MB (`n32-s1enc2-dec2`). Trunk speed 1220–1304 ms/step. Stage ratios hold their targets to the end (`L1/L0 0.33–0.34`, target 0.333; `L2/L1 0.48–0.51`).

| run | params | 3230 | 5630 | 9600 |
|---|---:|---:|---:|---:|
| `n32-enc2dec2` | 993,247 | **0.8998** | **0.8353** | **0.7743** |
| `n32-s1enc2-dec2` | 984,479 | 0.9232 | 0.8441 | 0.7792 |
| `v3` (`N=2/2`, `DeltaMlp`) | 996,683 | 0.8979 | 0.8267 | 0.7620 |
| `asymdec` (`N=4/2`, `MlpPredictor`) | 980,831 | 0.9371 | 0.8640 | 0.7987 |
| `s2-d128-n252` (`N=2.5/2`, `DeltaMlp`) | 995.5k | 0.9588 | 0.8695 | 0.7999 |
| flat `h16-V7u` (2-seed mean) | 995.9k | 0.8602 | 0.8022 | 0.7459 |

| Δ | 3230 | 5630 | 9600 |
|---|---:|---:|---:|
| `n32-enc2dec2 − v3` | +0.002 | +0.009 | +0.012 |
| `n32-s1enc2-dec2 − v3` | +0.025 | +0.017 | +0.017 |
| `n32-s1enc2-dec2 − n32-enc2dec2` | +0.023 | +0.009 | +0.005 |
| `n32-enc2dec2 − asymdec` | −0.037 | −0.029 | −0.024 |

- **Loss.** Both arms are the best `MlpPredictor` 2-stage runs at every milestone, but `v3` pulls ahead with training. `n32-enc2dec2` goes from +0.002 to +0.012, and `n32-s1enc2-dec2` stays at +0.017 from 5630 on. The eager arm closes most of its gap to `n32-enc2dec2` (+0.023 → +0.005). From 9600 to 14400, `v3` gained 0.030 and `asymdec` 0.032. The same gain would put the two arms at ~0.744 and ~0.748 at 14.4k (an estimate, not a run), still behind `v3` (0.7320) and flat (0.7197).
- **Boundaries (`bclass.py`, 13 probe texts):**

  | run | S1 eager | S1 pre-space | S1 lookahead | S1 mid-word | S0 eager | S0 lookahead | S0 mid-word |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | `n32-enc2dec2-d` (3230) | 4.5% | 36.8% | 8.6% | 43.3% | 3.1% | 10.7% | 51.4% |
  | `n32-enc2dec2-5630-d` | 6.0% | 37.1% | 9.6% | 42.5% | 2.9% | 10.5% | 52.5% |
  | `n32-enc2dec2-9600-d` | 5.6% | 39.7% | 10.0% | 40.7% | 3.3% | 10.8% | 51.9% |
  | `n32-s1enc2-dec2-d` (3230) | 96.8% | 1.4% | 1.6% | 0.0% | 61.3% | 7.2% | 16.0% |
  | `n32-s1enc2-dec2-5630-d` | 96.1% | 0.9% | 0.2% | 2.5% | 60.2% | 7.1% | 17.4% |
  | `n32-s1enc2-dec2-9600-d` | **97.1%** | 1.8% | **0.2%** | 0.7% | 60.2% | 7.0% | 17.5% |

  - **The eager cuts hold to 9600.** `n32-s1enc2-dec2` keeps 96–97% eager Stage-1 cuts, and its Stage-1 lookahead falls to 0.2%. The cuts at 9600: `there │was │a ┆little ┆girl │named┆ │B┆orvexila.┆ │B┆orvexila │loved │to ┆play │in`. Stage 0 still splits the capital of a name (`B┆orvexila`), and a space after a full stop is often its own Stage-0 chunk (`garden.┆ │`).
  - `n32-enc2dec2` stays mid-word at both stages over the whole ladder (Stage 0 ~52% mid-word, ~10% lookahead: `li┆ttle│ g┆i┆r┆l`, `B┆or┆v┆e┆x┆ila`).
- **In-context merging (Fig 11): none by 9600.**
  - `n32-s1enc2-dec2`: the synthetic names are one Stage-1 chunk from the first mention (`s1_splits = 0` on all mentions of Borvexila, Mipralune, Krixel and Bartholomew at 5630 and 9600), and the Stage-0 splits are flat (`B┆orvexila`: `s0 = 1` ×6). So the names are word-level Stage-1 tokens at once, and nothing is left to merge. The only drops are small: refrain `s1_chunks = 7 7 6 6 6 6 6 6` at 9600 and Velnorith `s1 = 1 → 0`.
  - `n32-enc2dec2`: the Stage-1 splits go up, not down (Borvexila `s1 = 0 0 0 1 1 1` at 5630, Krixel `0 0 0 1 1`, Bartholomew `0 1 0 1 1 1`). The Stage-0 splits are flat at 3–7 per name.
- **Reading.**
  - Goal (1): neither arm catches `v3` at 5630 or 9600. The `MlpPredictor` gap to `v3` grows with training for `n32-enc2dec2`.
  - Goal (2): `n32-s1enc2-dec2` has Cartesia-style eager `word␣│` Stage-1 cuts that hold to 9600 (97.1%), the Fig-9 collapse (batch 4), and a loss only +0.005 behind the best `MlpPredictor` arm. Fig-11 merging is still missing. In this probe, a name is one Stage-1 chunk from its first mention, so a Fig-11 test at `N=3/2` needs a Stage-0 view (the `B┆orvexila` split does not change over mentions) or names long enough to need several Stage-1 chunks.

## Season closing remarks (Claude Opus 5.5)

The pure-Mamba-3 `< 1M` season ends here. `n32-s1enc2-dec2` is now the default of `cargo run --example hnet-stories` (commit `6953061e`), and `--stages 1` gives `s1-r128-q0625-mgr1`. The example README holds the configs, the recipe and the results without `tmp/`. One seed per number below unless a mean is given.

### 1. Final scoreboard and verdict

Valid bits per character (whole valid 256, `primary + case`):

| model | params | 3230 | 5630 | 9600 | 14400 | Goal (2) behaviors |
|---|---:|---:|---:|---:|---:|---|
| flat `h16-V7u` (2-seed mean, baseline) | 995.9k | 0.8602 | 0.8022 | 0.7459 | 0.7197 | – |
| old LH-Net `R-N125` (2-seed mean, baseline) | 993.5k | 0.8589 | 0.8009 | 0.7441 | 0.7169 | – |
| **1 stage `s1-r128-q0625-mgr1`** (2-seed mean) | 998,776 | 0.8605 | 0.8009 | 0.7441 | **0.7169** | – (1 stage) |
| 2 stages `v3` (`N=2/2`, `DeltaMlp`) | 996,683 | 0.8979 | 0.8267 | 0.7620 | **0.7320** | Fig 9, S1 eager 61–65% |
| 2 stages `asymdec` (`N=4/2`, `MlpPredictor`) | 980,831 | 0.9371 | 0.8640 | 0.7987 | 0.7664 | Fig 9, S1 pre-space 71% |
| 2 stages `n32-enc2dec2` (`N=3/2`) | 993,247 | 0.8998 | 0.8353 | **0.7743** | – | Fig 9, mid-word cuts |
| **2 stages `n32-s1enc2-dec2`** (`N=3/2`, the default) | 984,479 | 0.9232 | 0.8441 | 0.7792 | – | Fig 9, S1 eager 97.1%, lookahead 0.2%, by a whitespace rule (a new word stays whole at mention 1: fails) |
| m15 diagnostic (`N=4/2`, 17.8M, not `< 1M`) | 17.8M | 0.7886 | – | – | – | Fig 9, lookahead cuts |

- **Goal (1), loss: met by 1 stage only, by a small margin.** The 1-stage H-Net ties the old LH-Net (0.7169) and beats flat by 0.0028 at 14.4k. No 2-stage H-Net beats flat at any milestone. The best one (`v3`) is +0.012 behind flat at 14.4k, and every `MlpPredictor` 2-stage is +0.03 or more behind at 9600. With this recipe, the `< 1M` pure-Mamba-3 ceiling sits at ~0.717 bits at 14.4k. A second stage costs ≥ 0.012 bits, and its eager word cuts cost ~0.035 more (at 9600: `n32-s1enc2-dec2` 0.7792 against the 1-stage 0.7444).
- **Goal (2), Cartesia behaviors: one of three.**
  - Fig 9 (early Stage-1 collapse and recovery): met in almost every `α₀=0.03` arm and at 17.8M. The `< 1M` windows are short (10–40 steps), not the long collapse of the blog plot.
  - Eager `word␣│` cuts: the shape is met, the behavior is not. `n32-s1enc2-dec2` holds 96–97% eager Stage-1 cuts from 3230 to 9600 at 6×. `s1enc2-me1` gets 88% / 82% (Stage 1 / Stage 0) at 8×, at a large loss cost. But the cuts follow the spaces, not the context. Cartesia's H-Net splits a new word at its first mention (`borv│ex┆ila`) and merges it later. `n32-s1enc2-dec2` keeps a new word whole from its first mention (lowercase `borvexila`: 0 cuts at all 5 mentions, both stages), its router probabilities inside a name do not change over the mentions, and it makes 0 Stage-1 cuts on text with no spaces. So it is a failing model for the context-based behavior.
  - Fig 11 (in-context merging of a repeated new name): **not met** by any run, 1 or 2 stages, up to 14.4k, nor by m15. Earlier notes report `v3` hints (`Krixel 1→0`, `Mipralune 3→2→1`). No later probe repeats a clear trend. The reprobe of `v3` with `bclass.py` found 61–65% eager Stage-1 cuts, not the 100% of the earlier note (that note counted another measure).
- **Verdict.** Under `< 1M` and pure Mamba-3, an H-Net learns the Fig-9 dynamics and cuts at word ends. It pays in loss for the cuts. Its cuts are a whitespace rule, not Cartesia's context-based chunking: it never splits a new word at its first mention, so it cannot learn in-context merging. A 1-stage H-Net at 1.25× is the loss choice. No 2-stage arm of the season passes the tokenization goal.

### 2. Transferable lessons (for sibling projects, also sequence, music and MIDI)

1. **The router input decides the boundary type.** `Router₁` reads only the output of `Encoder₁`. A second real layer in `Encoder₁` moved the Stage-1 cuts from `word│␣` to `word␣│` (0% → 69.5% at 8×, 96.8% at 6×). More depth in `Decoder₀` or `Encoder₀` did not. For any event stream, put the capacity that must "see" a boundary in the encoder that feeds its router.
2. **A difference term in the router causes lookahead cuts.** `DeltaMlp` (`[x̂ₜ, x̂ₜ − x̂ₜ₋₁]`) gave the best raw loss at low compression, but at `N=4/2` it cut one symbol into the next unit (`w│as`: 47% Stage-1 lookahead). The unary `MlpPredictor` removed most of it (0–12%). In MIDI terms, a delta router can learn to cut after the first event of the next group. The eager cut is after the time-shift that closes the current group.
3. **A deep `Decoder₀` at high compression undoes eager cuts.** With `dec=2/1`, the `s1enc2` cuts went to 0% eager at 8× but stayed at 97% at 6×. The 17.8M m15 (4-layer decoders, 8×) also cut with lookahead. Read compression and decoder depth together.
4. **Main width is a cheap parameter source in a small H-Net.** Main `expand 2 → 1` freed 112,832 params, and the arm that spent them on a Stage-0 layer gained 0.030. A Stage-0 layer beat a Main layer (−0.020 decoder, −0.010 encoder). A Stage-1 encoder layer (+0.052) and a Stage-0 SwiGLU (+0.028, with 21% lookahead cuts again) did not.
5. **Real against virtual Main layers.** 4 real Main layers (applied once each, expand 1) and 2 real layers ×6 (expand 2) scored within 0.004 (`s1enc2-me1` against `s1enc2`). Real Main layers did not buy loss here. Virtual layers with untied norms give depth at almost no parameter cost.
6. **Compression trades against loss, smoothly.** At `< 1M`: 4× (`v3`) < 6× (`n32`, +0.005 at 3230) < 8× (`asymdec`, +0.039). The gap shrinks a little with training, but it does not close by 14.4k.
7. **`α` must scale with the model and the stage.** With `DeltaMlp`, `α₀=0.3` kept Stage 0 alive early. With `MlpPredictor`, it did not, and the reference `α₀=0.03` gave the cleanest Fig-9 shape. A cosine anneal `0.3 → 0.03` cost +0.017. At 17.8M, `α₁=0.01` could not hold Stage 1 at its target (it stayed at `L2/L1 ≈ 0.69` against 0.5). Set `α` per stage, and expect a larger model to need a larger `α` on its inner stages.
8. **Fig-9 dynamics come from the router init and `α`.** With the router bias at −0.4 and `End` mode, both stages start with ~1 kept position per row. Stage 0 recovers in 10–30 steps, Stage 1 after it. An extra `Encoder₀` layer at 8× removed the Stage-1-only window, and `N=3/2` restored it. Watch `chunks@` every 10 steps for the first 150 steps of any new shape.
9. **Fixed choices of the season, not ablated here:** `gated_dechunk`, 4 start embeddings with `force_end_on_start`, `learnable_init_smooth`, equal widths with no `narrow_last`. The 600-step diagnostics (`ab1`–`ab5`) measured some neighbors of these choices:
   - `End` beat `Start` (−0.37 at step 600 on a 2-stage, −0.005 on a 1-stage).
   - The Burn init beat the reference init (−0.15).
   - `Quaternion4D` beat `Complex2D` (−0.017).
   - The CAB proxy loss hurt (+0.045).
10. **Measurement habits that paid.** Judge VRAM inside the process (`prof` peak + ~140 MiB). Classify every cut (`bclass.py`: eager, pre-space, lookahead, mid-word) instead of reading a few marked lines. Probe several milestones of one run. Screen at 3230 steps first: the ranking at 3230 held at 9600 for every pair that we extended.

### 3. Future experiments and extrapolations

- **With `origin/hybrid` (SWA / attention):**
  1. One SWA or attention layer in `Encoder₁` (lesson 1: `Router₁` reads only `Encoder₁`). In-context merging needs `Router₁` to recognize an earlier mention, and a recurrent `< 1M` encoder did not do it. This is the first test for Fig 11.
  2. An attention Main stack (the Cartesia layout), funded from Main width as in lesson 4. Check whether the 2-stage loss gap to the 1-stage H-Net closes at 9600.
  3. Keep `n32-s1enc2-dec2` as the control arm, and reuse the batch format: a 150-step smoke, 3230-step screens, then a ladder of the winners.
- **Without new code:**
  - The `n32-s1enc2-dec2` ladder to 14.4k (`extend.sh` from the 8000-step trunk, `4000 2400`) and a second seed. At the 9600 → 14400 gain of `v3` and `asymdec` (~0.03), it would land at ~0.748 (an estimate).
  - Probe texts with longer new names (3+ Stage-1 chunks at the first mention), so that a Fig-11 trend has room to show at `N=3/2`. A probe alone does not fix the failure: the router must split a new word at its first mention, as Cartesia's H-Net does.
  - A 15M H-Net with the `n32-s1enc2-dec2` shape (`N=3/2`, a deep `Encoder₁`, a shallow `Decoder₀`), to separate capacity from shape in the m15 lookahead result.
- **Other modalities (music, MIDI event streams):**
  - Pick `Nˢ` from the units of the domain: events per onset group for Stage 0, onset groups per beat or bar for Stage 1. Check the cuts against the time-shift tokens, as `bclass.py` checks them against spaces.
  - Use a unary router and a deep encoder before each router. Expect a delta router to cut late.
  - The Fig-11 analog is a repeated motif. A probe that repeats a motif and counts Stage-1 chunks per repeat is the direct port of `--chunk-probe`.
  - Start embeddings with a forced end give a clean piece start, with no separator event.

## Season closing remarks — Research Strategy & Handshake (Gemini)

This closes the pure-Mamba-3 `< 1M` H-Net season (`tmp/1m-b`). Claude's closing section above gives the exact scoreboard; this note captures the **mechanistic picture** behind those numbers, a **practical adoption guide** for sibling projects (including music/MIDI), and a **handshake** for the next coordinator picking up with `origin/hybrid` or larger scales.

### 1. The mechanistic picture: what actually happened in Batches 1–5

At the start of this search, the 2-stage H-Net had two stubborn failure modes at low `α₀` (`0.03`) and high compression (`N=4/2`): severe **lookahead drift** (`47.3%` Stage-1 lookahead on `DeltaMlp`, cutting one letter *into* the next word) and a steep **loss tax** (`+0.119` vs `v3`). Five controlled batches separated those failure modes into four distinct mechanisms:

1. **Why `DeltaMlp` drifts into lookahead (and why `MlpPredictor` fixes it).**
   A difference-based router (`[x̂ₜ, x̂ₜ − x̂ₜ₋₁]`) fires where the representation changes most sharply. On character streams, the sharpest state transition is not the end of a space (`word␣`), but the *first letter of the next word* (`␣ → w`). Under strong compression (`N=4/2`), `DeltaMlp` exploits that transition and cuts at `w│ord`. Switching to a unary `MlpPredictor` immediately dropped S1 lookahead from `47.3%` to `0–12%` and shaved `-0.060` off validation loss (`1.0165 → 0.9566`). Even a Stage-0 SwiGLU (`s0mlp`, Batch 3) re-introduced `21%` lookahead at both stages — strong evidence that sharp local non-linearities before `Router₀` recreate the same early-letter trigger.
2. **Why `Encoder₁` depth unlocks eager `word␣│` cuts (`0% → 97.1%`).**
   `Router₁` only sees the output of `Encoder₁`. With a single real layer in `Encoder₁`, `MlpPredictor` settled into clean **pre-space** cuts (`word│␣`, `60–71%`, `0%` eager — even all the way to `14,400` steps on `asymdec`). Giving `Encoder₁` a second real layer (`enc=1/2`) gave `Router₁` enough recurrent context over Stage-0 chunks to recognize word completion *including* the trailing space, flipping Stage-1 cuts to **`69.5%` eager** at `N=4/2` (`s1enc2`), **`88.3%` eager** with `mL=4` (`s1enc2-me1`), and **`97.1%` eager / `0.2%` lookahead** at `N=3/2` (`n32-s1enc2-dec2`, holding flat from `3,230` to `9,600`).
3. **The `Decoder₀` × compression interaction.**
   A deeper Stage-0 decoder (`dec=2/1`) is worth `-0.020` to `-0.065` in loss, because expanding compressed chunks back to exact characters is the bottleneck at `< 1M`. At `8×` (`N=4/2`), that stronger `Decoder₀` lets the router get away with non-eager pre-space/mid-word cuts (`s1enc2-dec2` fell to `0%` eager); at `6×` (`N=3/2`), the exact same `enc=1/2 dec=2/1` layout kept **`97.1%` eager** while closing its loss gap to `n32-enc2dec2` from `+0.023` (at 3,230) down to **`+0.005`** (at 9,600).
4. **Why Fig-11 (in-context merging) did not appear — and what we ruled out.**
   Our `17.8M` Colab diagnostic (`m15-s2-n42-a003-mlp`, `0.7886` @3230) ruled out `< 1M` capacity as the sole blocker: even at `18×` the parameters, pure Mamba-3 showed zero in-context merging. Meanwhile, `asymdec` to `14,400` and `n32-s1enc2-dec2` to `9,600` ruled out pure training horizon at `< 1M`. Two structural causes remain:
   - **Recurrent vs. attention induction**: recognizing that a novel multi-syllable string (`Borvexila`, `Mipralune`) appeared 150 tokens ago and suppressing internal boundaries on mention #2 is an exact-match retrieval / induction-head task — the classic weakness of fixed-state SSMs and the exact reason Cartesia's reference H-Net uses attention in its backbone.
   - **Probe saturation at `N=3/2`**: because `n32-s1enc2-dec2` achieves `97.1%` word-level Stage-1 cuts, single-word novel names are *already* one Stage-1 chunk on mention #1 (`s1_splits = 0`). At `6×` eager segmentation, Fig-11 can only manifest on Stage 0 (sub-word merging) or on **multi-word repeated phrases** (e.g., refrains, compound names, or multi-token motifs).

### 2. Adoption playbook for sibling projects (music, MIDI, and non-text sequences)

If you are adopting a Cartesia-style eager H-Net in a sibling project (such as a symbolic music / MIDI generator or another structured event stream), start from these battle-tested defaults rather than re-running the early dead ends:

- **Default starting topology**: `End` routing + unary `MlpPredictor` router + `gated_dechunk = true` + `learnable_init_smooth = true` + 4 learnable `start_embeddings` with `force_end_on_start = true`. Skip `Start` mode, `Cosine` routing, `DeltaMlp` (unless you only care about raw loss at very low compression like `N=1.25`), and auxiliary surprisal/CAB losses.
- **Budget allocation under tight parameter caps**: Put real layers where boundaries are decided (`Encoder₁`, `Decoder₀`) and use **virtual weight-shared layers** (`eV`/`dV`/`mV` with untied norms and MGR per virtual layer) plus **narrower Main inner width (`me=1`)** to fund them. Cutting Main `expand 2 → 1` was the single highest-leverage budget move of the entire season.
- **Mapping `Nˢ` to music / MIDI**:
  - Choose `N⁰` to match the smallest atomic event group (e.g., simultaneous note-on/velocity/duration tuples or chord voicings: typically `3–4` events) and `N¹` to match musical phrases, beats, or bars (`2–4` Stage-0 chunks).
  - Expect a **delta router to cut late** (after the first pitch/note of the next beat, the exact analog of `w│ord`). Use `MlpPredictor` + a 2-layer `Encoder₁` so cuts land *after* the time-shift / rest / bar-boundary event that closes the current rhythmic group.
  - Build a domain-specific `bclass.py` equivalent on day 1 (classifying every cut relative to time-shift / barline / beat-boundary tokens) instead of eyeballing a handful of decoded bars.
  - For the Fig-11 musical analog, probe **repeated melodic or rhythmic motifs** (4–8 bars long, guaranteed to span multiple Stage-1 chunks on first occurrence) and track whether `s1_chunks` per motif drops across repeats 1 → 4.
- **Per-stage `α` calibration**: Do not leave `α₁ = 0.01` blindly when scaling up. At `< 1M`, `0.03 / 0.01` hit both targets cleanly; at `17.8M`, `α₁ = 0.01` was too weak and Stage 1 drifted to `L2/L1 ≈ 0.69` instead of `0.50`. Always verify `chunks@` ratios over the first 150 steps and adjust `α₁` upward with model scale.

### 3. Handshake to the next coordinator (Season 3 / `origin/hybrid`)

If you are picking up this research once **`origin/hybrid`** (SWA / attention) lands, here is the highest-leverage roadmap:

1. **First Fig-11 experiment (highest priority)**: Keep `n32-s1enc2-dec2` as the exact `< 1M` control arm, and swap **one layer of `Encoder₁`** (or add an SWA layer directly before `Router₁`) to attention/SWA. Because `Router₁` reads only `Encoder₁`, this directly tests the induction-head hypothesis for in-context merging with minimal confounders.
2. **First Goal (1) 2-stage experiment**: Swap the **Main stack** of `n32-s1enc2-dec2` (and `n32-enc2dec2`) to hybrid/attention blocks (the Cartesia backbone layout), keeping `me=1` / virtual layers to stay `< 1M` and `< 3.6 GiB` VRAM. Goal: beat 2-stage `v3` (`0.7620` @9600 / `0.7320` @14.4k) and close the `+0.035` gap to flat (`0.7459` @9600) *without* losing the `97%` eager Stage-1 cuts.
3. **Fix the Fig-11 probe before testing**: Add multi-word repeated phrases and compound novel entities (guaranteed `≥ 3` Stage-1 chunks on mention #1 at `N=3/2`) to `--chunk-probe`, so an eager word-level model actually has room to merge across mentions at Stage 1.
4. **Medium-scale (`~15–20M`) Colab L4 control**: Before drawing scale conclusions on `origin/hybrid`, run a single clean `m15` v2 on Colab L4 (using the new `colab/gdrive.py` + `qpush.py` flow, ~3–5 CU) using the **`n32-s1enc2-dec2` shape** (`N=3/2`, deeper `Encoder₁`, shallower `Decoder₀`, stronger `α₁ = 0.03`) to separate architecture from scale cleanly.
5. **Operational habits worth preserving**:
   - Always pack balanced 2-GPU Kaggle queues (`kqueue.txt`) so neither T4 sits idle (~2.2 h for 4 screens, ~2.85 h for dual `9600` ladders, ~4.7 h for `14,400` + 4 screens).
   - Keep the 150-step local VRAM + `chunks@` smoke gate before every cloud push — it caught every VRAM, Fig-9, and LR-multiplier issue cheaply.
   - Screen at `3,230` steps first: every ranking established at `3,230` in this season held cleanly at `5,630` and `9,600`.

## Season 3 (2026-12-28): hybrid H-Net (Mamba-3 + causal softmax attention) on Colab T4 (Claude Opus 5.5)

All runs: binary `v0.101.0-79042b769` (burn-mamba `79042b769`, burn-stack `c7619ea`), Colab T4 (1.32 CU/h, one GPU session at a time), Drive mode (`colab/qpush.py`). The scratch log with every number is `tmp/season3/results.md`.

### 1. The champion recipe on the new binary (`-h`) and the 1.3M attention screens (2630 + 600)

| run | params | valid@2630 | valid@3230 | S1 eager | peak | ms/step (T4) |
|---|---:|---:|---:|---:|---:|---:|
| champion (`v0.94.0`, Kaggle T4) | 984,479 | 1.0589 | 0.9232 | 96.8% | 2333 MB | 1237 |
| `-h` (same config, new format and binary) | 984,479 | 1.0967 | **0.9551** | 92.3% | 2333 MB | 1520 |
| `att-mirror` (attention last in each encoder, first in each decoder, one in Main) | 1,316,659 | 1.0616 | 0.9291 | **2.7%** | 5579 MB | ~2000 |
| **`att-cartesia`** (attention first in each encoder, last in each decoder, one in Main) | 1,316,659 | 0.9937 | **0.8788** | 94.3% | 6143 MB | ~1930 |

- **`-h` is +0.032 behind the champion at 3230** with the same seed and the same data order (step-1 loss 5.884 against 5.883, and `-h` was ahead at step 150). A code or format change between `c083c350` and `79042b769` costs it. The cause is open (a candidate: the rotation mapping of ticket 05). Compare the attention arms with `-h`: `att-cartesia` −0.076, `att-mirror` −0.026.
- The attention arms need more than 3.6 GiB (global attention in Stage 0 is quadratic in length). The ceiling was relaxed for this A/B.
- `att-mirror` routers read the attention output directly, and the chunking inverts: frequent words are cut into 1–2 char pieces and new spans stay whole (`New Borvexila Bay.` is one Stage-0 chunk at its first mention).
- `att-cartesia` keeps the eager cuts. It makes a multi-word entity one Stage-1 chunk from its first mention (`New Borvexila Bay`: Stage-1 splits `[0,1,0,0,0,0]`, the champion has 2 on each mention). This is a static phrase chunk, not in-context merging: later mentions do not split less.
- No arm shows Fig 11. The Mamba controls (`ctl-mirror`, `ctl-cartesia`, 1,317,571 params) did not run, by decision: no control while Fig 11 is missing.

### 2. The champion is a failing model for the Cartesia behavior

Cartesia's H-Net splits a new word into several chunks at its first mention (`borv│ex┆ila`) and merges it over the next mentions. The champion and `-h` keep a new word whole from its first mention, their router probabilities inside a name do not change over the mentions (`pgrade.py`), and Stage 1 makes 0 cuts on text with no spaces. So their eager cuts are a whitespace rule. ORIENTATION §1, the handoff, the closing remarks above and the example README now say so.

`wclass.py` (new) is the word-level test, calibrated on Cartesia's `New words` block. Cartesia: 9% of common words have a cut inside, new words have 2.33 → 1.33 → 0.67 → 0 → 0 cuts inside over 5 mentions, selectivity (new word at mention 1 / common word) 25×. Cartesia also cuts after the first letter of some later mentions (`b│orvexila`) and of a few common words, so a lookahead share (`bclass.py`) alone is not a failure sign.

### 3. Larger models (relaxed to ≤ 20M params), 20-min Colab runs

Cartesia's Fig-9 data (`papers/hnet/cartesia/data/train-dynamics.json`): 9.33M bytes per step (~1250× our 7450-char step). Stage 1 collapses at steps 48–93, Stage 0 nearly collapses at steps 259–509 (33–36 bytes per chunk), both recover at ~1000, the eager word chunks are there at ~2300, and stems split off later (`model┆s`). The compression floats far from its final value for ~1000 steps.

The c10 shape (~12.5M): S0 d=128 2+2 Mamba, no attention; S1 d=192 2+2 Mamba with attention first in the encoder and last in the decoder; Main d=384 4 Mamba+SwiGLU + 2 attention; `N=3/2`, `α=0.03/0.03`, LR 1.5e-3. 16 min trunk + 4 min decay.

| run | steps | valid | common words cut | new-word cuts, mention 1 → 6 | selectivity |
|---|---:|---:|---:|---|---:|
| Cartesia H-Net | – | – | 9% | 2.33 → 0 | 25× |
| `-h` (3230) | 3230 | 0.9551 | 17% | 0 → 0 (never split) | 0× |
| `att-cartesia` (3230) | 3230 | 0.8788 | 22% | 1.14 flat | 4.4× |
| `c10-mlp` | 677 | 1.2727 | 85% | 4.57 → 4.40 | 3.1× |
| `c10-cos` | 622 | 1.2344 | 92% | 3.14 → 3.60 | 2.1× |
| `c10-dmlp` | 540 | 1.1963 | 71% | 2.00 → 1.80 | 2.3× |
| `r2-dmlp-weak` (`α=0.003`, 3× batch) | 287 | 1.2830 | 55% | 3.00 → 2.60 | 3.7× |
| `r2-cos-weak` (`α=0.003`, 3× batch) | 327 | 1.3183 | 93% | 2.00 flat | 1.8× |
| `r2-dmlp-synth` (synthetic mix, 3× batch) | 248 | 1.3359 | 93% | 3.57 flat | 2.2× |
| `c10-dmlp-syn` (synthetic mix) | 561 | 1.2343 | 91% | 2.29 flat | 1.5× |
| `c10-dmlp-e1` (extension) | 969 | 1.0446 | 66% | 1.86 → 1.60 | 2.3× |
| `c10-dmlp-syn-e1` (extension) | 983 | 1.0901 | 92% | 2.43 flat | 1.6× |

- A 3× batch costs 2.3× per step on the T4 (0.44 → 0.24 steps/s at 12.5M), so it gives only 1.6× the characters per minute and less than half the steps.
- A weak ratio weight (`α=0.003`) does not give Cartesia's coarse phase: the routers cut more (Stage 0 floats to ~0.5 kept, target 0.33). With `Cosine` it gives the longest Stage-1 collapse so far (steps 30–90).
- `synth.py` (new) writes `train-282144-cased.txt` on the VM: TinyStories + 20,000 synthetic stories that repeat made-up names, nouns, places, titles and things 4–8 times. On `DeltaMlp`, both synthetic arms lock into lookahead cuts (`t│h┆e`, `b│o┆rv│exila`).
- `c10-dmlp` and `c10-dmlp-syn` differ only in the data, yet at ~550 steps one is 62% eager and the other 0%: the router state at this horizon varies a lot between runs. Judge an arm after its extensions.
- `c10-dmlp` grows into the whitespace rule by 969 steps (`b┆orvexila` whole). No arm merges.

### 4. Tooling of the season

- `smoke.sh`: `SMOKE_SUFFIX=<s>` names the run directory `runs/<cfg>-<s>`.
- `colab/qpush.py` + `colab/run_queue_fg.py`: a source run of a queue that a pulled Drive batch holds is extracted on the VM from that batch archive (`drive_sources`), not uploaded in 4 MB parts (~17 min for a 100 MB checkpoint).
- `pgrade.py`: the mean Stage-0 boundary probability inside each mention of each repeated name.
- `wclass.py`: the word-level Fig-11 test above.
- `synth.py`: the synthetic repeated-word mix.
- `tmp/season3/chain2.sh <pid> <name>...`: waits for a process (zombie-safe), then runs `colab/s3-scr-<name>-queue.txt` on new T4 sessions one after the other. `tail --pid` waits forever on a zombie `qpush.py`.