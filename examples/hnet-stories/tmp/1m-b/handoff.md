# Handoff: End of Season 2 (Pure Mamba-3 `< 1M`) → Season 3 (`hybrid` / Attention)

Read `ORIENTATION.md` (goals, constraints, tooling) and `notes.md` (full experiment tables and closing remarks) first.

---

## 0. Season 3 state (2026-12-28, in progress; details in `notes.md` "Season 3")

- **Goal now:** Fig 11. A model must first split a new word at its first mention and keep common words whole (`wclass.py`: Cartesia 9% common words cut, selectivity 25×, new-word cuts 2.33 → 0 over 5 mentions). Then the cuts must fall over the mentions.
- **Limits (user, 2026-12-28):** up to 10–20M params, no VRAM test, every run on Colab T4, each Colab run ≤ 30 min (extend good arms in pieces), sub-agents allowed.
- **Done:** `-h` (the champion recipe on the new binary, +0.032 behind the champion: cause open), `att-mirror`, `att-cartesia` (best loss 0.8788 @3230, eager, no Fig 11), 9 runs at 12.5M (routers, weak `α`, 3× batch, the synthetic mix). No run shows Fig 11. The best word-level shape: `r2-dmlp-weak` (selectivity 3.7×, new-word cuts 3.00 → 2.60 at 287 steps).
- **Running when this was written** (`tmp/season3/chain.log`, one T4 session each, ~27 min): `r2-dmlp-weak-e1` → `c20-mlp` (18.9M, the Cartesia proportions: 4+4 Mamba Stage 0, attention + 4+4 Mamba Stage 1, Main with 4 attention layers, `N=4/2`, `MlpPredictor`) → `r2-dmlp-weak-e2` → `c20-mlp-e1`. Each batch lands in `runs/` through `colab/qpull.py` at the end of its push. Process each with `summ.py <run>-d`, `bclass.py`, `wclass.py` and `pgrade.py` on `runs/<run>-d/cprobe.txt`.
- **Next:** extend the arm whose selectivity rises and whose new-word cuts fall. Open causes to test: Main strength against the outer stages (Cartesia's Main is a 40-layer Transformer, so Main can model unfamiliar strings better than the outer stages and the router spends Main tokens inside new words), attention in the outer decoders for copying, the training horizon, and the `-h` regression of the new binary.

---

## 1. Where Season 2 Ended (Committed & Verified)

- **Code state**:
  - `burn-stack` pinned at `61fc8e3` in `Cargo.toml`: `RouterKind::{Cosine, Predictor, ScaledCosine, LinearPredictor, MlpPredictor, DeltaMlp}`, `gated_dechunk`, `width_proj`, per-stage `ChunkCap`, `force_keep_all`.
  - `burn-mamba` (`main`): unified mixed `RotationConfig` (`Real1D`, `Complex2D`, `Quaternion4D`, `Rotor4D`), optional cosine annealing of `ratio_weights`, `--chunk-probe` (6 repeated-name stories, 2 repeated-phrase probes, held-out validation stories), and `examples/hnet-stories` defaults updated to the Season 2 winners.
- **Goal (1) — Loss Leader (`s1-r128-q0625-mgr1`, 1 stage, 998,776 params, 3095–3192 MB peak)**:
  - Exposed via `cargo run --example hnet-stories -- --stages 1`.
  - 2-seed mean valid bpc (whole valid 256 cased stories, `primary + case`): `0.8605` (3230) → `0.8009` (5630) → `0.7441` (9600) → **`0.7169`** (14,400).
  - Beats flat Mamba-3 `h16-V7u` (`0.7197`) by **`-0.0028`** and matches old LH-Net `R-N125` (`0.7169`) at **`-387 MB` less VRAM**.
- **Goal (2) — 2-Stage Eager-Shape Leader, failing the context-based goal (`s2-n32-a003-mlp-s1enc2-dec2`, 2 stages, 984,479 params, 2333 MB peak)**:
  - Now the default of `cargo run --example hnet-stories`.
  - Valid bpc (seed 0): `0.9232` (3230) → `0.8441` (5630) → **`0.7792`** (9600, ~73.2M chars / ~16M BPE-eq tokens, 34.8% of 1 epoch) — `+0.035` behind the 1-stage leader, `+0.017` behind the best-loss 2-stage `s2-heavy-s0-v3` (`0.7620` @9600 / `0.7320` @14.4k).
  - Post-season probes at 9600: `--long-stories` `0..1024 = 0.8955`, `1024..2048 = 0.9080`, `2048.. = 0.8868` per char (`-0.0347 ± 0.0188` per-story tail vs. start); `--context-use -n 2048` far gain `+0.1646 ± 0.0020`, **name re-mention `letters` gain `+0.8760 ± 0.0129`** (`+1.4168 ± 0.0178` vs. swapped story, matching/exceeding the 14.4k 1-stage leader's `+0.8565`).
  - **Fig 9 (early Stage-1 collapse & recovery)**: reproduced (short 10–40 step window across `α₀=0.03` arms and `m15`, sitting inside the 128-step LR warmup).
  - **Eager `word␣│` boundaries: the shape is there, the behavior fails.** `97.1%` Stage-1 eager, `0.2%` lookahead, `0.7%` mid-word at 9600 (holding flat from 3230). Stage 1 chooses which spaces to keep: on 82-char length-matched English vs. gibberish (16 words, 15 spaces), it cuts `10/15` spaces on English (merging phrases like `The little │`, `a sweet song │`) vs. `15/15` on gibberish, and `21.7%` of all Stage-1 chunks across the 13 standard probes are multi-word phrases. It also segments the OOD H-Net paper abstract with 0 mid-word Stage-1 cuts and splits contractions (`Don'│t `, `I'│ll `). **But the cuts are whitespace-based, not context-based, so this is a failing model for the Cartesia behavior:**
    - Cartesia's H-Net splits a new word into several chunks at its first mention, as a tokenizer splits an unknown string (`borv│ex┆ila`), and merges it over the next mentions (Fig 11, "New concepts"). The champion keeps a new word whole from its first mention: lowercase `borvexila` has 0 cuts inside it at all 5 mentions, at both stages.
    - The router probabilities inside a name do not move over the mentions (Borvexila interior mean `p0` `0.235–0.256` at 9600, no trend; `pgrade.py`).
    - On text with no spaces (`Onceuponatime...`), Stage 1 makes 0 cuts (§3, item 1).
    - So the champion learned which spaces to keep. Fig 11 cannot appear in it, because no first mention is split.
  - **Fig 11 (in-context merging of repeated novel names / phrases)**: **not reproduced** on any pure-Mamba-3 run (1 or 2 stages, up to 14.4k steps, including a repeated 3-word entity `New Borvexila Bay` staying 3 Stage-1 chunks ×5, and on the `17.8M`-param Colab diagnostic `m15-s2-n42-a003-mlp`, which reached `0.7886` @3230 with zero in-context merging).

---

## 2. What Season 2 Ruled Out

Before designing Season 3 experiments, do not re-test hypotheses already settled by Batches 1–5 and `m15`:

- **Naive scaling of an `N=4/2` pure-Mamba-3 layout**: `m15-s2-n42-a003-mlp` (`17.8M` params, `enc=4/3 dec=4/3`, 512d Main + SwiGLU, `N=4/2`, `α=0.03/0.01`, 3,230 steps) showed zero Fig-11 merging and drifted into lookahead cuts (`25.5%` S1 / `37.7%` S0). *(Caveat: `m15` ran before `n32-s1enc2-dec2` was discovered and only for 3,230 steps — testing the `n32-s1enc2-dec2` eager shape at ~15–20M and longer horizons remains open in Track C.)*
- **Not just training horizon at `< 1M`**: `asymdec` to `14,400` steps and `n32-s1enc2-dec2` to `9,600` steps showed flat per-mention splits with no emerging downward trend.
- **Not just `Start` vs. `End` or proxy supervision**: `End` + pure end-to-end training decisively beat `Start` and CAB/surprisal proxy losses, while `MlpPredictor` + 2-layer `Encoder₁` (`enc=1/2`) gave the eager boundary shape without any auxiliary loss. It did not give context-based boundaries (§1): its cuts follow the spaces.
- **Not `Encoder₀` depth alone**: adding a 2nd real layer to `Encoder₀` (`s0enc2`, `enc2dec2`) improved loss (`0.8998` @3230 on `n32-enc2dec2`) but did not trigger eager cuts or Fig-11 merging.

---

## 3. Blind Spots & New Diagnostics for Season 3

Post-season stress testing and sampling exposed six failure modes that the status-quo metrics (`valid bpc`, `bclass.py`, `--chunk-probe`, `--long-stories`, `--context-use`) currently hide:

1. **The "Space-Gating Ceiling" (invisible to `bclass.py`)**:
   - On space-free English (`Onceuponatime...`) and `CamelCase` (`OnceUponATime...`), Stage 1 of `n32-s1enc2-dec2` drops to **0 cuts** (while Stage 0 still catches capitals in `CamelCase`). Stage 1 learned *which spaces/punctuation to keep*, not delimiter-free segmentation — a major blind spot for CJK, DNA, dense code, or MIDI.
   - **Caveat & clean experiment**: zero-shot space-free text is heavily OOD for a model trained 100% on spaced English. Beyond adding `Δ_skip = skip_rate(English) − skip_rate(length-matched gibberish)` (currently `+33%`: `10/15` vs `15/15`) to `--chunk-probe`/`bclass.py`, train a bare 2-stage model on **space-stripped TinyStories** (an English analog of Cartesia's 4-letter DNA test) — or add lightweight space-free/`CamelCase` augmentation — to test whether our H-Net discovers word/morpheme boundaries from predictability alone without whitespace crutches.
2. **Stage-0 single-character "glue" waste (`B┆`, `L┆`, `named┆ │`)**:
   - Stage 0 fires on almost every mid-sentence capital (`B┆orvexila`, `L┆ily`, `named H┆urricane` at `p0 = 0.95–0.98`) while staying quiet right after a period (`attractive. Hurricane`, `p0 = 0.44–0.45`) — so it is reacting to **surprisal on the factorized `UPPER` flag** (giving Main a 1-char heads-up on proper nouns), and also often cuts right *before* spaces (`named┆ │`). This spends Stage-0 chunk budget on 1-char lone-capital and lone-space chunks instead of morphemes (`wonder┆ed`).
   - **Add to `bclass.py` & ablations**: track **1-char Stage-0 chunk fraction** (lone-capital and lone-space), and test random all-lowercase/all-uppercase augmentation (or a lowercase-only ablation) to see if Stage 0 shifts toward true subword stems.
3. **Dataset-incentive confound for Fig 11 (not just architecture)**:
   - TinyStories stories are ~800 chars, recycle ~20 common names, and almost never repeat boilerplate templates or novel OOV entities — so even an attention-equipped router might hit optimal TinyStories loss via static phrase gating with zero gradient incentive to learn in-context induction.
   - **Control experiment**: test `hybrid` (SWA in `Encoder₁` and/or `Encoder₀`) both on plain TinyStories *and* with **5–10% synthetic novel-entity / repeated-format stories** mixed into training (procedurally generated 8–12 char names repeated 6×, or repeated boilerplate lines) to separate *architectural capability* from *data incentive*.
4. **Teacher-forced recall (`--context-use`) hides autoregressive copy collapse**:
   - `n32-s1enc2-dec2` scored `+0.876` bpc on teacher-forced name re-mentions, yet in free-running generation `tiny silver compass` (from ~950 chars earlier) mutated into `compassionate`, and `Borvexila` drifted into `Borver / Borven / Borve / Borves`. Teacher forcing resets spelling errors at every character and masks fuzzy SSM memory.
   - **Add eval**: a fast (~10s GPU) **autoregressive exact-copy eval** (50 prompts placing a novel name or rare object at char 0–200, followed by 400–1,000 chars of filler and a recall cue, scored by greedy exact match + character edit distance).
5. **Missing Cartesia Part-2 axis: OOD loss-to-loss transfer**:
   - Ranking solely by in-distribution TinyStories `wv` hides whether learned 2-stage word/phrase chunks transfer better out of distribution (Cartesia Part 2's core finding; `n32-s1enc2-dec2` already segments the OOD H-Net abstract cleanly).
   - **Add eval**: a fixed ~50–100 KB **OOD prose/dialogue validation split** scored alongside `wv` on flat, 1-stage, and 2-stage checkpoints to plot `(in-domain bpc, OOD bpc)`.
6. **Batch-mean `L2/L1` hides boundary evolution (and warmup confounds Fig 9)**:
   - Our step 0–40 Stage-1 collapse sits inside the 128-step LR warmup, and scalar `chunks@` averages don't show *which* boundaries move over training.
   - **Add logging**: snapshot exact Stage-0/Stage-1 boundaries on **one fixed ~500-char held-out text** at ~15–20 log-spaced steps (`0, 10, 20, 40, 80, 160, 320, 640, 1280, 2630, ...`) — a direct mini Cartesia Fig-9 timeline.

---

## 4. Recommended Next Experiments (Season 3 / `hybrid` Branch)

### Track A — Cracking Fig-11 In-Context Tokenization (Highest Priority)
1. **Get a router that splits a new word at its first mention**:
   - Because `n32-s1enc2-dec2` cuts by whitespace, single-word novel names (`Borvexila`, `Mipralune`, `Krixel`, `Bartholomew`) are *already* 1 Stage-1 chunk on mention #1 (`s1_splits = 0`). This is not a probe problem: it is the failure of §1. A Cartesia-like model splits the first mention.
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

### Track C — Compute/VRAM-Matched Main Stack & Medium-Scale Controls
- **Relax the strict `< 1M` param cap into a compute/VRAM-matched track (high leverage)**:
  - Cartesia never parameter-matched their 2-stage H-Net to SmolLM3 (`3.67B` vs `3.08B`, `+19%`) or to isotropic Byte Transformers (where `N×` compression allows ~`N×` more Main params at equal FLOPs/byte).
  - Under our rigid `< 1M` cap, `n32-s1enc2-dec2` runs Main **6× fewer times per char** and uses **`1.1 GB` less VRAM** (`2.3` vs `3.5 GB`) than the 996k flat baseline, yet had to starve Main down to `expand = 1` and 2 real layers.
  - Alongside `< 1M` controls, run a **FLOP/wall-clock + `< 3.6 GiB` VRAM-matched** 2-stage H-Net (allowing a ~2–4M param Main stack at the same ms/step and VRAM as the 996k flat Mamba-3 baseline) and score both in-domain `wv` and OOD bpc. (This also avoids the `1 Transformer layer ≈ 2 Mamba layers` depth confound.)
- **Medium-scale (`~15–20M`, Colab L4 / T4) `m15` v2**:
  - Re-run `m15` using the **`n32-s1enc2-dec2` shape** (`N=3/2`, deeper `Encoder₁`, shallower `Decoder₀`, stronger `α₁ = 0.03` since `α₁ = 0.01` drifted to `L2/L1 ≈ 0.69` at 17.8M) — both pure Mamba-3 (separating shape from scale on `m15`'s lookahead drift) and with SWA/attention once `hybrid` is ready.
- **Space-stripped TinyStories ablation**:
  - Train a bare 2-stage `n32-s1enc2-dec2` on space-stripped TinyStories (no whitespace) to test whether pure-Mamba-3 H-Net discovers word/morpheme boundaries without explicit delimiters.
- Optional cheap `< 1M` completion without new code: extend `s2-n32-a003-mlp-s1enc2-dec2` from its 8000-step trunk to `14,400` (`4000 2400`, est. `~0.748` bpc) + seed 1.

---

## 5. Operational Workflow (Proven in Batches 1–5)

1. **Always run a 150-step local smoke first** (`./smoke.sh <cfg> 150`): verifies `< 3600 MiB` process peak (`prof` peak + ~140 MiB), `chunks@` Fig-9 dynamics, and sane LR multipliers before spending cloud time.
2. **Screen at `3,230` steps (`2630 + 600`) before extending**: every ranking at 3230 in Season 2 held cleanly at 5630 and 9600.
3. **Measure every leaf with `cprobe.sh` + `bclass.py [--s1]`**: never judge boundary quality by eyeballing a single line; track eager / pre-space / lookahead / mid-word percentages and per-mention split trends across all 13 probe texts.
4. **Keep cloud queues balanced**: on Kaggle `T4 × 2`, pack equal-length lines (e.g., 4 screens in ~2.2 h, or two 9600 ladders in ~2.85 h); on Colab, use `colab/qpush.py` (with Drive auto-unassign, or `colab stop` immediately after download).
