# Hybrid H-Net: Mamba and softmax attention layers in the stacks of an H-Net

## Problem Statement

The hybrid-layers effort (`.scratch/hybrid-layers/`) gave a layer stack one
block config for each real layer, so one stack can hold Mamba layers and
softmax attention layers (`EitherBlock`, ADR-0016). The H-Net does not use it
yet. `HNetShape::init` (`../burn-stack/src/modules/hnet/shape.rs`) takes one
block config for each stage and one for the main stack. The config of a stage
builds every real layer of its encoder and of its decoder. ADR-0016 of both
repos and the hybrid-layers spec list "a hybrid stage of the H-Net" as later
work.

The `hnet-stories` research (`examples/hnet-stories/tmp/1m-b/`, gitignored)
needs that work now. Its 2-stage champion `s2-n32-a003-mlp-s1enc2-dec2`
(984,479 params, the example default) learns Cartesia-style eager `word␣│`
Stage-1 cuts. But no pure-Mamba-3 run shows in-context merging of a repeated
new name (Cartesia Part 1, Fig 11). The handoff of that season
(`tmp/1m-b/handoff.md`, Track A) names attention as the next lever: `Router₁`
reads only `Encoder₁`, and a lookup of an earlier mention is an induction-head
task.

The first experiment is a strict superset of the champion, with the `< 1M`
param ceiling relaxed for a clear A/B:

- each stage encoder gets one global causal attention layer, applied last,
- each stage decoder gets one global causal attention layer, applied first,
- the main stack gets one global causal attention layer in the middle of its
  6 applied Mamba layers.

A second layout mirrors it (the Cartesia order of `hnet_2stage_L`: attention
first in each encoder and last in each decoder). A later control fills the
same slots with Mamba layers of about the same param count.

The `--chunk-probe` of the example also cannot show Fig-11 merging at `N=3/2`:
each single-word probe name is one Stage-1 chunk from its first mention, so
Stage 1 has nothing to merge.

## Solution

Five tickets, in order. Each ticket changes one repo (or the gitignored
research tooling).

| # | Repo | Ticket | Delivers |
|---|---|---|---|
| 01 | burn-stack | `../burn-stack/.scratch/hybrid-hnet/issues/01-hnet-per-stack-block-configs.md` | `HNetStageBlocks<C>`, `HNetShape::init_of`, `HNetShape::muon_plan_of`, the same on `HNetVocabShape`: one block config list for each stack of an H-Net |
| 02 | burn-mamba | `issues/02-mamba-hybrid-hnet-config.md` | `MambaHybridHNetVocabNet`, `MambaHybridHNetVocabNetConfig` and the tests of a whole hybrid H-Net |
| 03 | burn-mamba | `issues/03-multiword-chunk-probe.md` | Probe stories with repeated multi-word entities in `--chunk-probe` |
| 04 | burn-mamba | `issues/04-hnet-stories-hybrid-model.md` | `hnet-stories` builds a hybrid H-Net. The defaults stay the pure-Mamba configs |
| 05 | research tooling | `issues/05-gen-py-attention-layouts.md` | `tmp/1m-b/gen.py` writes hybrid configs: attention slots, presets, attention settings |

Ticket 03 comes before ticket 04 on purpose. Ticket 04 changes the record
paths of the example network (each block gets a `Left` segment), so a binary
after ticket 04 cannot load the old checkpoints. A binary at ticket 03 can
probe the champion checkpoints with the new probe stories.

## User Stories

- As a researcher, I write a `model_config.json` whose stacks hold Mamba-3
  layers and causal softmax attention layers at chosen positions, and
  `hnet-stories` trains, samples and probes it.
- As a researcher, the default `hnet-stories` configs keep their param counts
  (984,479 and 998,776) and their layer order, so the champion stays the
  control arm.
- As a researcher, `gen.py` writes the champion plus attention layers with one
  key (`att=mirror` or `att=cartesia`), and later the Mamba control with the
  same slot syntax.
- As a researcher, `--chunk-probe` shows whether a repeated multi-word entity
  merges into fewer Stage-1 chunks over its mentions.

## Implementation Decisions

- **burn-stack API (ticket 01).** `HNetStageBlocks<C> { encoder: Vec<C>,
  decoder: Option<Vec<C>> }`. Each list holds one config for each real layer
  of its stack, or one config for all of them (the `LayersBuilder` rule).
  `HNetShape::init_of(&[HNetStageBlocks<CE>], &[CM], device)` and
  `muon_plan_of`. The current `init` and `muon_plan` stay, and they call the
  new methods with one-config lists. The change adds API and breaks nothing,
  so burn-stack keeps version 0.54.0.
- **burn-mamba config (ticket 02).** `MambaHybridHNetVocabNetConfig { shape:
  HNetVocabShape, stage_blocks: Vec<HNetStageBlocks<MambaHybridBlockConfig>>,
  main_blocks: Vec<MambaHybridBlockConfig> }`, and the network
  `HNetVocabNetwork<MambaHybridBlock, MambaHybridBlock>`. The options of the
  network are `(MambaHybridOptions, MambaHybridOptions)`: the stages, then the
  main stack. `MambaHNetVocabNetConfig` does not change.
- **The example (ticket 04).** `HNetStoriesConfig::model` becomes a
  `MambaHybridHNetVocabNetConfig`. The pure-Mamba defaults become hybrid
  configs whose blocks are all `Left`. A forward from fresh caches uses the
  fast path of attention (`read_kv_cache = false`): it is exact from an empty
  cache, and on cubecl a call with no mask can use a flash kernel. A forward
  from carried caches uses the general path.
- **No back-compatibility of old example JSON or checkpoints.** The old runs
  keep their tagged binaries (`tmp/1m-b/build.sh`). A loader for two formats
  would add code that only old runs need.
- **Attention capacity.** With no sliding window, the KV capacity `c` and the
  rotary rows `L` of a fresh cache must cover each call (a host assert
  `s ≤ c`). Early in training a stage can keep almost every position, so each
  stack takes the capacity of the outermost sequence. The example checks the
  capacity at start, and a CLI flag overrides it for long evaluations.

## Testing Decisions

- burn-stack: the H-Net seam ("One module alone", `src/modules/hnet/tests.rs`)
  with `EitherBlock<RefBlock, RefBlock>` stacks. Forward/step parity in both
  step modes, windows through the caches, padded rows, gradient parity, Muon
  scoping and the panics of the new checks. Tolerance `dtype_tol(TOL)`,
  `TOL = 1e-4`.
- burn-mamba: the forward/step parity seam, `src/family/tests/hybrid.rs`, with
  a whole hybrid H-Net of Mamba-3 and causal softmax attention. Tolerance
  `dtype_tol(1e-4)`.
- The example: `examples/hnet-stories/tests.rs` (the param counts of the
  defaults, a small hybrid config).
- Training quality has no test seam. Colab runs answer it after ticket 05:
  a 150-step smoke, then 3230-step screens. The local GPU runs no job of this
  effort.

## Out of Scope

- The runs themselves (smoke, screens, ladders, probes of new runs). They
  follow the workflow of `tmp/1m-b/handoff.md` §5, on Colab.
- A zero init of the attention output projection. `InitPolicy` does not reach
  `core.output.weight` (ADR-0016). A later ticket can add it if the runs ask
  for it.
- A sliding window. The mask of a windowed call is dense, so a window saves no
  memory here. The first runs use global attention.
- Back-compatibility of the example JSON and checkpoints (see above).
