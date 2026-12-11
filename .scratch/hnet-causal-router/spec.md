# Causal end-marking router, bidirectional forward and optional decoder for 1-D H-Net

## Problem Statement

The 1-D H-Net in burn-stack marks only chunk starts through a cosine router that
forces a chunk start at position 0. To close a chunk at position `t − 1`, the
router must first read position `t`. This one-position lag withholds the closed
chunk from the inner H-Net when the decoder predicts the first token of the next
chunk. It also forces every sequence to keep position 0.

Four limits also block upcoming experiments on text and 1-D image hosts:

- The stage router uses only adjacent-position cosine distance. It offers no
  single-position predictor router and no learnable initial smooth vector before
  the first chunk end.
- `HNet::forward` requires `CausalBlock`, so a bidirectional block cannot run
  inside a 1-D H-Net forward pass.
- Every stage requires a decoder. An encoder-only H-Net (such as a causal
  classifier) has no forward path to the main stack and no task gradient path to
  the router.
- The public routing mask field still uses the retired name `chunk_boundary_bs`
  instead of the glossary terms chunk start, chunk end and kept position.

## Solution

Extend the 1-D H-Net in burn-stack (minor version 0.51.0) and update burn-mamba
to adopt the new pin and expose routing controls in `hnet-stories`:

- Add a paired routing mode (`Start` default, `End` zero-delay) per ADR-0014 so
  both modes keep the marked position with zero latency in the step.
- Add a per-stage router kind (`Cosine` default, `Predictor` single linear layer
  with sigmoid). This isolates cosine routing and leaves room for richer
  predictors later.
- Add optional learnable initial smoothing (`z̄_0`) and optional `force_last` at
  the last real position of a finite forward. Also add optional forced chunk end
  on the last start embedding.
- Rename the public routing mask field to `kept_bs` and align docs and source
  term mappings with the glossary.
- Relax `HNet::forward` to `Block` while keeping `HNet::step` on `CausalBlock`
  (ADR-0015).
- Make the stage decoder optional (all-present or all-absent across stages). Add
  `HNet::forward_main` for both full and decoder-less H-Nets, plus a
  configurable downsampler gradient path.

## User Stories

1. As a model author, I want `Start` routing mode as the default, so that
   existing configs keep identical numerical behavior.
2. As a model author, I want `End` routing mode without forcing position 0, so
   that chunks close at their chunk end with zero latency.
3. As a model author, I want one paired routing mode for chunk edge and kept
   position, so that I cannot misconfigure a one-position delay.
4. As a model author, I want exact forward-versus-step parity in `End` mode
   across masked and gathered steps, so that streaming matches training.
5. As a model author, I want `End` mode to read an initial smooth vector `z̄_0`
   before the first chunk end, so that early positions stay defined.
6. As a model author, I want an option for a learnable `z̄_0` initialized to
   zero, so that I can test learned initial context.
7. As a model author, I want a stage with zero kept positions to skip the inner
   H-Net, so that router collapse does not crash runs.
8. As a model author, I want a per-stage router kind (`Cosine` or `Predictor`),
   so that I can compare cosine routing against a linear predictor.
9. As a model author, I want `Predictor` initialized at probability 0.5 with an
   empty router cache, so that it carries no unused step state.
10. As a model author, I want `force_last` to close the last real position of
    each row, so that padded classifiers always close their final chunk.
11. As a model author, I want `force_end_on_start` on `HNetVocabShape`, so that
    the first real token after start embeddings already sees inner context.
12. As a model author, I want `forward_opened` and `prime` plus `step` to match
    under `force_end_on_start`, so that training and sampling agree.
13. As a model author, I want the routing mask field named `kept_bs`, so that
    code and logs match the glossary terms.
14. As a model author, I want `fractions` and `ratio_loss` to omit any forced
    position 0 in `End` mode, so that ratio loss stays accurate.
15. As a model author, I want new router and `z̄_0` parameters on the fallback
    optimizer, so that Muon updates only layer-stack matrices.
16. As a model author, I want `HNet::forward` to accept any `Block`, so that a
    bidirectional block can run inside a 1-D H-Net.
17. As a model author, I want decoder-less stages, so that an encoder-only H-Net
    allocates no unused decoder weights.
18. As a model author, I want `init` to reject mixed decoder presence across
    stages, so that impossible upsample shapes fail fast.
19. As a model author, I want `HNet::forward_main` to return main-stack outputs
    and padding, so that a classifier can read the last real chunk.
20. As a model author, I want `HNet::forward_main` to run on full H-Nets too, so
    that training can use an auxiliary decoder skipped at inference.
21. As a model author, I want selectable downsampler gradient paths on
    decoder-less stages, so that task gradients reach the router without a
    decoder.
22. As a model author, I want `HNet::forward` and `HNet::step` to panic on a
    decoder-less H-Net, so that invalid full-U-Net calls fail clearly.
23. As a burn-mamba user, I want `hnet-stories` updated to burn-stack 0.51.0 and
    routing flags, so that I can run `Start` and `End` Mamba experiments.

## Implementation Decisions

- **Paired routing mode (ADR-0014).** Add a serializable `RoutingMode` enum
  (`Start` default, `End`) on the stage shape. Both modes keep the marked
  position with zero delay. `Start` forces `p_0 = 1.0` on a fresh row. `End`
  does not. Downsampling, upsampling, EMA smoothing and both step modes keep
  their existing algorithms.
- **Per-stage router kind.** Add a serializable `RouterKind` enum (`Cosine`
  default, `Predictor`) on the stage shape. `Cosine` keeps the identity `q_proj`
  and `k_proj` projections and adjacent-position state. `Predictor` uses a
  single bias-enabled linear layer (`d_model` to 1) plus sigmoid, zero-init for
  initial probability 0.5. Its router cache holds no tensors and joins cache
  traversal cleanly.
- **Initial smooth vector and forced chunk ends.** Add `learnable_init_smooth`
  (default `false`) and `force_last` (default `false`) on the stage shape. When
  `learnable_init_smooth` is true, each stage holds a learnable 1-D vector
  initialized to zero as the fresh-row carry `z̄_0`. When `force_last` is true,
  `forward` and `forward_main` force `p = 1.0` at the last real position of each
  non-empty row. On the vocab shape, add `force_end_on_start` (default `false`).
  `init` checks that it has at least one start embedding and `End` mode on stage
  0. Both `forward_opened` and `prime` force `p = 1.0` on the last start
  embedding at stage 0 so their outputs and caches match.
- **Glossary alignment and minor version bump.** Rename
  `Routing::chunk_boundary_bs` to `Routing::kept_bs`. Update headers, comments
  and source-term mappings to use chunk start, chunk end and kept position. Bump
  burn-stack from 0.50.0 to 0.51.0.
- **Bidirectional 1-D forward (ADR-0015).** Split the `HNet` impl blocks so
  `forward`, `forward_main` and `zero_caches` require only `E: Block, M: Block`.
  Keep `step` on `E: CausalBlock, M: CausalBlock`.
- **Optional decoder.** Change the stage shape's `decoder` field to
  `Option<NetworkShape>`, keeping a helper constructor for two-stack stages.
  `init` enforces that either every stage has a decoder or none does. When
  stages have no decoder, skip decoder stacks, decoder norms and residual
  projections, and store an empty decoder cache list per stage.
- **Main-stack forward (`HNet::forward_main`).** Add `HNet::forward_main`
  returning main-stack outputs, optional right-padding mask, caches and
  per-stage routing. If a stage produces zero kept positions, return a
  zero-length inner sequence cleanly. Calling `HNet::forward` or `HNet::step` on
  a decoder-less H-Net panics with a clear message.
- **Downsampler gradient path for decoder-less stages.** Add a serializable
  `DownsampleGrad` enum on the stage shape: `None` (default), `ScaleKeptSte`,
  and `SmoothDownsampled`. `ScaleKeptSte` multiplies gathered encoder vectors by
  `STE(P_k)` before the inner H-Net. `SmoothDownsampled` runs the existing
  chunked EMA smooth over gathered encoder vectors before the inner H-Net,
  reusing the stage smooth carry. Both run on the downward path so every stage
  of a multi-stage encoder-only H-Net receives router gradients.
- **Muon plan.** Keep `Predictor` projections and learnable `init_smooth` on the
  fallback optimizer. Omit absent decoders from the plan when `decoder` is
  `None`.
- **burn-mamba adoption.** Move both burn-stack pins to the pushed 0.51.0
  commit. Migrate `chunk_boundary_bs` to `kept_bs`, and add CLI/config flags for
  routing mode and router kind in `hnet-stories` with unchanged defaults.

## Testing Decisions

Good tests exercise external container behavior through public APIs. They check
invariants against definitions (parity, cache carry, padding isolation, gradient
flow and plan contracts) rather than internal helpers.

- **Primary seam: H-Net module tests over `RefBlock`.** Test `Start`, `End` with
  `Cosine`, and `End` with `Predictor`. Check forward-versus-step parity
  (outputs, caches, `kept_bs` masks and gradients) across both step modes. Check
  windowed carry, padded rows matching unpadded rows, zero-chunk skip with zero
  and learnable `z̄_0`, `force_last` on padded rows, and `force_end_on_start`
  parity between `forward_opened` and `prime` plus `step`. Check decoder-less
  `forward_main`, all-or-none decoder panics, `forward`/`step` panics without
  decoders, and non-zero router gradients under `ScaleKeptSte` and
  `SmoothDownsampled`. Check `fractions`, `ratio_loss` and `MuonPlan` coverage.
- **Container seam: forward-only `RefBlock` tests.** Run `HNet::forward` and
  `HNet::forward_main` over `ForwardOnlyBlock` (`Block`, not `CausalBlock`) and
  `BidiBlock<RefBlock>` to prove the relaxed `Block` bound holds. Check
  `MuonPlan` fit as well.
- **Consumer seam: burn-mamba family and example tests.** Check
  `MambaHNetVocabNet` config round-trip and forward-versus-step parity in `End`
  mode (`Cosine` and `Predictor`) on a real Mamba family. Check that
  `hnet-stories` builds and passes example tests against the 0.51.0 pin.
- **Prior art:** existing H-Net parity, gradient and Muon tests in burn-stack,
  forward-only `RefBlock` container tests, and Mamba H-Net family tests in
  burn-mamba. Any test that cannot fail first due to signature changes gets a
  mutation check recorded in its ticket.

## Out of Scope

- Wiring H-Net into `mnist-class` or `mnist-ae` (separate follow-up spec and
  tickets after burn-stack 0.51.0 lands).
- Training-quality comparisons of `Start` versus `End` on `hnet-stories` or
  `mnist-class` (measured by GPU runs, outside unit test seams).
- Direction 2: non-local 2D grouping (`Block`-only module, ADR-0015).
- DTP / FLEXITOKENS chunk-mean pooling, SOMBRERO CAB surprisal loss, Bolmo
  512-way decode head, delayed variant (B), and richer multi-layer predictor
  routers.
- Changing `residual_proj`'s default bias or dtype in `HNetStage` (kept so
  existing `Start` checkpoints stay numerically identical).

## Further Notes

- Research background, figure checks and source citations live in
  `../burn-stack/.scratch/hnet-causal-router/research.md`.
- Domain vocabulary and architectural trade-offs live in
  `../burn-stack/GLOSSARY.md`, ADR-0014 and ADR-0015.
- Follow the multi-repo workflow in `docs/agents/issue-tracker.md`. Each ticket
  changes one repo, and burn-stack tickets live under
  `../burn-stack/.scratch/hnet-causal-router/issues/`.
