# 03: Hybrid stacks of Mamba and softmax attention

Repo: burn-mamba

Status: ready-for-agent

Blocked by: ../burn-stack/.scratch/hybrid-layers/issues/01-either-block-and-per-slot-caches.md, ../burn-stack/.scratch/hybrid-layers/issues/02-per-layer-block-configs.md

Spec: `../spec.md`

**What to build:** burn-mamba gives a hybrid stack: a layer stack whose real
layers hold a `MambaBlock` or a `CausalSoftmaxAttention`. It uses the
`EitherBlock` of burn-stack ticket 01 and the per-layer configs of burn-stack
ticket 02. This ticket adds the type aliases, two serializable configs, the tests
of a whole hybrid network and burn-mamba ADR-0016. The pin moves to burn-stack
0.54.0.

### Pin and version

- [ ] Move both `rev` values of burn-stack in `Cargo.toml` to the pushed commit of
  ticket 02. Follow "The burn-stack pin" of `docs/agents/issue-tracker.md`.
- [ ] Bump the version to `0.100.0`. The pin moves a burn-stack minor version.
- [ ] Fix each break that burn-stack 0.54.0 gives in this repo. For example,
  `src/padding/tests.rs` builds a `LayersBuilder` with `..LayersBuilder::new(2, block)`,
  and it must still compile. Fix the examples too.
- [ ] Move `examples/tiny-stories/training.rs` from
  `net.layers.real_layers[0].block.reset_align(..)` to
  `net.layers.reset_align(..)`. The value does not change for a stack of one
  family.

### Types and configs

- [ ] Add `src/family/hybrid.rs`, behind
  `#[cfg(all(feature = "softmax-attention", any(feature = "mamba1", feature = "mamba2", feature = "mamba3")))]`.
  Export its items from `src/family/mod.rs` and from the prelude of the crate.
- [ ] Add these type aliases:

  | Alias | Type |
  |---|---|
  | `MambaHybridBlock` | `EitherBlock<MambaBlock, CausalSoftmaxAttention>` |
  | `MambaHybridCache` | `EitherCache<MambaCache, SoftmaxAttentionCache>` |
  | `MambaHybridOptions` | `(MambaScanOptions, SoftmaxAttentionOptions)` |
  | `MambaHybridBlockConfig` | `EitherBlockConfig<MambaBlockConfig, CausalSoftmaxAttentionConfig>` |
  | `MambaHybridLatentNet` | `LatentNetwork<MambaHybridBlock>` |
  | `MambaHybridVocabNet` | `VocabNetwork<MambaHybridBlock>` |

- [ ] Add `MambaHybridLatentNetConfig { shape: LatentShape, blocks: Vec<MambaHybridBlockConfig> }`
  and `MambaHybridVocabNetConfig { shape: VocabShape, blocks: Vec<MambaHybridBlockConfig> }`.
  Each derives `Config` and `Debug`. Each has:
  - `init(device)`, through `LatentShape::init_of` or `VocabShape::init_of`,
  - `muon_plan()`, through `NetworkShape::muon_plan_of`,
  - an `impl ModelConfigExt`, as the other configs of `src/family/config.rs` have.
- [ ] Each struct doc states the rules: one config for each real layer (or one
  config for all), the variant selects the family, and the options are
  `(MambaScanOptions, SoftmaxAttentionOptions)`.
- [ ] Update the header of `src/family/block.rs`. It cites ADR-0009 for a mixed
  stack. It then cites ADR-0016.

### ADR and docs

- [ ] Write `docs/adr/0016-a-hybrid-stack-is-a-layer-stack-of-either-blocks.md`.
  Its decision: a hybrid stack is a `Layers<EitherBlock<MambaBlock, CausalSoftmaxAttention>>`,
  with one block config for each real layer. Its consequences:
  - it supersedes the consequence of ADR-0009 that a stack holds one family, and
    the sentence that the first block sizes each zero cache,
  - it settles the mixing decision that ADR-0013 left open,
  - each parameter path holds `Left` or `Right`, for example
    `layers.real_layers.2.block.Right.core.query.weight` and
    `layers.real_layers.0.block.Left.Mamba3.in_proj.weight`,
  - `MambaScanOptions` is still one value, so the `Left` layers of one stack hold
    one Mamba family,
  - a hybrid stack with an attention layer takes no packed rows and no gradient
    horizon,
  - `InitPolicy::default_residual_paths` does not name `core.output.weight`. So the
    default rescale does not reach the output projection of attention, but the
    rescale depth counts its branch. This holds before this ADR too. A later
    ticket decides the fix.
  - Give the considered options of burn-stack ADR-0016 by reference, and add the
    fourth arm of `MambaBlock` that ADR-0013 rejects.
- [ ] In ADR-0009, add one line under its consequences: "ADR-0016 supersedes the
  rule that a stack holds one family." Do not change its other text.
- [ ] Add an entry **Hybrid stack** to `GLOSSARY.md`: "A layer stack whose real
  layers hold blocks of more than one family."
- [ ] Update `docs/file-map.md` with `src/family/hybrid.rs` and
  `src/family/tests/hybrid.rs`.
- [ ] Update the scope lines of `AGENTS.md`, `src/lib.rs` and `README.md`: a stack
  can mix the Mamba families and softmax attention.

### Tests: block contracts

Seam "Block contracts" of `docs/agents/testing.md`.

- [ ] In `src/family/tests/block_contract.rs`, run each contract on two hybrid
  settings, behind the gate of `src/family/hybrid.rs`:
  - `MambaHybridBlockConfig::Left(MambaBlockConfig::Mamba3(m3()))`, with the
    options `(MambaScanOptions::Mamba3(scan), SoftmaxAttentionOptions::default())`
    and the tolerance `MAMBA3_TOL`. `scan` is
    `Mamba3ScanOptions::new(SsdPath::SerialRecalculated).with_chunk_len(Some(4))`.
  - `MambaHybridBlockConfig::Right(causal(16))` of
    `causal_softmax_attention_settings`, with the options
    `(MambaScanOptions::mamba3_default(), SoftmaxAttentionOptions::default())`
    and the tolerance `SOFTMAX_ATTENTION_TOL`.
- [ ] Each causal contract also runs on both settings.

### Tests: a hybrid network

Add `src/family/tests/hybrid.rs`, behind the gate of `src/family/hybrid.rs`.
Each comparison uses `dtype_tol(1e-4)`. If a comparison needs a larger
tolerance, record the measured difference under `## Comments`, and ask before
you raise it.

The network of the spec is a `MambaHybridVocabNetConfig`:

- `blocks = [M, M, T, T]`. `M` is `Left(MambaBlockConfig::Mamba3(m3()))` at
  `D_MODEL = 16`. `T` is `Right(CausalSoftmaxAttentionConfig::new(SoftmaxAttentionSettings::new(16, 2, 16, 32)))`:
  2 heads, a rotary table of 16 rows and an attention capacity of 32.
- `n_real_layers = 4` and `n_virtual_layers = Some((7, Schedule::Custom(vec![0, 1, 2, 0, 1, 0, 3])))`.
  The run order is `[M1, M2, T1, M1, M2, M1, T2]`.
- `mlp = Some(GatedMlpConfig::new(16, 32))` and
  `mlp_layers = Some(vec![false, false, true, true])`.
- The options are `(MambaScanOptions::Mamba3(scan), SoftmaxAttentionOptions::default())`,
  with the `scan` of the block contracts above.
- The sequence has 12 positions, so it fits in the rotary table and the
  attention capacity.

The tests:

- [ ] `a_hybrid_network_starts_each_layer_from_its_own_cache`. The variants of
  `net.layers.fresh_caches(2, &device)` are `[L, L, R, L, L, L, R]`.
- [ ] `a_hybrid_network_forward_equals_step_unrolled`. Both runs start from `None`
  caches. Compare the logits and the caches.
- [ ] `a_hybrid_network_splits_into_windows_through_the_caches`. A forward of 12
  positions equals a forward of 5 positions and then of 7 positions. Use the
  general path of attention (`read_kv_cache = true`).
- [ ] `a_hybrid_config_json_round_trip_keeps_the_network`. Round-trip the config
  through `config_to_json` and `MambaHybridVocabNetConfig::load_binary`. Load the
  record of the first network into the network of the parsed config. The logits
  are equal.
- [ ] `the_parameter_paths_of_a_hybrid_network_hold_the_variant`. The paths hold
  `layers.real_layers.0.block.Left.Mamba3.` and
  `layers.real_layers.2.block.Right.core.query.weight`.
- [ ] `the_muon_plan_of_a_hybrid_network_selects_each_weight_once`. Use
  `MuonPlan::describe` on the network:
  - exactly one spec selects each Mamba-3 projection of real layers 0 and 1,
  - exactly one spec selects each of `core.query.weight`, `core.key.weight`,
    `core.value.weight` and `core.output.weight` of real layers 2 and 3,
  - `mlp.fc1.weight` and `mlp.fc2.weight` exist on real layers 2 and 3 only, and
    exactly one spec selects each one,
  - no spec selects the embedding, the LM head or `flag_head`.
- [ ] `a_hybrid_network_takes_no_packed_rows`. `net.layers.reset_align(&options)`
  is `None`, and `forward_packed` panics with "takes no packed rows".
- [ ] `a_hybrid_network_refuses_a_gradient_horizon`. A config with
  `grad_horizon = Some(GradHorizon::last(2, 7))` panics at `init`.
- [ ] `the_attention_layers_of_a_hybrid_network_read_their_own_options`. A forward
  with `read_kv_cache = false` from fresh caches gives the same logits as a
  forward with `read_kv_cache = true`. From a warm cache, the two differ.

### Close

- [ ] Add `src/family/tests/hybrid.rs` to the row "Forward/step parity" of
  `docs/agents/testing.md`.
- [ ] Do a mutation run for each new test that did not fail first. Record each
  result under `## Comments`. Include these breaks:
  - `muon_plan` of a hybrid config calls `NetworkShape::muon_plan` with
    `blocks[0]`,
  - `init` of a hybrid config ignores `blocks` after the first config,
  - the options tuple swaps its halves in one test.
- [ ] Run `cargo test --lib -- --test-threads=1` and
  `cargo test --examples -j 1 -- --test-threads=1`.
- [ ] Run `cargo run --example reset-majority -- --training --inference`.
- [ ] The complete check passes: `./scripts/check.sh`. Each per-family build in it
  gives no warning.

## Context

This effort has three tickets. Each ticket changes one repo.

| Ticket | Repo | Blocked by |
|---|---|---|
| `../burn-stack/.scratch/hybrid-layers/issues/01-either-block-and-per-slot-caches.md` | burn-stack | none |
| `../burn-stack/.scratch/hybrid-layers/issues/02-per-layer-block-configs.md` | burn-stack | 01 |
| `.scratch/hybrid-layers/issues/03-hybrid-stack-integration.md` (this ticket) | burn-mamba | 01, 02 |

What the burn-stack tickets deliver:

- **Ticket 01.** `EitherBlock<A, B>` (`Left` and `Right`), `EitherCache<CA, CB>` and
  `EitherBlockConfig<CA, CB>`. The options are `(A::Options, B::Options)`.
  `Layers::fresh_caches` gives each virtual layer the fresh cache of its own
  real layer. `Layers::reset_align` gives `None` when a real layer gives `None`,
  else the least common multiple. `Layers::forward_packed` asserts it first.
- **Ticket 02.** burn-stack 0.54.0:
  - `LayersBuilder::blocks: Vec<C>`, `LayersBuilder::per_layer` and
    `LayersBuilder::d_model`,
  - the checks of the widths and of `Schedule::Custom` at the build,
  - `NetworkShape::mlp_layers: Option<Vec<bool>>` and
    `NetworkShape::residual_branches`,
  - `NetworkShape::layers_of`, `init_of` and `muon_plan_of`, and `build_of` and
    `init_of` on `LatentShape` and `VocabShape`,
  - a per-layer Muon plan, scoped with `.within("real_layers.{i}.")`,
  - burn-stack ADR-0016.

Facts and reasons from the design:

- **Why an either block, not a fourth arm of `MambaBlock`.** ADR-0013 rejects the
  arm, because it makes softmax attention compete with Mamba in one stack. The
  either block keeps `MambaBlock` as it is.
- **Why the configs derive `Config`.** The structs have no generic. Their field
  holds `EitherBlockConfig<..>`, which has the serde traits and a hand-written
  `Config`. `MambaBidiLayersConfig` holds `BidiBlockConfig<MambaBlockConfig>` the
  same way.
- **The step of attention.** `CausalSoftmaxAttention::step` uses the default
  options, so it reads the KV cache. A forward with `read_kv_cache = false` cuts
  the attention context of a warm cache on purpose.
- **The H-Net.** `HNetShape::init` still takes one config for each stage. A hybrid
  stage of the 2-stage H-Net is later work. `MambaHNetVocabNetConfig` does not
  change.
- **Memory.** The test network is small. Do not load a checkpoint in this ticket.

## Names that stay

| Name | What it is |
|---|---|
| `MambaBlock`, `MambaCache`, `MambaBlockConfig`, `MambaScanOptions` | The run-time choice between Mamba families. It is the `Left` variant of a hybrid block. |
| `MambaLatentNetConfig`, `MambaVocabNetConfig`, `MambaBidiLayersConfig`, `MambaHNetVocabNetConfig` | The configs of one family. They keep their `{ shape, block }` JSON. |
| `CausalSoftmaxAttention`, `SoftmaxAttention` | The attention blocks. `SoftmaxAttention` is not causal, so it is not in a hybrid stack. |

Write "hybrid stack" for a stack of more than one family. Do not write "mixed
model" or "hybrid model".

## Burn autodiff rules

These rules come from `../burn-stack/docs/burn/autodiff-semantics.md`.

- **§9.5, "Enum modules".** Each variant adds a segment to each parameter path.
  A hybrid path has two enum segments: `block.Left.Mamba3.in_proj.weight`. A
  record of one variant does not load into a layer of the other variant.
- **§9.3, and §11 trap 4.** The caches of a hybrid stack go through the
  `CacheTensors` of `EitherCache`, `MambaCache` and `SoftmaxAttentionCache`. Do
  not use `Module::map` on a cache.
- **§5.2, and §11 trap 11.** Burn permits one backward for each graph. A test that
  compares two runs builds two graphs.
- **§8, "Gradient checkpointing".** `cache_detach` lifts each tensor with the
  strategy of the first tensor of the traversal. The traversal of an either cache
  is the traversal of its variant, so nothing changes.

## Burn config rules

These rules come from `../burn-stack/docs/burn/config-semantics.md`.

- **§2, "What `#[derive(Config)]` generates".** A struct with no generic can derive
  `Config`, also when a field holds a generic type with the serde traits.
- **§1 rule 3, and §4.** The JSON must hold each field of the new configs.
  These configs have no older JSON. The old `{ shape, block }` configs do not
  change.
- **§1 rules 2 and 4, and §6 traps 2 and 3.** Add no `#[serde(...)]` attribute. Do
  not derive `Clone`, `Serialize` or `Deserialize` beside `Config`.
- **§1 rule 5, and §5.** Round-trip the config with `config_to_json` and
  `load_binary`.

## References

- `docs/adr/0009-family-choice-at-the-block.md` and
  `docs/adr/0013-burn-mamba-also-hosts-softmax-attention.md`.
- `../burn-stack/docs/adr/0016-a-layer-stack-mixes-blocks-through-an-either-block.md`
  (from ticket 02).
- `GLOSSARY.md` and `../burn-stack/GLOSSARY.md`: **Real layer**, **Virtual
  layer**, **Either block**.
- Code to copy: `src/family/config.rs` (a `{ shape, block }` config and its
  `ModelConfigExt`) and `src/family/block.rs` (the gates of the families).
- Tests to copy: `src/family/tests/block_contract.rs` (the settings and their
  tolerances), `src/family/tests/optim.rs` (a Muon report) and
  `src/padding/tests.rs`.
- `../burn-stack/src/reference/tests/either.rs` and
  `../burn-stack/src/reference/tests/per_layer.rs` (from tickets 01 and 02).
- Seams in `docs/agents/testing.md`: "Block contracts" and "Forward/step parity".

## Comments
