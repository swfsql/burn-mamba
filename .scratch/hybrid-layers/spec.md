# Hybrid layer stacks: blocks of two families in one layer stack

## Problem Statement

A layer stack of burn-stack holds one block type and one block config. A model
author cannot build a stack that mixes Mamba layers and softmax attention
layers, for example 2 Mamba real layers `M1, M2` and 2 attention real layers
`T1, T2`, run as `[M1, M2, T1, M1, M2, M1, T2]` with
`Schedule::Custom(vec![0, 1, 2, 0, 1, 0, 3])`.

The 2-stage H-Net (`hnet_2stage_L`, layout
`["m4", ["T1m4", ["T26"], "m4T1"], "m4"]`) needs such stacks. ADR-0013 left the
mixing decision for later. ADR-0009 records that a stack holds one family.

These parts of burn-stack assume that each real layer has the same block:

| Part | Assumption | Effect on a mixed stack |
|---|---|---|
| `Layers::fresh_caches` (`src/modules/layers.rs`) | The view of `real_layers[0]` sizes the cache of each virtual layer. | `forward`, `forward_packed` (also its origins), `step`, `prime` and `HNet::fresh_caches` give a Mamba cache to an attention layer. The layer panics. |
| `LayersBuilder::block: C` | One block config builds each real layer. | A mixed stack has no builder. |
| `LatentNetworkBuilder::init`, `VocabNetworkBuilder::init` | `self.layers.block.d_model()` | These break when the builder holds a list. |
| `NetworkShape::layers`, `init`, `muon_plan` and the shapes of the networks | One block config for each stack | A mixed stack has no shape method. |
| `NetworkShape::mlp`, `residuals_per_layer` | Each real layer has the feed-forward, or no real layer has it. | A stack with a feed-forward on some layers only has no config. The `InitPolicy` depth is wrong for it. |
| `LayerUntied::Norm2` in `Layer::init` | Each real layer has a feed-forward. | The build panics on a layer with no feed-forward. |
| `MuonPlan` specs | The specs match path substrings across the whole stack. | Two configs that give one path two column layouts collide. |
| `CausalBlock::reset_align` | A caller reads `real_layers[0]` (`examples/tiny-stories/training.rs`). | The caller gets the alignment of layer 0 only. |
| `Schedule::Custom` | No check | A short map panics on `unwrap`. An index past the real layers panics on an index, with no clear message. |

Burn 0.22.1 also has a limit: `#[derive(Config)]` writes `impl Config for Name`
with no generics. So a generic block config writes its `Config` parts by hand.

## Solution

The change spans two repos, in three tickets:

1. **burn-stack ticket 01.** A generic `EitherBlock<A, B>` (variants `Left` and
   `Right`) with `EitherCache` and `EitherBlockConfig`. The cache of each virtual
   layer comes from its own real layer. A new `Layers::reset_align` gives the
   alignment of the whole stack.
2. **burn-stack ticket 02.** `LayersBuilder` holds one block config for each real
   layer. `NetworkShape` gets a feed-forward mask, per-layer shape methods and a
   per-layer Muon plan. burn-stack moves to 0.54.0, and its ADR-0016 records the
   design.
3. **burn-mamba ticket 03.** Type aliases and configs for a hybrid stack of
   `MambaBlock` and `CausalSoftmaxAttention`. The pin moves, and burn-mamba
   ADR-0016 supersedes the single-family rule of ADR-0009.

## User Stories

### Build a hybrid stack

1. As a model author, I want one layer stack with Mamba real layers and softmax
   attention real layers, so that I can build hybrid models.
2. As a model author, I want a block config for each real layer, so that each real
   layer selects its family and its size.
3. As a model author, I want `Schedule::Custom` to run my real layers in any order,
   so that I can write `[M1, M2, T1, M1, M2, M1, T2]`.
4. As a model author, I want a clear panic when `Schedule::Custom` has the wrong
   length or an index past the real layers, so that I find the error at the build.
5. As a model author, I want a clear panic when two block configs give different
   `d_model` values, so that a width error does not reach a forward.
6. As a model author, I want a real layer that my schedule never runs to stay
   legal, so that the current behavior does not change.

### Run a hybrid stack

7. As a model author, I want `forward`, `step` and `prime` to start each virtual
   layer from the fresh cache of its own block, so that a call with no caches
   works.
8. As a model author, I want one options value for the whole stack, so that each
   layer takes the options of its own family.
9. As a model author, I want the forward of a hybrid stack to equal its step, so
   that training and decoding agree.
10. As a model author, I want `Layers::reset_align` for the whole stack, so that I
    place the resets of packed rows at an alignment that each layer accepts.
11. As a model author, I want a clear panic when a stack with an attention layer
    gets packed rows, so that I know which layer refuses them.
12. As a model author, I want a clear panic when a cache of the wrong family
    reaches a layer, so that a mixed-up cache list never runs.

### Configure the feed-forward

13. As a model author, I want a feed-forward on some real layers only, so that I
    can put it on the attention layers alone.
14. As a model author, I want old JSON configs with no mask to load unchanged, so
    that my saved configs keep working.
15. As a model author, I want the `InitPolicy` rescale to count the real
    residual branches, so that a masked stack starts at the right scale.
16. As a model author, I want `LayerUntied::Norm2` to untie the second pre-norm of
    each layer that has a feed-forward, so that a masked stack can untie it.

### Optimize a hybrid stack

17. As a model author, I want a Muon plan that scopes the specs of each real layer
    to that layer, so that two configs with one weight name never collide.
18. As a model author, I want the Muon plan of a hybrid network to select each
    block weight and each feed-forward weight once, so that no weight stays on
    AdamW silently.

### Save and load

19. As a model author, I want a JSON round trip of a hybrid config, so that I can
    save it and build the same network again.
20. As a model author, I want a record round trip of a hybrid network, so that I
    can save and load the weights.

## Implementation Decisions

### `EitherBlock` (burn-stack ticket 01)

- `#[derive(Module, Debug)] enum EitherBlock<A: Module, B: Module> { Left(A), Right(B) }`
  in a new burn-stack module `src/modules/either.rs`. The first step of ticket 01
  is a compile check of this derive. Burn 0.22.1 tests a generic enum module
  with one generic only.
- `#[derive(Clone, Debug)] enum EitherCache<CA, CB> { Left(CA), Right(CB) }`. Its
  `CacheTensors::zip_tensors` panics when the two variants differ.
- `Block::Options` is the bare tuple `(A::Options, B::Options)`. Each layer takes
  its half. One value then serves each layer of the stack.
- Each method of `Block` and `CausalBlock` dispatches on the variant of `self`. A
  cache or an origin of the other variant panics with a clear message.
- `reset_align` of a block gives the value of its own variant. Only the stack
  combines the values: `Layers::reset_align` gives `None` when a real layer gives
  `None`, else the least common multiple of each value.
- `Layers::forward_packed` asserts that `Layers::reset_align` is `Some`, before
  the loop. The message names the first real layer that gives `None`.
- `Layers::fresh_caches` makes one `application(0)` view for each real layer. It
  then makes the fresh cache of virtual layer `i` from the view of `real_idx(i)`,
  one call for each virtual layer.
- `EitherBlockConfig<CA, CB>` derives `Debug`, `Clone`, `serde::Serialize` and
  `serde::Deserialize`. It writes `impl Config {}` and `Display` by hand, as
  `BidiBlockConfig` does. The JSON is externally tagged, for example
  `{"Left": {"Mamba3": {...}}}`.
- `EitherBlockConfig::muon_projections` gives the specs of its variant with no
  scope. The per-layer plan of ticket 02 scopes them.

### Per-layer configs (burn-stack ticket 02)

- `LayersBuilder::block: C` becomes `blocks: Vec<C>`. `new(n, block)` stores one
  config, and the build uses it for each real layer. A new
  `per_layer(blocks)` sets `n_real_layers = blocks.len()`.
- `LayersBuilder::init` panics when the length of `blocks` is not 1 and not
  `n_real_layers`. It also panics when two configs give different `d_model`
  values. A new `LayersBuilder::d_model()` gives the shared width.
- `LayersBuilder::init` checks `Schedule::Custom`. The map length must equal the
  virtual layer count, and each index must be less than `n_real_layers`. A real
  layer that the map does not reach stays legal, and the docs say so.
- `NetworkShape` gets `mlp_layers: Option<Vec<bool>>`, default `None`. `None`
  keeps the current rule. `Some(mask)` needs `mlp`, and its length must equal
  `n_real_layers`. Real layer `i` has the feed-forward when `mask[i]` is `true`.
- `NetworkShape::residual_branches()` replaces `residuals_per_layer()`. It gives
  the sum over the virtual layers of 1, plus 1 when the real layer has a
  feed-forward.
- `LayerUntied::Norm2` unties the second pre-norm of each real layer that has a
  feed-forward. A stack with `Norm2` and no feed-forward on any layer still
  panics.
- New shape methods take one config for each real layer: `NetworkShape::layers_of`,
  `init_of` and `muon_plan_of`, and `build_of` and `init_of` on `LatentShape`
  and `VocabShape`. The methods that take one config do not change.
- `muon_plan_of` scopes the specs of real layer `i` with
  `.within("real_layers.{i}.")`, also its feed-forward specs. `real_layers.1.`
  is not a substring of `real_layers.10.`.
- burn-stack ADR-0016 records `EitherBlock` and the per-layer configs.

### Hybrid configs (burn-mamba ticket 03)

- Type aliases over `EitherBlock<MambaBlock, CausalSoftmaxAttention>`, with the
  config, the cache, the options and the two networks.
- `MambaHybridLatentNetConfig` and `MambaHybridVocabNetConfig` are
  `{ shape, blocks }`, with `blocks: Vec<MambaHybridBlockConfig>`. They derive
  `Config`, because the structs themselves have no generic.
- burn-mamba ADR-0016 supersedes the single-family rule of ADR-0009 and settles
  the mixing decision of ADR-0013.

## Testing Decisions

- burn-stack seam "Containers with `RefBlock`": a new
  `src/reference/tests/either.rs` (ticket 01) and per-layer tests (ticket 02).
  `EitherBlock<RefBlock, RefBlock>` shows the cache bug, because the variants
  differ.
- burn-stack seam "Block contracts": each contract on
  `EitherBlockConfig::Left` and `EitherBlockConfig::Right` of `RefBlockConfig`.
- burn-stack seam "The Muon plan": `src/reference/tests/muon.rs` checks the
  per-layer scopes.
- burn-mamba: the block contracts on a Mamba-3 setting and on a causal attention
  setting, each in an either block. A new `src/family/tests/hybrid.rs` checks a
  whole hybrid network.
- The tolerance is `dtype_tol(TOL)` with `TOL = 1e-4` in burn-stack, and
  `dtype_tol(1e-4)` in burn-mamba. Each ticket names its commands.

## Out of Scope

- **Per-stack layer lists in an H-Net.** `HNetShape::init` takes one block config
  for each stage, for both its encoder and its decoder. The 2-stage H-Net needs a
  list for each stack (`T1m4` and `m4T1`). This is later work for the 2-stage
  effort. The feed-forward mask of ticket 02 already reaches the stacks of an
  H-Net.
- **The residual rescale of attention.** `InitPolicy::default_residual_paths`
  names `out_proj.weight` and `mlp.fc2.weight`. The output projection of softmax
  attention is `core.output.weight`, so the default rescale does not reach it.
  The rescale depth still counts the attention branches. This holds before this
  change too. Ticket 03 records it in ADR-0016 of burn-mamba.
- **Packed rows through softmax attention.** The attention block has no packed
  forward, so a stack with an attention layer takes no packed rows.
- **A gradient horizon over softmax attention.** The attention block refuses a
  horizon, so a stack with an attention layer takes only `None`.
- **Mamba-2 and Mamba-3 in one stack.** `MambaScanOptions` is one value. A stack
  that mixes Mamba families in `MambaBlock` still panics.
- **Three or more block types.** They nest, for example
  `EitherBlock<EitherBlock<A, B>, C>`. No ticket adds a shorter form.

## Further Notes

- `#[derive(Module)]` on an enum adds the variant name to each parameter path
  (`docs/burn/autodiff-semantics.md` §9.5 of burn-stack). A hybrid path is, for
  example, `layers.real_layers.2.block.Right.core.query.weight`.
- A record of one variant does not load into a layer of the other variant. Burn
  reports the missing tensors.
- An unscoped union of two `ProjSpec` lists can select one weight twice. This
  design scopes each real layer, so it does not depend on what Burn does then.
