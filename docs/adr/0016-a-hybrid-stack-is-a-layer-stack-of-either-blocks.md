# A hybrid stack is a layer stack of either blocks

A hybrid stack is a layer stack whose real layers hold blocks of more than one
family. In this crate, it is a
`Layers<EitherBlock<MambaBlock, CausalSoftmaxAttention>>`, with one block
config for each real layer. `EitherBlock` and the per-layer configs come from
burn-stack (burn-stack ADR-0016). A `Left` real layer holds a `MambaBlock`, and
a `Right` real layer holds a `CausalSoftmaxAttention`. `MambaBlock` stays as it
is, so softmax attention does not compete with Mamba in that enum.

`src/family/hybrid.rs` holds the type aliases (`MambaHybridBlock`,
`MambaHybridCache`, `MambaHybridOptions`, `MambaHybridBlockConfig` and the two
networks) and the configs `MambaHybridLatentNetConfig` and
`MambaHybridVocabNetConfig`. Each config is the pair `{ shape, blocks }`, and it
derives `Config`, because the struct has no generic. The options of a hybrid
stack are the pair `(MambaScanOptions, SoftmaxAttentionOptions)`. Each layer
reads the half of its variant.

## Considered Options

- **The options of burn-stack ADR-0016**: that ADR gives each option and its
  reasons. Examples are a concrete hybrid enum in each family crate, trait
  objects and a stack generic over a list of block types.
- **A fourth arm of `MambaBlock`**: ADR-0013 rejects it. The enum chooses
  between Mamba families at run time, and a fourth arm would make softmax
  attention compete with Mamba in one stack.

## Consequences

- This ADR supersedes the consequence of ADR-0009 that a stack holds one
  family. It also supersedes the rule there that the first block sizes the
  fresh cache of each virtual layer. Each virtual layer starts from the fresh
  cache of its own real layer.
- It settles the decision that ADR-0013 left open: a layer stack mixes
  families through an either block.
- Each parameter path of a block holds `Left` or `Right`, for example
  `layers.real_layers.2.block.Right.core.query.weight` and
  `layers.real_layers.0.block.Left.Mamba3.in_proj.weight`. A record of one
  variant does not load into a layer of the other variant.
- `MambaScanOptions` is still one value. So the `Left` layers of one stack hold
  one Mamba family. A stack with two Mamba families panics at its first
  `forward`.
- Softmax attention takes no packed rows and refuses a gradient horizon. So a
  hybrid stack with an attention layer takes no packed rows and no gradient
  horizon.
- `InitPolicy::default_residual_paths` does not name `core.output.weight`. So
  the default rescale does not reach the output projection of softmax
  attention, but the rescale depth counts its branch. A stack of softmax
  attention alone has the same gap. A later ticket decides the fix.
- An H-Net can also hold hybrid stacks. `MambaHybridHNetVocabNetConfig` holds
  one list of block configs for each stack: the encoder and the decoder of
  each stage (an `HNetStageBlocks` of burn-stack), and the main stack. Each
  list follows the rule of `blocks`. The options of the hybrid H-Net are the
  pair `(MambaHybridOptions, MambaHybridOptions)`: the stacks of the stages,
  then the main stack. `MambaHNetVocabNetConfig` keeps one block config for
  each stage.
