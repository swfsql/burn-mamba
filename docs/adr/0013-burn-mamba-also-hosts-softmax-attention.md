# burn-mamba also hosts the softmax attention family

The softmax attention family lives in burn-mamba, in `src/softmax_attention/`,
behind the feature `softmax-attention`. A new family crate was the other
option. But burn-mamba-example and hnet-stories already depend on burn-mamba,
and the family uses the same patterns as the Mamba families: padding, spec
checks and cache traversal. A new crate adds a third repo and a third pin to
each change, and it has one family and no other consumer. The goal past
pretrained `hnet_1stage_L` is to train hnet-stories on hybrid stacks, which
mix softmax attention layers with Mamba layers.

The block is a type of its own, with its own cache and config, and it
implements `Block`, `CausalBlock` and `BlockConfig` directly. It is not an arm
of `MambaBlock` (ADR-0009). That enum chooses between Mamba families at run
time, and a fourth arm would make softmax attention compete with Mamba in one
stack. An H-Net with Mamba stages and a softmax attention main stack is
`HNet<E, M>` with two families, which ADR-0009 already permits. How a layer
stack mixes families is a later decision. It takes this block as a plain type.

## Considered Options

- **A new family crate**: the reasons are above. A later move is one module and
  one dependency line. Record paths follow field names, not crates, so a move
  does not change them.
- **burn-stack**: its code is block-agnostic (burn-stack ADR-0002).
- **A fourth arm of `MambaBlock`**: the reasons are above.

## Consequences

- No code is shared between the softmax attention family and the rotation of
  Mamba-3. The **rotation** is a factor of the state transition, with a
  data-dependent angle. The **rotary position embedding** turns q and k by a
  fixed angle for each position. The RoPE-trick code of Mamba-3 has `rope_trick`
  in its names, so that no reader mixes the two.
- The family adds no shim to burn-stack.
- The feature is `softmax-attention = []`. It does not need `autodiff`, because
  the family has no custom backward. It uses `module::attention` of Burn.
- ADR-0002 stays true: Mamba-specific code stays in this crate. This crate now
  also holds a family that is not Mamba.
