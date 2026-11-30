# A block reads its sizes from its spec

Each Mamba block keeps one block spec: its sizes and its settings, apart from its
parameters. The config computes the spec, and the block keeps it as one
`#[module(skip)]` field. Each formula of a size or of a count has one home. A
formula whose inputs are only on the config stays on the config, for example
`expand · d_model`. Each other formula is a method of the spec. The block reads
each size from its spec, not from the shape of a parameter.

The parameters also carry the sizes. So the block checks its spec against them,
and an unexpected shape fails fast:

- Each place in the code that reads the shape of a parameter asserts that shape
  against the spec. It reads the shape with `.dims()`, so the draw order of the
  lazy parameters stays the same.
- A full check runs at the end of `init` and at the start of each forward and
  `step`. It compares each fact of the spec with one parameter that carries it,
  and the width of `in_proj` with the spec. It reads `Param::lazy_shape`, so it
  draws no lazy parameter.
- `spec()` runs each check of `init`. So an invalid config fails at the first
  read of its spec.

The cost: a block that a caller edits by hand, for example in a test, must edit
its spec and its parameters together.

## Considered Options

- **Each size from the shape of a parameter**:
  - An untie choice tiles a parameter along one axis. On a tiled Mamba-3 block,
    `nheads()` reads `d_h` and gives `nheads · n` with no error. burn-stack runs
    each block through `Layer::application`, so its own calls see one copy. A
    direct call does not.
  - The config and the block compute the same counts in two places. A new option
    of the plant then changes both places.
  - No parameter carries a setting such as the tap pattern or the gain. So the
    block also keeps fields, and it has two sources of facts.
- **The block keeps its whole config**:
  - The config holds values that only `init` reads, for example `dt_min`,
    `kalman_kappa_init` and `has_proj_bias`. After training or a load, these
    values do not describe the block.
- **A spec of the sizes only**:
  - `tap_pattern_spec`, `rotation_spec` and the in-projection layout read sizes
    and settings together. With this option, they read two sources.
- **A check that knows the tiling**: the check reads the untie list of the spec,
  and it accepts a whole multiple along the untied axis.
  - The block does not know the count of applications, so this check is weaker.
    burn-stack never calls a tiled block.

## Consequences

- A call on a block that an untie choice tiled panics at its first read of a
  size. The message says that a tiled block runs only through
  `Layer::application`.
- A saved record stays the same. A Burn record holds only the tensor parameters,
  and the spec is not a parameter.
- The sizes and the settings of a block are fields of its spec, not of the block.
