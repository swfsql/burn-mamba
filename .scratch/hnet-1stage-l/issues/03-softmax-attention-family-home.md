# 03: Where the softmax attention family lives

Type: grilling

Status: resolved

Blocked by: 02

Map: `../map.md`

## Question

Which crate holds the softmax attention family? Which crate holds the shim
around Burn, if there is one?

- The family can start in burn-mamba. A new family crate is another option.
  burn-stack stays block-agnostic (burn-stack ADR-0002).
- A small shim around a Burn part can go in burn-stack.
- The answer must let a later layer stack mix softmax attention layers with
  Mamba layers. It must not make the two families compete as arms of one enum.

## Answer

burn-mamba holds the family. No shim goes to burn-stack. ADR-0013 records
the home, and ADR-0014 records the rule for each shim over Burn.

### Home

- **Crate and module.** burn-mamba, in `src/softmax_attention/`, outside
  `src/family/`. The feature is `softmax-attention = []`, and it is in
  `default`. It does not need `autodiff`, because the family uses
  `module::attention` of Burn and has no custom backward. The feature does not
  forward to burn-stack, like `mamba1`. burn-mamba-example forwards it.
- **A type of its own.** The block, its cache and its config implement
  `Block`, `CausalBlock` and `BlockConfig` directly. The family is not an arm of
  `MambaBlock`, and `MambaBlock`, `MambaCache` and `MambaBlockConfig` do not
  change. hnet_1stage_L is `HNet<Mamba side, softmax attention>`
  (ADR-0009 already lets the main stack hold another family). A later
  mechanism that mixes families in one layer stack takes the block as a plain
  type. That mechanism stays in the fog of the 2-stage model.
- **No packed rows.** The family does not override `block_forward_packed`. An
  H-Net takes no packed rows (`examples/hnet-stories/training.rs:142`).
- **Scope lines.** The spec changes the scope lines of `AGENTS.md:3`,
  `src/lib.rs:1` and `README.md` in the same change that adds the family.

### The rotation of Mamba-3 and the rotary position embedding stay apart

- The **rotation** of Mamba-3 is a factor of the state transition, with a
  data-dependent angle. The **RoPE trick** moves it into B and C. The **rotary
  position embedding** turns q and k by a fixed angle for each position. These
  are different things (`M3/structure/methods_complex.tex:62`–`80`). The two
  families share no code.
- Ticket 02 named `apply_rope` as a candidate shim for burn-stack. That is
  withdrawn. `apply_rope_partial` with halves pairs `n` with `n + state_rank/2`,
  so it is also the wrong layout for goombalab, which pairs `n` with `n + 24`
  inside the first 48 dims.
- **Rename.** The spec renames the RoPE-trick code: `mamba3::rotation::rope`
  becomes `rope_trick`, `apply_rope` becomes `apply_rope_trick`, and
  `apply_rope_partial` becomes `apply_rope_trick_partial`. The locals (`x_rope`,
  `x_h1_rope`, `b_rope`, …) and the prose that names our rotation "RoPE"
  change too. `wrap_angle` moves to `rotation/mod.rs`. The quoted source words
  (`rope_fraction`, `num_rope_angles`, the "RoPE" of the paper) do not change.

  The public paths break, so the first commit bumps the minor version. The
  rename is one ticket with no change of behavior. It can land before the
  attention work.

### Burn first, then the contracts (ADR-0014)

- **Pairing.** The default is the interleaved pairing of Burn's
  `RotaryEncoding`. burn-mamba-example gets the halves pairing of goombalab with
  a permutation of the rows of Wq and Wk at load time (ticket 01). The family
  has no pairing option.
- **Rotary width.** A config field. Its default rotates the whole head dim, as
  Burn does. burn-mamba-example sets 48.
- **Start of each row.** The cache holds the start of each row: the count of
  real tokens that the row consumed. The start is a `[batch]` tensor, and
  there is no scalar path. A padded position does not move the start, so the
  next window or step ignores the padding. Rows of one batch have different
  starts in hnet-stories training (`examples/hnet-stories/training.rs:144`), in
  the main stack of each H-Net (each row has its own count of chunks), and in
  the contract `padded_rows_equal_each_row_alone`.
- **Attention capacity.** A run-time setting, not a property of the model. No
  weight depends on it. A full KV cache is an error by default. Burn has no
  sliding-window attention (`burn-nn/src/modules/attention/` holds only `mha`,
  `cross_attention` and the masks), so the **sliding window** is an opt-in
  setting of the family, and it is part of this spec. With a sliding window,
  the attention capacity is its size.
- **Causal mask.** The block comes in two forms: with the causal mask
  (`Block` + `CausalBlock`) and without it (`Block` only, with no step). Because
  of burn-stack ADR-0011, the choice is at the type level.
- **Cache.** The cache of the block holds the KV cache and the start of each
  row, and possibly a rotary table (ticket 04).

### Tests

- burn-mamba: the block contracts on the default config and on a config with a
  rotary width. One test checks that equal starts give the result of
  `RotaryEncoding::apply` of Burn.
- burn-mamba-example: one small test on random data. It checks only that the
  permutation of Wq and Wk gives the halves pairing on the first 48 dims.

### For ticket 04

- The source of the angles. Burn's table with `shift`: `shift` takes
  `&mut self`, `block_step` takes `&self`, and the starts of the rows drift
  apart with no bound. Or cos and sin from position × `theta` on the fly:
  `batch × width/2` per step. Positions in f32 are exact only up to 2²⁴, and
  `wrap_angle` can serve.
- A shift or a ring for the sliding window.
- The config shape and the field names.
- The form of the two types: a marker type parameter, or two types over shared
  internals.

### Domain model

- burn-mamba `GLOSSARY.md`: **Sliding window**, **Causal mask**, **KV cache**,
  **Attention capacity**.
- burn-stack `GLOSSARY.md`: **Softmax attention** has no direction. **Cache**
  no longer avoids "KV cache".
- `docs/source-terms.md`: `window_size`, `rotary_emb_*`, `max_seqlen`, `MHA` and
  the `T` of `arch_layout`. `d_intermediate` already has an entry there
  (**Feed-forward**), and `GatedMlpConfig` of burn-stack uses the same name.
