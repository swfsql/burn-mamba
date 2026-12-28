# Tensor notation

A tensor name ends with a suffix that gives its shape, backed by shape
`assert`s. Such a name needs no extra comment. Comments can write a shape as
`_bhl` or `[...]`. Paper style (upper-case `A, B, C, H, Y, L, …`) belongs in
comments, never in code identifiers.

A lower-case letter is a base dimension (below). An upper-case letter is a
relation of base dimensions (offset, multiple or concatenation): `X` can be
`x±1` or `x*2`, and `XY` can be `x+y` or `x*y`. A letter in a formula can be a
paper symbol instead of a shape letter. For example, `hₜ` is the state while
`_bhl` still has `h` = `nheads`.

| Letter | Dimension | Paper | Python | Typical |
|---|---|---|---|---|
| `b` | `batch` | — | `batch` | varies |
| `s` | write-axis length (= `tokens`·`u`) | `T` | `seqlen` | varies |
| `t` | `tokens` = `s`/`u`, the read-axis length (Mamba-3) | `T` | `seqlen` | varies |
| `u` | `micro_steps` (Mamba-3) | — | — | 1 (stock) |
| `d` | `d_model` | `D` | `d_model` | 768, 1024 |
| `i` | `d_inner` = `expand`·`d_model` | `E·D` | `d_inner` | 2·`d_model` |
| `h` | `nheads` | `H` | `nheads` | `d_inner`/`per_head_dim` |
| `p` | `per_head_dim` | `P` | `headdim` | 64, 128 |
| `r` | `state_rank` | `N` | `d_state` | 64, 128, 256 |
| `m` | `mimo_rank` (Mamba-3) | `R` | `mimo_rank` | 1–8 |
| `n` | `nchunks` = `s`/`chunk_len` | — | `nchunks` | varies |
| `g` | `ngroups` | `G` | `ngroups` | 1 … `nheads` |
| `l` | `chunk_len` | `Q` (Mamba-2), `C` (Mamba-3) | `chunk_size` | 64 … 256 |
| `a` | `num_rotation_angles` (`complex_blocks`) | — | `num_rope_angles` | varies |
| `v` | `conv_dim` = `d_inner`+2·`ngroups`·`state_rank` (Mamba-2) | — | `conv_dim` | — |
| `k` | `conv_kernel` (Mamba-1/2) | — | `d_conv` | 4 |
| `c` | the attention capacity (softmax attention) | — | `max_seqlen` | 400 |
| `w` | the rotary width (softmax attention). It never means the sliding window. | — | `rotary_emb_dim` | 48 |

In the softmax attention family, three letters have another meaning:

- `l` is the row count `L` of the rotary table.
- `i` is half of the rotary width.
- `d` is the head dim in `k_bhcd` and in the other per-head tensors.

The `R` of the Mamba-3 paper is the `M` of our comments: both are `mimo_rank`.
A shape letter `R` is a relation of `r`, the state rank.

## Einsum subscripts

The subscripts of an operand in an `einsum!` call are the suffix letters of
its name: `einsum!("bnlhr,bnhpr->bnlhp", c_bnlhr, state_bnhpr)`. A label that
repeats inside one operand is a diagonal in einsum. So an operand whose suffix
repeats a letter for two different axes takes the subscripts below. The table
also gives the subscripts of the axes that have no letter in the table above.

| Axes | Suffix | Subscripts |
|---|---|---|
| Intra-chunk target and source positions | `ll` (`cb_bnhll`) | target `t`, source `l` |
| The same, with `chunk_len·mimo_rank` fused (shared kernels) | `TMLM`, `LM` (`cb_bnhTMLM`, `b_bnLMhr`) | target `T` = `t·m`, source `L` = `l·m` |
| Mamba-3 MIMO read rank and write rank | `mM` (`qk_dot_bnlhmM`) | read `m`, write `M` |
| Chunk-to-chunk state scan, each `nchunks + 1` | `NN` (`decay_chunk_bhNN`) | target `K`, source `N` |
| Token-band taps | `J` (`weight_btJh`) | `J` |

The names keep their suffixes. Only the subscripts change, for example
`einsum!("bnthr,bnlhr->bnhtl", c_bnlhr, b_bnlhr)` gives `cb_bnhll`. In a
subscript, `t` is the target position and not `tokens`.
