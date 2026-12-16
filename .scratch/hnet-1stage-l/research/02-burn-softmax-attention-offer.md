# 02: What Burn gives for softmax attention

Ticket: `../issues/02-burn-softmax-attention-offer.md`. Map: `../map.md`.
Ticket 01 answer: `../issues/01-goombalab-module-map.md`.

## Sources and pins

| Tag | Path | Pin check |
|---|---|---|
| `BN/` | `/shared/projects/burn/crates/` | Checkout is tag `v0.22.1` (`907ab111a`). burn-stack pins `burn = "0.22.1"` (`/shared/projects/burn-stack/Cargo.toml:83`), and its lock has `burn-nn`, `burn-tensor`, `burn-backend` 0.22.1 from crates.io (`Cargo.lock:643`, `:913`, `:1100`). **Match.** |
| `CK/` | `/usr/local/cargo/registry/src/index.crates.io-1949cf8c6b5b557f/cubek-attention-0.3.1/` | The lock pins `cubek`/`cubek-attention` 0.3.1 and `cubecl` 0.11.3 (`Cargo.lock:2144`, `:2163`, `:1636`). The local `/shared/projects/cubek` is `0.3.0-pre.3` (`f7a6a647`) and `/shared/projects/cubecl` is `0.11.0-pre.4` (`afe4c5d51`, branch `capture-tmp`). **No match**, so this note cites the registry copy of cubek-attention 0.3.1. |
| `BS/` | `/shared/projects/burn-stack/src/` | HEAD `98a6d65`. |
| `BM/` | `/shared/projects/burn-mamba/tmp/hnet-1stage-l/research-02/src/` | This worktree. |
| `MG/` | `/shared/projects/midi-gen/src/slice_ar/model/attention.rs` | |
| `GB/` | `/shared/projects/py/goombalab/hnet/` | |

Terms follow `/shared/projects/burn-stack/GLOSSARY.md`. Its entry **Cache**
says to avoid "KV cache", so this note says "the cache (keys and values)".

## Answer in short

1. **There is a portable attention op.** `burn::tensor::module::attention(q, k,
   v, mask, bias, options)` is a required method of the `ModuleOps` backend
   trait (`BN/burn-backend/src/backend/ops/modules/base.rs:938-966`). Every
   backend implements it. Its fallback is built from standard float ops
   (`BN/burn-backend/src/backend/ops/modules/attention.rs:14-85`). It fits
   burn-mamba ADR-0001: we call a Burn op and write no kernel.
2. **Training works on every backend, but always through the fallback.**
   `Autodiff` calls `attention_fallback::<Self>` (`BN/burn-autodiff/src/ops/module.rs:2023-2032`),
   so the backward goes through the composed ops and keeps the
   `[batch, heads, seq_q, seq_kv]` scores. cubek 0.3.1 has a flash backward
   (`CK/src/backward/launch/mod.rs:38`), but Burn 0.22.1 does not call it.
3. **The causal flag is bottom-right aligned** (`offset = seq_k − seq_q`,
   `attention.rs:96-110`). The flex and cubek paths use the same alignment. So
   `is_causal` is correct only when the keys are exactly "the past keys of the
   row and then the new keys". A cache with fixed capacity and a length for each
   row cannot use the flag. It needs a bool mask.
4. **The op has no window, no per-row length and no GQA.** The options are
   `scale`, `softcap` and `is_causal` only (`BN/burn-std/src/ops.rs:607-622`).
   Padding, the per-row cache length and a sliding window are bool masks that
   the family builds.
5. **burn-nn `MultiHeadAttention` and `MhaCache` are not usable.** They do not
   call the attention op. They have no hook for the rotary. They mask with
   `-1e4` and return the full weights. The cache grows by `cat`, has private
   fields, and needs the whole sequence again on each call (details below).
6. **burn-nn `RotaryEncoding` is not usable for the step.** Its `apply(x,
   start)` takes one host `usize` for the whole batch
   (`BN/burn-nn/src/modules/rope_encoding.rs:164`). The main stack of an H-Net
   has a different position on each row. It also panics past
   `max_sequence_length`, and it has no partial rotary.
7. **burn-mamba already has the rotation that we need.**
   `apply_rope(x, angles, rotate_pairwise)` (`BM/mamba3/rotation/rope.rs:69`)
   takes angles of any shape (so a position for each row) and does
   **half-split** (`rotate_pairwise = false`) or interleaved rotation. With
   it, goombalab's half-split rotary needs no row permutation of `Wq`/`Wk`.
8. **Shim scope.** A shim is small: build a bool mask from the lengths of the
   rows (with an optional window), write the new keys and values at the length
   of each row, and compute the angles from the positions. Everything else is
   `module::attention` unchanged.

## Decision table

| Burn part | Use | Why (contract that decides) |
|---|---|---|
| `module::attention` (op) | **Unchanged** for the score, softmax and value product, with `mask: Some(..)`, `is_causal: false` and `scale: None`. `is_causal: true` only on the fast path of a forward from the zero cache with no padding. | Same op for the forward and the step, so the forward equals the step unrolled up to a float tolerance. Portable on every backend, and autodiff works (fallback). |
| `AttentionModuleOptions::is_causal` | **Shim** (replace with a bool mask) whenever there is a cache with capacity or a pad | Bottom-right alignment uses the shape, not the length of each row (`attention.rs:98`). |
| `AttentionModuleOptions::scale` | **Leave `None`** | The default `1/√head_dim` is the goombalab scale (`1/√96`, ticket 01). On cubecl, a `Some` scale forces the fallback (`BN/burn-cubecl/src/ops/module.rs:332`). |
| bool `mask` argument | **Unchanged**, expanded to the full `[b, h, q, k]` shape | The trait documents the full shape (`base.rs:946-947`). A broadcast mask has an open cubecl flash bug (#4778, `BN/burn-backend-tests/tests/tensor/float/module/attention.rs:583-593`). |
| `attn_bias` | **Do not use** | It forces the fallback on cubecl and tch (`burn-cubecl/src/ops/module.rs:332`, `burn-tch/src/ops/module.rs:496`). No hnet use. |
| `nn::MultiHeadAttention` | **No** | No rotary hook, no call of the attention op, `-1e4` masking, dropout 0.1 by default (`BN/burn-nn/src/modules/attention/mha.rs:24-30`, `:287-324`). Separate Q/K/V `Linear`s and not a fused `Wqkv`. |
| `nn::MhaCache` / `TensorCache` | **No** | Grows by `cat` (`BN/burn-nn/src/modules/cache/autoregressive.rs:21-28`), so the shape changes at each step and `HNet::step`'s `mask_where` fails. Private fields and no `Clone` (`mha.rs:338-348`), so no `CacheTensors`. It caches the query and the output too, and needs the whole input sequence on each call (`autoregressive.rs:22-25`). |
| `nn::generate_autoregressive_mask` | **No** (trivial) | `tril_mask` with batch expand only (`mask.rs:11-18`). Fixed `[seq, seq]` square, no per-row length. |
| `nn::RotaryEncoding` | **No** for the block (it can stay a test oracle) | Host `start` for each call, panics past the table, interleaved only, `&mut self` shift (details below). Use `apply_rope` (burn-mamba) or a copy. |
| cubek flash kernels | **Indirect only** (through the op, with `dev-autotune`) | Without the `autotune` feature, cubecl uses the fallback (`BN/burn-cubecl/src/kernel/attention/base.rs:34-44`). Calling cubek directly breaks ADR-0001. |

## The attention op in detail

**Signature.** `module::attention(query [b,h,q,d], key [b,h,k,d], value
[b,h,k,dv], mask: Option<[b,h,q,k] Bool>, attn_bias: Option<[b,h,q,k]>,
options) -> [b,h,q,dv]` (`BN/burn-tensor/src/tensor/module.rs:794-831`). `true`
in the mask means "masked out". Q, K and V have the same number of heads, so
there is no GQA (burn-stack has `gqa_expand_to_heads`, `BS/modules/misc/gqa.rs:30`,
but hnet_1stage_L has 16 heads in Q, K and V). There is no dropout
(`module.rs:811-814`).

**Fallback order** (`attention.rs:26-84`): scores `QKᵀ·scale` → softcap → bool
mask to `-inf` → causal mask to `-inf` → add the bias → softmax that is safe
for NaN. Rows that are fully masked give 0, not NaN (`attention.rs:68-81`). The
flex path does the same (`BN/burn-flex/src/ops/attention.rs:637`, `:992`). So an
empty row of the cache (length 0) is safe.

**Backends** (all in Burn 0.22.1):

| Backend | What runs | Cite |
|---|---|---|
| flex (default) | Native CPU code: naive if `q·k ≤ 256K`, else a tiled online-softmax flash. Mask, bias and broadcast are supported. f16/bf16 compute in f32. | `burn-flex/src/ops/module.rs:723-732`, `burn-flex/src/ops/attention.rs:1-75`, `:79-120`, `:136-147`, `:311-313` |
| ndarray | Fallback | `burn-ndarray/src/ops/module.rs:390-399` |
| cubecl (wgpu, cuda, …) | Fallback by default. Autotune between the flash kernels (cubek) and the fallback only with `autotune`. Bias, softcap or a `Some` scale → fallback. If the flash setup has an invalid config (for example a head dim that the tile does not divide), it also uses the fallback. | `burn-cubecl/src/ops/module.rs:323-347`, `kernel/attention/base.rs:34-44`, `:89-102`, `kernel/attention/tune.rs:37-55` |
| fusion | Records an IR op, then calls the inner backend | `burn-fusion/src/ops/module.rs:1544-1574` |
| router / dispatch | Forwards | `burn-router/src/ops/module.rs:1084`, `burn-dispatch/src/ops/module.rs:558-567` |
| autodiff | **Fallback over the autodiff backend** (composed ops → backward for free) | `burn-autodiff/src/ops/module.rs:2023-2032`; test `burn-backend-tests/tests/autodiff/attention.rs:7-10` |
| tch | torch SDPA when there is no bias | `burn-tch/src/ops/module.rs:488-509` (risk below) |

**Cost.** The fallback, and so every training forward, holds the scores
`[b, h, q, k]`. The cubecl flash path accumulates in f32
(`kernel/attention/base.rs:136-141`). The fallback in f16 does its softmax in
f16. midi-gen casts Q and K to f32 before the scores for this reason
(`MG:116-119`).

## RotaryEncoding in detail (`BN/burn-nn/src/modules/rope_encoding.rs`)

- **Layout:** interleaved. `reshape([.., d/2, 2])` rotates adjacent pairs
  (`:183`, `:254-276`). goombalab is half-split, so this matches only after the
  `π` permutation of ticket 01.
- **Partial rotary:** none. The last axis must equal `d_model` (`:166`). The
  options are slice, rotate and `cat`, or `init_with_frequency_scaling` (`:46`)
  with the high frequencies set to 0 (the ticket 01 trick).
- **`start`:** one `usize` for each call (`:164`, `:189`). No position for
  each row.
- **`max_sequence_length`:** a precomputed `[max_len, d, 2]` table
  (`:108-114`). Past it, `slice` panics. The slice check always runs, not only
  in debug (`BN/burn-tensor/src/tensor/api/check.rs:694-710`, `:1379-1385`).
  `shift(&mut self, start)` (`:200-232`) moves the window, but it needs
  `&mut self`, and `block_step` takes `&self`. It also accepts only a start that
  increases.
- **Autodiff trap:** `freq_complex` is a plain `Tensor` field, so it is a
  constant. `Module::train()` lifts it with `Tensor::from_inner`
  (`BN/burn-core/src/module/param/constant.rs:131-133`), which gives the
  `Disabled` strategy. With gradient checkpointing, an op that mixes it with Q
  then panics (`/shared/projects/burn-stack/docs/burn/autodiff-semantics.md`
  rules 2 and 8). The record of a constant is not saved (`constant.rs:97`).

**Better fit:** burn-mamba's `apply_rope` (`BM/mamba3/rotation/rope.rs:43-110`,
feature `mamba3`). The angles are any tensor `[..., n/2]`, so `pos_b ⊗ inv_freq`
gives a position for each row with no table and no limit. It has both layouts.
It wraps the angles mod 2π (`:37-41`). This changes the rounding, but in f32
the difference is negligible. Two families would then use it (Mamba-3 and
softmax attention). Under burn-stack ADR-0002 (`/shared/projects/burn-stack/docs/adr/0002-block-agnostic-code.md`),
a mechanism that more than one family uses can move to burn-stack. Ticket 03
decides this.

## Masks

| Mask | Burn gives | The family builds |
|---|---|---|
| Causal, no cache, no pad | `is_causal: true` | nothing |
| Causal over a cache with capacity `C` | nothing that knows each row | `masked[b,·,i,j] = j > len_b + i` (keys written first), expanded to `[b,h,q,C]` |
| Right padding | nothing for this op (`MhaInput::mask_pad` is for the MHA module only, `mha.rs:180-184`) | Right padding needs **no score mask** for real queries: padded keys come after the real keys, so the causal mask already hides them. Padding decides only **which keys and values go into the cache** and the new `len_b`. |
| Sliding window `w` (2-stage, `window_size` 1023, `GB/configs/hnet_2stage_L.json`) | nothing (no option, also no option in cubek: `CK/src/forward/definition/base.rs:34-37`) | `masked |= j < pos_i − w` (flash-attn semantics: left window `w`, so `w+1` keys). For the step, a ring buffer of `w+1` slots, with the keys rotated when they are written. |

## Against the block contracts

The contracts are in `BS/modules/mod.rs:115-216`, `BS/modules/cache.rs:150-227`
and `BS/block_contract.rs`.

- **Fixed shape of the cache.** `select_rows` does `a.mask_where(mask, b)` on
  each tensor (`BS/modules/hnet/cache.rs:99-108`). The default `StepMode::Masked`
  uses it (`BS/modules/hnet/mod.rs:134-144`). A captured step writes each slot
  in place with `slice_assign` over the whole tensor (`BS/modules/cache.rs:170-227`).
  Both need the same shape at every step. So the cache holds keys and values
  `[b, h, C, d]`, preallocated at a capacity `C` from the config.
  `Block::zero_cache(batch, device)` has no capacity argument
  (`BS/modules/mod.rs:145`), so `C` (and `w`) must be fields of the block or
  its config.
- **Only float tensors with batch on axis 0.** `CacheTensors` is implemented
  for `Tensor<D>` (float) only (`BS/modules/cache.rs:248`), and axis 0 is the
  batch (`:185-189`). So the length of each row and its rotary position are a
  **float** tensor `[b]` (or `[b, 1]`). f32 holds integers exactly to 2²⁴. Do
  not let it become f16, which is exact only to 2048.
- **Writing at a different offset in each row.** The step writes slot `len_b`:
  `K.mask_where(onehot(len_b), k_new.expand)`. This is fixed-shape and
  capturable. The forward writes `t < real_b` at `len_b + t`: `scatter` with
  `IndexingUpdateOp::Assign` (`BN/burn-tensor/src/tensor/api/base.rs:1970`, with
  an autodiff backward in `BN/burn-autodiff/src/ops/tensor.rs:1120`), or a
  per-slot `mask_where`. I did not check which backends implement `Assign`.
- **Forward equals the step unrolled** (`BS/block_contract.rs:97-118`). This is
  met when the forward and the step call the same op with the same masks.
  A forward from a warm cache must attend over `[cache | new]`
  (`block_contract.rs:129-160`, split windows), so it cannot use the fast path
  with `is_causal` alone.
- **Padded rows equal each row alone, and the cache compares exactly**
  (`block_contract.rs:167-226`, `cache_diff` at `:957`). Slots past `len_b`
  must keep their incoming value (zero), and an empty row must return the
  incoming cache. So padded keys must not be written.
- **Backend hop, detach and gradient horizon.** These are plain float tensors,
  so `cache_to_inner`, `cache_from_inner` and `cache_detach` apply with no
  change (`BS/modules/layers.rs:807`, `:826`). An untracked layer runs on the
  `valid()` copy. That is safe because the block has no constant tensor field
  (one more reason not to embed `RotaryEncoding`).
- **Packed rows.** By default there are none (`reset_align` is `None`,
  `BS/modules/mod.rs:194-216`). A segment mask could add them later.

## What the shim needs (about 150 lines)

1. `attend(q, k_buf, v_buf, len_b, q_pos_offset, window: Option<usize>) ->
   [b,h,q,d]`: build the bool mask `[b,h,q,C]` from `arange(C)`, `len_b` and
   the query index (causal plus window), expand it, and call
   `module::attention(.., Some(mask), None, Default)`.
2. `write_rows(buf, new, len_b, real_b)`: put the new keys and values at the
   offset of each row, with no write for padding. Return `len_b + real_b`.
3. Rotary: `angles = (len_b + t) ⊗ inv_freq[..rot/2]`, then
   `apply_rope(.., rotate_pairwise = false)` on the first `rot` dims, and `cat`
   with the rest.
4. Optional fast path: no pad and a zero cache → `is_causal: true` over the new
   keys only, so that cubecl can pick a flash kernel for prefill.

Each item is specific to attention except item 3. Under burn-stack ADR-0002,
items 1, 2 and 4 belong in the family crate. Item 3 is the candidate to share.

## Gaps the family must fill itself

- The fused `Wqkv` split (`(three h d)`) and `out_proj`, with no bias. The
  burn-stack `split_into` (`BS/modules/misc/split.rs:11`) and the Muon
  sub-projections of `muon_projections` can serve the fused projection.
- The cache struct (keys, values, `len_b`, position) and its `CacheTensors`
  traversal.
- The capacity and window config fields, and the behavior when `len_b`
  reaches `C`: panic, stop, or roll the window.
- The masks above, the per-row write, and the partial half-split rotary.
- A check of the rotary layout (ticket 04): for example, compare with
  `RotaryEncoding` after the `π` permutation as an oracle in a test.

## midi-gen compared (`MG`)

midi-gen has separate `q/k/v/o` `Linear`s and a per-head QK-RMSNorm
(`MG:40-53`). It casts Q and K to f32 for the scores (`MG:116-119`). The causal
mask is built on the host, `O(seq²)`, on the inner device, with `-1e9`
(`MG:121-136`). The key padding mask is broadcast (`MG:138-144`). There is no
RoPE, no cache and no step. It does not call `module::attention`. Only the f32
cast and the GatedMlp layer layout (`MG:190-210`) carry over. The attention op
replaces its mask code, and the cache and the rotary are new.

## Risks and things not verified

- **tch:** the native path passes Burn's bool mask straight to
  `scaled_dot_product_attention` (`burn-tch/src/ops/module.rs:500-508`). By the
  PyTorch docs (not a local source), torch's bool mask means "attend", and its
  `is_causal` is top-left aligned. I did not check whether this is a real bug.
  Do not test forward/step agreement on tch first.
- Mask broadcast: burn-nn's own MHA relies on `mask_fill` broadcast
  (`mha.rs:299-315`). The op path does not promise it on cubecl (#4778).
  Always expand.
- The cubek flash backward exists in 0.3.1 but is not wired into Burn. A
  future Burn could change the memory of training. No code here depends on it.
- I did not build or run code. All findings come from reading the source.
