# 01: goombalab-to-ours module map for `hnet_1stage_L`

Ticket: `../issues/01-goombalab-module-map.md`. Map: `../map.md`.

## Sources and abbreviations

| Tag | Path or URL |
|---|---|
| `GB/` | `/shared/projects/py/goombalab/hnet/` (commit `3673fe1`) |
| `MS/` | `/shared/projects/py/state-spaces/mamba/mamba_ssm/` (HEAD `a14b1df`). goombalab pins `a6a1dae` (`GB/pyproject.toml:16`). `git diff a6a1dae HEAD` shows no change in `modules/mamba2.py`. |
| `FA` | flash-attn `activations.py`, https://raw.githubusercontent.com/Dao-AILab/flash-attention/main/flash_attn/ops/activations.py (no local copy). goombalab pins `flash_attn==2.8.0.post2` (`GB/pyproject.toml:17`). |
| `BS/` | `/shared/projects/burn-stack/src/modules/` |
| `BN/` | `/shared/projects/burn/crates/` (commit `907ab111a`) |
| `EX/` | `/shared/projects/burn-mamba-example/src/` |
| HF | `swfsql/hnet_1stage_L`, revision `refs/pr/1`, file `model.safetensors`. https://huggingface.co/api/models/swfsql/hnet_1stage_L/tree/refs%2Fpr%2F1 |

## Answer in short

1. **Checkpoint.** 214 tensors, all `F32`, 679,405,312 parameters. The header
   length is 26,984 bytes, and `8 + 26,984 + 2,717,621,248` is the file size
   (2,717,648,240), so the header covers the whole file. The breakdown is 8
   Mamba-2 layers (52.8M), 22 softmax attention layers with a feed-forward
   (622.9M), and 3.7M in the other tensors.
2. **Routing.** The defaults of `HNetStageShape` reproduce goombalab:
   `RouterKind::Cosine`, `RoutingMode::Start`, `force_last: false`,
   `learnable_init_smooth: false`, `downsample_grad: None`,
   `gated_dechunk: false`, and `HNetShape::width_proj: false`. The router,
   the `p > ½` decision, the STE confidence, the EMA smoothing, the upsampler,
   `residual_proj` (with its bias), `pad_dimension` and the slice back to the
   input width all match. The remaining differences are in precision only:
   fp32 residual, a bf16 EMA and the eps values. See "Mismatches".
3. **Stacks.** goombalab `Block` is our **layer**: Pre-LN, block, and an
   optional feed-forward with its own Pre-LN and residual. `Isotropic` is our
   `Layers` plus the final `RmsNorm` of the stack. The fused `fc1`
   `[value | gate]` order of `SwiGLU` is the order of `GatedMlp`. The
   embedding has no scale, and no norm comes before `lm_head`. The head is
   untied.
4. **Softmax attention.** `Wqkv` is one fused projection with rows
   `[Q(h,d) | K(h,d) | V(h,d)]` and no bias. `out_proj` has no bias. The scale
   is the default `1/√96`. The mask is causal with no window (`-1`). The rotary
   position embedding is half-split over the first 48 of the 96 dims of each
   head, with base 10000. Positions are indices in the **main stack**
   sequence (kept positions), not byte indices.
5. **Rotary permutation (numerically checked).** In each head, permute the
   rows of the Q and K sub-projections of `Wqkv` with
   `new[2j] = old[j]`, `new[2j+1] = old[j+24]` for `j < 24`, and
   `new[i] = old[i]` for `i ≥ 48`. Do not permute V or `out_proj`. After that,
   burn-nn `RotaryEncoding` gives the same attention scores in two ways:
   apply it with `d_model = 48` to the first 48 dims, or apply it with
   `d_model = 96` and a frequency-scaling closure that sets the 24 high pairs
   to frequency 0.
6. **Mamba-2.** The block config is the same as the `mamba2-130m` example
   (`headdim 64`, `ngroups 1`, `d_state 128`, `d_conv 4`, `expand 2`, no
   projection bias, conv bias, gated norm after the gate, `D` per head,
   `dt_limit (0, ∞)`). Only the width changes: `d_model` 1024 gives
   `nheads` 32 and `d_inner` 2048.
7. **Load precedent.** The existing examples use regex key renames,
   `PyTorchToBurnAdapter` (it transposes `Linear`), `FloatCastAdapter`,
   `skip_enum_variants`, an allow-list for the flag channel, and a
   transpose of the embedding after the load (`tie_lm_head`). They do **no**
   value permutation. A rotary row permutation would be the first one.

## 1. Checkpoint header

Fetch: `Range: bytes=0-7` gives the u64 LE `26984`. `Range: bytes=8-26991`
gives the JSON. `__metadata__` is `{"format": "pt"}`. The repo also holds
`pytorch_model.bin` (2,717,693,627 B) and a README that only states
`license: apache-2.0`. The header bytes are in the gitignored
`tmp/research-01/dl/header.json`.

### Tensors that occur once

| Name | Shape | dtype |
|---|---|---|
| `embeddings.weight` | `[256, 1024]` | F32 |
| `lm_head.weight` | `[256, 1024]` | F32 |
| `backbone.encoder.rmsnorm.weight` | `[1024]` | F32 |
| `backbone.decoder.rmsnorm.weight` | `[1024]` | F32 |
| `backbone.routing_module.q_proj_layer.weight` | `[1024, 1024]` | F32 |
| `backbone.routing_module.k_proj_layer.weight` | `[1024, 1024]` | F32 |
| `backbone.residual_proj.weight` | `[1024, 1024]` | F32 |
| `backbone.residual_proj.bias` | `[1024]` | F32 |
| `backbone.main_network.pad_dimension` | `[512]` | F32 |
| `backbone.main_network.main_network.rmsnorm.weight` | `[1536]` | F32 |

### Mamba-2 layer: `backbone.{encoder,decoder}.layers.{0..3}` (8 layers, 9 tensors each)

Example: `backbone.encoder.layers.0`.

| Suffix | Shape | Note |
|---|---|---|
| `norm1.weight` | `[1024]` | Pre-LN |
| `mixer.in_proj.weight` | `[4384, 1024]` | `2·2048 + 2·1·128 + 32`: `[z, x, B, C, dt]`, no bias |
| `mixer.conv1d.weight` | `[2304, 1, 4]` | `2048 + 2·128` channels |
| `mixer.conv1d.bias` | `[2304]` | |
| `mixer.dt_bias` | `[32]` | |
| `mixer.A_log` | `[32]` | |
| `mixer.D` | `[32]` | one per head |
| `mixer.norm.weight` | `[2048]` | gated RMSNorm, one group |
| `mixer.out_proj.weight` | `[1024, 2048]` | no bias |

The layers have no `norm2` and no `mlp`, because `d_intermediate[0] = 0` and
the arch letter is a lowercase `m` (`GB/hnet/modules/block.py:62`).

### Softmax attention layer: `backbone.main_network.main_network.layers.{0..21}` (22 layers, 6 tensors each)

Example: `backbone.main_network.main_network.layers.0`.

| Suffix | Shape | Note |
|---|---|---|
| `norm1.weight` | `[1536]` | Pre-LN of the block |
| `mixer.Wqkv.weight` | `[4608, 1536]` | `3·16·96`, no bias |
| `mixer.out_proj.weight` | `[1536, 1536]` | no bias |
| `norm2.weight` | `[1536]` | Pre-LN of the feed-forward |
| `mlp.fc1.weight` | `[8192, 1536]` | `[value 4096 \| gate 4096]`, no bias |
| `mlp.fc2.weight` | `[1536, 4096]` | no bias |

The nesting `main_network.main_network` exists because the main stack is an
innermost `HNet` (stage 1) that wraps an `Isotropic`
(`GB/hnet/models/hnet.py:62-95`). `pad_dimension` belongs to that inner
`HNet` (`GB/hnet/models/hnet.py:111-118`).

## 2. Mapping table

Our paths come from the struct fields: `HNetVocabNetwork`
(`BS/hnet/network.rs:29-47`), `HNet`/`HNetStage`/`HNetMain`
(`BS/hnet/mod.rs:163-240`), `Layers.real_layers` (`BS/layers.rs:27`),
`Layer.{norm, block, norm2, mlp}` (`BS/layer.rs:37-56`) and `GatedMlp`
(`BS/mlp.rs:88-95`). The Mamba-2 renames are those of the 130m example
(`EX/common/store_load.rs:143-148`). With `skip_enum_variants(true)`
(`EX/common/store_load.rs:72`), the `Router::Cosine` and `MambaBlock::Mamba2`
variant segments disappear. These paths are **expected** paths. A manifest test
like `EX/common/store_load.rs:410-449` must confirm them.

"T" means the `PyTorchToBurnAdapter` transpose of a `Linear` weight
(`BN/burn-store/src/adapter.rs:438-449`, `:541`).

| Checkpoint | Ours | Transform |
|---|---|---|
| `embeddings.weight` | `embedding.weight` | none (`pad_vocab_size_multiple = 1`, 256 rows) |
| `lm_head.weight` | `lm_head.weight` | T (`missing_lm_head: false`) |
| `backbone.encoder.layers.{i}.norm1.weight` | `hnet.stages.0.encoder.real_layers.{i}.norm.gamma` | rename |
| `backbone.encoder.layers.{i}.mixer.X` | `hnet.stages.0.encoder.real_layers.{i}.block.X'` | as 130m: `A_log→a_log_h`, `D→d_h`, `dt_bias→dt_bias_h`, `norm.weight→norm.gamma`, T on `in_proj`/`out_proj` |
| `backbone.encoder.rmsnorm.weight` | `hnet.stages.0.encoder_norm.gamma` | rename |
| `backbone.routing_module.q_proj_layer.weight` | `hnet.stages.0.router.q_proj.weight` | T |
| `backbone.routing_module.k_proj_layer.weight` | `hnet.stages.0.router.k_proj.weight` | T |
| `backbone.residual_proj.{weight,bias}` | `hnet.stages.0.residual_proj.{weight,bias}` | T on the weight |
| `backbone.decoder.layers.{i}.*` | `hnet.stages.0.decoder.real_layers.{i}.*` | as the encoder |
| `backbone.decoder.rmsnorm.weight` | `hnet.stages.0.decoder_norm.gamma` | rename |
| `backbone.main_network.pad_dimension` | `hnet.main.pad_dimension` | none |
| `…main_network.layers.{i}.norm1.weight` | `hnet.main.layers.real_layers.{i}.norm.gamma` | rename |
| `…main_network.layers.{i}.norm2.weight` | `hnet.main.layers.real_layers.{i}.norm2.gamma` | rename |
| `…main_network.layers.{i}.mlp.fc{1,2}.weight` | `hnet.main.layers.real_layers.{i}.mlp.fc{1,2}.weight` | T, no split (same `[value \| gate]` order) |
| `…main_network.layers.{i}.mixer.Wqkv.weight` | the softmax attention block (no family exists yet), e.g. `…block.wqkv.weight` | T, plus the rotary row permutation (section 5), unless the block rotates half-split |
| `…main_network.layers.{i}.mixer.out_proj.weight` | e.g. `…block.out_proj.weight` | T |
| `backbone.main_network.main_network.rmsnorm.weight` | `hnet.main.norm.gamma` | rename |
| (none) | `flag_embedding`, `flag_head.{weight,bias}` | `ALLOWED_MISSING`, as in `EX/common/store_load.rs:45-54` |

The test helper `remapped` (`EX/common/store_load.rs:376-387`) has a
heuristic: it transposes only the rank-2 `.weight` tensors in `.layers.`. That
heuristic is wrong here, because the router, `residual_proj` and `lm_head`
are `Linear` weights outside the layers. The adapter itself uses the module
type, so the load itself is not affected.

## 3. Routing: `dc.py` and `hnet.py` against burn-stack

| Part | goombalab | Ours | Match |
|---|---|---|---|
| Router input | Encoder output after `Isotropic.rmsnorm` (`GB/hnet/modules/isotropic.py:175-177`, `GB/hnet/models/hnet.py:244-263`) | `encoder_norm` output (`BS/hnet/mod.rs:519`) | yes |
| `p` | `clamp((1 − cos(W_q x̂ₜ₋₁, W_k x̂ₜ))/2, 0, 1)`, q on the previous position, k on the current one (`GB/hnet/modules/dc.py:86-92`) | the same (`BS/hnet/routing.rs:108-138`, `:519-528`) | yes |
| First position | `p₀ = 1` (`dc.py:94-96`). In the step, `p = 1` until the row has seen a token (`dc.py:150-154`). | `RoutingMode::Start`: `p₀ = 1` on a fresh row, in the forward and in the step (`routing.rs:124-135`, `:153-158`) | yes |
| Decision | `argmax([1−p, p])`, so `p > ½`. At `p = ½`, argmax returns index 0 (`dc.py:102-106`). The step uses `p > 0.5` (`dc.py:162`). | `p > ½` (`mod.rs:529`) | yes |
| Confidence for the STE | `selected_probs = max(1−p, p)` (`dc.py:130-132`, `:163`). `STE.forward = 1`, and the backward is the identity (`hnet.py:20-31`). | `c = p` where kept, else `1−p`. `STE(c) = c − sg(c) + 1` (`mod.rs:299-303`). | yes |
| Chunk | gather the kept positions in order (`dc.py:183-205`) | `chunk::plan` and `gather_positions` (`BS/hnet/chunk.rs:183-225`) | yes |
| Smoothing | `z̄ₖ = Pₖẑₖ + (1−Pₖ)z̄ₖ₋₁`, with `P` = the clamped `p` at the kept position, `[1e-4, 1−1e-4]`. The SSD kernel computes it with `A = −1`, `Δ = ln(1/(1−P))`, `x = ẑ/Δ` (`dc.py:256-294`). The step: `p·h + (1−p)·last` (`dc.py:315-336`). | the same recurrence, with the same clamp, as an f32 chunked scan (`BS/hnet/smooth.rs:53-140`) | yes (the precision differs, M5) |
| Upsample | `out[t] = z̄[cumsum(b)[t] − 1]` (`dc.py:303-308`) | `Z = [carry, z̄…]`, `out[t] = Z[upto[t]]` (`chunk.rs:227-235`) | yes. With Start mode, `upto ≥ 1` from position 0. |
| Initial EMA carry | zeros (`dc.py:232-237`) | zeros when `learnable_init_smooth: false` (`mod.rs:342-348`) | yes |
| Residual | `residual_proj` is fp32 `Linear(d, d)` **with** bias, zero init. `out·STE(c) + residual`, computed in fp32 (`hnet.py:102-109`, `:253-256`, `:286-288`). | `residual_proj = zero_linear(d, d, true)` (`BS/hnet/shape.rs:200-205`). `confident` (`mod.rs:691`, `:299-303`). | yes (the precision differs, M3) |
| `pad_dimension` | It belongs to the inner `HNet` (stage 1, key `backbone.main_network.pad_dimension`). It is concatenated after the input, and the output is sliced to `[..., :D]` after the final norm of the main stack (`hnet.py:111-118`, `:227-242`). | `HNetMain.pad_dimension`, `widen`, `narrow_last(norm(y), d_in)` (`mod.rs:208-222`, `:245-276`, `:362-386`) | yes |
| Decoder input and output | the decoder `Isotropic` ends in `rmsnorm`, then the slice to `D` (`hnet.py:290-300`) | `decoder_norm`, then `narrow_last` (`mod.rs:732`) | yes |

**Settings that reproduce goombalab.** These are all defaults
(`BS/hnet/shape.rs:36-92`): `router_kind: Cosine`,
`routing_mode: Start`, `learnable_init_smooth: false`, `force_last: false`,
`downsample_grad: None`, `gated_dechunk: false`, `decoder: Some(..)`,
`width_proj: false`. `chunk_multiple` and `smooth_scan_block` change only
shapes and the order of the float operations. `StepMode` can be either mode.

**No match on our side (unused here).** `RouterKind::{Predictor,
ScaledCosine, LinearPredictor, MlpPredictor, DeltaMlp}`, `RoutingMode::End`,
`init_smooth`, `up_proj`/`down_proj`, `dechunk_gate` and `DownsampleGrad`
have no goombalab counterpart. They must stay off.

**No match on goombalab's side.** goombalab supports a forward with a cache
only as the first call of a fresh row (`dc.py:74-80`, `:248-254`). Our forward
continues from any cache. That is a superset and changes nothing here.

## 4. Stacks, norms, embedding and head

- **Layer.** `Block.forward` (`GB/hnet/modules/block.py:108-137`) does
  `residual = x + residual`, then `h = norm1(residual)`, then the block. With
  a feed-forward, it does `residual = h + residual`, then
  `mlp(norm2(residual))`. That is our **layer** with its
  internal feed-forward residual (`BS/layer.rs:7-28`), followed by
  `Layers`' `x + delta`. It is the same macro architecture as the
  `reference_stack` of the examples (`EX/common/mod.rs:162-190`):
  `ResidualsConfig::Standard`, no ignored residuals, no virtual layers.
- **Final norm of each stack.** `Isotropic.forward` ends with
  `rmsnorm(hidden + residual)` (`GB/hnet/modules/isotropic.py:175-177`).
  These are our `encoder_norm`, `decoder_norm` and `HNetMain.norm`.
- **fp32 residual.** `residual_in_fp32=True` (`block.py:43`,
  `isotropic.py:176`) keeps the residual stream in fp32 while the blocks run
  in bf16 (`GB/generate.py:38`). Our `Layers` has no such mode (M3).
- **RMSNorm.** The reference is `x·rsqrt(mean(x²) + 1e-5)·w` (`block.py:41`,
  `isotropic.py:98`; the formula is in `MS/ops/triton/layer_norm.py:118-121`).
  Ours is `x / √max(mean(x²), 8.16e-8) · γ` (`BS/norm/mod.rs:33-35`,
  `/shared/projects/burn-stack/src/utils/mod.rs:85-97`) (M4).
- **Feed-forward.** `SwiGLU`: `y, gate = fc1(x).chunk(2)`, then
  `fc2(swiglu(gate, y))` (`GB/hnet/modules/mlp.py:25-32`). `swiglu(x, y)` is
  `x·σ(x)·y` (`FA`, lines 105-109), so the result is
  `fc2(value ⊙ silu(gate))` with the value half first. `GatedMlp` uses the
  same order (`BS/mlp.rs:7-15`, `:109-113`). Use
  `GatedMlpConfig::new(1536, 4096)`. `multiple_of = 128` keeps 4096.
- **Embedding and head.** `nn.Embedding(256, 1024)` with no scale, and
  `lm_head = Linear(1024, 256, bias=False)` applied directly to the backbone
  output (`GB/hnet/models/mixer_seq.py:39`, `:48`, `:95-128`).
  `tie_embeddings: false`. Ours: `HNetVocabNetwork` has no norm before the
  head (`BS/hnet/network.rs:16-18`). Set `missing_lm_head: false`,
  `pad_vocab_size_multiple: 1` and `n_start_embeddings: 0`.
- **BOS.** BOS (254) is an ordinary byte token at the front of the prompt
  (`GB/hnet/utils/tokenizers.py:7-8`, `:16-17`; `GB/generate.py:76`). It is
  not a start embedding.

## 5. Softmax attention: `mha.py` and `rotary.py`

- **Q/K/V packing.** `qkv = Wqkv(x)` is rearranged
  `"... (three h d) -> ... three h d"` with `d = 96`
  (`GB/hnet/modules/mha.py:379-382`). So the rows are `[0:1536)` Q,
  `[1536:3072)` K and `[3072:4608)` V, and in each part, row `h·96 + d`.
  `Wqkv` is a **fused projection** with three sub-projections.
- **Biases.** `qkv_proj_bias=False` and `out_proj_bias=False`
  (`mha.py:196-197`, `:233`, `:242-244`). The config gives no override
  (`GB/configs/hnet_1stage_L.json`).
- **Scale and mask.** `softmax_scale=None` gives the flash-attn default
  `1/√head_dim = 1/√96`. `causal=True`, and `window_size=(-1, -1)` for
  stage 1 (`mha.py:61-75`; the config `window_size: [1023, -1]`). The
  context is `"... h d -> ... (h d)"`, then `out_proj` (`mha.py:403`).
  Burn has `burn::tensor::module::attention` (`BN/burn-tensor/src/tensor/module.rs:795-834`).
  Its scale defaults to `1/√head_dim`, and its `is_causal` mask aligns to the
  bottom-right corner (`BN/burn-backend/src/backend/ops/modules/attention.rs:87-106`).
  That alignment is the flash-attn convention, which a KV-cache step needs.
  `burn-nn`'s `MultiHeadAttention` holds separate q/k/v `Linear`s, with biases
  on by default, and no RoPE or KV cache (`BN/burn-nn/src/modules/attention/mha.rs:18-59`).
  So it is not a direct fit.
- **Rotary position embedding.** `RotaryEmbedding(dim=48, base=10000,
  interleaved=False)` (`mha.py:225-231`). `inv_freq_j = 1/10000^(2j/48)`
  (`GB/hnet/modules/rotary.py:439-446`). Positions are fp32
  (`rotary.py:463-478`). Non-interleaved means `rotate_half`: the pairs are
  `(j, j+24)` for `j < 24`. Dims 48..95 pass through
  (`rotary.py:10-40`). It applies to Q and K, not to V (`rotary.py:498-590`).
  The step path (`mha.py:383-401`; `48 % 16 == 0`) uses
  `flash_attn_with_kvcache` with `rotary_interleaved=False` and the same
  tables.
- **Positions.** The rotary offset is the `seqlen_offset` of the main-stack
  `Isotropic` (`mha.py:366-374`). It advances by the chunked length after a
  prefill (`isotropic.py:182-185`) and by 1 for each main-stack step
  (`isotropic.py:202`). The main stack steps only when the token is a kept
  position (`hnet.py:334-339`). So position = the index of the kept position
  in the main-stack sequence.
- **burn-nn `RotaryEncoding`.** `θ_i = 1/θ^(2i/d_model)` for `i < d_model/2`
  (`BN/burn-nn/src/modules/rope_encoding.rs:75-83`). It rotates the adjacent
  pairs `(2i, 2i+1)`: `out[2i] = x[2i]cos − x[2i+1]sin`,
  `out[2i+1] = x[2i]sin + x[2i+1]cos` (`rope_encoding.rs:176-193`,
  `:254-277`). It rotates the **whole** last axis, which must equal
  `d_model` (`rope_encoding.rs:165-166`). `init_with_frequency_scaling` takes
  a closure that can replace `θ` (`rope_encoding.rs:46-52`, `:85`).
  `apply(x, start)` takes the position offset, and `max_sequence_length` sizes
  a precomputed `[L, d_model, 2]` table (`rope_encoding.rs:164`, `:200-231`).

### The load-time permutation

Let `π` be the order of the head dims: `π = [0,24, 1,25, …, 23,47, 48, 49, …, 95]`.
In other words, `π[2j] = j`, `π[2j+1] = j + 24` for `j < 24`, and
`π[i] = i` for `i ≥ 48`. For each head `h ∈ 0..16`:

```text
Wq'[h·96 + i, :] = Wq[h·96 + π[i], :]      Wq = Wqkv[   0:1536, :]
Wk'[h·96 + i, :] = Wk[h·96 + π[i], :]      Wk = Wqkv[1536:3072, :]
Wv, out_proj: unchanged
```

These indices are in PyTorch `[out, in]` rows. After the `Linear` transpose,
they are the **columns** of our `[in, out]` weight. The permuted head then
satisfies `rot_goomba(q)[π] = rot_burn(q[π])`, and `q·k` does not change under
the same permutation of `q` and `k`. So the scores, the softmax and the context
(V is not permuted) are equal. Our block can then use either of these:

- (a) `RotaryEncodingConfig::new(L, 48)` on `x[..., :48]`, with
  `x[..., 48:]` passed through (a narrow and a cat), or
- (b) `RotaryEncodingConfig::new(L, 96).init_with_frequency_scaling(|_| θ₉₆)`
  with `θ₉₆ = [1/10000^(2j/48) for j < 24] ++ [0; 24]`. A frequency of 0 gives
  `cos = 1` and `sin = 0` on the dims 48..95, so this needs no narrow and no
  cat.

Check: `tmp/research-01/scripts/rotary_perm.py` (gitignored, float64) runs
the two formulas as they are written in the source. Over 200 random `q`, `k`
and positions below 5000, the largest score difference is `5.3e-15` with `π`
in both forms (a) and (b). Without `π`, a sample difference is `14.06`.

**Without a permutation.** A half-split rotation in plain tensor ops
(`cat(−x₂, x₁)`, as `rotate_half` does) loads `Wqkv` unchanged. Then the load
has no value transform, and a new hybrid stack trained from scratch does not
depend on the layout. The trade-off is ours to decide: we can reuse burn-nn
and add the first value permutation to the loader, or we can write about ten
lines of rotary code and keep the loader declarative.

## 6. Mamba-2: `hnet_1stage_L` against `mamba2-130m`

`ssm_cfg = {chunk_size 256, d_conv 4, d_state 128, expand 2}`
(`GB/configs/hnet_1stage_L.json`). It goes to `Mamba2Wrapper(Mamba2)`
(`GB/hnet/modules/block.py:15-32`, `:49-57`). All the other arguments are the
`Mamba2` defaults (`MS/modules/mamba2.py:38-65`, `:138-145`).

| Setting | hnet (`MS/modules/mamba2.py`) | 130m example (`EX/common/mod.rs:366-385`) |
|---|---|---|
| `d_model` | 1024 | 768 |
| `headdim` | 64, so `nheads = 32` | 64, so 24 |
| `ngroups` | 1 | 1 |
| `d_state`, `d_conv`, `expand` | 128, 4, 2 | 128, 4, 2 |
| `bias` (in/out proj) | False | `has_proj_bias(false)` |
| `conv_bias` | True | `has_conv_bias(true)` |
| `rmsnorm`, `norm_before_gate` | True, False (group size `d_ssm/ngroups = 2048`) | `is_norm_before_gate(false)` |
| `D_has_hdim` | False (`D: [32]`) | the same (`D: [24]`) |
| `dt_limit` | `(0, ∞)` | `(0.0, ∞)` |
| learnable initial state | none | `has_learnable_init_state(false)` |
| `chunk_size` | 256 | the burn-mamba SSD path chooses (numbers only) |

Only the width differs. The tensor layouts are the same: compare the header
with `MAMBA2_MANIFEST` (`EX/common/store_load.rs:247-260`). The Mamba-2
layers have no feed-forward (`NetworkShape.mlp: None`), as in the 130m
model.

### Load-time transforms of the existing examples (precedent)

All of these are in `EX/common/store_load.rs`:

1. Regex key renames, applied in order (`:112-173`). The structural rules
   (`backbone.layers.{i}.mixer.` → `layers.real_layers.{i}.block.`), then
   `norm(_f|2)?.weight → …gamma`, then the family renames (`A_log → a_log_h`,
   `D → d_h`, `dt_bias → dt_bias_h`, Mamba-3 `B_bias`, `C_bias`, `B_norm`,
   `C_norm`, `mimo_*`).
2. `PyTorchToBurnAdapter`: it transposes `Linear` weights. Then
   `FloatCastAdapter` casts to the build precision (`:76-78`).
3. `skip_enum_variants(true)` for the `MambaBlock` enum (`:72`).
4. `allow_partial(true)` with a strict `ALLOWED_MISSING` check (the flag
   channel), and a warning for unused tensors (`:45-54`, `:83-101`).
5. After the load: `tie_lm_head` transposes the embedding into a new
   `lm_head` (`:175-191`). `hnet_1stage_L` is untied, so it does not need
   this.
6. Manifest tests: a vendored manifest of layer 0, key-coverage and
   rule-firing tests, and an ignored test of the whole header
   (`:193-561`).

No example permutes, splits or rescales tensor values. A grep for
`permute`, `swap_dims` and `interleav` in `EX/` finds only `tie_lm_head`.

## 7. Mismatches

| # | Mismatch | Effect | Options |
|---|---|---|---|
| M1 | The rotary pairs are half-split in goombalab and adjacent in burn-nn. | A wrong layout still gives a working position code, so the text can still look plausible (map trap). | The permutation `π` (section 5), or a half-split rotary in our block. Either way, write a test that compares one head with `rotary.py:21-40` numbers. |
| M2 | goombalab rotates 48 of the 96 dims. burn-nn rotates the whole last axis. | `d_model = 96` with no other change rotates every dim with the wrong frequencies. | Narrow and cat, or the scaling closure (section 5). |
| M3 | goombalab keeps the residual stream in fp32 (`block.py:43`) and computes `residual_proj` in fp32 (`hnet.py:102-109`), with bf16 blocks. We have one dtype. | Nothing at f32 (the checkpoint is F32). A small drift at f16/bf16. | Run f32 first. The f16/bf16 question stays open on the map. |
| M4 | RMSNorm eps: `+1e-5` in goombalab, a clamp at `8.16e-8` in ours. | `≤ 1e-5/mean(x²)` relative. The 130m examples already accept this deviation. | none |
| M5 | The EMA runs in bf16 (`DeChunkLayer.dtype = bfloat16`, `dc.py:218`, `:277-283`). Ours runs in f32. | Numbers only. Ours is more exact. | none |
| M6 | The cosine normalize eps: `F.normalize` uses `max(‖v‖, 1e-12)`. Ours uses `max(‖v‖², eps²)` with `eps = 8.16e-8` (`routing.rs:512-528`). | It matters only for a vector of almost zero length. In Start mode, `p₀` is forced anyway. | none |
| M7 | Our vocab network has a flag channel (`flag_embedding`, `flag_head`). | none, by precedent | `ALLOWED_MISSING` |
| M8 | Our routers and modes that goombalab does not have (section 3). | none, if left off | the defaults |

## 8. Open risks for the map

- **There is no softmax attention family yet.** No `*Attention` struct exists
  in `burn-stack/src` or `burn-mamba/src`. The family must implement
  `Block` and `CausalBlock`, with a KV cache and a feed-forward-capable
  layer. The Burn `attention` op and `RotaryEncoding` cover the math.
- **The shape of the KV cache under H-Net steps.** `HNet::step` mixes caches
  per row: `select_rows` uses `mask_where` in `StepMode::Masked`, and
  `merge_rows` uses `cat` and `select` on axis 0 in `Gathered`
  (`BS/hnet/cache.rs:99-135`). Both need old and new cache tensors of the
  **same shape**. So a KV cache that grows by `cat` cannot pass through an
  H-Net step. The cache needs a preallocated capacity and a per-row length,
  as goombalab preallocates `[batch, max_seqlen, 2, h, d]`
  (`mha.py:246-257`, `:162-188`). It also needs a per-row rotary position.
- **Inner padding.** `forward` pads the main-stack sequence to the largest
  chunk count, rounded up to `chunk_multiple` (`BS/hnet/chunk.rs:183-217`).
  Causal attention hides the right padding from the real queries. But a
  forward that leaves a cache must store the per-row real length, or the next
  step reads padded keys.
- **Rotary positions count kept positions.** A test must catch a block that
  counts bytes (outer positions) in place of main-stack positions.
- **The remapping test heuristic.** The transpose rule of
  `EX/common/store_load.rs:376-387` must change for the `Linear`s outside the
  layers (section 2).
- **Memory.** The weights alone take 2.72 GB at f32. A precomputed
  `RotaryEncoding` table is `L × 96 × 2` floats for each layer that holds
  one: share one table, or keep `L` small.
- **The paths in section 2 are expected, not verified.** No code builds an
  `HNetVocabNetwork<Mamba2, Attention>` yet. Confirm the paths with a
  manifest test before any fetch, as the 130m example does.
