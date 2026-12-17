# 01: goombalab-to-ours module map for hnet_1stage_L

Type: research

Status: resolved

Map: `../map.md`

## Question

For each tensor of the `hnet_1stage_L` checkpoint, which parameter of ours takes
it? Which computations of goombalab differ from ours?

- Read the safetensors header of HF `swfsql/hnet_1stage_L`, revision
  `refs/pr/1`, with an HTTP range request. Do not download the 2.72 GB file. Give
  the names, the shapes and the dtypes.
- Compare `../py/goombalab/hnet/hnet/modules/dc.py` with the burn-stack
  `Router`, `RoutingMode`, smoothing and STE. Which settings of ours give the
  goombalab routing? Which parts have no match?
- Compare the Isotropic stack, the norms, the fp32 residual, `pad_dimension`,
  the embedding and `lm_head` with burn-stack `HNet`, `HNetStage`, `Layers` and
  `GatedMlp`.
- From `mha.py`: the packing of Q, K and V, the biases, the softmax scale, and
  the rotary (half-split, 48 of 96 dims, base 10000).
- From the Mamba-2 config: is any setting different from the one that the
  `mamba2-130m` example of burn-mamba-example loads? Note the permutations that
  the existing examples do at load time. They are precedent.

## Answer

Full note: `.scratch/hnet-1stage-l/research/01-goombalab-module-map.md` on the
throwaway branch `research/goombalab-module-map` (commit `4db545f0`, not
pushed).

- **Checkpoint.** 214 tensors, all F32, 679.4M parameters. The header and the
  tensor bytes give the file size, so the list is complete. 8 Mamba-2 layers
  (width 1024, 9 tensors each), 22 layers with softmax attention and a
  feed-forward (width 1536, 6 tensors each), and 10 other tensors.
- **Routing.** The burn-stack defaults give the goombalab routing: `Cosine`,
  `RoutingMode::Start`, no `force_last`, no `init_smooth`,
  `DownsampleGrad::None`, no dechunk gate, `width_proj: false`. The other
  differences are only in precision (fp32 residual, bf16 EMA, norm eps). In f32
  they do not matter.
- **Rotary.** Inside each head, permute the rows of Wq and Wk with
  `π = [0,24,1,25,…,23,47,48..95]`. Then burn-nn `RotaryEncoding` matches the
  checkpoint (`d_model=48` on a slice, or `d_model=96` with the top 24
  frequencies set to 0). The float64 check gives a score error of 5e-15 with `π`
  and of about 14 without it. The other option is a half-split rotary of our
  own, with no permutation.
- **Load-time transforms.** No existing example permutes values at load time.
  They only rename keys, transpose `Linear` weights and cast dtypes.
- **Softmax attention.** Wqkv is fused as `(three h d)`. There are no biases.
  The scale is `1/√96`, and the attention is full causal. The rotary positions
  count the kept positions of the main stack, not the bytes.
- **Mamba-2.** The same settings as `mamba2-130m`, except `d_model=1024`
  (32 heads).
- **Open risk for ticket 04.** `HNet::step` selects cache rows with
  `mask_where`, so a cache must keep the same shape from step to step. A KV cache
  that grows by `cat` cannot pass through it. The KV cache needs a preallocated
  capacity with a length and a rotary position for each row, as goombalab does.
- **For the spec.** The parameter paths on our side are inferred from struct
  fields. A manifest test must check them. The transpose rule of the example's
  remap test must change, because the router, `residual_proj` and `lm_head` are
  `Linear` weights outside the layers.
