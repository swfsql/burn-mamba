# 01: goombalab-to-ours module map for hnet_1stage_L

Type: research

Status: open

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
