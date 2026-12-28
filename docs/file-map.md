# File map

Update this map in the same change that adds, deletes or renames a listed file.
A directory `x/` next to a file `x.rs` holds only the `tests.rs` of `x.rs`.

```text
src/
├─ padding.rs            right padding inside a block
├─ packing.rs            packed segments (`forward_packed`)
├─ row_end.rs            `RowEnd`: the read of each "last samples" cache field at the row end, the start field of an empty row
├─ spec_check.rs         the check of a block spec against the shapes of the parameters (ADR-0012)
├─ ssd_path.rs           `SsdPath`: the SSD path of Mamba-2 and Mamba-3
├─ standard_ssd/         the standard SSD scan on primitives (ADR-0010)
│  ├─ kernels.rs         the forward K1–K5, the backward of each kernel
│  ├─ combined_backward.rs  the assembly of the backward of one SSD call
│  └─ read_axis.rs       the read-axis helpers on primitives
├─ mamba1/               Mamba-1 block (sequential selective scan) + cache
│  └─ spec.rs            `Mamba1Spec`: the block spec, and the full check `check_spec`
├─ mamba2/               Mamba-2 block (`mamba2.rs`: the SSD math) + `cache.rs` (`fresh_cache`, `cache_with_state`)
│  ├─ scan_options.rs    `Mamba2ScanOptions`: the SSD path and the chunk length
│  ├─ spec.rs            `Mamba2Spec`: the block spec, and the full check `check_spec`
│  └─ ssd/               the three SSD paths, run by `Mamba2SsdInput` (`ssd_path.rs`)
│     └─ serial_recalculated/  the chain rule and `D` skip around the standard scan
├─ mamba3/               Mamba-3 block (`mamba3.rs`: the math) + `cache.rs` (the cache of both pathways, the frame cache, the tap FIFO, `fresh_cache`, `cache_with_state`)
│  ├─ helpers.rs         shared by both pathways and by forward and step
│  ├─ in_proj_layout.rs  the table of the channel groups of the in-projection
│  ├─ plant_frame.rs     the entry and the tail around each scan
│  ├─ scan_options.rs    `Mamba3ScanOptions`: the SSD path, the chunk length and the `Pathway`
│  ├─ spec.rs            `Mamba3Spec`: the block spec, its counts and the layout, and the full check `check_spec`
│  ├─ tap_pattern.rs     the tap pattern (`TapPattern`)
│  ├─ double_ssd/        double-SSD pathway
│  │  ├─ double_ssd/     its forward, and `step`
│  │  └─ ssd/            the standard SSD paths
│  │     ├─ serial_recalculated/  the calls into the standard scan
│  │     └─ ssd_path/    `Mamba3DoubleSsdInput`
│  ├─ single_ssd/        single-SSD pathway
│  │  ├─ single_ssd/     its forward
│  │  ├─ token_band.rs   the lag-`u` correction band
│  │  └─ ssd/            one-pass SSD paths, `diag.rs` (the diagonal γ-correction)
│  │     ├─ serial_recalculated/  recompute backward (+ its `diag.rs`)
│  │     └─ ssd_path/    `Mamba3SingleSsdInput`
│  ├─ rotation/          `RotationKind`, `RotationConfig`, `RotationSpec`, `RotationState`, `rotate_bc_forward`, `wrap_angle`, `rope_trick.rs` (RoPE trick)
│  ├─ product/           MambaProduct (micro-steps)
│  ├─ positive/          positive systems: `scan.rs`, `kalman.rs` (gain), `tropical.rs`
│  └─ quat_scan/         quaternion cumulative product, recompute backward
├─ softmax_attention/    the softmax attention family (ADR-0013), outside `family/`. `mod.rs`: the math of a call
│  ├─ settings.rs        `SoftmaxAttentionSettings` (the shared config), `SoftmaxAttentionSpec`
│  ├─ core.rs            `SoftmaxAttentionCore` (the four projections, the shared forward), `SoftmaxAttentionOptions`
│  ├─ cache.rs           `SoftmaxAttentionCache` (the KV cache and the plain rotary state), its traversal, `fresh_cache`
│  ├─ causal.rs          `CausalSoftmaxAttention`: the causal block, its config and its trait impls
│  ├─ softmax_attention.rs  `SoftmaxAttention`: the block without the causal mask, its config and its trait impls
│  └─ tests.rs           the mechanisms against their direct forms (Burn, the attention op, the definitions)
└─ family/               the run-time family choice (ADR-0009) and the hybrid stacks (ADR-0016)
   ├─ mod.rs             `MambaScanOptions`, why the MIMO tensors are not Muon matrices
   ├─ block.rs           `MambaBlock`, `MambaCache`, the network aliases
   ├─ adapters.rs        `impl Block`/`CausalBlock`/`BlockConfig` of each family
   ├─ config.rs          `MambaBlockConfig`, the `{ shape, block }` configs
   ├─ hybrid.rs          the hybrid stack aliases (`MambaHybridBlock`, …), the `{ shape, blocks }` configs and the hybrid H-Net config
   ├─ cache_traversal.rs  the cache traversal (`CacheTensors`) of each family: the one list of the tensors (backend hop, captured steps)
   └─ tests/             the block contracts on each block setting, bidirectional setting and hybrid setting (`block_contract.rs`), the tests that only Mamba needs
      ├─ hybrid.rs       a whole hybrid network and a whole hybrid H-Net: the caches, forward/step parity, the config, the paths, the Muon plan, the refusals
      └─ spec.rs         the block spec of each family: a read on a stored tiled block, the full check of `in_proj`
build.rs                 the `cube_backend` cfg (the cubecl `backend-*` features)
benches/layer.rs         single-block benches, run by `bench.sh`/`kernels.sh`
info/                    derivation notes
scripts/                 the float64 checks of the `info/` notes, `check.sh` (CI), `compare_reports.py` and `kernels_report.py` (bench gates)
examples/                see `examples/README.md`
docs/                    `adr/`, `agents/`, `source-terms.md`, `notation.md`, `file-map.md`, `box.tsv`
```
