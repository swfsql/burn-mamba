# 15: The hnet-1stage-l checkpoint

Repo: burn-mamba-example

Status: resolved

Blocked by: `14-example-enums-byte-tokenizer-and-sampler.md`

Spec: `../spec.md`

**What to build:** A user selects `hnet-1stage-l`, and the native binary generates text with
the pretrained H-Net `hnet_1stage_L`, one byte at a time. The weights come from HF
`swfsql/hnet_1stage_L`, revision `refs/pr/1`. The load stops on any tensor or parameter that
does not match. The checkpoint is native only, and the web demos do not change.

### Feature, order and wasm

- [ ] Add the family feature `softmax-attention = ["burn-mamba/softmax-attention"]` and the
  checkpoint feature `hnet-1stage-l = ["mamba2", "softmax-attention"]` to `Cargo.toml`.
- [ ] The entry is the last one in `CHECKPOINTS`, so a build with several checkpoints does not
  load the 2.72 GB file by default. Update the priority comments and the priority test.
- [ ] `MAMBA_CHECKPOINT=hnet-1stage-l` selects it. Add its id to the `compile_error!` list of
  `src/native/mod.rs`, so that a native build with only this checkpoint is valid.
- [ ] A wasm build with the feature stops at a `compile_error!` in `src/wasm/mod.rs`, which
  says that the checkpoint is native only. This command fails with that message:
  `cargo +nightly check --target wasm32-unknown-unknown --no-default-features --features "yew,backend-flex,backend-simd,hnet-1stage-l"`.
- [ ] `scripts/check.sh` has `hnet-1stage-l` only in `native_features`. It is not in
  `checkpoints`, because the wasm builds use that list.
- [ ] There is no `frontend/` directory, no deploy step, and no entry in `bench.sh` or
  `kernels.sh`. The "Add a checkpoint" checklist states this exemption for a native-only
  checkpoint.

### Topology

- [ ] The network is `HNetVocabNetwork<Mamba2, CausalSoftmaxAttention>`. Build it with
  `HNetVocabShape::init(&[stage], &main, device)`. `MambaHNetVocabNet` does not fit, because it
  has Mamba on both sides.
- [ ] The topology has these values. A comment beside each value names its source, as in the
  other topologies:

  | Part | Value |
  |---|---|
  | encoder and decoder | 4 layers each, width 1024, no feed-forward |
  | Mamba-2 config | the values of `mamba2_130m::topology()`, with `d_model` 1024 |
  | Mamba-2 scan options | the scan options of `mamba2-130m` |
  | main stack | 22 layers, width 1536, `GatedMlpConfig` with `d_intermediate` 4096, `multiple_of` 128 and no bias |
  | softmax attention | 16 heads, the four biases `false`, `rotary_width: Some(48)`, no sliding window |
  | `default_attention_capacity`, `default_max_window` | 400 and 400 |
  | stage | `HNetStageShape::with_stacks(encoder, decoder)`, with no routing option set |
  | `width_proj`, `chunk_multiple` | the defaults, `false` and 1 |
  | vocabulary | 256, `pad_vocab_size_multiple` 1, `missing_lm_head: false`, no start embeddings |

- [ ] The stacks use `reference_stack`, which sets each field of `NetworkShape`.

### Network arm and runs

- [ ] `NetworkSpec`, `Network` and `Caches` each have a second arm, `HNet`, behind the feature
  `hnet-1stage-l`. `run_sequential` and `run_parallel` stay one copy each.
- [ ] The arm sets the flag of each input pair to 0. It keeps only the first 256 of the 257
  logits, because the checkpoint has no weights for the flag head.
- [ ] The step uses `StepMode::Gathered`. The forward gives the options
  `(mamba2_scan_options, softmax_options)`, and `softmax_options` has `read_kv_cache: false`.
- [ ] `Network` and `Caches` of two different arms panic with a clear message.
- [ ] **Length check.** `Network` gives its position limit: the attention capacity for `HNet`,
  and `None` for `Mamba`. Before the first call of the network, both runs return an error when
  the token count of the prompt or the run length is more than the limit. The error gives the
  two numbers and the name `attention_capacity`.
- [ ] The settings of the spec are:

  | Setting | Value |
  |---|---|
  | tokenizer | `TokenizerSpec::Byte` |
  | sampler | greedy: no temperature, a repeat penalty of `1.0` |
  | prompt | `"Mamba is the"` |
  | sequential run | 400 bytes, with the BOS and the prompt |
  | parallel run | 100 bytes |

- [ ] **Fallback sampler.** The spec can hold a second `SamplerSettings`. For this checkpoint it
  has the seed `299792458`, the temperature `1.0`, the top-p `0.9` and a repeat penalty of
  `1.0`. `MAMBA_SAMPLER=fallback` selects it in the native binary. With a checkpoint that has
  no fallback, or with another value, the binary stops with an error. The selection is one
  function that takes the spec and the value of the variable as an `Option`, so that a test sets no
  environment variable.

### Load module

- [ ] Add a module next to `src/common/store_load.rs`, for example
  `src/common/hnet_load.rs`. Gate it on the feature and on a target that is not wasm. It uses
  `WeightsSource::File` and the current hub client.
- [ ] The load path of the Mamba checkpoints and the rules of `key_remapping` do not change. Only
  these two changes of `src/common/store_load.rs` are part of this ticket:
  - `ALLOWED_MISSING` becomes `pub(crate)`, and the new module uses it.
  - The test `manifests_cover_the_whole_checkpoint` supports a manifest with several layer groups.
    Each group has a key prefix and a layer count. A Mamba checkpoint has one group. This checkpoint
    has three: 4 encoder layers, 4 decoder layers and 22 main layers.
- [ ] It does these steps:
  1. Read the tensors with `get_all_tensors()` of a `SafetensorsStore` that has no key remapping
     and no adapter.
  2. Rename each key with the table below.
  3. Compare the dtype and the shape of each source tensor with the expected values, before any
     transform. The expected shape comes from the topology, in the PyTorch layout. For a `Wqkv`, it
     is `[3·d_model, d_model]`. A tensor that differs gives an error, so no closure can panic on it.
  4. Split the rows of each `Wqkv` into three equal parts: `query`, `key` and `value`.
  5. Permute the rows of `query` and `key` inside each head, as "Permutation" states. Do this in
     the PyTorch layout `[out, in]`, before the transpose.
  6. Transpose each 2-D weight of a `Linear`. The embedding is not a `Linear`, so do not
     transpose it.
  7. Call `module.apply(tensors, None, None, true)`. The last argument skips the enum segment of
     the router (`Cosine`).
- [ ] **Memory.** The load holds no second full copy of the weights. Transform one tensor at a
  time. For example, give `apply` tensors from `burn::store::burn_pack::Tensor::deferred`, whose
  closure transforms the bytes when `apply` reads them. burn re-exports this path, so do not add
  `burn-pack` to `Cargo.toml`. The largest tensor has 48 MiB.
- [ ] **Strict result.** The load returns an error, with the names, in each of these cases:
  - A parameter is missing that is not `flag_embedding`, `flag_head.weight` or
    `flag_head.bias`.
  - One of those three parameters is not missing.
  - `unused` is not empty.
  - `errors` is not empty.
  - A source tensor has a wrong shape or a wrong dtype. Step 3 finds this before `apply` runs.
  - A checkpoint key matches no rule of the table.

| Checkpoint key | Parameter path | Transform |
|---|---|---|
| `embeddings.weight` | `embedding.weight` | none |
| `lm_head.weight` | `lm_head.weight` | transpose |
| `backbone.{encoder,decoder}.layers.{i}.norm1.weight` | `hnet.stages.0.{encoder,decoder}.real_layers.{i}.norm.gamma` | none |
| `backbone.{encoder,decoder}.layers.{i}.mixer.X` | `hnet.stages.0.{encoder,decoder}.real_layers.{i}.block.X'` | see below |
| `backbone.{encoder,decoder}.rmsnorm.weight` | `hnet.stages.0.{encoder,decoder}_norm.gamma` | none |
| `backbone.routing_module.{q,k}_proj_layer.weight` | `hnet.stages.0.router.{q,k}_proj.weight` | transpose |
| `backbone.residual_proj.weight` | `hnet.stages.0.residual_proj.weight` | transpose |
| `backbone.residual_proj.bias` | `hnet.stages.0.residual_proj.bias` | none |
| `backbone.main_network.pad_dimension` | `hnet.main.pad_dimension` | none |
| `backbone.main_network.main_network.rmsnorm.weight` | `hnet.main.norm.gamma` | none |
| `backbone.main_network.main_network.layers.{i}.norm1.weight` | `hnet.main.layers.real_layers.{i}.norm.gamma` | none |
| `backbone.main_network.main_network.layers.{i}.norm2.weight` | `hnet.main.layers.real_layers.{i}.norm2.gamma` | none |
| `backbone.main_network.main_network.layers.{i}.mlp.fc{1,2}.weight` | `hnet.main.layers.real_layers.{i}.mlp.fc{1,2}.weight` | transpose |
| `backbone.main_network.main_network.layers.{i}.mixer.Wqkv.weight` | `hnet.main.layers.real_layers.{i}.block.core.{query,key,value}.weight` | split, permute `query` and `key`, transpose |
| `backbone.main_network.main_network.layers.{i}.mixer.out_proj.weight` | `hnet.main.layers.real_layers.{i}.block.core.output.weight` | transpose |

The names `X'` of the Mamba-2 block are those of `key_remapping` for `mamba2-130m`:

- `A_log` becomes `a_log_h`, `D` becomes `d_h`, and `dt_bias` becomes `dt_bias_h`.
- `norm.weight` becomes `norm.gamma`.
- `in_proj.weight` and `out_proj.weight` keep their names, with a transpose.
- `conv1d.weight` and `conv1d.bias` keep their names, with no transform.

### Permutation

The checkpoint pairs dim `j` with dim `j + 24` in the first 48 of the 96 dims of each head. Our
block pairs adjacent dims. So row `i` of the new head is row `π[i]` of the old head:

```text
π = [0, 24, 1, 25, …, 23, 47, 48, 49, …, 95]
π[2j] = j,  π[2j + 1] = j + 24   for j < 24
π[i] = i                         for i ≥ 48
query'[h·96 + i, :] = Wq[h·96 + π[i], :]
key'  [h·96 + i, :] = Wk[h·96 + π[i], :]
```

`value` and `output` do not change. Compute `π` from the head dim and the rotary width of the
topology, so that a small test model can use the same code.

### Automated tests

These tests need no weights. The app loads and runs only f32 (ADR-0003). So each float tolerance
below is a plain constant. It equals the f32 value of `dtype_tol(1e-4)` in burn-stack. Do not add
a burn-stack dev-dependency for it.

- [ ] **Manifest.** A vendored manifest has the names and the shapes of the checkpoint, from
  "Checkpoint header" below. Expanded over the layers, it has exactly 214 tensors.
  - The transform gives exactly 258 parameter paths, with no path twice.
  - These paths and shapes equal those of the built network, minus the three flag parameters.
  - The test reads the shapes of the full topology with a `ModuleVisitor` and
    `Param::lazy_shape()`. So it draws no weight and needs little memory.
  - Each rule of the key table matches at least one tensor.
- [ ] **Strict load.** On a small random model, a complete set of tensors loads. Then each of
  these changes gives an error that names the tensor:
  - one tensor less,
  - one more tensor with an unknown name,
  - one `Linear` weight with a wrong shape,
  - one `Wqkv` with a wrong shape, for example one row less. It gives an error, not a panic.
- [ ] **Load values.** On that model, each loaded parameter equals the expected transform of its
  tensor, exactly. This includes `query`, `key` and `value` of one `Wqkv`.
- [ ] **Permutation.** A small random `CausalSoftmaxAttention` has 2 heads, a head dim of 96 and
  `rotary_width: Some(48)`. Its weights come from random PyTorch-layout matrices, through the load
  transform.
  - The expected outputs come from a direct computation in the test. It turns the first 48 dims
    of `q` and `k` by halves: `x₀' = x₀·cos − x₁·sin` and `x₁' = x₁·cos + x₀·sin`, with
    `x₀ = x[j]` and `x₁ = x[j + 24]`. The angle is `position / 10000^(2j/48)`. Then it applies the
    causal softmax with the scale `1/√96`.
  - The outputs agree within `1e-4`, as the largest difference divided by the largest expected
    magnitude or by 1.
  - Without the permutation, the same comparison gives more than `1e-2`.
- [ ] **Step modes.** On a small random `HNetVocabNetwork<Mamba2, CausalSoftmaxAttention>` with 2
  rows and at least 12 tokens, `StepMode::Masked` and `StepMode::Gathered` give equal logits within
  `1e-4`.
  - The test asserts that at least one position is kept and that at least one is not kept, after
    the first position. Else it proves nothing.
  - The forward with `read_kv_cache: false` gives the same logits within `1e-4`.
- [ ] **Limits.** On a small random network in the run wrapper, a run length of the attention
  capacity plus 1 gives the length error, in both runs. So does a prompt with too many bytes. A run
  length equal to the attention capacity gives no error.
- [ ] **Finite logits.** Set `lm_head.weight` of a small random network to NaN, so that the NaN
  reaches each logit. Then a sequential run and a parallel run each give the finite-check error of
  ticket 14, not a normal stop.
- [ ] **Sampler selection.** The function that selects the sampler has a test with these cases:
  - no value: the default sampler of the checkpoint,
  - `fallback`, with a checkpoint that has a fallback: that fallback,
  - `fallback`, with a checkpoint that has none: an error,
  - an unknown value: an error that names the value.
- [ ] The test of the whole header (`#[ignore]`, `manifests_cover_the_whole_checkpoint`) also
  covers this manifest, with its three layer groups. The agent does not run it, because it can fetch
  2.72 GB.
- [ ] The two tests that call `key_remapping` still run on only the four Mamba manifests.
- [ ] `./scripts/check.sh` passes, with the native build, the tests and the two wasm builds.
- [ ] The bench compiles with the feature, and it skips the entry:
  `cargo check --benches --no-default-features --features "native,backend-flex,backend-simd,mamba1-130m,mamba2-130m,mamba3-siso-187m,mamba3-mimo-187m,hnet-1stage-l"`.
- [ ] A native build with only this checkpoint compiles with no warning:
  `cargo check --no-default-features --features "native,backend-flex,backend-simd,hnet-1stage-l"`.

### Manual native gates

Ask the user before each fetch, load or run of the 2.72 GB model. This machine has a memory cap of
10 GiB, and a load has a peak RSS of about 4.80 GiB. The command is:
`RUSTFLAGS="-C target-cpu=native" MAMBA_CHECKPOINT=hnet-1stage-l cargo run --release --no-default-features --features "native,backend-flex,backend-simd,hnet-1stage-l"`.

- [ ] **Coherent text.** The sequential run of 400 bytes gives coherent text. If the greedy text
  loops, run again with `MAMBA_SAMPLER=fallback`.
- [ ] **Run agreement.** With the greedy sampler, the parallel run and the sequential run give the
  same text over the 100 bytes of the parallel run. This compares the fast path with the step.
- [ ] **Memory of the load.** The peak RSS at the end of the load is at most 6.0 GiB. Read `VmHWM` in
  `/proc/<pid>/status` after the log line of the built network and before the first run. The load
  probe gave 4.80 GiB, and a second full copy would give about 7.3 GiB.
- [ ] Record the two texts, the load time and the peak RSS under `## Comments`. No gate compares
  logits with the Python code.

### Docs

- [ ] `README.md` has a line for the native-only checkpoint: its size, its byte tokenizer, its
  command, and that it has no web demo. It also names `MAMBA_SAMPLER`.
- [ ] Update `AGENTS.md`, `docs/file-map.md` and the seam table of `docs/agents/testing.md`.
- [ ] Update `GLOSSARY.md` through the `domain-modeling` skill. The entry **Checkpoint** says that
  each checkpoint has one family, and this one has two. Add
  `softmax-attention` to the entry **Family feature**. Add a term for a native-only checkpoint.
- [ ] Bump the version from `0.12.0` to `0.13.0` only if a public item of the library breaks.

## Context

The order of the tickets of this effort is below. They all stay in
`.scratch/hnet-1stage-l/issues/` of burn-mamba, and each one changes one repo.

| Ticket | Repo | Blocked by |
|---|---|---|
| `07-reconcile-burn-stack-branches.md` | burn-stack | none |
| `08-burn-stack-grad-horizon-hook.md` | burn-stack | 07 |
| `09-mamba3-rope-trick-rename.md` | burn-mamba | none |
| `10-burn-mamba-pin-gates-and-padding-prep.md` | burn-mamba | 08, 09 |
| `11-softmax-attention-family-and-contracts.md` | burn-mamba | 10 |
| `12-softmax-attention-fast-path.md` | burn-mamba | 11 |
| `13-example-migrate-to-current-api.md` | burn-mamba-example | 12 |
| `14-example-enums-byte-tokenizer-and-sampler.md` | burn-mamba-example | 13 |
| `15-example-hnet-1stage-l-checkpoint.md` (this ticket) | burn-mamba-example | 14 |

What the earlier tickets deliver:

- **Tickets 11 and 12.** `CausalSoftmaxAttentionConfig { attention, sliding_window }` over
  `SoftmaxAttentionSettings`, with the weights `core.query`, `core.key`, `core.value` and
  `core.output`. `SoftmaxAttentionOptions` has `read_kv_cache`. An overflow of the KV cache gives
  NaN.
- **Ticket 13.** The app on the current API. Its burn-mamba pin already holds the softmax attention
  family. The app reaches the H-Net types through `burn_mamba::burn_stack::modules`.
- **Ticket 14.** The enums `NetworkSpec`, `TokenizerSpec`, `Network` and `Caches`, with a `Mamba`
  arm. Also `SamplerSettings`, `RunSettings`, the byte tokenizer (BOS 254, EOS 255) and the finite
  check.

Facts and reasons from the design:

- **Why the length check is sufficient.** The main stack reads at most one kept position for each
  byte. So a run that passes the check cannot overflow a KV cache.
- **Why `default_max_window` is 400.** Each call copies the rotary table of each layer. At 400
  positions, all the tables take about 3.22 MiB. An equal value removes a second limit.
- **Memory.** In f32, the KV caches of the main stack take about 103 MiB at 400 positions. The load
  probe gave 11.2 s, 2.70 GiB of anon memory and a peak RSS of 4.80 GiB. A second full copy adds up
  to 2.53 GiB.
- **The rotary trap.** A wrong pairing still gives text that looks sensible. Only the permutation
  test finds it.
- **Positions.** The rotary positions of the main stack count its kept positions, not the bytes. The
  cache of the block does this with no code here.
- **Routing.** The defaults of burn-stack give the routing of the checkpoint: a cosine router,
  `RoutingMode::Start` and no other option.
- **The parameter paths.** A trial network of this shape, with a Mamba-2 main stack, printed each path
  of the key table except the four of `block.core`. Its large weights stayed lazy. Ticket 11 gives the
  four other paths.
- **Backends.** Test on `flex`. The mask convention of the tch backend is not verified.

### Checkpoint header

The file has 2,717,648,240 bytes and 214 tensors, all F32.

| Name | Shape |
|---|---|
| `embeddings.weight`, `lm_head.weight` | `[256, 1024]` |
| `backbone.encoder.rmsnorm.weight`, `backbone.decoder.rmsnorm.weight` | `[1024]` |
| `backbone.routing_module.q_proj_layer.weight`, `backbone.routing_module.k_proj_layer.weight` | `[1024, 1024]` |
| `backbone.residual_proj.weight` | `[1024, 1024]` |
| `backbone.residual_proj.bias` | `[1024]` |
| `backbone.main_network.pad_dimension` | `[512]` |
| `backbone.main_network.main_network.rmsnorm.weight` | `[1536]` |

Each of the 8 layers `backbone.{encoder,decoder}.layers.{0..3}` has 9 tensors:

| Suffix | Shape |
|---|---|
| `norm1.weight` | `[1024]` |
| `mixer.in_proj.weight` | `[4384, 1024]` |
| `mixer.conv1d.weight` | `[2304, 1, 4]` |
| `mixer.conv1d.bias` | `[2304]` |
| `mixer.dt_bias`, `mixer.A_log`, `mixer.D` | `[32]` |
| `mixer.norm.weight` | `[2048]` |
| `mixer.out_proj.weight` | `[1024, 2048]` |

Each of the 22 layers `backbone.main_network.main_network.layers.{0..21}` has 6 tensors:

| Suffix | Shape |
|---|---|
| `norm1.weight`, `norm2.weight` | `[1536]` |
| `mixer.Wqkv.weight` | `[4608, 1536]`, with the rows of Wq, then Wk, then Wv |
| `mixer.out_proj.weight` | `[1536, 1536]` |
| `mlp.fc1.weight` | `[8192, 1536]` |
| `mlp.fc2.weight` | `[1536, 4096]` |

The counts are 10 + 8 × 9 + 22 × 6 = 214. Each `Wqkv` becomes three parameters, so the total is
214 + 22 × 2 = 258.

## Names that stay

| Name | What it is |
|---|---|
| `checkpoints` in `scripts/check.sh` | The list of the checkpoints with a web demo. The new id is not in it. |
| `ALLOWED_MISSING` in `src/common/store_load.rs` | The same three flag parameters, for the Mamba checkpoints. Its value does not change. Only its visibility does. |
| `key_remapping` | The 1-to-1 rules of the Mamba checkpoints. It cannot split a tensor, so do not extend it. |
| `MambaWrapperBuilder` | The builder of the browser page, for Mamba only |

## References

- `src/common/store_load.rs`: the strict load, the vendored manifests and their tests.
- `src/common/mod.rs`: `hf::mamba2_130m::topology()`, `reference_stack`, `CHECKPOINTS` and the
  checklist.
- `../burn-stack/src/modules/hnet/shape.rs` (`HNetVocabShape`, `HNetShape`, `HNetStageShape`),
  `../burn-stack/src/modules/hnet/network.rs` and `StepMode` in
  `../burn-stack/src/modules/hnet/mod.rs`.
- `forward_equals_step_unrolled` in `../burn-stack/src/modules/hnet/tests.rs`: the prior art for the
  test of the step modes.
- `../burn-mamba/src/softmax_attention/`: the block, its config and its options.
- `../burn-mamba/.scratch/hnet-1stage-l/issues/01-goombalab-module-map.md`,
  `../burn-mamba/.scratch/hnet-1stage-l/issues/05-load-probe.md` and
  `../burn-mamba/.scratch/hnet-1stage-l/issues/06-byte-model-in-example.md`: the resolved
  decisions.
- `../burn-mamba/docs/source-terms.md`: the words of goombalab in our terms.
- burn-store 0.22.1 in the cargo registry: `src/traits.rs` (`apply`, `get_all_tensors`) and
  `src/apply_result.rs`. burn-pack 0.22.1: `src/tensor.rs` (`Tensor::deferred`), which
  the app reaches as `burn::store::burn_pack`.
- `docs/adr/0002-hardcoded-topologies.md`, `docs/adr/0003-weights-load-as-f32.md` and
  `docs/adr/0004-compile-time-list-run-time-pick.md`.
- Seams in `docs/agents/testing.md` of burn-mamba-example: "Checkpoint against module", "Manifest
  against checkpoint", "Compiled-in checkpoint list" and "Sequential against parallel".

## Comments

- Committed locally on `main` in `burn-mamba-example` at
  `1dfee71b664be9840dae10706417921d4a495905` (version `0.13.0`). Not pushed.
- Automated checks passed with zero warnings: `./scripts/check.sh` (76 tests
  passed, 2 ignored, both wasm builds clean), bench `cargo check`, native-only
  `hnet-1stage-l` `cargo check`, and the wasm `compile_error!` check.
- Measured random-weight test margins: permutation error `5e-7` vs `0.23`
  without permutation, and step-mode / fast-path agreement `6e-7` with 15 of 30
  positions kept after the first.
- Manual native gates passed on `flex` (user run):
  - Load time: about 25 s.
  - Peak RAM: about 3 GB (below the 6.0 GiB gate).
  - Generation rate: 1.35 bytes/s.
  - Sequential greedy text: `"Mamba is the name of a species of venomous snake found in Africa. The snake is also known as the African rock python, the African rock python, ..."` (coherent start, then greedy repetition).
  - Parallel greedy text matched the sequential start (`"Mamba is the name of a species"`).
  - User approved resolving the ticket and pushing `burn-mamba-example` `main` while testing `MAMBA_SAMPLER=fallback` on CUDA.
