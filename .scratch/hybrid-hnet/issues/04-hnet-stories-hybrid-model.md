# 04: `hnet-stories` on the hybrid H-Net

Repo: burn-mamba

Status: ready-for-agent

Blocked by: 02-mamba-hybrid-hnet-config.md, 03-multiword-chunk-probe.md

Spec: `../spec.md`

**What to build:** `examples/hnet-stories` builds, trains, samples and probes a
`MambaHybridHNetVocabNet` (ticket 02), so a `model_config.json` can put causal
softmax attention layers at any position of any stack. The two default configs
keep their layers, their order and their param counts (984,479 and 998,776):
every block of a default is `Left`. Training and each evaluation run the fast
path of attention from fresh caches. The example checks the attention capacity
at start, and `--attn-capacity` overrides it.

### The model

- [ ] `HNetStoriesConfig::model` becomes a `MambaHybridHNetVocabNetConfig`.
  `ModelConfigExt::Model` becomes `MambaHybridHNetVocabNet`. Replace each
  `MambaHNetVocabNet` of `model.rs`, `training.rs`, `inference.rs`, `main.rs`
  and `tests.rs`.
- [ ] `model_config(flags)` builds each default as today, then wraps it with
  `MambaHybridHNetVocabNetConfig::from_mamba`. The header table of
  `model_config` and the module header of `model.rs` stay true.
- [ ] The old `model_config.json` format (`stage_blocks` of one config each,
  `main_block`) no longer loads, and the old checkpoints no longer load (each
  block path gets a `Left` segment). Do not add a loader for the old format.
  State this in the README, with the reason: the old runs keep their tagged
  binaries (`tmp/1m-b/build.sh`).

### The options

- [ ] `Settings::scan_options: (MambaScanOptions, MambaScanOptions)` becomes the
  options of the hybrid H-Net, `(MambaHybridOptions, MambaHybridOptions)`: the
  stages, then the main stack. The Mamba halves come from the current CLI flags
  (`--ssd-path`, `--main-ssd-path`, …), as today. Rename the field (for
  example `hnet_options`) and its docs.
- [ ] A forward from fresh caches uses `SoftmaxAttentionOptions` with
  `read_kv_cache = false` (the fast path) in both halves:
  `forward_opened` in `training.rs` and every `forward_opened` of
  `inference.rs` (prompting, `--context-use`, `--long-stories`,
  `--chunk-probe`). The fast path is exact from an empty KV cache (ticket 02
  tests it), it costs `s × s` scores in place of `s × (c + s)`, and on cubecl a
  call with no mask can use a flash kernel.
- [ ] A forward from carried caches (the `Some(caches)` arm of `training.rs`,
  used when `run_len > 1`) uses `read_kv_cache = true`, so a window reads the
  pairs of the earlier windows. `step` and `prime` keep their current calls:
  the step of attention reads its KV cache.

### The attention capacity

With no sliding window, each attention call needs `s ≤ c` (a host assert, also
on the fast path), and its rotary table needs `s ≤ L`. The capacity `c` is
`default_attention_capacity`, and `L` is `default_max_window`, in the
`SoftmaxAttentionSettings` of each `Right` block. Early in training a stage can
keep almost every position, so a stage stack and the main stack can see a
sequence as long as the outer one.

- [ ] At start, for a training run, the example checks each `Right` block of
  each stack: both `c` and `L` are at least the longest training sequence (the
  largest bucket, or `seq_len` with no bucketing, plus `n_start_embeddings`,
  rounded up to `chunk_multiple`). The panic message names the stack, the real
  layer, the two values and `--attn-capacity`.
- [ ] Add `--attn-capacity <n>`. It sets `c` and `L` of every `Right` block of
  the model config before the example builds the network and loads a
  checkpoint into it. `c` and `L` are fields of the spec, not params, so the
  record must not restore the old values. Check with a test (or a run under
  **Comments**) that the new value reaches the fresh caches after the load.
- [ ] The evaluations that know their longest input (`--context-use`,
  `--long-stories`, the prompted samples) check it against `c` and `L` before
  their first call, with a message that names `--attn-capacity`. A config with
  no `Right` block skips each check.

### Docs

- [ ] `examples/hnet-stories/README.md`: add a section on hybrid configs. It
  gives these items:
  - how a `model_config.json` places an attention layer (`HNetStageBlocks`,
    `Schedule::Custom`, the `Left`/`Right` variants),
  - the options and the two paths,
  - the capacity rule and `--attn-capacity`,
  - the VRAM note: stage-0 global attention costs `s²` scores per head. A
    sliding window saves no memory here, because the mask of a windowed call
    is dense.
  - the format change of the JSON and the checkpoints.
- [ ] The module headers of `training.rs` and `inference.rs`, where they name
  the network type or the scan options.

### Tests

The seam is "Example data and hand-set solutions" (`docs/agents/testing.md`):
`examples/hnet-stories/tests.rs`.

- [ ] `default_model_flags_give_the_two_stage_config` and
  `one_stage_flag_gives_the_one_stage_config` pass with the new type, with the
  same param counts (984,479 and 998,776) and the same layer counts. Each block
  of a default is `Left`.
- [ ] A small hybrid config (`tiny_hnet` style): an attention layer in each
  stack, the main stack with `Schedule::Custom`. It survives
  `json_round_trip`, it builds, and `Settings`' forward of a training batch from
  fresh caches equals the forward with `read_kv_cache = true`. Tolerance
  `dtype_tol(1e-4)`.
- [ ] The capacity check panics on a hybrid config whose `c` is less than the
  longest training sequence, and `--attn-capacity` lifts it. Use
  `panic_text` and check a word of the message.
- [ ] A test of a new signature passes at its first run. Break the new code
  once for each such test (for example, skip the capacity check, or apply
  `--attn-capacity` after the build), run the test, and record each break in
  **Mutation result**.

### Close

- [ ] `cargo test --examples -j 1 -- --test-threads=1`,
  `cargo test --lib -- --test-threads=1` and `./scripts/check.sh` pass.
- [ ] Do not run `reset-majority` or any GPU training: the user runs the
  training on Colab. A flex run of a few steps of the default config (a CPU job)
  is fine as a smoke test of the build, for example
  `BURN_DEVICE=flex cargo run --release --example hnet-stories -- --training -a tmp/hybrid-hnet/flex-smoke …`
  with a small step count.
- [ ] Commit (title, short body, `Co-Authored-By:` trailer). Run
  `/mattpocock-skills:code-review` on the commits of this ticket, and commit the
  fixes on top.
- [ ] Set `Status: resolved` and commit this file.

## Context

The tickets of the spec (`../spec.md`), in order:

1. burn-stack `../burn-stack/.scratch/hybrid-hnet/issues/01-hnet-per-stack-block-configs.md`:
   `HNetStageBlocks<C>` (`encoder: Vec<C>`, `decoder: Option<Vec<C>>`),
   `HNetVocabShape::init_of`, `muon_plan_of`.
2. `02-mamba-hybrid-hnet-config.md`: `MambaHybridHNetVocabNet`,
   `MambaHybridHNetVocabNetConfig { shape, stage_blocks, main_blocks }`,
   `from_mamba`, and a test that the fast path equals the general path from
   fresh caches.
3. `03-multiword-chunk-probe.md`: the multi-word probe stories. It landed
   first, so a binary at ticket 03 still probes the old checkpoints.
4. This ticket.
5. `05-gen-py-attention-layouts.md`: `tmp/1m-b/gen.py` writes the hybrid JSON
   of this ticket.

The LR multipliers of `training.rs` group the params by path prefix
(`hnet.stages.{s}.`, then the main stack). An attention layer of a stack sits
under the prefix of that stack, so it takes the multiplier of its stage. Check
that this still holds with the `Left`/`Right` path segments.

## Names that stay

| Name | What it is |
|---|---|
| `model_config(flags)` | The defaults of the example. Its output type changes, its layers do not. |
| `HNetStoriesConfig` | The saved model config. Only the type of `model` changes. |
| The CLI flags of the scan options | `--ssd-path`, `--ssd-chunk-len`, `--pathway` and the `--main-*` flags keep their names and meaning. |

## Burn config rules

These rules come from `../burn-stack/docs/burn/config-semantics.md`.

- **§1 rule 3, and §6 trap 1.** `HNetStoriesConfig::model` changes type, so an
  old JSON fails to load. This is intended (see "The model").
- **§1 rule 5, and §5.** The JSON tests use `json_round_trip` of `tests.rs`
  (`config_to_json` and `load_binary`).

## References

- `examples/hnet-stories/{model.rs, training.rs, inference.rs, main.rs, cli.rs, tests.rs, README.md}`.
- `src/family/hybrid.rs` (after ticket 02), `src/softmax_attention/mod.rs` (the
  two paths, the capacity, the overflow rules), `src/softmax_attention/core.rs`
  (`SoftmaxAttentionOptions`), `src/softmax_attention/settings.rs`.
- `examples/hnet-stories/tmp/1m-b/ORIENTATION.md` §2 (the run constraints:
  VRAM, CUDA features, the flex device for accounting).

## Comments
