# 02: The config of a hybrid H-Net of Mamba and softmax attention

Repo: burn-mamba

Status: ready-for-agent

Blocked by: ../burn-stack/.scratch/hybrid-hnet/issues/01-hnet-per-stack-block-configs.md

Spec: `../spec.md`

**What to build:** burn-mamba gives a hybrid H-Net: an H-Net whose stacks (the
encoder and decoder of each stage, and the main stack) hold `MambaBlock` and
`CausalSoftmaxAttention` real layers at any position. It uses
`HNetStageBlocks`, `HNetVocabShape::init_of` and `muon_plan_of` of burn-stack
ticket 01. This ticket adds a type alias, a serializable config, the tests of a
whole hybrid H-Net, and the doc updates. The pin moves to the pushed commit of
burn-stack ticket 01.

### Pin

- [ ] Move both `rev` values of burn-stack in `Cargo.toml` to the pushed commit
  of burn-stack ticket 01 (its **Comments** give the hash). Follow "The
  burn-stack pin" of `docs/agents/issue-tracker.md`. During the work, the
  `[patch]` at the end of `Cargo.toml` can point at `../burn-stack`. Comment it
  out before each commit, and run `cargo check` to update `Cargo.lock`.
- [ ] burn-stack stays at 0.54.0 and this ticket only adds API, so the version
  of burn-mamba does not change.

### Types and config

In `src/family/hybrid.rs`, beside the other hybrid configs:

- [ ] `pub type MambaHybridHNetVocabNet = HNetVocabNetwork<MambaHybridBlock,
  MambaHybridBlock>;`
- [ ] `MambaHybridHNetVocabNetConfig`, `#[derive(Config, Debug)]`, with the fields
  - `shape: HNetVocabShape`,
  - `stage_blocks: Vec<HNetStageBlocks<MambaHybridBlockConfig>>`: one entry
    per stage, outermost first,
  - `main_blocks: Vec<MambaHybridBlockConfig>`: the main stack.
  Each list holds one config for each real layer of its stack, or one config
  for all of them.
- [ ] `init(&self, device) -> MambaHybridHNetVocabNet` calls
  `self.shape.init_of(&self.stage_blocks, &self.main_blocks, device)`.
  `muon_plan(&self)` (behind `feature = "optim"`) calls `muon_plan_of`.
  Implement `ModelConfigExt` as the other hybrid configs do.
- [ ] `MambaHybridHNetVocabNetConfig::from_mamba(config: &MambaHNetVocabNetConfig)
  -> Self`: the same network with every block `Left`. Each stage gives
  `HNetStageBlocks::uniform(Left(stage_block), has_decoder)`, and the main
  stack gives `vec![Left(main_block)]`.
- [ ] The options of the network are `(MambaHybridOptions, MambaHybridOptions)`:
  the stage stacks, then the main stack. State it in the docs of the config.
- [ ] Export the new names from `src/lib.rs` and the prelude, beside the other
  hybrid names.

### ADR and docs

- [ ] `docs/adr/0016-a-hybrid-stack-is-a-layer-stack-of-either-blocks.md`:
  replace the consequence "The H-Net takes one block config for each stage. A
  hybrid stage is later work." with the hybrid H-Net: one list for each stack,
  the config `MambaHybridHNetVocabNetConfig`, the options pair.
- [ ] The header of `src/family/hybrid.rs` and of `src/family/mod.rs`: name the
  hybrid H-Net.
- [ ] `docs/file-map.md` and `GLOSSARY.md`, where they list the hybrid configs
  or say that the H-Net cannot be hybrid.

### Tests

The seam is "Forward/step parity" (`docs/agents/testing.md`):
`src/family/tests/hybrid.rs`. Reuse its helpers (`mamba()`, `attention()`,
`options_with(read_kv_cache)`, `assert_close`, `param_paths`) and the H-Net
tests of `src/family/tests/block.rs` (`hnet_mixes_stage_and_main_family`,
`hnet_end_mode_matches_step_for_cosine_and_predictor`). Tolerance
`dtype_tol(TOL)`, `TOL = 1e-4` (the constant of `hybrid.rs`).

The test network: a 2-stage hybrid H-Net with Mamba-3 blocks (`m3`) and causal
softmax attention, small widths. Each encoder, each decoder and the main stack
hold at least one Mamba and one attention real layer. The main stack uses
`Schedule::Custom` with a Mamba real layer applied twice. Use `RoutingMode::End`
with `MlpPredictor` on at least one test, as the example does. Choose the KV
capacity and the rotary rows of the attention configs at least as large as the
longest sequence of the test, at every stage.

- [ ] `forward` equals `step` unrolled, in `StepMode::Masked` and in
  `StepMode::Gathered` (the logits, and the caches with `cache_diff`).
- [ ] `forward` splits into windows through the caches (the general path of
  attention, `read_kv_cache = true`).
- [ ] From fresh caches, `forward` with `read_kv_cache = false` in both halves of
  the options equals `forward` with `read_kv_cache = true` (the logits and the
  ratio losses). `hnet-stories` trains on the fast path (ticket 04), and this
  test is its guarantee.
- [ ] Padded rows match each row alone.
- [ ] A JSON round trip (`config_to_json`, `MambaHybridHNetVocabNetConfig::load_binary`)
  keeps the network: the same param paths and the same logits under one
  seed.
- [ ] The param paths hold the variant: an attention weight of each stack reads
  `…stages.<s>.encoder.real_layers.<i>.block.Right.core.query.weight` (read the
  real format from `param_paths` first). A Mamba weight reads
  `…block.Left.Mamba3…`.
- [ ] The Muon plan selects each Muon weight of each stack once: the attention
  projections of every stack and the Mamba projections (copy
  `the_muon_plan_of_a_hybrid_network_selects_each_weight_once`).
- [ ] `from_mamba` of a `MambaHNetVocabNetConfig` gives the same param count as
  that config. Then check whether, under one seed, the two networks give the
  same logits. If they do, keep that check in the test. If they do not (the
  init draws in another order), drop that check and record the reason under
  **Decisions**.

A test of a new signature passes at its first run. Break the new code once for
each such test (for example, give `init` the first config of each list only,
or pass `read_kv_cache = true` where the test asks for `false`), and run the
test. It must fail. Record each break in **Mutation result**.

### Close

- [ ] `cargo test --lib family -- --test-threads=1`, then
  `cargo test --lib -- --test-threads=1`, `cargo test --examples -j 1 --
  --test-threads=1`, `cargo doc --all --no-deps` and `./scripts/check.sh` pass.
- [ ] Commit (title, short body, `Co-Authored-By:` trailer). Run
  `/mattpocock-skills:code-review` on the commits of this ticket, and commit the
  fixes on top.
- [ ] Set `Status: resolved` and commit this file.

## Context

The tickets of the spec (`../spec.md`), in order:

1. `../burn-stack/.scratch/hybrid-hnet/issues/01-hnet-per-stack-block-configs.md`
   delivers `HNetStageBlocks<C>` (`encoder: Vec<C>`, `decoder: Option<Vec<C>>`,
   `uniform(block, has_decoder)`), `HNetShape::init_of`, `muon_plan_of`, and
   the same on `HNetVocabShape`. Each list holds one config per real layer, or
   one config for all.
2. This ticket.
3. `03-multiword-chunk-probe.md`: new probe stories in `hnet-stories`.
4. `04-hnet-stories-hybrid-model.md`: `hnet-stories` moves to
   `MambaHybridHNetVocabNetConfig` and uses `from_mamba` for its defaults.
5. `05-gen-py-attention-layouts.md`: the research tooling.

`MambaHNetVocabNetConfig` and `MambaHNetVocabNet` do not change.

## Names that stay

| Name | What it is |
|---|---|
| `MambaHNetVocabNetConfig`, `MambaHNetVocabNet` | The H-Net of one Mamba family. Its JSON keeps `{ shape, stage_blocks, main_block }`. |
| `MambaHybridVocabNetConfig`, `MambaHybridLatentNetConfig` | The flat hybrid networks. |
| `MambaHybridOptions` | The options of one hybrid stack. The hybrid H-Net takes a pair of them. |

## Burn config rules

These rules come from `../burn-stack/docs/burn/config-semantics.md`.

- **§1 rules 2 and 4.** `MambaHybridHNetVocabNetConfig` has no generic, so it
  derives `Config` and `Debug` only. Its field types (`HNetStageBlocks<..>`,
  `EitherBlockConfig<..>`) carry the serde traits and a hand-written `Config`.
- **§1 rule 3.** Every field is required in the JSON.
- **§1 rule 5, and §5.** Test the round trip with `config_to_json` and
  `load_binary`.

## Burn autodiff rules

No new gradient test. The padded-row and window tests use the inference
backend, as the other tests of `hybrid.rs` do.

## References

- `src/family/hybrid.rs` (the hybrid configs to copy), `src/family/config.rs`
  (`MambaHNetVocabNetConfig`).
- `src/family/tests/hybrid.rs` and `src/family/tests/block.rs` (the tests to
  copy).
- `src/softmax_attention/mod.rs` (the two paths, the capacity and the
  overflow rules), `src/softmax_attention/settings.rs`
  (`default_attention_capacity`, `default_max_window`).
- `../burn-stack/src/modules/hnet/shape.rs` (after burn-stack ticket 01).
- `docs/adr/0016-*.md`, `.scratch/hybrid-layers/issues/03-hybrid-stack-integration.md`.

## Comments
