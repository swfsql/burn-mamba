# 02: The config of a hybrid H-Net of Mamba and softmax attention

Repo: burn-mamba

Status: resolved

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

### Pin

Both `rev` values are `c7619eab7d2e5e21e823abd556e92d61cd6f42bf` (burn-stack
`c7619ea`, "Tickets: resolve hybrid-hnet 01", pushed). The Comments of ticket
01 give `6d5d641`. `c7619ea` comes after it and changes only the ticket file
of ticket 01, so the code is the same. The `[patch]` stays commented out.
`cargo check` updated `Cargo.lock`. The version stays `0.101.0`.

### Test result

- `cargo test --lib family -- --test-threads=1`: 77 passed.
- `cargo test --lib -- --test-threads=1`: 410 passed, 0 failed, 3 ignored.
  `family::tests::hybrid` holds 19 tests: 10 of the flat hybrid network and 9
  new tests of the hybrid H-Net.
- `cargo test --examples -j 1 -- --test-threads=1`: 70 passed, 0 failed, 2
  ignored. Exit 0.
- `cargo check`, `cargo check --tests` and `cargo doc --all --no-deps`: no
  warnings.
- `./scripts/check.sh`: exit 0. The first run found one sentence of 32 words
  in the crate doc of `src/lib.rs`. The second run passed after the fix.
- Each comparison of the new tests passes at `dtype_tol(1e-4)`.

Each new test passed at its first run. The mutation runs below check each of
them.

### Mutation result

Each break was undone after its run.

- **M1. `init` takes the first config of each list only.** 8 H-Net tests
  fail.
- **M2. `muon_plan` takes the first config of each list only.**
  `the_muon_plan_of_a_hybrid_hnet_selects_each_weight_once` fails.
- **M3. `from_mamba` always adds a decoder list.**
  `from_mamba_gives_the_same_network_in_the_left_variant` fails.
- **M4. The hybrid network of the `from_mamba` test builds under another
  seed.** The logits check of that test fails.
- **M5. `seeded` reads no parameter.** The JSON test and the `from_mamba`
  test fail. A parameter of Burn draws its value at its first read.
- **M6 and M7. `read_kv_cache = true` where the test asks for `false`: in the
  stage half, then in the main half.**
  `each_stack_of_a_hybrid_hnet_reads_its_own_options` fails on each.
- **M8. The second window starts from no caches.**
  `a_hybrid_hnet_splits_into_windows_through_the_caches` fails.
- **M9. The padded forward takes no pad mask.**
  `a_hybrid_hnet_padded_rows_match_each_row_alone` fails.
- **M10. The MLP predictor keeps its output bias of −0.4.** The step test, the
  window test and the fast-path test fail on the check "each stage keeps some
  positions and drops some positions". The padded-rows test also has this
  check now.

### Decisions

- The new test `each_stack_of_a_hybrid_hnet_reads_its_own_options`. The
  fast-path test of the ticket checks that two runs are equal, so the break
  "pass `read_kv_cache = true` where the test asks for `false`" cannot fail
  it. The new test starts from a warm cache, where the fast path gives other
  logits. It uses `Start` routing. Under `End`, a chunk that ends late in the
  window changes the logits of that window by about 1e-7.
- Each stack of the test network holds attention, so the options test does
  not find a swap of the two halves. burn-stack splits the options.
- `from_mamba` maps over `stage_blocks`, not over the stages. So a config with
  a wrong stage count keeps that count, and `init` panics on it as for the
  Mamba config.
- `hnet_net` sets the output bias of each `MlpPredictor` to 0. With the
  default bias of −0.4, a stage of the test can keep no position. The JSON,
  path, Muon and `from_mamba` tests build through `config.init`, so they test
  the default init.
- The `from_mamba` test keeps the check of the same logits under one seed. The
  two networks give the same logits when `seeded` reads each parameter once.
- The config docs add the attention capacity rule of the spec.
- `GLOSSARY.md` does not change. It names no hybrid config and no limit of the
  H-Net.
- `docs/agents/testing.md` (the seam row) and the crate doc of `src/lib.rs`
  also name the hybrid H-Net.

### Review result

`/mattpocock-skills:code-review` of the commits since `1b7b968d2`. The two
agents ran one after the other. Neither found a hard violation or a missing
requirement in the code.

Standards, fixed:

- The doc of `muon_plan` named `HNetShape::muon_plan_of`. It names
  `HNetVocabShape::muon_plan_of`, which the code calls.
- The doc of `attention_of_width` said "Both cover `SEQ`". The longest
  sequence is a warm window of 4 positions and then `SEQ` positions (16). The
  doc says so.
- A list item of the header of `src/family/tests/mod.rs` held a sentence
  fragment.
- Two statements of `each_stack_of_a_hybrid_hnet_reads_its_own_options` were
  on one line.

Standards, not changed:

- `cache_row` and `right_pad` repeat `cache_row` and `pad_mask` of
  `src/padding/tests.rs`. They are private helpers of two test modules, and
  the ticket says to copy the tests.
- The Muon report parse repeats the flat test. The ticket says to copy that
  test.
- The `'M'`/`'T'` layout strings stay, as the `'L'`/`'R'` characters of the
  flat tests.
- `HNET_MAIN_VARIANTS` stays a hand-set value. A test compares against a value
  that it does not compute from the same constants.
- `ratio_loss(3.0)` stays, as in `src/family/tests/block.rs`.

Spec, fixed:

- The doc of the options test states that it does not find a swap of the two
  halves.
- The Mutation result and the Decisions are in this file.

Spec, not changed:

- The pin is on `c7619ea`, not on `6d5d641` (see **Pin**).
