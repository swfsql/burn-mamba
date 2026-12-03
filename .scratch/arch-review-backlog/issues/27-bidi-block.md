# 27: The Mamba blocks are causal blocks, and a bidirectional stack is a layer stack

Status: resolved

Blocked by: `../burn-stack/.scratch/arch-review-backlog/issues/14-stack-unit.md` (pushed)

This ticket is the burn-mamba half of burn-stack tickets 20 and 14. The triage split
burn-stack ticket 14 by repo. Its **Triage notes** give the checks against the code
and the decisions of the maintainer, with the rejected options.

**Files:** `src/family/` (`block.rs`, `adapters.rs`, `config.rs`, `mod.rs`, and the
tests `block_contract.rs`, `config.rs`, `optim.rs`), `src/lib.rs`, `examples/mnist-ae/`,
`README.md`, `examples/README.md`, `Cargo.toml`, `Cargo.lock`.

## Agent brief

**Category:** enhancement

**Summary:** burn-mamba follows burn-stack tickets 20 and 14. Each Mamba block
implements `Block` and `CausalBlock`. `MambaBidiLayers` becomes a
`Layers<BidiBlock<MambaBlock>>`, and `mnist-ae` moves to it. The burn-stack pin moves
to the pushed commit of ticket 14.

**Context:** The order of the tickets:

1. burn-stack `.scratch/arch-review-backlog/issues/20-causal-block.md`: `Block` keeps
   the forward part, and `CausalBlock: Block` holds `block_step`,
   `block_forward_packed` and `reset_align`. The 11 block contracts become 8 on
   `Block` and 8 on `CausalBlock`.
2. burn-stack `.scratch/arch-review-backlog/issues/14-stack-unit.md`: `BidiBlock<M>`,
   `BidiCache<C>` and `BidiBlockConfig<C>` arrive. `BidiLayers`, `BidiLayerPair`,
   `BidiSchedule` and `BidiShape` go.
3. This ticket. It starts after the push of ticket 14. Follow "The burn-stack pin" of
   `docs/agents/issue-tracker.md`.

**Current behavior:**

- `MambaBlock` and the adapters of `Mamba1`, `Mamba2` and `Mamba3` each have one
  `impl Block` with every method of the trait.
- `MambaBidiLayers` is `BidiLayers<MambaBlock>`. `MambaBidiLayersConfig` is
  `{ shape: BidiShape, block: MambaBlockConfig }`, with `init` and `muon_plan`. The
  crate root exports `BidiShape`.
- The contract runner (`src/family/tests/block_contract.rs`) runs each of the 11
  contracts on each block setting.
- `bidi_layers_config_survives_a_json_round_trip` and a Muon plan test build a
  `BidiShape`.
- `mnist-ae` builds two `MambaBidiLayersConfig`s with
  `BidiShape::new(n, OutputMergeConfig::cat_linear(n))` and
  `BidiSchedule::StridedStretched`. The encoder suppresses its first residual and
  holds the class latents. Both stacks suppress their last residual. `model_config()`
  gives `n_enc_layers = 2`, `n_dec_layers = 2` and `n_virtual_layers = 4`. These count
  passes, so each stack has one real pair and two virtual pairs.

**Desired behavior:**

- Each of the four impls splits into `impl Block` (`Cache`, `Options`,
  `block_forward`, `zero_cache`, `untied_params`) and `impl CausalBlock`
  (`block_step`, `block_forward_packed`, `reset_align`). No value changes.
- `MambaBidiLayers` is `Layers<BidiBlock<MambaBlock>>`.
- `MambaBidiLayersConfig` is `{ shape: NetworkShape, block:
  BidiBlockConfig<MambaBlockConfig> }`, with `#[derive(Config)]`: the type of its
  field is concrete. `init` calls `NetworkShape::init`, and `muon_plan` calls
  `NetworkShape::muon_plan`.
- The crate root exports `BidiBlockConfig` and `OutputMergeConfig` in place of
  `BidiShape`.
- The contract runner runs the 16 contracts of ticket 20 on each block setting of
  today. It also runs the 8 forward contracts on these bidirectional settings:
  - `BidiBlockConfig<MambaBlockConfig>` over each enabled family, with the `CatLinear`
    merge,
  - Mamba-3 with `shared_block` and the `Mean` merge.

  Its module header lists them.
- `mnist-ae` moves to the new stack with no new tuning. The parameter search is the
  maintainer's work.
  - `n_enc_layers`, `n_dec_layers` and `n_virtual_layers` count bidirectional layers,
    so they count pairs. `model_config()` gives `1`, `1` and `2`. Their docs do not ask
    for an even count.
  - Each stack is `NetworkShape::new(n_real)` with
    `Some((n_virtual, Schedule::Stretched))`, the ignore flags of today and the class
    latents of the encoder. Its block is
    `BidiBlockConfig::new(MambaBlockConfig::Mamba3(…), OutputMergeConfig::CatLinear)`.
    No feed-forward, no init policy and no horizon, as today.
  - `Schedule::Stretched` over the pairs gives the map of `StridedStretched` over the
    passes. The untied Mamba-3 tensors keep two copies for each inner block.
  - The model loses one pre-norm for each real pair: `d_model` = 6 parameters in each
    stack, 12 in total. Nothing else changes in the parameters.

**Key interfaces:**

```rust
pub type MambaBidiLayers = Layers<BidiBlock<MambaBlock>>;

#[derive(Config, Debug)]
pub struct MambaBidiLayersConfig {
    /// Everything about the stack except its block.
    pub shape: NetworkShape,
    /// The bidirectional block over a block of one family.
    pub block: BidiBlockConfig<MambaBlockConfig>,
}
```

**Names that stay:**

| Name | What it is |
|---|---|
| `MambaBidiLayers`, `MambaBidiLayersConfig` | The names stay. Their types change as **Key interfaces** gives. |
| `MambaBlock`, `MambaBlockConfig`, `MambaCache` | No change, apart from the split of the impl. |
| `MambaLatentNet`, `MambaVocabNet`, `MambaHNetVocabNet` and their configs | No change. |
| `n_enc_layers`, `n_dec_layers`, `n_virtual_layers` of `mnist-ae` | The names stay. They count pairs. |

These go: the export of `BidiShape`, and each use of `BidiShape`, `BidiSchedule`,
`OutputMergeConfig::cat_linear` and `OutputMergeConfig::mean`.

**References:**

- The module headers: `src/family/mod.rs` (the run-time family choice) and
  `src/family/tests/block_contract.rs` (the block settings).
- burn-stack, after ticket 14: the headers of `src/modules/bidi.rs` and
  `src/block_contract.rs`, and its ADR-0011.
- The tests to change: `bidi_layers_config_survives_a_json_round_trip` in
  `src/family/tests/config.rs`, and the `MambaBidiLayersConfig` case of
  `src/family/tests/optim.rs`.
- The seams of `docs/agents/testing.md`. The block contracts are the seam of the
  family impls. The JSON test is the seam of the config.
- ADR-0009 (the family choice at the block).

**Acceptance criteria:**

- [ ] The four impls split into `Block` and `CausalBlock`. No expected value and no
      tolerance of an existing test changes.
- [ ] `MambaBidiLayers` and `MambaBidiLayersConfig` have the shapes of **Key
      interfaces**. The JSON test builds a config with a layer schedule, the
      `CatLinear` merge and `shared_block`, and gets an equal config back.
- [ ] The contract runner runs the 16 contracts on each block setting, and the 8
      forward contracts on the bidirectional settings of **Desired behavior**.
- [ ] `mnist-ae` builds its stacks as **Desired behavior** says. Before the change,
      save the `num_params` of `AeConfig::init` from `model_config(16)` in
      `tmp/t27/`. After the change, the count is that number minus 12.
- [ ] `cargo run --example mnist-ae -- --training --inference --max-batches 20
      --artifacts-path tmp/t27/mnist-ae` runs on flex with no panic, once with the
      default optimizer and once with `--sgd` (the captured step). Its values are not
      a gate.
- [ ] The docs describe the code of this ticket:
      - `README.md` and `examples/README.md` name the containers of today. A
        bidirectional stack is a `Layers` of bidirectional blocks.
      - The README and the module docs of `mnist-ae` describe a stack of
        bidirectional layers. Their counts are of pairs.
      - The docs of `src/family/` name `BidiBlock` where they name `BidiLayers`
        today.
- [ ] `Cargo.toml`: both burn-stack `rev` values point to the pushed commit of ticket
      14, and the `[patch]` is a comment. The version is the next minor version
      (0.92.0 when it is free), because the pin moves to a new minor version of
      burn-stack.
- [ ] `cargo check`, `cargo doc --all --no-deps`,
      `cargo test --lib -- --test-threads=1` and
      `cargo test --examples -j 1 -- --test-threads=1` pass with no warnings.
      `./scripts/check.sh` passes.
- [ ] The coverage gate of `docs/agents/testing.md`, with `BASE` the last commit
      before this ticket. The compare shows no lost item, or the **Coverage result**
      under `## Comments` names each lost item with its reason.

**Out of scope:**

- A new tuning of `mnist-ae`, or a claim about its quality.
- A bidirectional network alias or config (`LatentNetwork<BidiBlock<…>>`).
- A bench gate: no op of a block changes.
- Each change in burn-stack: tickets 20 and 14.

## Comments

### Implementation notes

BASE is `e20fe71f`. The pin moves to burn-stack `8c07cc3`, the pushed commit of ticket
14 (burn-stack 0.49.0). The version of this crate is 0.92.0.

- `src/family/adapters.rs` and `src/family/block.rs`: each of the four impls is an
  `impl Block` and an `impl CausalBlock`. No body changes. The `CausalBlock` impl of
  `Mamba1` holds only `block_step`, so Mamba-1 keeps the defaults of the packed rows.
- `benches/layer.rs`: `run_step` calls `block_step`, so it takes `M: CausalBlock`. The
  ticket does not list the file, but the bench does not compile without this bound.
- `src/mamba3/rotation/tests.rs`: `quaternion_bidi_forward_runs` also builds a
  `MambaBidiLayersConfig`. It moves to `NetworkShape::new(1)` and the `Mean` merge. Its
  doc said that the old stack gave double-SSD caches to a quaternion block. No code of
  `BidiBlock` or of the Mamba-3 cache does this, so the doc now states what the test
  checks.
- The crate root exports `BidiBlockConfig` and `OutputMergeConfig` by name, as the
  ticket asks. The `burn_stack::prelude::*` of the same `prelude` also exports them.
- The contract runner has one trait for each group: `ContractOnBlock` and
  `ContractOnCausalBlock`. `on_each_setting` runs a contract on `Block` on the block
  settings and on the bidirectional settings. `on_each_causal_setting` runs a contract
  on `CausalBlock` on the block settings.
- The bidirectional settings come from the `MambaBlock` settings, through
  `Setting::in_bidi_block`. The tied setting of each family gets `CatLinear`. The
  untied Mamba-3 setting (`DtBias`, `D`) gets `shared_block` and `Mean`. So the untied
  contract also runs on a bidirectional block with one inner block.
- The JSON test uses the `stack()` of `src/family/tests/config.rs`. It sets each knob of
  `NetworkShape` away from its default: the layer schedule, the horizon, the
  feed-forward and the init policy. Its block is
  `BidiBlockConfig::new(…, CatLinear).with_shared_block(true)`.
- `mnist-ae`: `AeConfig::stack_block` gives the block config of both stacks, and
  `muon_plan` takes the specs of that config. These are the specs of BASE: those of the
  Mamba-3 block and `CatLinear.weight`. The default of `n_virtual_layers` goes from 6 to
  3. So the default depth stays 3 bidirectional blocks.
- The glossary of burn-stack lists "bidirectional pair" and "bidirectional layer" under
  _Avoid_. So the docs of `mnist-ae` say "a layer stack of bidirectional blocks". A
  layer count counts layers, and each layer holds one bidirectional block.
- `docs/agents/testing.md` and the header of `src/family/tests/mod.rs` name the
  bidirectional settings of the runner.

### Mutation result

Each changed test passed at its first run. Each break ran once, and then I undid it.
`rg MUTATION src benches examples Cargo.toml` finds nothing. The logs are
`tmp/t27/mutation-M<n>.log`.

| break | the tests that fail |
|---|---|
| M1. `CausalBlock::block_step` of `Mamba2` adds 1 to its output. | `forward_equals_step_unrolled` on the 6 Mamba-2 settings, `untied_stack_equals_the_stack_of_its_application_views_in_the_step` on the untied Mamba-2 setting, and `hnet_mixes_stage_and_main_family` and `prime_and_class_tokens_through_the_enum` of `block.rs` |
| M2. The Mamba-3 arm of `CausalBlock::block_step` of `MambaBlock` gives its incoming cache. | `forward_equals_step_unrolled` on the 2 `MambaBlock` Mamba-3 settings, the untied contract in the step on the untied one, and the same two tests of `block.rs` |
| M3. `CausalBlock::block_forward_packed` of `Mamba3` takes its incoming cache as the origin. | `packed_segments_equal_each_segment_alone` on the 22 Mamba-3 settings that take packed rows |
| M4. `Block::block_forward` of `MambaBlock` ignores its padding mask. | `padded_rows_equal_each_row_alone` on the 4 `MambaBlock` settings and on the 4 bidirectional settings |
| M5. `MambaBidiLayersConfig::muon_plan` gives no spec. | `each_family_gives_a_fixed_count_of_muon_specs` |
| M6. `Block::zero_cache` of `Mamba3` gives one row too many. | `quaternion_bidi_forward_runs` |
| M7. The serde of `BidiBlockConfig` skips `shared_block` (burn-stack). | `bidi_layers_config_survives_a_json_round_trip`: `parsed.block.shared_block` is `false` |
| M8. The Mamba-2 arm of `CausalBlock::block_step` of `MambaBlock` adds a random draw to its output. | On the `MambaBlock` Mamba-2 setting: `forward_equals_step_unrolled` and the four step halves `record_round_trip_keeps_the_block_in_the_step`, `json_round_trip_keeps_the_config_in_the_step`, `cache_traversal_moves_every_field_in_the_step` and `cut_keeps_the_outputs_and_the_caches_in_the_step`. Also the same two tests of `block.rs`. |
| M9. `Block::untied_params` of `MambaBlock` gives no parameter. | `the_enum_gives_the_untied_params_of_its_block`, on each family. No other test. |

M1 to M5, M8 and M9 ran the tests of `src/family/`. M6 and M7 ran only the test of their row,
so their rows do not list the other tests that they can fail.

M7 is in burn-stack, because the JSON test reaches no other new code that can lose a
field. Another session was open, so M7 did not change `../burn-stack`. It ran on a
`git archive` of `8c07cc3` in `tmp/t27/burn-stack-m7`, through a `[patch]` to that
path. A copy restored `Cargo.lock`.

**A gap that this ticket did not add.** A first M4 made `MambaBlock::untied_params`
give no parameter. No test failed (`tmp/t27/mutation-M4-untied-params.log`). Each untied
contract returns early when `untied_params` is empty. The tables of
`src/family/tests/untied.rs` test the `untied_params` of each family, not of the enum.

At BASE, the doc of `mamba_block_settings` said that the untied setting checks the
untied parameters of the enum. The maintainer asked for a test after the review. So
`the_enum_gives_the_untied_params_of_its_block` (`src/family/tests/untied.rs`) closes
the gap.

The new test is a table test, with one untie choice for each family. Each expected path
starts with the variant segment that ADR-0009 gives. The doc of `mamba_block_settings`
names the test. M9 is the break of the first M4, and the new test finds it.

### mnist-ae result

- BASE: `num_params` is 3842 (`tmp/t27/num-params-base.txt`).
- After the change: 3830 in both runs, 12 fewer.
- `cargo run --example mnist-ae -- --training --inference --max-batches 20
  --artifacts-path tmp/t27/mnist-ae`: no panic, exit 0
  (`tmp/t27/run-mnist-ae.log`).
- The same command with `--sgd` and `--artifacts-path tmp/t27/mnist-ae-sgd`: no panic,
  exit 0 (`tmp/t27/run-mnist-ae-sgd.log`). The second path keeps the run from the
  optimizer record of the first run.
- The saved `model_config.json` holds `n_enc_layers` 1, `n_dec_layers` 1 and
  `n_virtual_layers` 2.

### Review

`/mattpocock-skills:code-review` ran on `git diff e20fe71f`, with one Standards agent and
then one Spec agent. The reports are `tmp/t27/review-standards.md` and
`tmp/t27/review-spec.md`. The Spec agent found no missing requirement and no wrong
implementation.

Fixed:

- Stale docs. The header of `src/family/tests/reset_align.rs` names
  `CausalBlock::reset_align`. The header of `src/family/config.rs` names the
  bidirectional block config. The headers of `src/family/adapters.rs` and
  `src/family/tests/mod.rs`, ADR-0009 and the File Map of `CLAUDE.md` name
  `CausalBlock` or the bidirectional settings.
- The two comments "first input (before flip)" of `mnist-ae` lose "(before flip)". The
  flip is inside each bidirectional block.
- The doc of `mamba_block_settings` states the limit of the untied setting (see the gap
  above).
- The failure message of the runner says "these settings", because it also lists the
  bidirectional settings.
- The runner has no tuple type `MambaBlockCase` and no `named_settings`. Each function
  gives `Setting`s, and `Setting::in_bidi_block` makes a bidirectional setting.
- The doc of `MambaBidiLayersConfig` loses a sentence that the header of
  `src/family/config.rs` also holds.
- The doc of `quaternion_bidi_forward_runs` names the two inner blocks.
- M8 fails the four step halves. No other break failed them.
- `tmp/t27/check-all-targets.log` records `cargo check --all-targets` with the bench.
  `scripts/check.sh` does not build the bench.
- `tmp/t27.discard` tags the ticket directory.

Not changed:

- `on_each_setting` and `on_each_causal_setting` repeat four `run_on` lines. Each
  runner takes the contract trait of its group, so one function cannot serve both
  without more code.
- `AeConfig::muon_plan` takes the specs of the block config, not
  `NetworkShape::muon_plan`. BASE has the same form, and neither stack has a
  feed-forward. A change of the Muon plan of `mnist-ae` is out of scope.
- The default of `n_virtual_layers` goes from 6 to 3, as the Spec agent noted. So the
  default depth stays 3 bidirectional blocks.

### Coverage result

`./scripts/check.sh --coverage-base tmp/t27/coverage-base.json`. The base report is the
`--save` report of BASE `e20fe71f`. The log is `tmp/t27/check.log`.

| measure | BASE | working tree |
|---|---|---|
| lines | 6965 of 7032 (99.0%) | 6965 of 7032 (99.0%) |
| branches | 181 of 194 (93.3%) | 181 of 194 (93.3%) |
| conditions | 84 of 97 (86.6%) | 84 of 97 (86.6%) |

Lost items: 0 lines, 0 branches, 0 conditions.

### Test results

- `cargo test --lib -- --test-threads=1`: 330 passed, 0 failed, 3 ignored. The test of
  the gap is the 330th.
- `cargo test --examples -j 1 -- --test-threads=1`: 56 passed, 0 failed, 2 ignored.
- `cargo check` (also each family alone) and both `cargo doc` runs: no warnings.
- `./scripts/check.sh --coverage-base tmp/t27/coverage-base.json`: it passes, after the
  fixes of the review (`tmp/t27/check.log`). The first run found 3 new hard STE
  findings, and the second run found 3 unresolved doc links. Both are fixed.
