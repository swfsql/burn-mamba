# 27: The Mamba blocks are causal blocks, and a bidirectional stack is a layer stack

Status: ready-for-agent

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
