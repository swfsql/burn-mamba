# 24: A family builds the block for one application, and the layer tiles it

Status: resolved

Blocked by: `../burn-stack/.scratch/arch-review-backlog/issues/13-untied-tiling.md`

This ticket is the burn-mamba half of burn-stack ticket 13. That ticket was split by
repo at its triage. Its **Triage notes** give the checks against the code and the
decisions of the maintainer. This ticket starts after the burn-stack commits of
ticket 13 are pushed, because each burn-mamba commit builds against the pin.

**Files:** `src/mamba1/mamba1.rs`, `src/mamba2/mamba2.rs`, `src/mamba3/mamba3.rs` (the
init of each config), `src/family/adapters.rs`, `src/family/config.rs`,
`src/family/tests/untied.rs`, `src/family/tests/block.rs`, `Cargo.toml`.

## Agent brief

**Category:** enhancement

**Summary:** burn-mamba follows burn-stack ticket 13. The three `init_applications` go,
and each family init builds the block for one application. A table test of each
family checks the tensors that each untie choice names.

**Current behaviour:**

- `Mamba1Config`, `Mamba2Config` and `Mamba3Config` have
  `init_applications(n_applications, device)`. It tiles each untied parameter by hand
  with `untied::tile(param, axis, copies(…))`. `init(device)` calls it with 1.
- `Mamba1::untied_params`, `Mamba2::untied_params` and `Mamba3::untied_params` give the
  axis of each parameter again.
- The `BlockConfig` impls of the three configs and of `MambaBlockConfig` take a count
  of applications.
- The block contract finds a tensor that grows with the count and that
  `untied_params` does not name. burn-stack ticket 13 removes that check.

**Desired behaviour:**

- The init of each family calls no `untied::tile`. The layer tiles each parameter
  that `untied_params` names (burn-stack ticket 13).
- The copies of each untied parameter start from the same draw, as before.
- At a fixed seed, most settings start from the same values as before. These settings
  start from other values: a real layer with more than one application that unties
  Mamba-2 `InProjTail` or `Conv1d`, or Mamba-3 `InProjTail`. The cause is the lazy
  draw of Burn (see the **Triage notes** of burn-stack ticket 13). So
  `examples/mnist-class` starts from other values.
- A table test of each family fails when `untied_params` misses a tensor of an untie
  choice, names a wrong tensor or gives a wrong axis.

**Key interfaces:**

- **The pin**: both `rev` values of burn-stack in `Cargo.toml` are the pushed commit
  of burn-stack ticket 13 (burn-stack version 0.45.0). The `[patch]` is a comment.
- **`Mamba1Config`, `Mamba2Config` and `Mamba3Config`**:
  - `init_applications` goes. `init(device)` builds the block for one application.
    Each config check of the init stays, with its message.
  - The split of the `in_proj` tail stays in the init. With `InProjTail` untied,
    `in_proj_tail` has the width of one application.
  - The `copies` closures go.
- **`untied_params` of each family** does not change. It is the one list of the untied
  parameters and of their axes.
- **The `BlockConfig` impls** of the three configs and of `MambaBlockConfig`:
  `init_block(&self, device)` calls `init`.
- **The table tests**: three new tests in `src/family/tests/untied.rs`, one for each
  family.
  - Each test has one row for each untie choice. A row gives a config with the tensor
    of the choice, and the paths and the axes of its tensors.
  - The config of each row enables each optional tensor of its choice. Examples: the
    biases, the learnable initial state, `mimo_rank` 2, the output norm, a Kalman gain,
    `Tropical::MaxPlus`.
  - The test builds the block of each row with the one untie choice. It compares the
    paths and the axes of `untied_params` with the row.
  - An exhaustive `match` on the untie enum gives the rows. So a new untie choice does
    not compile without its row.
  - A failure collects one line for each wrong row, with the name of the untie choice.
  - The rows give what the code gives now:

    | Family | Untie choice | Tensors (axis) |
    |---|---|---|
    | Mamba-1 | `Conv1d` | `conv1d.weight` (0), `conv1d.bias` (0) |
    | Mamba-1 | `XProj` | `x_proj.weight` (1) |
    | Mamba-1 | `DtProj` | `dt_proj.weight` (1), `dt_proj.bias` (0) |
    | Mamba-1 | `ALog`, `D` | `a_log` (0), `d` (0) |
    | Mamba-2 | `InProjTail` | `in_proj_tail.weight` (1), `in_proj_tail.bias` (0) |
    | Mamba-2 | `Conv1d` | `conv1d.weight` (0), `conv1d.bias` (0) |
    | Mamba-2 | `DtBias`, `ALog`, `D` | `dt_bias_h`, `a_log_h`, `d_h` (0) |
    | Mamba-2 | `Norm`, `InitState` | `norm.gamma`, `init_state_hpr` (0) |
    | Mamba-3 | `InProjTail` | `in_proj_tail.weight` (1), `in_proj_tail.bias` (0) |
    | Mamba-3 | `DtBias`, `D` | `dt_bias_h`, `d_h` (0) |
    | Mamba-3 | `BNorm`, `CNorm` | `b_norm.gamma`, `c_norm.gamma` (0) |
    | Mamba-3 | `BBias`, `CBias` | `b_bias_hmr`, `c_bias_hmr` (0) |
    | Mamba-3 | `MimoX`, `MimoZ`, `MimoO` | `mimo_x_hmp`, `mimo_z_hmp`, `mimo_o_hmp` (0) |
    | Mamba-3 | `OutNorm`, `InitState` | `out_norm.gamma`, `init_state_hpr` (0) |
    | Mamba-3 | `KalmanKappa`, `KalmanRead` | `kalman_log_kappa_h`, `kalman_read_h` (0) |
    | Mamba-3 | `TropicalReadout` | `tropical_readout_hp` (0) |

    A row with two or three untie choices gives one tensor for each choice, in that
    order. A path is the module path of the parameter in the block.
- **The other tests**:
  - `mamba3_layout_follows_the_untie_list` builds with `init`. It tiles with
    `untied::tile(block, &block.untied_params(), 3)`. Its assertions do not change.
  - Each `BlockConfig::init_block` call of a test loses the count.
- **The docs**:
  - The doc of each `init` says that the block holds one copy of each parameter, and
    that the layer tiles the untied parameters.
  - The header of `src/family/tests/untied.rs` names the table tests of the three
    families.
  - Each doc that says that the family init tiles a parameter follows the code.
  - ADR-0008 of burn-stack, `GLOSSARY.md` and `CLAUDE.md` do not change.

**Constraints:**

- Do not change a value, an expected value or a tolerance.
- Add only the three table tests.
- The `Cargo.toml` version goes to 0.87.0 in the first commit that breaks the public
  API. The pin move to a new minor version of burn-stack is such a break. The commit
  message states the breaks, and the settings whose start values change at a fixed
  seed.
- Use "The burn-stack pin" of the issue-tracker config for the `[patch]` and the
  `rev` values.
- Do not change burn-stack.
- The prose check of `scripts/check.sh` compares the hard violations of each changed
  file with `origin/main`. Split each moved sentence that is over the cap.

**Acceptance criteria:**

- [x] This command finds nothing:
      `rg -w 'init_applications|n_applications' --glob '!**/tmp/**' --glob '!.scratch/**' src benches examples`
- [x] `rg -n 'untied::tile\(' src` finds only lines of `src/family/tests/untied.rs`.
- [x] Both `rev` values of burn-stack in `Cargo.toml` are the pushed commit of
      burn-stack ticket 13, and the `[patch]` is a comment.
- [x] `cargo test --lib -- --list` lists 3 tests more than BASE.
- [x] `cargo test --lib -- --test-threads=1` passes. It has 3 passed tests more than
      BASE, and the same count of ignored tests.
- [x] A mutation check with two temporary breaks. Undo each break after its run, and
      write the result under `## Comments`:
  - `Mamba3::untied_params` gives no parameter for `KalmanKappa`. Then the Mamba-3
    table test fails, and its failure names `KalmanKappa`.
  - `Mamba1::untied_params` gives axis 0 for `XProj`. Then the Mamba-1 table test
    fails, and its failure names `XProj`.
- [x] `cargo test --examples -j 1 -- --test-threads=1` passes.
- [x] `cargo check --benches` has no warning.
- [x] `./scripts/check.sh` passes.
- [x] `python3 ../burn-stack/scripts/coverage.py . --base BASE` shows no lost
      condition. The base build takes some minutes, so run it in the background. Copy
      its lost items into a **Coverage result** under `## Comments`.
- [x] `Cargo.toml` has version 0.87.0.

BASE is the last commit before the first commit of this ticket. It builds against the
old pin.

**Benches:** no gate. No tensor op of a forward changes, and the benches do not time
the init.

**Out of scope:**

- burn-stack: its ticket 13.
- A lazy tiled parameter, or a test of the start values at a fixed seed.
- A new run of `examples/mnist-class` or of another example.
- The learnable initial state in the zero cache: ticket 19.
- A new application axis:
  `../burn-stack/.scratch/untied-application-axis/issues/01-application-axis.md`.
- The notes and the scripts under a `tmp/` directory.

## Comments

### Implementation notes

BASE is `8858292e`. Its lib tests: 309 listed, 306 passed, 3 ignored. After the change:
312 listed, 309 passed, 3 ignored. The pin is burn-stack `012a430` (version 0.45.0).

Choices that **Key interfaces** does not name:

- The three tests are `mamba1_each_untie_choice_names_its_tensors`,
  `mamba2_each_untie_choice_names_its_tensors` and
  `mamba3_each_untie_choice_names_its_tensors`. They share `check_table` and
  `param_paths`. `param_paths` gives the module path of each float parameter by its
  `ParamId`.
- The code calls a row of the table a **case**, because the glossary of burn-stack
  defines **Row** as one sequence of a batch. In each test, a nested `fn case` holds
  the exhaustive `match`. A list of the untie choices beside it gives the order of
  the run. A new untie choice does not compile without its arm in the `match`. But
  the list does not get the new choice automatically, so a new choice also goes into
  the list by hand.
- The Kalman rows use `Gain::Kalman`. The `Conv1d` rows set `has_conv_bias` to `true`,
  which is also its default.
- `mod untied` loses its `cfg(feature = "mamba3")`. Each test has the `cfg` of its
  family, so the file compiles with each family alone.
- `mamba3_layout_follows_the_untie_list` tiles through a closure: the block of a
  config, then `untied::tile(block, &params, 3)` with the `untied_params` of that block.

### Mutation result

Both breaks are undone.

- `Mamba3::untied_params` gave `vec![]` for `KalmanKappa`. Then
  `mamba3_each_untie_choice_names_its_tensors` failed with
  `- KalmanKappa: \`untied_params\` gives [], and the row gives [("kalman_log_kappa_h", 0)]`.
- `Mamba1::untied_params` gave axis 0 for `XProj`. Then
  `mamba1_each_untie_choice_names_its_tensors` failed with
  `- XProj: \`untied_params\` gives [("x_proj.weight", 0)], and the row gives [("x_proj.weight", 1)]`.

### Coverage result

`python3 ../burn-stack/scripts/coverage.py . --base tmp/coverage-base-8858292e.json`.
The report is the `--save` report of BASE `8858292e` from its git worktree
(`target/coverage-base`).

| measure | base | working tree |
|---|---|---|
| lines | 6842 of 6947 (98.5%) | 6793 of 6887 (98.6%) |
| branches | 196 of 220 (89.1%) | 192 of 214 (89.7%) |
| conditions | 87 of 110 (79.1%) | 86 of 107 (80.4%) |

Lost items: 0 lines, 0 branches, 0 conditions. The counts decrease because the change
removes covered code. The 3 covered conditions on changed lines are the `copies`
closures of the three inits, and the change removes them. The test files do not count.

### Review

`/code-review` ran on `git diff 8858292e`, with one Standards agent and then one Spec
agent. The reports are `tmp/review-t24-standards.md` and `tmp/review-t24-spec.md`.
The Spec agent found no wrong implementation and no scope creep.

Fixed:

- "row" had a second meaning: the glossary of burn-stack defines **Row** as one
  sequence of a batch. The table tests call a table entry a "case" (`fn case`, the
  docs and the two failure messages).
- The header sentence "So that contract does not see" read as "so that". It is
  "So the contract does not see".
- The doc of each `fn case` said "a config with each tensor of `part`, and these
  tensors". It says "a config that enables each tensor of `part`, and the path and
  the axis of each such tensor".
- The type `Tensors` holds paths and axes, so it is `PathAxes`. The closure parameter
  of `check_table` is `build`, because it builds a block.
- The doc of `check_table` treats `untied_params` as singular, as the rest of the
  file does.
- The Spec agent found one more setting whose start values change at a fixed seed.
  `examples/mnist-ae` unties Mamba-3 `InProjTail` over 2 real layers that run as 4
  virtual layers. The commit message names it with `examples/mnist-class`.

Not fixed:

- `param_paths` repeats the path visitor of `ParamShapes` in
  `src/family/tests/block.rs`. `ParamShapes` reads the shape of each parameter, so it
  draws each lazy parameter. The table tests need only the id. A shared visitor also
  changes `block.rs` beyond the `init_block` calls of this ticket.
- The three test bodies have the same shape. Each family has its own config type and
  its own `with_untied`, so a shared body needs a new trait for three lines.
- The list of the untie choices of each test is a second list beside the `match` (see
  **Implementation notes**). Rust gives no list of the variants of an enum without a
  macro or a new dependency. The block contracts have the same hand-written lists.
