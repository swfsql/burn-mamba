# 21: Each Mamba block holds one spec of its sizes and settings

Status: resolved

Blocked by: None

From the architecture review of 2026-11-16. Line numbers are those of commit
`7807d31b`.

**Files:** `src/mamba3/mamba3.rs:377-464,467-512,1101-1207,1463-1499`.

**Problem:** `Mamba3` and `Mamba3Config` each compute the same facts:
`in_proj_layout` (`:501` and `:1183`, two equal bodies), `num_rotation_blocks`,
`d_inner` and `nheads`. The block also stores four counts that follow from the config:
`rotation_dim`, `num_rotation_angles`, `num_rotation_channels` and `num_quat_blocks`.
`tap_pattern_spec` and `rotation_spec` build two more bundles from the same fields. A
new option of the plant changes both sides.

**Direction:** One value holds the geometry and the non-parameter settings of a block.
The config computes it once. The block holds it as one `#[module(skip)]` field, and
`in_proj_layout`, the two specs and the fresh caches read it.

**Not checked:** Which of the plain fields of `Mamba3` (`dt_limit`, `a_floor`,
`rotation_range`, the counts) a record holds now, and so whether saved records change.
Mamba-2 and Mamba-1 can have the same shape. That was not read.

**Cost:** A break of the public fields of `Mamba3`.

## Agent brief

The triage extended this ticket to Mamba-1, Mamba-2 and Mamba-3. It also gave the
value its name: the **block spec**. This brief is the contract. The text above is the
note of the review. The **Triage notes** under `## Comments` give the checks against
the code and the decisions of the maintainer.

ADR-0012 (`docs/adr/0012-block-reads-its-sizes-from-its-spec.md`) and the **Block
spec** entry of `GLOSSARY.md` are already in the repo. The code follows them.

**Files:** `src/mamba1/`, `src/mamba2/` and `src/mamba3/` (each block, its config,
its cache, a new `spec.rs`), `src/mamba3/in_proj_layout.rs`, `src/family/` (the
adapters, a new `tests/spec.rs`), the tests that read a block field, `CLAUDE.md` (the
File Map), `Cargo.toml`.

**Category:** enhancement

**Summary:** Each Mamba block keeps one block spec. The config computes it, each
formula of a size has one home, and the block checks the spec against the shapes of
its parameters.

**Current behaviour:**

- `Mamba3` and `Mamba3Config` each compute the same counts. `in_proj_layout` and
  `num_rotation_blocks` have two equal bodies. `Mamba3` also stores four counts that
  follow from the config: `rotation_dim`, `num_rotation_angles`,
  `num_rotation_channels` and `num_quat_blocks`. The test helper `as_real1d` sets each
  of them by hand.
- `Mamba3` has 18 fields that are not parameters or modules. Some have
  `#[module(skip)]`, and the others are plain `usize` or `f64` fields. `Mamba2` has
  `dt_limit`, `state_rank`, `ngroups` and `untied`. `Mamba1` has `untied`.
- The blocks read some sizes from the shape of a parameter. There are 17 such reads,
  each with `.dims()`:

  | Family | Function | Parameter that it reads | Sizes |
  |---|---|---|---|
  | Mamba-1 | `forward`, `step` | `d`, `conv1d.weight` | `d_inner`, `conv_kernel` |
  | Mamba-1 | `ssm` | `a_log`, `dt_proj.weight` | `d_inner`, `state_rank`, `dt_rank` |
  | Mamba-1 | `ssm_step` | `dt_proj.weight` | `dt_rank`, `d_inner` |
  | Mamba-1 | `zero_cache` | `a_log`, `conv1d.weight` | `d_inner`, `state_rank`, `conv_kernel` |
  | Mamba-2 | `d_inner()` | `norm.gamma` | `d_inner` |
  | Mamba-2 | `nheads()` | `a_log_h` | `nheads` |
  | Mamba-2 | `forward_packed`, `conv_packed`, `step`, `zero_cache` | `conv1d.weight` | `conv_dim`, `conv_kernel` |
  | Mamba-3 | `d_inner()` | `out_proj.weight` | `d_inner` |
  | Mamba-3 | `nheads()` | `d_h` | `nheads` |

- An untie choice tiles a parameter along one axis. A direct call on a stored tiled
  block reads the tiled shape with no error. For example, Mamba-3 `nheads()` gives
  `nheads · n` under `Mamba3Untied::D`. burn-stack calls each block method on the view
  of one application (`Layer::application`), so its own calls are correct.

**Desired behaviour:**

- Each family has one spec type: `Mamba1Spec`, `Mamba2Spec` and `Mamba3Spec`. Each
  block holds its spec as one field, `#[module(skip)] pub spec`. The block has no
  other field that is not a parameter or a module.
- The config builds the spec with `spec()`, and `init` builds the block from it.
- Each formula of a size or of a count has one home (see **Key interfaces**).
- Each read of the table keeps its `.dims()` read of the same parameter. It takes the
  size from the spec, and it asserts each dimension that it reads against the spec.
  This includes a dimension that it discards now, for example `_d_inner` of
  `dt_proj.weight`. A dimension that the spec does not hold, for example `d_model`,
  gets no assert.
- A full check of the spec runs at the end of `init` and at the start of each entry.
  The entries are `forward` and `step` of Mamba-1, and `forward_packed` and `step` of
  Mamba-2 and Mamba-3. The check reads `Param::lazy_shape()`, so it draws no lazy
  parameter.
- Each check is exact. On a stored tiled block, the first read of a size panics.
- Each failure message names the parameter, its shape, the fact and the value in the
  spec. It ends with a hint about the tiling. The form: "`d_h` has shape [12], and
  the spec gives `nheads` = 4. A tiled block runs only through `Layer::application`."
- `spec()` runs each check of `init`, in the same order and with the same messages.
  `init` calls `spec()` first. So an invalid config also fails at `cfg.spec()`,
  `cfg.d_in_proj()` and `cfg.muon_projections()`.
- Each check that runs now stays: each explicit `assert` and each implicit panic,
  with the same condition and message, at the same call or before it. Examples of an
  implicit panic: the division by `per_head_dim` in `nheads()`, the `div_ceil` by
  `state_rank` in Mamba-1 `dt_rank()`, and the zero-width panic of
  `InProjLayout::new`.
- The draw order of the lazy parameters stays the same. So the start values at a
  fixed seed stay the same. Only the `.dims()` reads of the table draw, as now. The
  new checks read `lazy_shape()`.
- A saved record stays the same. A Burn record holds only the tensor parameters, and
  a `#[module(skip)]` field is not in it.

**Key interfaces:**

- **`Mamba3Spec`** stores the base facts as `pub` fields: `nheads`, `per_head_dim`,
  `state_rank`, `ngroups`, `mimo_rank`, `micro_steps`, `rotation`, `rotation_dim`,
  `rotation_range`, `tap_pattern`, `dt_limit`, `a_floor`, `gain`, `tropical`,
  `siso_specialization`, `siso_specialization_decode` and `untied`. Its methods are
  the one home of each count:
  - `d_inner()` (`nheads · per_head_dim`) and `bc_width()` (`ngroups · state_rank ·
    mimo_rank`),
  - `num_rotation_angles()`, `num_quat_blocks()`, `num_rotation_channels()` and
    `num_rotation_blocks()`, with the formulas that the config has now,
  - `in_proj_layout()`, `d_in_proj()` and `d_in_proj_tail()`,
  - `tap_pattern_spec()`, `rotation_spec()` and `use_siso_decode_kernels()`.
- **`Mamba2Spec`** stores `nheads`, `per_head_dim`, `state_rank`, `ngroups`,
  `conv_kernel`, `dt_limit` and `untied`. Its methods: `d_inner()`, `conv_dim()`,
  `d_in_proj()` (`d_inner + conv_dim + nheads`) and `d_in_proj_tail()` (`nheads`, the
  Δ sub-projection that `Mamba2Untied::InProjTail` moves).
- **`Mamba1Spec`** stores `d_inner` and `dt_rank` (after the overrides of the config),
  `state_rank`, `conv_kernel` and `untied`. Its method: `d_in_proj()`
  (`2 · d_inner`).
- Each spec derives at least `Debug` and `Clone`, which a `#[module(skip)]` field
  needs.
- **The configs** keep only the formulas whose inputs exist only on the config:
  - `Mamba1Config::d_inner()` and `dt_rank()`,
  - `Mamba2Config::d_inner()` and `nheads()`,
  - `Mamba3Config::d_inner()`, `nheads()` and `rotation_dim()`.

  `Mamba3Config` also keeps `d_in_proj()`, `d_in_proj_tail()` and
  `muon_projections()`, and they read `self.spec()`. The examples call `d_in_proj()`.
  The `muon_projections()` of Mamba-1 and Mamba-2 read `self.spec()` for each count
  that is a spec method.
- **The blocks:** `Mamba2` and `Mamba3` keep `d_inner()`, `nheads()` and
  `per_head_dim()`. Each one reads the spec. `d_inner()` and `nheads()` also assert
  the parameter of the table. `Mamba1` gets no such method, and its code reads
  `self.spec`.
- The cache builders stay on the block and read `self.spec`: `zero_cache`,
  `cache_with_state`, `zero_rotation_state` and `zero_positive_state`.
- **`InProjLayout::new`** takes `&Mamba3Spec`. `InProjSettings` goes.
- **The full check** is one method of each block, for example `check_spec`. It
  compares each fact with one parameter:

  | Family | Fact | Parameter |
  |---|---|---|
  | Mamba-1 | `d_inner` | `d` |
  | Mamba-1 | `state_rank` | `a_log` |
  | Mamba-1 | `conv_kernel` | `conv1d.weight` |
  | Mamba-1 | `dt_rank` | `dt_proj.weight` |
  | Mamba-1 | `d_in_proj()` | `in_proj.weight` |
  | Mamba-2 | `nheads` | `a_log_h` |
  | Mamba-2 | `d_inner()` | `norm.gamma` |
  | Mamba-2 | `conv_dim()`, `conv_kernel` | `conv1d.weight` |
  | Mamba-2 | `d_in_proj()`, `d_in_proj_tail()` | `in_proj.weight`, `in_proj_tail.weight` |
  | Mamba-3 | `nheads` | `d_h` |
  | Mamba-3 | `d_inner()` | `out_proj.weight` |
  | Mamba-3 | `mimo_rank`, `state_rank` | `b_bias_hmr` |
  | Mamba-3 | `d_in_proj()`, `d_in_proj_tail()` | `in_proj.weight`, `in_proj_tail.weight` |

  When the untie list of the spec has `InProjTail`, `in_proj` has the width
  `d_in_proj() − d_in_proj_tail()`, and `in_proj_tail` has the width
  `d_in_proj_tail()`. Else `in_proj` has the width `d_in_proj()`, and `in_proj_tail`
  is `None`.
- **The tests:** six new tests in a new `src/family/tests/spec.rs`, two for each
  family. Each test has the `cfg` of its family, so the file compiles with each family
  alone.
  - **Tiled**, with `#[should_panic]` on the expected text "A tiled block runs only
    through". The test builds the block with one untie choice. It tiles the block with
    `untied::tile(block, &params, 3)`, with the `untied_params` of that block. Then it
    calls one read on the stored tiled block:
    - Mamba-1: `Mamba1Untied::ALog`, then `zero_cache`,
    - Mamba-2: `Mamba2Untied::ALog`, then `nheads()`,
    - Mamba-3: `Mamba3Untied::D`, then `nheads()`.
  - **Mismatch**, with `#[should_panic]` on the expected text
    `` `in_proj.weight` has shape ``. The test builds the block and replaces its
    `in_proj` with a `Linear` that has one more output channel. Then it calls the
    forward on a small input. Only the full check reads `in_proj`, so only the full
    check gives this message. In Mamba-1, the reads of the table check each fact of
    the spec. So a changed spec field fails at a read even without the full check, and
    the mutation check of that test then proves nothing.
  - `as_real1d` sets `spec.rotation` and `spec.rotation_dim`, and no other field of
    the spec. It is the only code that sets a block field by hand.

**Move or removal:** The formulas move into the specs. No capability goes. These
tests check the counts with expected values, so they are the check that the old way
and the new way agree: `config_rotation_channels_and_d_in_proj` and
`real1d_projects_no_rotation_channels` (`src/mamba3/rotation/tests.rs`),
`in_proj_repeats_only_the_per_micro_step_sub_projections` (`src/mamba3/product/tests.rs`)
and `none_drops_the_lambda_channels` (`src/mamba3/tap_pattern/tests.rs`). They change
only their calls, not their expected values.

**Names that stay:**

| Name | What it is |
|---|---|
| `TapPatternSpec`, `RotationSpec` | The parts of `Mamba3Spec` that the discretisation and the rotation read. `Mamba3Spec` builds them. |
| `InProjLayout` | The table of the channel groups. Its constructor takes the spec. |
| The fields of each config, for example `Mamba3Config::state_rank`, and their `with_*` builders | The inputs of the config. They do not change. |
| The config methods of **Key interfaces** | The formulas from inputs that exist only on the config, and `d_in_proj()`, `d_in_proj_tail()` and `muon_projections()`. |
| `d_inner()`, `nheads()` and `per_head_dim()` of `Mamba2` and `Mamba3` | The forwarders to the spec. |
| `untied_params`, `project_in`, the cache builders | Block methods. They read `self.spec`. |
| `ProjSpec` of burn-stack | The Muon spec of a projection. It is not a block spec. |

The items that go:

- The fields of `Mamba3`: `state_rank`, `ngroups`, `num_rotation_angles`,
  `rotation_dim`, `mimo_rank`, `micro_steps`, `rotation`, `tap_pattern`, `gain`,
  `tropical`, `rotation_range`, `num_rotation_channels`, `num_quat_blocks`,
  `dt_limit`, `a_floor`, `siso_specialization`, `siso_specialization_decode` and
  `untied`.
- The methods of `Mamba3`: `rotation_kind`, `num_rotation_blocks`, `in_proj_layout`,
  `tap_pattern_spec`, `rotation_spec` and `use_siso_decode_kernels`.
- The methods of `Mamba3Config`: `num_rotation_angles`, `num_quat_blocks`,
  `num_rotation_channels`, `num_rotation_blocks` and `in_proj_layout`.
- The fields of `Mamba2`: `dt_limit`, `state_rank`, `ngroups` and `untied`. The
  methods `Mamba2::conv_dim` and `Mamba2Config::conv_dim`.
- The field `Mamba1::untied`.
- `InProjSettings`.

**References:**

- ADR-0012 gives the decision and its rejected options. ADR-0009 gives the family
  choice at the block.
- The module header of `src/mamba3/mamba3.rs` (the math and the notation), and the
  docs of `src/mamba3/in_proj_layout.rs`, `TapPatternSpec` and `RotationSpec`.
- The tiling: the header of `src/utils/untied.rs` of burn-stack (`tile`, `view`,
  `Layer::application`). `zero_caches_for` in `src/modules/layers.rs` of burn-stack
  takes the view of application 0.
- Burn 0.22.1, in `../burn/crates/`:
  - `Param::lazy_shape` (`burn-core/src/module/param/base.rs`) gives the shape of a
    lazy parameter with no draw.
  - `Initializer::init` (`burn-nn/src/initializer.rs`) makes a lazy parameter.
    `.dims()` on a `Param` draws it.
  - `Module::into_record` (`burn-core/src/module/base.rs`) records only the tensor
    parameters. The plain types are empty modules (`burn-core/src/module/param/constant.rs`).
- The tests to copy: `src/family/tests/untied.rs` (the untie tables, `untied::tile`,
  `mamba3_layout_follows_the_untie_list`) and `as_real1d` in
  `src/mamba3/rotation/tests.rs`.
- The seam of the new tests: **Block contracts** of `docs/agents/testing.md`. Its
  "A test that cannot fail first" section applies to the mismatch tests.

**Constraints:**

- Do not change a value, an expected value or a tolerance.
- Do not change the draw order of a lazy parameter. Keep each `.dims()` read of the
  table. Each new check reads `lazy_shape()`.
- Keep each panic message that a test matches, for example with
  `should_panic(expected = …)`.
- A test that calls a block method on a stored tiled block panics after this change.
  Change its call to go through `Layer::application`, and list it under
  `## Comments`.
- A test that reads a count from a config that `init` rejects panics after this
  change. Do not change it. List it under `## Comments`, and ask the maintainer.
- The panic messages follow the Strict STE style. The prose check of
  `scripts/check.sh` reads them.
- The `Cargo.toml` version goes to 0.90.0 in the first commit that breaks the public
  API. The commit message names the breaks.
- Do not change burn-stack or the pin.
- The prose check of `scripts/check.sh` compares the hard violations of each changed
  file with `origin/main`. Split each moved sentence that is over the cap.
- Each new file gets its line in the File Map of `CLAUDE.md`. The header of
  `src/family/tests/mod.rs` names `spec.rs`.
- Each doc that names a moved item follows the code. Examples: the module header and
  the field docs of `src/mamba3/mamba3.rs`, the docs of `in_proj_layout.rs`,
  `TapPatternSpec` and `RotationSpec`, and the struct docs of `Mamba1` and `Mamba2`.

**Acceptance criteria:** The shape checks and the panics are exact, so they have no
tolerance. The other tests keep their own tolerances.

- [ ] `rg -n 'InProjSettings' src` finds nothing.
- [ ] `rg -c '#\[module\(skip\)\]' src/mamba1/mamba1.rs src/mamba2/mamba2.rs src/mamba3/mamba3.rs`
      gives 1 for each file, and that line is on the `spec` field.
- [ ] This command finds only lines of the three `spec.rs` files:
      `rg -n 'fn (num_rotation_angles|num_quat_blocks|num_rotation_channels|num_rotation_blocks|in_proj_layout|tap_pattern_spec|rotation_spec|use_siso_decode_kernels|conv_dim|bc_width)\b' src`
- [ ] Each read of the table in **Current behaviour** asserts each dimension that it
      reads and that the spec holds. Write the list of the reads, each with its
      assert, under `## Comments`.
- [ ] The three tiled tests fail at BASE: write them first. Write the failures under
      `## Comments`.
- [ ] `cargo test --lib -- --list` lists 6 tests more than BASE.
- [ ] `cargo test --lib -- --test-threads=1` passes. It has 6 passed tests more than
      BASE, and the same count of ignored tests.
- [ ] A mutation check with six temporary breaks. Undo each break after its run, and
      write the result under `## Comments`:
  - For each tiled test, remove the assert of the read that the test calls. Then that
    tiled test fails.
  - For each family, remove the full check at the start of the forward. Then the
    mismatch test of that family fails.
- [ ] `cargo test --examples -j 1 -- --test-threads=1` passes.
- [ ] `cargo check --benches` and `cargo doc --all --no-deps` give no warning.
- [ ] `./scripts/check.sh --coverage-base tmp/t21/coverage-base.json` passes. Save
      the base report first with
      `python3 ../burn-stack/scripts/coverage.py . --revision BASE --save tmp/t21/coverage-base.json`.
      It takes some minutes, so run it in the background. The report shows no lost
      condition. Copy its lost items into a **Coverage result** under `## Comments`.
- [ ] `Cargo.toml` has version 0.90.0.

BASE is the last commit before the first commit of this ticket.

**Benches:** no gate. No tensor op changes, so the kernel counts stay the same. The
new checks read only the shape metadata, at an estimated cost of 1 to 2 µs for each
block in each step.

**Out of scope:**

- burn-stack and its pin.
- A check of the shape and the presence of each parameter. ADR-0012 rejects it.
- A check that knows the tiling. ADR-0012 rejects it.
- A change of a config field or of a `with_*` builder.
- A test of the start values at a fixed seed, and a new run of an example.
- The `info/` notes. They name the counts, which stay as spec methods.
- The notes and the scripts under a `tmp/` directory.

## Comments

### Triage notes

**Checks against the code** at commit `3009aa5a`:

- The claim of the review holds. `Mamba3::in_proj_layout` and
  `Mamba3Config::in_proj_layout` have the same body. They differ only in the field or
  the method `num_rotation_channels`. `num_rotation_blocks` has the same formula on
  both sides. The config computes `d_inner` and `nheads`, and the block reads them
  from `out_proj` and `d_h`.
- The "Not checked" items:
  - A saved record stays the same. In Burn 0.22.1, a record holds only the tensor
    parameters. A plain field (`usize`, `f64`, a tuple of them) is an empty module,
    and a `#[module(skip)]` field is not in the record. `load_record` keeps the
    values of the destination.
  - Mamba-1 and Mamba-2 have the same pattern on a smaller scale, and the same trap of
    the tiling. Mamba-2 `nheads()` reads `a_log_h`, which `ALog` tiles. Mamba-2
    `d_inner()` reads `norm.gamma`, which `Norm` tiles. Mamba-1 `zero_cache` reads
    `a_log` and `conv1d.weight`, which `ALog` and `Conv1d` tile.
- burn-stack calls each block method on the view of one application, or on a block
  that `init_block` just built. Only a direct call reaches a stored tiled block.
- No value of this kind exists. `InProjSettings` is its in-projection part. There is
  no `.out-of-scope/` directory, so no earlier request was rejected.
- The examples call only `Mamba3Config::d_in_proj()`, and the benches call none of
  the items that go. So the break stays in `src/`.

**Decisions of the maintainer**, with the rejected options:

- **The scope:** all three families, so that Mamba-1 and Mamba-2 stay in line with
  Mamba-3. The triage first proposed only Mamba-3.
- **The contents:** each fact of the block that is not a parameter, with the speed
  settings and `untied`. Rejected:
  - a spec without the speed settings and `untied` (a second rule to learn),
  - a spec of the sizes only (two sources for the specs and the layout).
- **The name:** the block spec, `MambaNSpec`, the field `spec` and the method
  `spec()`. Rejected:
  - geometry (wrong for the gain, the untie list and the speed settings),
  - settings (too near "config"),
  - shape (a word of the burn-stack types, for example `LatentShape`).
- **The source of the sizes:** the spec, not the shapes of the parameters. The
  maintainer added the checks against the shapes.
- **The stored facts:** the spec stores the base facts, and each count is a method.
  So no stored count can disagree with another one.
- **The homes of the formulas:** the config keeps only the formulas whose inputs exist
  only on the config. The spec has each other formula. The blocks of Mamba-2 and
  Mamba-3 keep `d_inner()`, `nheads()` and `per_head_dim()` as forwarders. Each
  family gets `d_in_proj()` on its spec, because the full check compares the width
  of `in_proj`.
- **The access:** `pub` fields. Rejected: private fields with getters and a checked
  constructor. Each test that edits a block then needs a builder.
- **The checks:** the maintainer wants no check to get weaker, and an unexpected
  shape to fail fast.
  - The check runs at each read of a parameter shape, at the end of `init`, and at
    the start of each forward and `step`.
  - The check covers at least each shape that the code reads now.
  - Rejected: a check of the shape and the presence of each parameter. It copies the
    shape table of `init`.
  - The check is exact. Rejected: a check that accepts a whole multiple along an
    untied axis. The block does not know the count of applications.
  - `spec()` runs each check of `init`. The triage first proposed that `spec()` run
    no check.
- **The draw order:** the reads that exist now keep `.dims()`, and the new checks
  read `lazy_shape()`. A change of the order changes the start values at a fixed
  seed, as ticket 24 found.
- **The tests:** two for each family. The triage first proposed a mismatch test that
  changes a field of the spec. In Mamba-1, the reads already check each fact of the
  spec, so that test passes without the full check. The mismatch test changes the
  width of `in_proj` instead.
- **The benches:** no gate.
- **The docs:** the triage wrote ADR-0012, the **Block spec** entry of `GLOSSARY.md`,
  and the rename of this ticket from `21-block-geometry.md`.

### Implementation notes

- `src/spec_check.rs` is a new file, outside the file list of the brief. It holds
  `check_shape` and `check_in_proj`, so the three families give one form of message.
  The File Map has its line.
- `check_spec` is a `pub` method of each block. A caller that edits a block by hand
  can run it.
- `per_head_dim()` of `Mamba2` and `Mamba3` stays `self.d_inner() / self.nheads()`.
  The two calls read the spec and run their checks, so the value equals
  `spec.per_head_dim`. The division keeps the panic of BASE at `nheads = 0`. The two
  calls also keep the draw order. At BASE, `per_head_dim()` is the first read of
  `out_proj.weight` in each entry of Mamba-3 (`plant_entry`, `step_double_ssd`,
  `zero_cache`). So `out_proj.weight` gets its draw before `project_in` draws
  `in_proj.weight`.
- At BASE, `Mamba3::in_proj_layout()` called `d_inner()`. Its caller `split_in_proj`
  runs after `per_head_dim()` in `plant_entry`. So the layout of the spec changes no
  draw.
- `Mamba3Config::spec()` builds the spec value first, and then it runs the checks of
  `init` in their order. The value has no check, so the order of the panics stays.
  The check "rotates nothing" reads `spec.num_rotation_angles()`. At the end,
  `spec()` builds the layout once, for the zero-width panic of `InProjLayout::new`.
- `Mamba2Config::spec()` runs the two checks of `a_init_range`. At BASE, `init` ran
  them after the draw of `dt_bias_h`. Now they run before each draw. A valid config
  draws the same values.
- The `conv1d.weight` check of `Mamba2::read_conv1d` replaces
  `assert_eq!(conv_dim, _conv_dim)` of `forward_packed` and `step`. It has the same
  condition at the same read, with the message of a spec check. No test matches the
  old message.
- `check_in_proj` also panics when the block has `in_proj_tail` and the spec does not
  untie `InProjTail`, or the reverse. Each such message names `in_proj_tail.weight`
  and the fact of the spec. It has no hint about the tiling, because a tiling
  changes no presence. No test reaches these two arms.
- `Mamba1Config::muon_projections` reads `d_inner`, `dt_rank` and `state_rank` of
  `self.spec()`. So an invalid config fails there, as at `init`.
  `Mamba2Config::muon_projections` reads `spec.d_inner()` and `spec.d_in_proj_tail()`.
- The public header of `src/mamba3/spec.rs` names `Mamba3Spec::in_proj_layout` as a
  code span. The item is private, and rustdoc gives a warning for a public link to
  it.

### Tests that set a block field by hand

The brief says that `as_real1d` is the only such code. Three more test helpers set a
field of the block. Each one now sets the same field of the spec, with the same value:

- `run_siso_specialization_step_parity` (`src/mamba3/double_ssd/double_ssd/tests.rs`):
  `siso_specialization` and `siso_specialization_decode`.
- `run_siso_specialization_forward_parity`
  (`src/mamba3/single_ssd/single_ssd/tests.rs`): the same two fields.
- `as_stock` (`src/mamba3/positive/tests.rs`): `gain` and `tropical`.

`as_real1d` sets `spec.rotation` and `spec.rotation_dim`, and no other field of the
spec.

### The reads and their checks

Each read keeps its `.dims()` read of the same parameter. It takes the size from the
spec, and it checks each dimension that it reads and that the spec holds.

| Family | Function | Parameter | Checked axes |
|---|---|---|---|
| Mamba-1 | `forward`, `step` (`check_d`) | `d` | 0: `d_inner` |
| Mamba-1 | `forward`, `step`, `zero_cache` (`check_conv1d`) | `conv1d.weight` | 0: `d_inner`, 2: `conv_kernel` |
| Mamba-1 | `ssm`, `zero_cache` (`check_a_log`) | `a_log` | 0: `d_inner`, 1: `state_rank` |
| Mamba-1 | `ssm`, `ssm_step` (`check_dt_proj`) | `dt_proj.weight` | 0: `dt_rank`, 1: `d_inner` |
| Mamba-2 | `d_inner()` | `norm.gamma` | 0: `d_inner()` |
| Mamba-2 | `nheads()` | `a_log_h` | 0: `nheads` |
| Mamba-2 | `forward_packed`, `conv_packed`, `step`, `zero_cache` (`read_conv1d`) | `conv1d.weight` | 0: `conv_dim()`, 2: `conv_kernel` |
| Mamba-3 | `d_inner()` | `out_proj.weight` | 0: `d_inner()` |
| Mamba-3 | `nheads()` | `d_h` | 0: `nheads` |

The spec does not hold the axis 1 of `conv1d.weight` (the channels of one group) or
the axis 1 of `out_proj.weight` (`d_model`). So these axes get no check.

### Red at BASE

The six tests ran on BASE `8f2fed51`, with only `src/family/tests/spec.rs` added
(`tmp/t21/red.log`). All six failed:

| Test | Failure |
|---|---|
| `mamba1_zero_cache_of_a_tiled_block_panics` | No panic. |
| `mamba2_nheads_of_a_tiled_block_panics` | No panic. |
| `mamba3_nheads_of_a_tiled_block_panics` | No panic. |
| `mamba1_forward_checks_the_width_of_in_proj` | A panic with another message: the `assert_eq!` of the output of `in_proj` (`[1, 4, 64]` against `[1, 4, 65]`). |
| `mamba2_forward_checks_the_width_of_in_proj` | The same `assert_eq!` of Mamba-2 (`[1, 4, 88]` against `[1, 4, 89]`). |
| `mamba3_forward_checks_the_width_of_in_proj` | The panic of `split_with_sizes` in burn-tensor: "Sum of split_sizes: '106', tensor size along dim '2': '107'". |

### Mutation result

The six breaks went in together, for one run (`tmp/t21/mutation.log`). Each test
reaches only its own break: a tiled test calls no forward, and a mismatch test tiles
nothing.

| Break | Test | Result |
|---|---|---|
| 1. `Mamba1::zero_cache` reads `a_log` with no check. | `mamba1_zero_cache_of_a_tiled_block_panics` | Fails: no panic. |
| 2. `Mamba2::nheads` reads `a_log_h` with no check. | `mamba2_nheads_of_a_tiled_block_panics` | Fails: no panic. |
| 3. `Mamba3::nheads` reads `d_h` with no check. | `mamba3_nheads_of_a_tiled_block_panics` | Fails: no panic. |
| 4. `Mamba1::forward` has no `check_spec`. | `mamba1_forward_checks_the_width_of_in_proj` | Fails: the `assert_eq!` of the output of `in_proj` panics first. |
| 5. `Mamba2::forward_packed` has no `check_spec`. | `mamba2_forward_checks_the_width_of_in_proj` | Fails: the same `assert_eq!` of Mamba-2. |
| 6. `Mamba3::forward_packed` has no `check_spec`. | `mamba3_forward_checks_the_width_of_in_proj` | Fails: the panic of `split_with_sizes`. |

The code is back to its state before the breaks.

### The checks

- `cargo test --lib -- --list` lists 327 tests. BASE lists 321.
- `cargo test --lib -- --test-threads=1`: 324 passed and 3 ignored. BASE: 318
  passed and 3 ignored. No test calls a block method on a stored tiled block, and no
  test reads a count from a config that `init` refuses.
- `cargo test --examples -j 1 -- --test-threads=1` passes.
- `cargo check --benches` and the two `cargo doc` runs of `scripts/check.sh` give no
  warning.
- `./scripts/check.sh --coverage-base tmp/t21/coverage-base.json` passes, before and
  after the fixes of the review (`tmp/t21/check.log`, `tmp/t21/check2.log`). The
  numbers below are those of the second run.

### Coverage result

0 lost lines, 0 lost branches and 0 lost conditions. The lost-items list of the
compare is "None.". The base report comes from a run at `8f2fed51` in the worktree
`target/coverage-base` (`tmp/t21/coverage-base.json`).

| measure | base `8f2fed51` | working tree |
|---|---|---|
| lines | 6787 of 6852 | 6965 of 7032 |
| branches | 181 of 194 | 181 of 194 |
| conditions | 84 of 97 | 84 of 97 |

The working tree has 2 more lines with no cover: `src/spec_check.rs:73-74`, the two
presence arms of `check_in_proj`. 224 covered lines of the base are on changed lines.
They are the reads, the moved checks of `init` and the moved fields.

### Review

`/mattpocock-skills:code-review` ran its two agents one after the other, on
`git diff 8f2fed51` of the working tree. The Spec agent found three gaps and one
issue of message form. The fixes:

- The doc of each `spec` field held the literal `#[module(skip)]`, so the acceptance
  grep gave 2 for each file. The doc now names "the `skip` attribute of the `Module`
  derive", and the grep gives 1.
- `per_head_dim()` returned `spec.per_head_dim`, and so it lost the panic of BASE at
  `nheads = 0`. It is `self.d_inner() / self.nheads()` again.
- `Mamba1Config::muon_projections` reads `self.spec()`.
- The two presence messages of `check_in_proj` name the parameter and the fact.

The Standards agent found no hard breach. The fixes:

- The inputs of the new tests are `x_bsd`.
- The header of `src/mamba3/spec.rs` and its File Map line said that each formula of
  a count is in the spec. The config keeps three formulas, and the header says so.
- Mamba-1 had two copies of the checks of `a_log` and `conv1d.weight`. One helper
  for each parameter (`check_d`, `check_a_log`, `check_conv1d`, `check_dt_proj`)
  replaces them and `read_d_and_conv`. The draw order stays.
- The three `spec.rs` headers cite ADR-0012, in place of a copy of its text.
- The doc of `as_stock` names the gain and the register of the spec.

The other judgement calls of the Standards agent stay as they are:

- A struct for the `(axis, fact, value)` items of `check_shape`.
- One argument for the five arguments of `check_in_proj`.
- A `spec.unties(part)` method for the five reads of the untie list.
- `Mamba3::tap_lag` as a method of `Mamba3Spec`.

Each one adds a type or a public method that the brief does not ask for.

The new shape of the Mamba-1 checks changes break 1 of the mutation result: now
`zero_cache` reads `a_log` with no call of `check_a_log`. The break ran again
(`tmp/t21/mutation-1b.log`), and `mamba1_zero_cache_of_a_tiled_block_panics` fails
with no panic.
