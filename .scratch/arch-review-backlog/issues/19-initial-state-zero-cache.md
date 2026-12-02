# 19: The learnable initial state is a start cache that the caller gives

Status: resolved

Blocked by: 18, 23, `../burn-stack/.scratch/arch-review-backlog/issues/18-packed-origin.md`

> **Read the agent brief first. It is the contract.** The triage changed the direction
> of the review. The **Direction** and the two paragraphs after it are superseded. They
> stay below only as the record of the review.

From the architecture review of 2026-11-16. Line numbers are those of commit
`7807d31b`. The review compiled nothing.

**Files:** `src/mamba2/mamba2.rs:194,955,1086`,
`src/mamba2/ssd/{minimal,serial}.rs`,
`src/mamba2/ssd/serial_recalculated/serial_recalculated.rs:43`,
`src/mamba3/double_ssd/double_ssd/mod.rs:263,288`,
`src/mamba3/single_ssd/single_ssd/mod.rs:373`,
`src/mamba3/{double_ssd,single_ssd}/ssd/` (the 2 input bundles and the 6 scans),
`src/family/tests/block_contract.rs:27-31`, `GLOSSARY.md` ("Learnable initial state").

**Problem:** `init_state_hpr` goes through 3 input bundles to 9 scans. The 3 `Minimal`
scans add it to the initial state. The 6 serial scans panic ("not yet implemented").
So the default SSD path panics when `has_learnable_init_state` is on. Two more facts
break block contracts when the state is not zero:

- `step` does not read it (`src/mamba2/mamba2.rs:1086`), so the forward is not equal to
  the step unrolled.
- Each forward adds it to the state of its cache. So a forward in two windows adds it
  two times, and is not equal to one forward.

The block contracts leave `InitState` out for this reason. A grep found no test and no
example that sets the option.

**Direction (superseded at triage):** The zero cache holds `h₀`, broadcast over the rows. Each SSD path, both
pathways, `step` and each segment of a packed row with no origin then start from it.
A carried cache already holds its state, so no call adds `h₀` to it. The input bundles
and the scans lose the field, and the 6 panics go.

**This changes a documented behaviour (superseded at triage).** The glossary says that each forward adds it
to the state of its cache. The official code does the same with `init_states`
(`../py/state-spaces/mamba/`). At the init (`h₀ = 0`), the values do not change. The
user decides this at triage. The glossary entry changes with the code.

**Also in burn-stack (superseded at triage):** `zero_caches_for` (`../burn-stack/src/modules/layers.rs:799`)
builds each slot from application 0. An untied `InitState` needs the application of
each slot. Split this ticket by repo at triage.

**Not checked:** The gradient of `h₀` through `zero_cache` under a gradient horizon
and in a captured step.

## Triage notes

**Checks against the code** (burn-mamba at `bcfbea63`, burn-stack at `012a430`). No
build ran.

- The problem holds. `init_state_hpr` goes into the three SSD input bundles
  (`Mamba2SsdInput`, `Mamba3DoubleSsdInput`, `Mamba3SingleSsdInput`), and from there to
  9 scans. The 3 `Minimal` scans add it to the start state of the call. The 3 `Serial`
  and the 3 `SerialRecalculated` scans assert that it is `None`. `SerialRecalculated` is
  the default SSD path.
- `step` starts from the zero cache, and it does not read the field. A forward from a
  cache that a call returned adds the field again.
- A packed call with the option on panics on every path. `Minimal` takes no resets
  (`packed_minimal_panics`), and the serial paths refuse the field. The review did not
  see this.
- The official code holds `init_states` as a module parameter. Read
  `docs/source-terms.md` (the row of `init_states`) before you read the source.
  - `../py/state-spaces/mamba/mamba_ssm/modules/mamba2_simple.py`: the option
    `learnable_init_states` builds `init_states`, at zeros and with
    `_no_weight_decay`. The forward gives it as `initial_states`, broadcast over the
    batch. That module has no inference cache, so each forward starts from
    `init_states`.
  - `../py/state-spaces/mamba/mamba_ssm/ops/triton/ssd_state_passing.py`: with
    `seq_idx`, the state passing sets the carry to zero at a new sequence. It does not
    load `initial_states` again. So only the first sequence of a packed row starts from
    `init_states`.
- The family API already takes a start state from the caller:
  `forward_packed(x, cache, origin, …)`. Each row starts from `cache`, and each segment
  starts from `origin`. Autodiff is a property of each tensor, so a trainable tensor in
  either one gets a gradient:
  - `src/packing/tests.rs` makes the origin a leaf, and it checks the gradient of the
    origin on Mamba-2 and Mamba-3.
  - The form-agreement tests compare `d_init_state` on each SSD path.
  - The custom backward of `SerialRecalculated` returns `d_initial_state` and
    `d_origin_bhpr`.
- The forward/step parity tests of each family start from a random cache. So they
  cover a start state in a cache.
- The `Block` adapters of Mamba-2 and Mamba-3 call `forward_packed` with
  `origin: None`. `Block::block_forward_packed` of burn-stack takes no origin. So in a
  container, each segment starts from the zero cache.
- No zero cache reads a parameter. The zero-state builders of Mamba-3 read only the
  config and the shapes.
- No `.out-of-scope/` directory exists in either repo.

**Decisions of the maintainer** (a grilling session):

1. The meaning of `h₀`: it is the start state of a fresh sequence.
   - A packed segment acts as one batch row in serial form. So each segment starts from
     the origin.
   - No call adds `h₀` to a cache that a call returned. That cache already holds what
     `h₀` became.
   - Every SSD path gives `h₀` the same meaning.
   - For packed rows, this departs from the official code. An ADR records this.
2. Where `h₀` lives: the caller gives it in a cache. The block holds no parameter for
   it, and the config has no option for it. The tensor decides whether `h₀` trains. A
   call with no cache starts from the zero cache.
3. This ticket **moves** the capability. It does not delete it.
4. Each Mamba-2 and Mamba-3 block gets a helper that builds a cache from a state:
   `cache_with_state`. The name avoids the glossary term **Start state**, which is the
   state of a segment at its reset.
5. burn-stack ticket 18 adds the origin to `Block::block_forward_packed` and to the
   packed forward of the containers. It blocks this ticket.
6. The zero cache stays all zeros, and it keeps its name. The rename to `fresh_cache`
   is not necessary. The change of `zero_caches_for` (decision 4 of burn-stack ticket
   12) is not necessary.
7. Each block contract adds noise to the weights first: burn-stack ticket 19. It waits
   for this ticket, because it runs the block contracts of burn-mamba.

**The options that the grilling rejected**, with the reasons. The ADR of this ticket
gives them as its considered options.

- **Each forward adds `h₀` to its incoming cache** (the behaviour of `Minimal` before
  this ticket):
  - `step` has no consistent meaning. A `step` is a call of one token. If it adds
    `h₀`, the state gets `h₀` at each token, which is an input and not a start. If it
    does not add `h₀`, the forward is not equal to the step unrolled.
  - It breaks three block contracts of burn-stack. These are
    `forward_equals_step_unrolled` and `forward_splits_into_windows_through_the_cache`.
    The third is the empty row of `padded_rows_equal_each_row_alone`: its final cache
    becomes the incoming cache plus `h₀`.
  - A training run that carries the cache from one window to the next adds `h₀` at
    each window.
- **A block parameter that the zero cache holds** (the direction of the review):
  - After training, the zero cache is not all zeros. The name `zero_cache` then needs a
    rename in both repos.
  - Each slot of a stack needs the zero cache of its own application, because the
    parameter can be untied. `zero_caches_for` of burn-stack builds each slot from
    application 0.
  - The block contracts build each block from a config, and the parameter starts at
    zero. So most contracts never see it.
- **The option that the maintainer chose: a cache from the caller.**
  - The family API already takes `cache` and `origin`, and the gradient of each one
    already works on every SSD path.
  - Autodiff is a property of each tensor, so the tensor itself decides whether `h₀`
    trains. No config option is necessary.

## Agent brief

**Category:** enhancement

**Summary:** The learnable initial state `h₀` of Mamba-2 and Mamba-3 moves from a
parameter of the block to a cache that the caller gives. Every SSD path then takes it,
at the start of each row and at the start of each segment.

**Context: the order of three tickets.** One session works on each ticket, one after
the other:

1. burn-stack ticket 18
   (`../burn-stack/.scratch/arch-review-backlog/issues/18-packed-origin.md`). It is
   complete and pushed before this ticket starts. So `Block::block_forward_packed` of
   the pushed burn-stack already takes an `origin`, and burn-stack is at 0.46.0.
2. This ticket.
3. burn-stack ticket 19
   (`../burn-stack/.scratch/arch-review-backlog/issues/19-contract-jitter.md`). It adds
   noise to the weights in each block contract, after this ticket. So this ticket adds
   no noise to the contracts.

**Read this before you start: this ticket moves a capability. It does not delete it.**

- Most of the diff deletes code. **Desired behaviour** gives each item that goes.
- The capability stays, and it grows. After this ticket, a caller can train a start
  state on every SSD path, in `forward`, in `step` and in a packed call. Before this
  ticket, only `Minimal` read it, and only in a forward with no packing.
- The capability moves to the caller. The caller holds `h₀`, for example as a `Param`
  of its own module. It builds a cache from `h₀` with `cache_with_state`. It gives that
  cache as `cache`, as `origin`, or as both.
- An implementation that deletes `init_state_hpr` but adds no `cache_with_state`, no
  test of a trainable start state, or no recipe in the docs fails this ticket.

**Names that stay.** Some names look like the deleted name, but they carry the
capability after this ticket. Do not delete or rename them:

| Name | What it is |
|---|---|
| `initial_state_bhpr` (about 83 uses) | The state of the incoming cache: the field of each SSD input bundle, and the new route of `h₀` |
| `initial_state_b1hpr` | The same state with a chunk axis, in `Minimal`. Only the add of `init_state_hpr` next to it goes. |
| `d_init_state`, `d_initial_state`, `d_initial_state_bhpr` | The gradient of that state, in the form-agreement tests and in the custom backward |
| `origin`, `origin_bhpr`, `d_origin_bhpr`, `SsdResets` | The origin of a packed call and its gradient |
| `Leaf`, `Broadcast`, `check_streams` in `src/packing/tests.rs` | The tests that make the origin a leaf, and that check its gradient |
| `init_state_bhr` in `src/mamba3/rotation/tests.rs` | An unrelated test variable |

Only these items go: `init_state_hpr`, `has_learnable_init_state` (and its builder
`with_has_learnable_init_state`), the two `InitState` variants, and the code and the
docs that read them.

**Current behaviour:**

- `has_learnable_init_state` of `Mamba2Config` and `Mamba3Config` builds
  `init_state_hpr: Option<Param<Tensor<3>>>`, of shape
  `[nheads, per_head_dim, state_rank]`, at zeros.
- Each forward gives it to the SSD input bundle. `Minimal` adds it, broadcast over the
  rows, to the start state of the call. `Serial` and `SerialRecalculated` panic.
- `step` does not read it. A forward from a cache that a call returned adds it again.
  A packed call with it panics.
- `Mamba2Untied::InitState` and `Mamba3Untied::InitState` untie it. The block
  contracts leave `InitState` out. The untied table tests list it.
- `forward_packed(x, cache, origin, …)` of each family already takes a start state
  from the caller. The **Triage notes** give the tests that cover it.

**Desired behaviour:**

- The block holds no initial state. These items go:
  - `init_state_hpr` of `Mamba2` and `Mamba3`, and `has_learnable_init_state` of their
    configs.
  - `InitState` of `Mamba2Untied` and of `Mamba3Untied`.
  - The `init_state_hpr` field of `Mamba2SsdInput`, `Mamba3DoubleSsdInput` and
    `Mamba3SingleSsdInput`, and its use in the 9 scans.
  - The 6 panics of the serial scans that refuse it.
- A caller gives `h₀` in a cache:
  - In `cache`, for the start of each row of a call.
  - In `origin`, for the start of each segment of a packed call. Each segment of a
    packed row then gives what it gives as its own row, from `h₀`.
- The tensor decides whether `h₀` trains. A trainable tensor gets a gradient on every
  SSD path. A constant tensor gives a fixed start. A call with no cache starts from the
  zero cache, as today.
- No call adds `h₀` to a cache. So a forward over two windows equals one forward, and
  `step` unrolled equals the forward, from any start cache.
- The zero cache stays all zeros, and it keeps its name.
- The `Block` adapters of Mamba-2, Mamba-3 and `MambaBlock` give the origin of
  `Block::block_forward_packed` (burn-stack ticket 18) to the family `forward_packed`.
  So a container can start each segment from `h₀`.
- A block with no initial state today gives the same values after this ticket.

**Key interfaces:**

- **`Mamba2::cache_with_state(&self, state_hpr: Tensor<3>, batch: usize) -> Mamba2Cache`**
  and **`Mamba3::cache_with_state(&self, state_hpr: Tensor<3>, batch: usize) -> Mamba3Cache`**:
  - The zero cache of `batch` rows, with `ssm_bhpr` equal to `state_hpr` broadcast over
    the rows.
  - Each other field is that of the zero cache. For Mamba-2, this is the conv window.
    For Mamba-3, these are the tap FIFO, the rotation and the registers of the positive
    systems.
  - It keeps the graph of `state_hpr`, so a gradient reaches it. It uses the device of
    `state_hpr`.
  - It asserts the shape `[nheads, per_head_dim, state_rank]`.
  - Its doc gives the recipe. The caller holds `h₀` as a `Param` of its own module,
    calls `cache_with_state`, and gives the result as `cache`, as `origin`, or as both.
    The doc says that the tensor decides whether `h₀` trains.
  - The recipe also gives these rules of Burn. Each one cites
    `../burn-stack/docs/burn/autodiff-semantics.md`:
    - Hold `h₀` as a `Param<Tensor<3>>`, not as a plain `Tensor` field. A plain field
      is a constant: no mapper, optimizer or record sees it (§9.3, trap 4).
    - In training, build the cache from `h0.val()` in each step. Burn runs one
      backward for each graph (rule 7, trap 11).
    - For a decode or an evaluation, use a plain device or `model.valid()`. If not,
      each step depends on a trainable leaf, and the graph grows with no limit
      (rule 6, trap 13).
    - A constant start is a plain tensor, or `x.without_autodiff()` (§10, "A constant
      inside a tracked op"). A plain input of an op acts as a constant (rule 2).
    - A trainable `h₀` has the checkpointing strategy of the block. If not, the first
      op that mixes them panics (rule 2, trap 2). A `Param` of the same model module
      gets the same `train`, `valid` and `fork` as the block.
  - It builds the other fields on `state_hpr.device()`. That device reports the
    autodiff context of `state_hpr`, so the new fields take that context (rule 1,
    §2).
- **The `Block` adapters**: `block_forward_packed` gives its origin as `Some(origin)` to
  the family `forward_packed`. `MambaBlock` gives each family the origin of its own
  cache type.
- **The docs**:
  - `GLOSSARY.md`, **Learnable initial state**: rewrite the entry. Do not delete it.
    Keep `_Avoid_: origin`. The new text:

    > A state `h₀` that the caller trains. The caller gives it as the state of a
    > cache. The cache of a call gives the start of each row. The origin gives the
    > start of each segment. The block holds no parameter for it. Every SSD path of
    > Mamba-2 and Mamba-3 takes it.

  - `GLOSSARY.md`, **Origin**: delete the entry. burn-stack ticket 18 moves it to the
    glossary of burn-stack.
  - A new ADR, `docs/adr/0011-…`: the learnable initial state is a cache that the
    caller gives. Use the form of `docs/adr/0010-one-standard-ssd-scan.md`. It states
    three options, with the reasons of **The options that the grilling rejected** in
    the **Triage notes**:
    - A block parameter that each forward adds.
    - A block parameter in the zero cache.
    - A cache from the caller: the decision.

    It cites the two source files of the **Triage notes**. Its consequences:
    - The caller owns the tensor, its trainability and its optimizer settings. The
      official code sets no weight decay on `init_states`.
    - The rules of Burn for a trainable tensor apply to `h₀`. The ADR cites
      `../burn-stack/docs/burn/autodiff-semantics.md`, and it does not repeat it.
    - Every SSD path, `step`, a split into windows and packed rows give `h₀` one
      meaning.
    - Each packed segment starts from the origin. The official code starts only the
      first sequence of a packed row from `init_states`.
    - A record that holds `init_state_hpr` does not load. There is no migration.
  - `docs/source-terms.md`, the row of `init_states`: our term stays **Learnable
    initial state**. Its wrong port: "A port can make it a parameter of the block, or
    add it at each call."
  - Each doc and comment that names `init_state_hpr` or `has_learnable_init_state`, or
    says that only `Minimal` supports the initial state. Some examples:
    - The doc of `SsdPath`.
    - The doc of the zero cache of Mamba-2, and the doc of `Mamba2::step`.
    - The module header of `family`.
    - The comments in the standard scan and in the serial scans.
    - The doc of the block contract settings.
  - ADR-0009 does not change.

**Steps, in this order:**

1. **The check of the move, before you delete anything.** Run it on
   `test_device().autodiff()`. For Mamba-2 and for both Mamba-3 pathways, on
   `Minimal`:
   - The old way: a block with `has_learnable_init_state` and a random
     `init_state_hpr`, run with no cache.
   - The new way: the same weights with `init_state_hpr` set to `None`, run from a cache
     whose state is the same `h₀` broadcast over the rows. `h₀` is a leaf with
     `require_grad`.
   - Compare the outputs, the final caches and the gradient of `h₀`. For the old way,
     this is the gradient of the parameter. For the new way, it is the gradient of the
     leaf before the broadcast.
   - Write the largest differences under `## Comments`. Use a throwaway test, and
     delete it in step 4.
   - The tolerance is that of the form-agreement test of the same family and pathway,
     in the `ssd_path/tests.rs` of its SSD directory. For Mamba-2, it is
     `dtype_tol(1e-4)`. If a difference is over the tolerance, stop and report.
2. Move the pin to the pushed commit of burn-stack ticket 18 (see
   `docs/agents/issue-tracker.md`). Change the adapters.
3. Add `cache_with_state` and its tests.
4. Delete the old way, and update the docs.

**References:**

- The module header of `src/packing.rs`: the cache, the origin and the resets of a
  packed call.
- The doc of `Mamba2::forward_packed` and of `Mamba3::forward_packed`: the contract of
  `cache` and `origin`.
- `src/packing/tests.rs`: its field maps `Leaf` and `Broadcast`, and `check_streams`,
  already build a leaf origin broadcast over the rows and compare the gradients. Use
  them for the origin test. `Broadcast` is close to `cache_with_state`. If
  `cache_with_state` makes it redundant, replace it.
- `docs/agents/testing.md`: the seams. Put each new test in the seam that its table
  gives:
  - The agreement of the SSD paths is a form agreement.
  - A test of the family API is one of the tests that only Mamba needs, in
    `src/family/tests/`.
  - A test of `cache_with_state` goes in the `tests.rs` of its file. The file map of
    `CLAUDE.md` gives the rule for a `tests.rs`.
- `docs/source-terms.md`: read it before you read the official code.
- The skills of `CLAUDE.md`: `asd-ste100` for each doc and comment, and
  `/mattpocock-skills:domain-modeling` for the glossary and the ADR.

**Constraints:**

- Read `../burn-stack/docs/burn/autodiff-semantics.md` before you write the recipe and
  the gradient tests: §1, §3, §9, §10 and §11.
  - `test_device()` gives a plain device. Each gradient test runs on
    `test_device().autodiff()`.
  - A leaf `h₀` is `t.detach().require_grad()` on that device. `require_grad` panics
    on a tensor with no autodiff (trap 10).
  - A test reads the gradient of a leaf with `grad`. It asks whether a gradient
    reaches a derived tensor with `is_tracked()` (§3).
- Do not change an expected value or a tolerance. A test changes only when it names a
  deleted item.
- The `Cargo.toml` version goes to 0.88.0 in the first commit that breaks the public
  API. The commit message states each break:
  - The config option and the block field.
  - The two `InitState` variants.
  - The records that hold `init_state_hpr`.
  - The move of the pin to burn-stack 0.46.0.
- The prose check of `scripts/check.sh` compares the hard violations of each changed
  file with `origin/main`.

**Acceptance criteria:**

- [x] The result of the check of step 1 is under `## Comments`.
- [x] This command finds nothing:
      `rg -w 'init_state_hpr|has_learnable_init_state|with_has_learnable_init_state' --glob '!**/tmp/**' --glob '!.scratch/**'`
- [x] `rg -n 'InitState' src` finds nothing.
- [x] A new test for Mamba-2 and for both Mamba-3 pathways. A trainable `h₀` goes
      through `cache_with_state` into the `cache` of a `forward`. The outputs and the
      gradient of `h₀` agree on `Minimal`, `Serial` and `SerialRecalculated`. The
      gradient is not zero.
- [x] A new test for Mamba-2 and for both Mamba-3 pathways. A trainable `h₀` goes
      through `cache_with_state` into the `origin` of a packed call. The test runs on
      `Serial` and on `SerialRecalculated`. Each row starts with a reset. Each segment gives the outputs
      that it gives alone from `cache_with_state(h₀)`. The gradient of `h₀` agrees
      between the two paths, and it is not zero.
- [x] A test of `cache_with_state`: each row of `ssm_bhpr` equals `h₀`, and each other
      field equals that of the zero cache.
- [x] A test of a constant start: a plain `h₀` (no autodiff) goes into the `cache` of a
      block on `test_device().autodiff()`. The forward runs, and it gives the outputs of
      the same values as a trainable leaf. The weights of the block get a gradient.
- [x] The block contracts pass on each block setting. With the new pin,
      `packed_segments_equal_each_segment_alone` uses a warm origin, so it checks the
      adapters.
- [x] The doc of the block contract settings has no exception for `InitState`.
- [x] `GLOSSARY.md` has the rewritten **Learnable initial state**, and no **Origin**.
- [x] The new ADR exists, and `docs/source-terms.md` has the new row text.
- [x] `cargo test --lib -- --test-threads=1` and
      `cargo test --examples -j 1 -- --test-threads=1` pass.
- [x] `./scripts/check.sh` passes.
- [x] `python3 ../burn-stack/scripts/coverage.py . --base BASE` shows no lost
      condition. The base build takes some minutes, so run it in the background. Copy
      its lost items into a **Coverage result** under `## Comments`.
- [x] `Cargo.toml` has version 0.88.0, and both `rev` values name the pushed commit of
      burn-stack ticket 18. The comment "The pin moves before this ticket" changes
      this item: the version is 0.89.0, and the pin `2f0065d` holds the commit
      `7355f1a` of burn-stack ticket 18.

BASE is the last commit before the first commit of this ticket.

**Benches:** none. A block with no initial state runs the same tensor ops.

**Out of scope:**

- burn-stack: its ticket 18 (the origin) and its ticket 19 (the noise on the weights in
  each block contract).
- A rename of the zero cache, and a change of `zero_caches_for`.
- An origin for `step`. It has no resets.
- An example that trains a start state.
- The optimizer settings of a start state.
- The notes and the scripts under a `tmp/` directory.

## Comments

### After burn-stack ticket 12 and ticket 23

The maintainer accepted burn-stack ticket 12
(`../burn-stack/.scratch/arch-review-backlog/issues/12-one-cache-stack.md`) and its
burn-mamba half, ticket 23. This ticket waits for ticket 23. After both:

- A block always gets a cache. `block_forward`, `block_forward_packed` and
  `block_step` take `Self::Cache`, and a container starts each slot from
  `zero_cache`. So the zero cache is the only start of a block in a container.
- The family API keeps its `Option`. A `None` there starts from `zero_cache`. So `h₀`
  in the zero cache also reaches a call with `None`.
- The block contract `zero_cache_equals_no_cache` is gone. So a zero cache that holds
  `h₀` breaks no contract.
- `zero_caches_for` did not change. It still builds each slot from application 0 of
  the first real layer. Decision 4 of burn-stack ticket 12 gives this ticket that
  change: build each slot from its own real layer and application. So an untied
  `InitState` gives each slot the copy of its application.
- That change also gives each slot of a hand-built mixed stack the zero cache of its
  own family. ADR-0009 says that such a stack panics at a `step` with no cache,
  because the first block sizes each zero cache. That consequence then changes.

### The pin moves before this ticket

The user asks for two messages of the examples in burn-stack (burn-stack ticket 07
of `.scratch/ste-sweep/`, commit `2f0065d`). That needs the pin of burn-stack 0.46.0.
So the pin moves in the follow-up of ticket 06 of `.scratch/ste-sweep/`, before this
ticket:

- The pin is burn-stack `2f0065d`, and the version of this crate is 0.88.0.
- `block_forward_packed` of `Mamba2`, `Mamba3` and `MambaBlock` takes the origin
  of burn-stack 0.46.0. It gives the origin to the family `forward_packed`.
- The packed call of the `tiny-stories` example gives no origin (`None`). So each
  layer starts from its zero cache, as before.

So the pin part of step 2 is done. The first break of this ticket bumps the version
to 0.89.0, and its commit message states the breaks of this ticket.

### The check of the move (step 1)

The check ran on `test_device().autodiff()` (flex, fp32), on `Minimal`, with 2 rows of
7 tokens. A chunk holds 4 tokens on Mamba-2 and 2 tokens on Mamba-3. `h₀` is random, with a standard deviation of 0.5.
The loss is a random weighted sum of the outputs and of every field of the final
cache. Each value is the largest relative difference (`max_rel_diff`) between the
old way and the new way.

| Setting | Outputs | Final cache | Gradient of `h₀` | Largest gradient of `h₀` |
|---|---|---|---|---|
| Mamba-2 | 0 | 0 | 0 | 5.87 |
| Mamba-3, base, double-SSD | 0 | 0 | 0 | 4.13 |
| Mamba-3, `mimo_rank` 2, `micro_steps` 2, `Vertical`, Kalman gain, double-SSD | 0 | 0 | 0 | 4.30 |
| Mamba-3, base, single-SSD | 0 | 0 | 0 | 3.87 |
| Mamba-3, `mimo_rank` 2, `micro_steps` 2, `Vertical`, Kalman gain, single-SSD | 0 | 0 | 0 | 4.24 |

The two ways give the same bits. The old way adds `h₀` to a zero state, so the state
at the start of the call is `h₀` exactly. No difference is over the tolerance.

### Mutation result

The new tests need `cache_with_state` before they compile, so none of them can fail
first. Each break below went into both `cache_with_state` (Mamba-2 and Mamba-3) at
once. The family tests run Mamba-2 first, so a break that fails Mamba-2 stops each of
them there.

| Break | The tests that fail |
|---|---|
| 1. The cache ignores the state: `cache_with_state` returns the zero cache. | `cache_with_state_puts_the_state_in_each_row` and `cache_with_state_keeps_the_graph_of_the_state` of both families. `a_trainable_initial_state_in_the_cache_agrees_on_each_ssd_path` and `a_trainable_initial_state_in_the_origin_starts_each_segment` (no gradient of `h₀`). |
| 2. No shape assert, and the other fields go on the device of the block. | `cache_with_state_refuses_a_state_of_another_shape` of both families (the panic of `expand` has another message). `cache_with_state_keeps_the_graph_of_the_state` of both families (a plain state gives autodiff fields). |
| 3. A plain state goes to autodiff (`Tensor::from_inner`). | `a_constant_initial_state_gives_the_outputs_of_a_trainable_one`. `cache_with_state_keeps_the_graph_of_the_state` of both families. |

Each test failed under at least one break. The code is back to its state before the
breaks.

### Coverage result

0 lost lines, 0 lost branches and 0 lost conditions. The lost-items list of the
compare is "None.". The base report comes from a run at `571b5357` in the worktree
`target/coverage-base` (`tmp/t19/coverage-base.json`). 43 covered lines of the base are
on changed lines. They are the reads of the deleted parameter, the 3 adds of `Minimal`
and the 6 refusals of the serial scans.

| measure | base `571b5357` | working tree |
|---|---|---|
| lines | 6808 of 6902 | 6787 of 6852 |
| branches | 192 of 214 | 181 of 194 |
| conditions | 86 of 107 | 84 of 97 |

### Implementation notes

- The origin test is in `src/family/tests/initial_state.rs`, with a small harness of
  its own. A reuse of `check_streams` needs a change of its signature, and so a change
  of the tests of `src/packing/tests.rs`. The constraints permit a change of a test
  only when it names a deleted item. `Broadcast` stays: it broadcasts a warm cache from
  a forward, and `cache_with_state` cannot build that cache.
- `GLOSSARY.md` joins two sentences of the new text of the brief with ", and". As a
  quote, the entry has 7 sentences, and the prose check permits 6.
- `docs/source-terms.md` gives `init_states` a row of its own, with the wrong port of
  the brief. The row of the origin loses "it is not learnable" and "make the origin
  learnable": a caller can give a trainable origin.
- The last consequence of ADR-0011 does not name the deleted identifier, so that the
  grep of the acceptance criteria finds nothing.
- The review (two agents, one after the other) found no missing item. The fixes: the
  ADR says "the state at the start of a fresh sequence", because **Start state** is
  the state at a reset. The graph tests of `cache_with_state` check the autodiff
  context of each field. The constant test takes `without_autodiff()` of an autodiff
  draw, as the recipe says. The tensor names of the family test have shape suffixes.
  The tolerance of the constant test has a name.
- The review also gave two duplicates, and both stay. The recipe is in the doc of each
  `cache_with_state`, because the brief asks for it in each doc. Also, a link from one
  family to the other breaks when only one family compiles. The two `cache/tests.rs`
  files are near copies, because the test of each `cache_with_state` goes in the
  `tests.rs` of its file.
