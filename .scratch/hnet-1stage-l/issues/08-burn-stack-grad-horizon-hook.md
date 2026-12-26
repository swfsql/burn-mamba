# 08: A block can refuse a gradient horizon

Repo: burn-stack

Status: resolved

Blocked by: `07-reconcile-burn-stack-branches.md`

Spec: `../spec.md`

**What to build:** A block tells its layer stack that it does not support a
gradient horizon. A stack over such a block panics when a gradient horizon is
set, at build and also after the build. The two cut contracts return early for
such a block. Each existing block keeps its behavior.

### The hook

- [ ] Add `fn takes_grad_horizon(&self) -> bool` to `Block`, with a default body
  that returns `true`. Its doc says what `false` means and which calls panic.
- [ ] `BidiBlock` gives the answer of its inner block: `true` only when the
  straight block and the reversed block (if it has one) both return `true`.
  Without this, the wrapper hides a refusal.
- [ ] `LayersBuilder::init` panics when `grad_horizon` is `Some` and a block of
  the stack returns `false`. This holds on each device.
- [ ] `Layers::grad_tracked` panics in the same case, because a caller can set the
  public field `grad_horizon` after the build. The assert comes before the early
  return for a device without autodiff, so both panics have the same condition.
- [ ] Both panics use one shared message, which names `takes_grad_horizon`.
- [ ] The docs of `Layers::grad_horizon` and the contract section of `README.md`
  name the hook.

### The contracts

- [ ] `cut_keeps_the_outputs_and_the_caches` and
  `cut_keeps_the_outputs_and_the_caches_in_the_step` return early when the block
  of the config returns `false`. The return comes before the call of `cut_stacks`.
  `cut_stacks` itself does not panic, because it sets `grad_horizon` in a struct
  literal. The panic would come later, inside `forward` or `step`.
- [ ] The doc of each cut contract states the early return. The other docs that
  describe an early return are the model for the text.

### Tests

- [ ] In `src/reference/tests/`, a new wrapper over `RefBlock` returns `false`. It
  implements `Block` and also `CausalBlock`, so that a test can call `step`.
  `ForwardOnlyBlock` has no step, so it does not fit. These cases pass:
  - The build with a gradient horizon panics, and the message has
    `takes_grad_horizon`.
  - The build with no horizon passes. Then the test sets
    `layers.grad_horizon = Some(...)`, and `forward` and `step` each panic with
    the same text. `forward` panics on an autodiff device and on a plain device.
  - The build with no horizon passes, and `forward` gives the outputs of the same
    stack over the inner `RefBlock`, within `dtype_tol(1e-6)`.
- [ ] The same build panic and post-build panic occur with this block inside a
  `BidiBlock`, with `shared_block` `false` and `true`. A `BidiBlock` has no step,
  so its test runs only `forward`.
- [ ] A stack over a block that returns `true` builds with a horizon. The existing
  tests of `src/reference/tests/grad_horizon.rs` cover this case and stay
  unchanged.
- [ ] In `src/block_contract/tests.rs`, both cut contracts return early on a
  `BrokenBlock` that returns `false`. The block also has `Breach::InnerBackend`,
  which breaks both cut contracts. So the test fails if the early return is
  absent. The tolerance is the `TOL` of that file (`1e-6`, through `dtype_tol`).
- [ ] `cargo test --lib -- --test-threads=1` passes, and then
  `./scripts/check.sh` passes.
- [ ] Do a mutation run for each new test that did not fail first. Record each
  result under `## Comments`, as `docs/agents/testing.md` states.

### Version

- [ ] The hook has a default body, so it breaks no implementer. If 0.53.0 of
  ticket 07 has no other breaking change, keep 0.53.0. Bump the minor version only
  if this ticket makes a breaking API change.
- [ ] After the review, push the commit. Write its hash under `## Comments`,
  because ticket 10 pins it.

## Context

The order of the tickets of this effort is below. They all stay in
`.scratch/hnet-1stage-l/issues/` of burn-mamba, and each one changes one repo.

| Ticket | Repo | Blocked by |
|---|---|---|
| `07-reconcile-burn-stack-branches.md` | burn-stack | none |
| `08-burn-stack-grad-horizon-hook.md` (this ticket) | burn-stack | 07 |
| `09-mamba3-rope-trick-rename.md` | burn-mamba | none |
| `10-burn-mamba-pin-gates-and-padding-prep.md` | burn-mamba | 08, 09 |
| `11-softmax-attention-family-and-contracts.md` | burn-mamba | 10 |
| `12-softmax-attention-fast-path.md` | burn-mamba | 11 |
| `13-example-migrate-to-current-api.md` | burn-mamba-example | 12 |
| `14-example-enums-byte-tokenizer-and-sampler.md` | burn-mamba-example | 13 |
| `15-example-hnet-1stage-l-checkpoint.md` | burn-mamba-example | 14 |

- **What ticket 07 delivers.** `main` and `hybrid` point at one commit, at version
  0.53.0, and each caller uses `fresh_cache`.
- **Why the hook exists.** Ticket 11 adds a softmax attention family that refuses a
  gradient horizon for now. Without the hook, a stack could give wrong gradients
  with no error.
- **Why a method and not a const.** A wrapper such as `BidiBlock` must ask its
  inner block.
- **No name of a family.** The code of burn-stack is block-agnostic (ADR-0002 of
  burn-stack). So the hook, its message and its tests name no family.

## Burn autodiff rules

These rules come from `docs/burn/autodiff-semantics.md` of burn-stack.

- **§4, "Device API".** `Device` equality ignores autodiff. `grad_tracked` asks
  `stack_device().is_autodiff()`, and it returns early on a plain device. So put
  the new assert before that return.
- **§9.3, "Plain `Tensor` fields".** The test block must hold its switch in a
  `#[module(skip)]` field, as `BrokenBlock` does. `valid()` and `train()` do not
  touch such a field, so the answer of the hook does not change on the inner backend.

## Burn config rules

These rules come from `docs/burn/config-semantics.md` of burn-stack. They apply
to the new switch of the test config.

- **§3, "Struct field classification".** Give the switch
  `#[config(default = true)]`. Then `new(...)` keeps its arguments, and the switch
  gets a `with_` builder. `takes_packed_rows` of `BrokenBlockConfig` is the model.
- **§6, "Traps", trap 3.** Derive only `Config` and `Debug`.

## References

- `src/modules/mod.rs`: the trait `Block`. `CausalBlock::reset_align` is the prior
  art for an answer that makes a contract return early.
- `src/modules/bidi.rs`: `impl Block for BidiBlock`. Its `untied_params` already
  asks both inner blocks.
- `src/modules/layers.rs`: `LayersBuilder::init`, `Layers::grad_tracked` and the
  field docs of `Layers::grad_horizon`.
- `src/block_contract.rs`: the two cut contracts, `cut_stacks`, and the module
  header, which gives the rule for an early return.
- `src/block_contract/tests.rs`: `BrokenBlock`, `BrokenBlockConfig`, and
  `packed_segments_equal_each_segment_alone_skips_a_block_without_packed_rows`,
  the test to copy.
- `src/reference/tests/forward_only.rs`: `ForwardOnlyBlock`, the prior art for the
  `Block` part of the wrapper. `BrokenBlock` is the prior art for its `CausalBlock`
  part. `assert_panics_with` in `src/reference/tests/grad_horizon.rs`
  reads the text of a panic.
- Seams in `docs/agents/testing.md` of burn-stack: "Containers with `RefBlock`"
  and "Block contracts".

## Comments

- Pushed burn-stack commit `102dc15e71880b98a453cd8b01d09b3e98bcc1f1` to `main`
  and `hybrid`, keeping version `0.53.0`.
- `cargo test --lib -- --test-threads=1` (309 passed, 0 failed, 4 ignored) and
  `./scripts/check.sh` (353 passed, 0 failed, 4 ignored) passed.
- Mutation results (each reverted cleanly):
  - Required mutation for `a_stack_with_no_horizon_runs_a_block_that_takes_none`
    (which passed before production code changed): ignoring `grad_horizon.is_none()`
    in the check broke `a_stack_with_no_horizon_runs_a_block_that_takes_none`,
    `a_call_with_a_late_horizon_refuses_a_block_that_takes_none`, and
    `a_bidi_block_keeps_the_refusal_of_its_inner_blocks`.
  - Extra mutations:
    - Checking only layer 0 broke
      `one_refusing_layer_refuses_the_horizon_of_the_stack`.
    - Moving the `grad_tracked` assert after the non-autodiff return broke both
      plain-device late-horizon tests.
    - Removing the `LayersBuilder::init` assert broke the build panic tests.
    - Checking only the straight block in `BidiBlock` broke
      `a_bidi_block_takes_a_horizon_only_when_both_inner_blocks_do`.
  - Both new cut-contract skip tests failed first (on `Breach::InnerBackend`
    before the assert, then on the assert before the early return).
- Note on pre-existing flake:
  `modules::hnet::tests::predictor_and_mixed_forward_and_step_have_the_same_gradients`
  failed once during an earlier run. Fifty-six isolated runs showed 3 failures
  on unmodified `bd5f5ce` and 0 failures with this commit.
