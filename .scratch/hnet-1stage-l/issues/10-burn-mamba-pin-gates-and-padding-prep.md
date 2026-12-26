# 10: The pin, the feature gates and the padding tests before softmax attention

Repo: burn-mamba

Status: resolved

Blocked by: `08-burn-stack-grad-horizon-hook.md`, `09-mamba3-rope-trick-rename.md`,
`16-mamba3-empty-row-rotation.md`

Spec: `../spec.md`

**What to build:** burn-mamba is ready for a family that is not Mamba. It pins the
burn-stack commit of ticket 08. It compiles with no Mamba family. Its padding tests
also compare the gradients of the input and of the incoming cache, for Mamba-1,
Mamba-2 and Mamba-3. This ticket adds no softmax attention code, and it changes no
value of a Mamba block.

### Pin and version

- [ ] Do the pin steps of `docs/agents/issue-tracker.md`, "The burn-stack pin":
  1. Push the burn-stack commit of ticket 08, or take its hash from that ticket.
  2. Set both `rev` values in `Cargo.toml` to it.
  3. Leave the `[patch]` commented out.
  4. Run `cargo check`, and commit the new `Cargo.lock`.
- [ ] Bump the version from `0.96.0` to `0.97.0`, because the pin moves to a new
  minor version of burn-stack.

### Feature gates

- [ ] Add `softmax-attention = []` to `Cargo.toml`, but not to `default`. Without this
  line, a `cfg` on the feature gives an `unexpected_cfgs` warning, and
  `./scripts/check.sh` fails on a warning. A comment says that the family of ticket 11
  fills the feature.
- [ ] In `src/lib.rs`, gate these items on `any(mamba1, mamba2, mamba3)`:
  - `pub mod family`,
  - the `MambaScanOptions` export of the prelude,
  - `mod row_end`.
- [ ] In `src/lib.rs`, gate `mod spec_check` on
  `any(mamba1, mamba2, mamba3, softmax-attention)`. Today its gate has only the three
  Mamba features, and the new family calls `check_shape`.
- [ ] A build with no Mamba family compiles with no error. The two commands are:
  - `cargo check --no-default-features --features "softmax-attention,backend-flex"`
  - `cargo check --tests --no-default-features --features "softmax-attention,backend-flex"`
- [ ] The only warnings of those two commands name unused items of `src/padding.rs`,
  `src/padding/tests.rs` and `src/spec_check.rs`. Ticket 11 uses these items. Do not hide
  the warnings with an `allow`, and do not add this build to `scripts/check.sh` yet.

### Wording on forwarded features

- [ ] `AGENTS.md`, `CODING_STANDARDS.md` and
  `docs/adr/0002-mamba-specific-code-stays-here.md` say that every feature forwards to
  burn-stack. Change them to: each feature that burn-stack also has forwards to it.
  `mamba1` already has no counterpart there.

### Padding tests

- [ ] `check_each_row_alone` in `src/padding/tests.rs` also compares the gradient of the
  input and the gradient of each tensor of the incoming cache. It does this for each
  setting that `padded_mamba1_is_each_row_alone`, `padded_mamba2_is_each_row_alone` and
  `padded_mamba3_is_each_row_alone` run today.
- [ ] The incoming cache is a set of new leaves. Take the cache of the prefix call, and
  give each tensor `detach()` and then `require_grad()`. The padded call and the calls of
  the single rows read the same leaves, and each single row narrows them on axis 0. A
  tensor with no autodiff stays as it is, because ticket 11 has such tensors in its cache.
- [ ] Walk the cache through `CacheTensors`, not through a list of fields. So the optional
  fields of Mamba-3 are included, and ticket 11 can use the same function.
- [ ] Compare the gradient of a Mamba-3 angle directly. The two runs read the same angle,
  so the two sides of a wrap at `±π` do not matter.
- [ ] The tolerances stay: `dtype_tol(1e-4)` (`VAL_TOL`) for values and `dtype_tol(1e-3)`
  (`GRAD_TOL`) for gradients, each times the scale of `assert_close`.
- [ ] A tensor with no gradient in one of the two runs must have none in the other, as
  `assert_grads_close` requires for the parameters.
- [ ] The helper takes a block with a cache of any type, so that ticket 11 adds its cases
  with no change to the helper.
- [ ] Update the header of `src/padding/tests.rs` with the two new gradients.
- [ ] `cargo test --lib padding -- --test-threads=1` passes.
- [ ] If a Mamba family fails a new comparison, stop and ask the user. Such a failure is a
  bug that exists today, and its fix is a separate ticket. Do not raise a tolerance.
- [ ] No production code changes for these tests, so they can pass at their first run. Do a
  mutation run: for each family, break the padding once, for example one `fill_padded` call,
  and see the new comparison fail. Record each result under `## Comments`.

### Close

- [ ] The complete check passes: `./scripts/check.sh`.

## Context

The order of the tickets of this effort is below. They all stay in
`.scratch/hnet-1stage-l/issues/` of burn-mamba, and each one changes one repo.

| Ticket | Repo | Blocked by |
|---|---|---|
| `07-reconcile-burn-stack-branches.md` | burn-stack | none |
| `08-burn-stack-grad-horizon-hook.md` | burn-stack | 07 |
| `09-mamba3-rope-trick-rename.md` | burn-mamba | none |
| `16-mamba3-empty-row-rotation.md` | burn-mamba | none |
| `10-burn-mamba-pin-gates-and-padding-prep.md` (this ticket) | burn-mamba | 08, 09, 16 |
| `11-softmax-attention-family-and-contracts.md` | burn-mamba | 10 |
| `12-softmax-attention-fast-path.md` | burn-mamba | 11 |
| `13-example-migrate-to-current-api.md` | burn-mamba-example | 12 |
| `14-example-enums-byte-tokenizer-and-sampler.md` | burn-mamba-example | 13 |
| `15-example-hnet-1stage-l-checkpoint.md` | burn-mamba-example | 14 |

What the blockers deliver:

- **Ticket 08.** burn-stack 0.53.0, on one branch, with `Block::takes_grad_horizon`. Its
  default is `true`, so the Mamba blocks need no change.
- **Ticket 09.** burn-mamba 0.96.0, with `rope_trick` in the names of the RoPE-trick code.
- **Ticket 16.** A Mamba-3 row with no real token returns its rotation untouched, in value and
  in gradient. Without it, the new comparison of the incoming cache fails for `Quaternion4D`
  and `Rotor4D`.

Facts and reasons:

- **The pin move.** In a trial, burn-mamba compiled with all targets against the merged
  branches of burn-stack, with no error and no warning. That trial did not have ticket 08,
  and it did not run the tests.
- **Why the gates.** With no Mamba family, `MambaScanOptions` is an enum with no variant, and
  its `#[derive(Config)]` does not compile. In a trial, the gate on `family` and on its export
  removed each error. The warnings that stayed named items of `src/row_end.rs`,
  `src/padding.rs` and `src/padding/tests.rs`.
- **Why a separate ticket.** A bug of a Mamba family in the new padding gradients must show
  before the attention work starts. The review of ticket 11 also stays on one subject.

## Names that stay

| Name | What it is |
|---|---|
| `src/padding.rs`, with no gate | A helper of each family. Ticket 11 also calls `fill_padded`. |
| `src/packing.rs`, with no gate | It compiles with no Mamba family, and `pub mod packing` is a public path. |
| `check_in_proj` in `src/spec_check.rs` | A check for Mamba-2 and Mamba-3 only. It keeps its own gate. |
| `padded_mamba3_network_closes_each_row_at_its_own_end` | A test of a network, not of one block. It does not change. |

## Burn autodiff rules

These rules come from `../burn-stack/docs/burn/autodiff-semantics.md`.

- **§5.1, and §11 trap 10.** `require_grad()` panics on a non-leaf. A tensor of a returned
  cache is a non-leaf, so call `detach()` first.
- **§5.2, and §11 trap 11.** Burn permits one backward for each graph. The padded loss and
  the loss of the single rows are two graphs that share only leaves. So one backward for each
  is correct. A shared prefix forward would break this, and the new cache leaves cut it.
- **§5.2.** `grad(&grads)` gives `None` when a leaf gets no gradient. Compare the presence too.
- **§9.3, "Plain `Tensor` fields".** `Module::visit` skips the tensors of a cache. So use
  `CacheTensors`, not a `ModuleVisitor`.

## References

- `src/lib.rs`: the modules and the prelude to gate.
- `src/padding/tests.rs`: `check_each_row_alone`, `param_grads`, `assert_grads_close` and the
  three family tests.
- `src/family/cache_traversal.rs`: the `CacheTensors` impl of each Mamba cache.
  `../burn-stack/src/modules/cache.rs`: the trait `TensorZip`. `cache_row` in
  `../burn-stack/src/block_contract.rs` shows how to take one row of a cache.
- `docs/agents/issue-tracker.md`, "The burn-stack pin".
- `docs/adr/0002-mamba-specific-code-stays-here.md` and
  `docs/adr/0013-burn-mamba-also-hosts-softmax-attention.md`.
- Seam in `docs/agents/testing.md`: no row names `src/padding/tests.rs`. Add it to the row
  "Mechanism against its direct form", because the direct form of a padded batch is each row
  alone.

## Comments

- Committed on `hybrid` at `8dbe0d20aadc830254a9e32d70ea7578c56f71b0`, at
  version `0.97.0`, pinning burn-stack to
  `102dc15e71880b98a453cd8b01d09b3e98bcc1f1`.
- Both no-Mamba checks (`softmax-attention,backend-flex` with and without
  `--tests`) compiled with zero errors and only the expected unused warnings in
  `src/padding.rs`, `src/spec_check.rs` and `src/padding/tests.rs`.
- `cargo test --lib padding -- --test-threads=1` and `./scripts/check.sh`
  passed with zero warnings.
- Mutation results (value-preserving gradient-only breaks, each reverted cleanly):
  - Mamba-1 input gradient: leaking `t - t.detach()` in the padded conv window
    of `mamba1.rs` failed `the input's gradient` (diff 2.36, scale 3.41, in 5
    of 5 repeats). A leak on `fill_padded(delta)` stayed within the input
    gradient tolerance, and the existing parameter gradient check caught it
    (`parameter 0` diff 0.0128 / scale 12.6, `parameter 1` diff 0.0073 / scale
    1.91).
  - Mamba-2 input gradient: leaking `dt_bsh - dt_bsh.detach()` at padded
    positions of `fill_padded(dt_bsh)` in `mamba2.rs` failed
    `the input's gradient` (diff 0.0190, scale 4.73).
  - Mamba-3 input gradient: leaking `da - da.detach()` at padded positions of
    `zero(self.da)` in `helpers.rs` failed `the input's gradient` (diff 0.0368,
    scale 6.32).
  - Incoming-cache gradient (detaching `incoming` in `RowEnd::start_field` on
    padded calls): failed `incoming cache tensor 0` in Mamba-1 (diff 2.70,
    scale 3.70), `incoming cache tensor 0` in Mamba-2 (diff 4.11, scale 5.11)
    and `incoming cache tensor 1` in Mamba-3 (diff 3.10, scale 4.10).
