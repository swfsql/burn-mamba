# 09: einsum! for the burn-mamba test loss seeds and the examples

Repo: burn-mamba

Status: resolved

Blocked by: 04-mamba2-tensor-paths-and-notation.md

Spec: `../spec.md`

**What to build:** the gradient-seed losses of the burn-mamba tests, such as
`(y * head).sum()`, and the candidate sites of the examples read as one
`einsum!` call each. Each test checks what it checked before, and each example
computes what it computed before.

## Context

Ticket 04 added the coding standard. burn-stack ticket 02 did the same for the
burn-stack test seeds: follow its choices. Another session works in
`examples/hnet-stories/`: change only the one line of this ticket there, and
re-read the file before the edit. The pin does not move.

## Sites

- [x] Test loss seeds: M1-29 (`inventory/M1.md`), M2-27 (`M2.md`), M3-10
  (`M3.md`), M4-10 (partial) and M4-11 (`M4.md`). The subscripts follow the
  rank of the operands. Do this after tickets 05-08 if they have landed, so the
  edits do not conflict. If a seed file changed meanwhile, rebase on it.
- [x] Examples, M4-13 (`M4.md`): `common/context.rs` (the masked NLL),
  `tiny-stories/contrast.rs` (`entropy`, and the `delta_km` matmul),
  `mnist-ae/model.rs` (the two reorders), `hnet-stories/training.rs` (one loss
  seed). The `contrast/tests.rs` twin of `entropy` is its oracle and stays.

Out of this ticket: M4-12 (`packing/tests.rs`: it needs a 0/1 selector and a
reshape, so `einsum!` does not make it clearer).

## Tests

- [x] All lib tests and example tests pass at their existing tolerances (see
  ticket 04, "Tests", for a failure by tolerance).
- [x] `cargo test --lib -- --test-threads=1`,
  `cargo test --examples -j 1 -- --test-threads=1` and `./scripts/check.sh`
  pass.
- [x] `cargo run --example reset-majority -- --training --inference` runs.

## References

- `einsum!`: `../burn/crates/burn-tensor/src/einsum_macros.rs`. A scalar
  result has shape `[1]`, as `.sum()` has.
- `examples/README.md` for the examples.
- Burn autodiff rules: `../burn-stack/docs/burn/autodiff-semantics.md` §5.2.

## Comments

- Commits:
  - `078f28b`: the Mamba-2 seeds (M1-29).
  - `af79a61`: the Mamba-3 SSD seeds (M2-27).
  - `821df53`: the other Mamba-3 seeds (M3-10).
  - `965ca4a`: the Mamba-1, attention, packing, padding and family seeds
    (M4-10, M4-11).
  - `6dbb6bb`: the examples (M4-13).
  - `08cba4e`: the `einsum` import of the block tests is behind the
    features of its test. The per-family test build warned on it.
  - `701f03e`: the review fixes.
- No tolerance changed. No public signature changed, so the version stays.
- At `701f03e`, `./scripts/check.sh` passes with its prose step. It runs
  the lib tests (412 passed, 3 ignored) and the example tests. At `6dbb6bb`,
  `cargo test --lib -- --test-threads=1`,
  `cargo test --examples -j 1 -- --test-threads=1` and
  `cargo run --example reset-majority -- --training --inference` also
  passed alone.
- Choices:
  - The seed operands get shape suffixes when the rename stays inside the
    test, as in burn-stack ticket 02. The block test seed takes the mask as
    a 2-D operand (`"bsd,bs->"`). Lone reductions (`final_carry.sum()`,
    `ratio_loss(..).sum()`) stay.
  - The quaternion axis `4` of a suffix takes the subscript `q`. A comment
    at each call names `q` and the block letter (`j` or `k`, from the
    suffix).
  - A flattened cache field (`[batch, everything else]`) takes the
    subscript `i`. A comment names it.
  - The contrast prefix product is `"km,mt->kt"`: the source position
    keeps the letter `m` of `delta_km`.
  - In `hnet-stories/training.rs`, the one line calls
    `burn::tensor::einsum!` by its path, with no new import line. The
    operands `sq_err` and `real` keep their names.
- One site that the inventory does not list is now `einsum!`: the seed of
  `a_tiny_generator_keeps_the_gradient_finite` (`rotation/tests.rs`,
  `"nq,q->"`).
