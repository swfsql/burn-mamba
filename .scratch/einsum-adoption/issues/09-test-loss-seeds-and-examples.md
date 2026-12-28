# 09: einsum! for the burn-mamba test loss seeds and the examples

Repo: burn-mamba

Status: ready-for-agent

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

- [ ] Test loss seeds: M1-29 (`inventory/M1.md`), M2-27 (`M2.md`), M3-10
  (`M3.md`), M4-10 (partial) and M4-11 (`M4.md`). The subscripts follow the
  rank of the operands. Do this after tickets 05-08 if they have landed, so the
  edits do not conflict. If a seed file changed meanwhile, rebase on it.
- [ ] Examples, M4-13 (`M4.md`): `common/context.rs` (the masked NLL),
  `tiny-stories/contrast.rs` (`entropy`, and the `delta_km` matmul),
  `mnist-ae/model.rs` (the two reorders), `hnet-stories/training.rs` (one loss
  seed). The `contrast/tests.rs` twin of `entropy` is its oracle and stays.

Out of this ticket: M4-12 (`packing/tests.rs`: it needs a 0/1 selector and a
reshape, so `einsum!` does not make it clearer).

## Tests

- [ ] All lib tests and example tests pass at their existing tolerances (see
  ticket 04, "Tests", for a failure by tolerance).
- [ ] `cargo test --lib -- --test-threads=1`,
  `cargo test --examples -j 1 -- --test-threads=1` and `./scripts/check.sh`
  pass.
- [ ] `cargo run --example reset-majority -- --training --inference` runs.

## References

- `einsum!`: `../burn/crates/burn-tensor/src/einsum_macros.rs`. A scalar
  result has shape `[1]`, as `.sum()` has.
- `examples/README.md` for the examples.
- Burn autodiff rules: `../burn-stack/docs/burn/autodiff-semantics.md` §5.2.

## Comments
