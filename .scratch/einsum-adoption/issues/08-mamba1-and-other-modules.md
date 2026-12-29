# 08: einsum! in Mamba-1, softmax attention and the other modules

Repo: burn-mamba

Status: resolved

Blocked by: 04-mamba2-tensor-paths-and-notation.md

Spec: `../spec.md`

**What to build:** the Mamba-1 selective scan and step (discretisation,
readout, `D·u`, the step conv), the softmax-attention head split and merge and
the rotary angles read as one `einsum!` call each. No public signature
changes. Outputs, caches and gradients do not change.

## Context

Ticket 04 added the notation rules and the coding standard. Softmax attention
has its own letter meanings for `l`, `i`, `d` (`docs/notation.md`, after the
table). The pin does not move.

## Sites

From `inventory/M4.md` (nothing was compiled, so check each equation):

- [x] Scan: M4-01 (ZOH `Ā`, Euler `B̄u`), M4-02 (per-step readout), M4-03
  (`D·u`, partial). `pub fn selective_scan` keeps its signature: only its body
  changes (spec, "No public signature changes").
- [x] Step: M4-05 (step conv, partial), M4-06 (discretisation), M4-07 (readout
  and `D·u`).
- [x] Reorders: M4-08 (`Mamba1::forward`), M4-09 (softmax-attention head split
  and merge in `core.rs`. The two test copies in `softmax_attention/tests.rs`
  are oracles of `core.rs` and stay).
- [x] M4-04 `rotary_rows` (partial: the outer product only).

Out of this ticket: softmax attention `QKᵀ` and `PV` (Burn's
`module::attention`), M4-10..13 (ticket 09).

## Tests

Seams (`docs/agents/testing.md`): "Forward/step parity"
(`src/mamba1/mamba1/tests.rs`, `src/family/tests/hybrid.rs`) and "Mechanism
against its direct form" (`src/softmax_attention/tests.rs`).

- [x] Mamba-1 has no independent numeric oracle: its tests compare the step
  with the forward. So change the scan (M4-01..03) and the step (M4-05..07) in
  separate commits, and run the Mamba-1 tests after each.
- [x] All existing tests pass at their existing tolerances (see ticket 04,
  "Tests", for a failure by tolerance).
- [x] `cargo test --lib -- --test-threads=1`, `./scripts/check.sh` and
  `cargo test --examples -j 1 -- --test-threads=1` pass.

## References

- `src/mamba1/mamba1.rs` header (math), `src/softmax_attention/core.rs` header.
  Shape letters: `docs/notation.md`.
- `einsum!`: `../burn/crates/burn-tensor/src/einsum_macros.rs`.
- Burn autodiff rules: `../burn-stack/docs/burn/autodiff-semantics.md` §1 and
  §11.

## Comments

- Commits:
  - `86aea72`: the scan (M4-01..03). The step did not change, and the
    Mamba-1 and hybrid tests passed.
  - `8a396f5`: the step (M4-05..07). The scan did not change, and the
    Mamba-1 and hybrid tests passed.
  - `debed39`: the two conv transposes of `Mamba1::forward` (M4-08).
  - `d3ef579`: the head split and merge (M4-09) and the rotary angles
    (M4-04).
  - `e30473e`: the review fixes.
- No tolerance changed. No public signature changed, so the version stays.
  `selective_scan`, `selective_scan_step`, `ssm` and `ssm_step` keep their
  types and argument layouts. Only the parameter names have new shape
  suffixes.
- At `e30473e`, `./scripts/check.sh` passes with its prose step. It runs the
  lib tests (412 passed, 3 ignored) and the example tests. At `d3ef579`,
  `cargo test --lib -- --test-threads=1` and
  `cargo test --examples -j 1 -- --test-threads=1` also passed alone.
- Choices that differ from the inventory:
  - The two time-major swaps of `Mamba1::ssm` (`Δ` and `C`) are now
    `einsum!` reorders. The inventory lists them only under the full form of
    M4-01. The layouts of `selective_scan` stay.
  - The three-operand calls keep the order `(Δ·B)·u`, as the inventory
    proposes. The order `Δ, u, B` gives a smaller first intermediate, but it
    changes the rounding. The first intermediate has the size of the old one.
- The step conv now lowers to a matmul with batch `i` (spec, "Out of
  Scope"). So its sum order can differ from the old `sum_dim`.
