# 07: einsum! in the rest of Mamba-3 (plant tail, rotation, positive read)

Repo: burn-mamba

Status: ready-for-agent

Blocked by: 04-mamba2-tensor-paths-and-notation.md

Spec: `../spec.md`

**What to build:** the MIMO merge and the `z` scale of the plant tail, the
tropical `c·e` term of the positive read, the angle increment of the rotation
and the broadcast scales of these modules. Each reads as one `einsum!` call.
The tropical `c·e` term gets its first direct numeric test. Outputs, caches
and gradients do not change.

## Context

Ticket 04 added the notation rules and the coding standard. Tickets 05 and 06
convert the SSD paths. This ticket touches other files: `plant_frame.rs`,
`mamba3.rs`, `rotation/mod.rs` and their tests. The pin does not move.

## Sites

From `inventory/M3.md` (nothing was compiled, so check each equation):

- [ ] M3-01 `plant_tail` MIMO merge and M3-02 `z_btmhp` (one group).
- [ ] M3-03 `positive_read`, the tropical `D` term `c·e` (partial).
- [ ] M3-04 `angle_increment` (ellipsis: write the output type).
- [ ] M3-07 the 4×4 matrix checks in `rotation/tests.rs`: the code under test
  does not use `einsum!`, so these can convert.
- [ ] The broadcast scales with no sum (M3, "Not candidates", the first
  bullet): the `Δ` scales of `rotation/mod.rs`, the `D` skip of
  `plant_frame.rs`, the Kalman gain and the tap tail decay of `mamba3.rs`.

Keep as they are (spec, "Excluded sites"): the oracles M3-05, M3-06, M3-08,
M3-09, the quaternion and rotation sign patterns, and the norms with a kept axis.
M3-10 is ticket 09.

## Tests

Seams (`docs/agents/testing.md`): "Mechanism against its direct form"
(`src/mamba3/plant_frame/tests.rs`, `src/mamba3/rotation/tests.rs`) and
"Forward/step parity" (the Mamba-3 block tests).

- [ ] M3-03 has no direct numeric test. Before the change, add one beside the
  tests of `positive_read` (find them with `rg -n positive_read src/mamba3`):
  hand-set `c` and `e` against the per-element product of the definition, at
  `dtype_tol(1e-5)`. It passes on the current code, then on the new code.
- [ ] All existing tests pass at their existing tolerances (see ticket 04,
  "Tests", for a failure by tolerance).
- [ ] `cargo test --lib -- --test-threads=1`, `./scripts/check.sh` and
  `cargo test --examples -j 1 -- --test-threads=1` pass.

## References

- Math reference: the header of `src/mamba3/mamba3.rs`. Terms: `GLOSSARY.md`
  (plant, tropical, positive). Subscripts: `docs/notation.md`.
- `einsum!`: `../burn/crates/burn-tensor/src/einsum_macros.rs`.
- Burn autodiff rules: `../burn-stack/docs/burn/autodiff-semantics.md` §1 and
  §11.

## Comments
