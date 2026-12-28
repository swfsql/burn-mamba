# 07: einsum! in the rest of Mamba-3 (plant tail, rotation, positive read)

Repo: burn-mamba

Status: resolved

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

- [x] M3-01 `plant_tail` MIMO merge and M3-02 `z_btmhp` (one group).
- [x] M3-03 `positive_read`, the tropical `D` term `c·e` (partial).
- [x] M3-04 `angle_increment` (ellipsis: write the output type).
- [x] M3-07 the 4×4 matrix checks in `rotation/tests.rs`: the code under test
  does not use `einsum!`, so these can convert.
- [x] The broadcast scales with no sum (M3, "Not candidates", the first
  bullet): the `Δ` scales of `rotation/mod.rs`, the `D` skip of
  `plant_frame.rs`, the Kalman gain and the tap tail decay of `mamba3.rs`.

Keep as they are (spec, "Excluded sites"): the oracles M3-05, M3-06, M3-08,
M3-09, the quaternion and rotation sign patterns, and the norms with a kept axis.
M3-10 is ticket 09.

## Tests

Seams (`docs/agents/testing.md`): "Mechanism against its direct form"
(`src/mamba3/plant_frame/tests.rs`, `src/mamba3/rotation/tests.rs`) and
"Forward/step parity" (the Mamba-3 block tests).

- [x] M3-03 has no direct numeric test. Before the change, add one beside the
  tests of `positive_read` (find them with `rg -n positive_read src/mamba3`):
  hand-set `c` and `e` against the per-element product of the definition, at
  `dtype_tol(1e-5)`. It passes on the current code, then on the new code.
- [x] All existing tests pass at their existing tolerances (see ticket 04,
  "Tests", for a failure by tolerance).
- [x] `cargo test --lib -- --test-threads=1`, `./scripts/check.sh` and
  `cargo test --examples -j 1 -- --test-threads=1` pass.

## References

- Math reference: the header of `src/mamba3/mamba3.rs`. Terms: `GLOSSARY.md`
  (plant, tropical, positive). Subscripts: `docs/notation.md`.
- `einsum!`: `../burn/crates/burn-tensor/src/einsum_macros.rs`.
- Burn autodiff rules: `../burn-stack/docs/burn/autodiff-semantics.md` §1 and
  §11.

## Comments

- Commits:
  - `e17cf6e`: the new test `tropical_readout_adds_c_times_e_to_each_rank`.
    It passed on the old code before the change.
  - `4835f58`: the Kalman gain, the tropical `c·e` term and the tap tail
    decay (`mamba3.rs`).
  - `585fad2`: the `D` skip, `z_btmhp` and the MIMO merge (`plant_frame.rs`).
  - `f65b8b6`: the four `Δ` scales of `rotation/mod.rs` and M3-07.
  - `07a84a8`: the review fixes.
- No tolerance changed. No public signature changed, so the version stays.
- At `07a84a8`, these pass: `./scripts/check.sh` with its prose step (it
  runs the lib tests, 412 passed and 3 ignored, and the example tests), and
  the Mamba-3 lib tests with `--features dev-f16` (252 passed, 5 ignored).
  At `f65b8b6`, `cargo test --examples -j 1 -- --test-threads=1` also passed
  alone.
- Choices that differ from the inventory:
  - The `ω·ln Λ` scale inside the Kalman gain is also an `einsum!`
    (`"bth,h->bth"`). The inventory does not list it.
  - The two generator increments use `j` for the quaternion block and `k`
    for the generator component, as the inventory proposes. The M3-07
    checks use `n` for the sample axis. In `docs/notation.md`, `k` and `n`
    have other meanings. So a comment at each call names these subscripts.
  - The M3-04 call has no type annotation, because the call is the return
    value and `-> Tensor<DP1>` gives the type.
- The MIMO merge now lowers to a batched matmul (spec, "Out of Scope").
