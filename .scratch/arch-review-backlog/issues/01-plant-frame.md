# 01: One plant frame around the three scans

Status: resolved

Blocked by: None

From the architecture review of 2026-11-03. Line numbers are those of commit
`42ca3d0e`. The review compiled nothing here.

**Files:** `src/mamba3/double_ssd/double_ssd/mod.rs:77-267,497-585,658-778,823-893`,
`src/mamba3/single_ssd/single_ssd/mod.rs:116-345,561-636`.

**Problem:** One plant option costs three edits: the double-SSD forward, the
single-SSD forward and `step`. A reader must diff 300 lines to find what a pathway
changes. Normalised, 114 of 126 pre-scan lines and 44 of 53 tail lines of double-SSD
occur in single-SSD. `step_project` and `step_finish` are a third copy, one rank
lower. The copies drift: `D:241-248` asserts the shapes of B and C, and single-SSD
does not.

**Direction:** One routine from `project_in` to the rotated B, C and masses. One
routine from the readout to `out_proj`. `step` enters at `tokens = 1`, as the
comments at `D:742-744` and `D:945-948` already describe. Each pathway keeps only
its middle.

**Decided with the user:**

- This work amends ADR-0007. Independence covers the scans. The pre-scan work and
  the tail are one module with their own tests.
- The user runs `./bench.sh` before and after. Decode kernels are shape-sensitive
  (`helpers.rs:771-774`). If decode slows down, `step` keeps its own frame, and only
  the two forwards share one.

**Do this before `02-in-projection-layout.md`,** so that only one split remains to
convert.

**Trade-off:** A wrong split or gate then fails both sides alike, so parity cannot
see it. The frame needs its own tests.

## Comments

### Agent brief

**Category:** enhancement

**Summary:** Move the work around each Mamba-3 scan into one `pub(crate)` module, the
plant frame. Both forward pathways and `step` call it. This brief replaces the
**Direction** above.

**Current behaviour:** `forward_double_ssd_packed` and `forward_single_ssd_packed`
hold the same work before and after their scans. `step_project` and `step_finish`
hold that work again, one rank lower. The copies drift:

- The double-SSD forward asserts the shapes of `B` and `C`. The single-SSD forward
  asserts neither, and `step_project` asserts only `B`.
- The single-SSD forward has no direct sanity check of `ν`.

**Desired behaviour:** The outputs, final caches and gradients of every pathway and
SSD path stay the same. Each pathway keeps only its middle.

**Key interfaces:** `src/mamba3/plant_frame.rs` holds two routines on `Mamba3`.

- **The entry** starts at the dimensions and assertions at the top of a forward. It
  holds the padding, the segments, the fresh cache, the origin, the in-projection,
  the split, the trapezoid coefficients, QK-Norm, the rotation and `save_tap_slots`.
  It returns one struct with one named field for each stream.
- **The tail** starts at `positive_tail`, after the readout. It holds the `D` skip,
  the gate, the MIMO merge and `out_proj`. The band correction of single-SSD runs
  before the tail and stays in that pathway.

**Constraints:**

- The frame uses one cache type, `Mamba3DoubleSsdCache`. A forward starts at a call
  boundary, so the existing `From` impls convert the single-SSD cache (ADR-0003).
- `step` has no SSD path. So the entry takes the chunk length only together with the
  resets.
- The entry keeps the checks of the double-SSD forward: the `B` and `C` shape
  assertions and the sanity check of `ν`.
- `λ` stays an `Option` in the entry. The delegation for `TapPattern::None` and the
  `expect` on `ν` stay in single-SSD.
- The fields of the struct move out to the code that uses them. Each tensor must drop
  no later than it does now. Do not hold the struct across the scan.
- Each scan stays independent (ADR-0007). `beta_side` and `tap_write` stay separate.
  The key scale, the boundary seed and the band stay in single-SSD.

**Order of work:** Make two commits.

1. Both forwards call the frame. `step` does not change.
2. `step` calls the frame with a read axis of length 1. It adds that axis to its
   input and deletes it from its output. Delete `step_project`, `step_finish` and
   `StepProjection`.

**Benches:** The agent stops after commit 2, because only the user runs the benches.
The user runs `./bench.sh` and `./kernels.sh` before commit 1 and after commit 2.

- Commit 2 stays when each `step` case keeps its kernel count, and its time stays
  within run noise as the user judges it.
- If commit 2 fails that condition, revert it. `step` then keeps its own frame, and
  only the two forwards share one.
- Commit 2 changes these forms in `step`: `in_proj` and `out_proj` get a read axis,
  the splits move to dim 2, and the gate runs at rank 5. The `D` skip changes from
  expand-then-multiply to a broadcast.
- The `helpers.rs:771-774` of the **Decided** section describes `mimo_outer_sum`.
  That function stays in the middle of `step`, with the same shapes. The same comment
  says that a broadcast can be more than 10× slower on the portable CPU backends. So
  look at the `D` skip first. No run measured this cost.

**Tests:** Parity cannot see a bug that both sides share. Expected values come from
the definitions, not from the code (`docs/agents/testing.md`). The new tests belong
to the seam "Mechanism against its direct form". Add
`src/mamba3/plant_frame/tests.rs` to that row.

- **The split:** Make the split a separate function, so that this test can call it.
  Put a distinct value in each channel group of the in-projection output. Check that
  each group reaches its named stream. Take the order from the doc of
  `Mamba3::in_proj`. Cover all optional groups on, each optional group off, and
  `u > 1`. Ticket `02-in-projection-layout.md` keeps this test.
- **The tail:** Compare the `D` skip, the gate and the MIMO merge with an explicit
  loop over the indices. Cover SISO and MIMO, each with and without `out_norm`.
- **The parity tests** stay as they are and must pass.
- **The throwaway check:** Before the first code change, capture the outputs, final
  caches and gradients on `flex` with a fixed seed. Use the configs of the parity
  tests, both pathways, `forward` and `step`. After each commit, compare within
  `dtype_tol`. Keep this check in `tmp/` with a `.discard` tag. Do not commit it.

**Docs in the same change:**

- Amend ADR-0007. Independence covers the scans. The entry and the tail are one
  module with their own tests.
- Add **Plant frame** to `GLOSSARY.md` through `/domain-modeling`. Proposed text: "The
  work of a Mamba-3 block around the plant. The entry ends at the rotated `B` and
  `C`, the masses and the tap slots. The tail starts after the readout and ends at
  `out_proj`."
- Add the File Map line of the new file.
- Update each comment that names a deleted item.

**Acceptance criteria:**

- [x] After commit 1, no forward calls `project_in`, `split_positive`,
  `qk_norm_expand_bias`, `rotate_bc_forward`, `save_tap_slots`, `positive_tail` or
  `out_proj` directly.
- [x] After commit 2, `step` also has no such call, unless the benches revert it.
- [x] The throwaway check passes after each commit.
- [x] The split and tail tests pass.
- [x] `./scripts/check.sh` passes with no warnings.
- [x] `cargo run --example reset-majority -- --training --inference` runs.
- [x] This ticket records the bench result.

**Out of scope:**

- The one description of the channel groups in `02-in-projection-layout.md`. The
  split keeps its order and its fixed arity.
- Any change to the public API, the configs or the records.
- Any change to `../burn-stack`.

### Implementation state

**Commits:** `35940af3` is commit 1 and `b83c462f` is commit 2. `6446426a` holds the
fixes of the review.

**Throwaway check:** it compared 17,010 entries against `98960779`. The entries are
the outputs, the final caches and all parameter gradients. They cover both pathways,
`forward` and `step`, the three SSD paths, and padded and packed calls. All entries
were bit-exact after each commit.

### Bench result

**Decision:** commit 2 stays. The user judged the `step` time to be within run noise.

The numbers come from one run of `./bench.sh` and `./kernels.sh` after commit 2,
against the reports of `98960779`.

- **`step` kernels:** 8 of the 9 cases keep their count in both columns.
  `mamba3/mimo-rank4` falls from 134 to 133 on `cuda`, and from 70 to 68 with fusion.
- **`step` time**, geometric mean of the change:

  | | flex | cuda | cuda + fusion + autotune |
  |---|---|---|---|
  | Mamba-3 (7 cases) | +2.3% | +1.8% | +8.0% |
  | Mamba-1 and Mamba-2 (code unchanged) | +7.3% | −1.9% | +4.0% |

**Open points for a later ticket:**

- Under fusion, the `forward` kernel counts of `mamba3/quaternion4d` rise from 251
  to 289, and those of `mamba3/rotor4d` rise from 327 to 365. Their `train` kernel
  counts each rise by 29. The `cuda` counts do not change. The cause is not known.
- `product::unfold_micro_b` now has only its test as a caller. It is `pub`, so this
  ticket keeps it.
