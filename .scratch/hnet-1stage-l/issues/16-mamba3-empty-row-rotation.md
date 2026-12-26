# 16: Mamba-3 returns the start rotation of an empty row untouched

Repo: burn-mamba

Status: resolved

Blocked by: None (can start immediately)

Spec: `../spec.md`

**What to build:** A Mamba-3 call returns the cumulative rotation of an empty row
untouched, in value and in gradient. Today, the call normalizes that rotation again, and
the backward then removes a part of its gradient. The fix is one new method of `RowEnd`,
and one use of it in the plant frame. This ticket lands before ticket 10.

In this ticket, a row is **empty** when its last segment has no real token. A row with no
reset has one segment, the whole row. The **start rotation** of a row is:

- the rotation of the origin cache, for a row with a reset in the call,
- the rotation of the incoming cache, for each other row.

### The method of `RowEnd`

- [ ] Add this method to `RowEnd` in `src/row_end.rs`:

  ```rust
  pub fn start_where_empty<const D: usize>(
      &self,
      field: Tensor<D>,
      incoming: Tensor<D>,
      origin: Option<Tensor<D>>,
  ) -> Tensor<D>
  ```

- [ ] The three tensors have the same shape, with the batch on axis 0. They have no axis
  of samples. An empty row of the result is its row of the start field, and each other
  row is its row of `field`. The start field is `origin` for a row with a reset, else
  `incoming`.
- [ ] A row is empty when its row end is not after the first position of its last segment
  (`end_b <= last_segment_start_b`). With no reset, that first position is `0`.
- [ ] With no padding (`end_b` is `None`), the method returns `field`. It runs no op and
  adds no graph node.
- [ ] Only Mamba-3 calls the method. Give it the `cfg_attr` of `read_after_zeros`, so that a
  build without `mamba3` has no `dead_code` warning.
- [ ] A call with padding and resets needs `origin`. Without it, the method panics with
  the message of `RowEnd::read`. Use one helper for the start field in both methods.

### The call in the plant frame

- [ ] In `Mamba3::plant_entry` (`src/mamba3/plant_frame.rs`), apply the method to
  `new_rotation`, directly after `rotate_bc_forward`. Take `incoming` from
  `cache.frame.rotation`, and `origin` from the origin of `packed`.
- [ ] Apply one rule to each rotation kind that turns: `Complex2D`, `Quaternion4D` and
  `Rotor4D`. `Real1D` holds no tensor, so its state goes through unchanged. A mismatch of
  the variants panics.
- [ ] `rotate_bc_forward`, `quat_normalize` and `src/mamba3/quat_scan/` do not change. No
  public signature changes, and the version stays `0.96.0`.

### Tests

- [ ] Add a test to `src/padding/tests.rs`: an empty row returns its start rotation. It
  runs `Complex2D`, `Quaternion4D` and `Rotor4D`, each on `forward_double_ssd_packed` and
  on `forward_single_ssd_packed`. Use a pattern with a tap, because the single-SSD pathway
  calls the double-SSD pathway for `TapPattern::None`.
- [ ] The test has two cases. In each one, the rotations of the incoming cache and of the
  origin cache are new leaves, from two different warm caches:
  - **Padded:** a batch with a full row and a row of padding only, with no resets. The
    start rotation of the second row is its incoming rotation.
  - **Packed:** a row with real tokens in its first chunk, then a reset at the second
    chunk, which holds only padding. The start rotation is the origin rotation. Use
    `SsdPath::Serial`, because `Minimal` takes no resets.
- [ ] The returned rotation of the empty row is equal to its start rotation, with a
  difference of exactly `0`.
- [ ] The loss is `sum(w · rotation)` over the empty row, with a random `w`. So the
  definition gives the expected gradient of the start rotation: `w`. The tolerance is
  `GRAD_TOL`, `dtype_tol(1e-3)`, times the scale of `assert_close`.
- [ ] In the packed case, the gradient of the incoming rotation is absent, or it is zero
  within `dtype_tol(1e-3)`.
- [ ] Before the fix, run the test. The gradient check must fail for `Quaternion4D` and
  `Rotor4D`, in the two cases. For `Complex2D`, the gradient check passes also before the
  fix. Record which `Complex2D` value checks fail.
- [ ] Extend `check` in `src/row_end/tests.rs` with the new method. Its direct form on the
  host selects the start field or `field` for each row. The values are small integers, so
  the comparison is exact.
- [ ] The rows of that test include:
  - a full row, a short row and a row of padding only, with no resets,
  - a last segment of padding only after real tokens (`"..|..|pp"`),
  - a reset at the first position of a row of padding only (`"|pppppp"`),
  - a call with no padding, with resets and without them.
- [ ] `packed_mamba3_streams_are_the_batch_of_their_sequences` and
  `padded_mamba3_is_each_row_alone` pass with no change to them or to their tolerances:
  `dtype_tol(1e-4)` (`VAL_TOL`) for values and `dtype_tol(1e-3)` (`GRAD_TOL`) for
  gradients.
- [ ] Do a mutation run, and undo each break. Record the **Mutation result** under
  `## Comments`:
  - Remove the call in `plant_entry`. The new test of `src/padding/tests.rs` must fail.
  - Make the method read only `end_b == 0`, a mask of the whole row. The stream
    `[9, 2, 0]` of the packed test must fail, and also the new cases of `row_end`.
  - Give `incoming` as the start field of each row. The packed case must fail.
- [ ] These commands pass:
  - `cargo test --lib row_end -- --test-threads=1`
  - `cargo test --lib padding -- --test-threads=1`
  - `cargo test --lib packing -- --test-threads=1`
  - `cargo test --lib mamba3 -- --test-threads=1`
  - `cargo test --lib family -- --test-threads=1`

### Docs

- [ ] The header of `src/row_end.rs` describes the new method. A cumulative field such as
  the rotation has no samples to read, so an empty row takes its start field.
- [ ] The headers of `src/padding.rs` and `src/mamba3/plant_frame.rs` state the rule for
  the rotation.
- [ ] The header of `src/padding/tests.rs` lists the new check.
- [ ] A comment at the call gives the reason: the normalization of a quaternion has a
  backward that removes the radial part of the gradient.
- [ ] Update the entry of `row_end.rs` in `docs/file-map.md`.

### Close

- [ ] The complete check passes: `./scripts/check.sh`.

## Context

The order of the tickets around this one is below. They all stay in
`.scratch/hnet-1stage-l/issues/` of burn-mamba.

| Ticket | Repo | Blocked by |
|---|---|---|
| `09-mamba3-rope-trick-rename.md` (resolved) | burn-mamba | none |
| `16-mamba3-empty-row-rotation.md` (this ticket) | burn-mamba | none |
| `10-burn-mamba-pin-gates-and-padding-prep.md` | burn-mamba | 08, 09, 16 |
| `11-softmax-attention-family-and-contracts.md` | burn-mamba | 10 |

**How the bug showed.** Ticket 10 extends `check_each_row_alone` with the gradients of the
incoming cache. Only one comparison failed:

- the kinds `Quaternion4D` and `Rotor4D`, on the two pathways,
- a row of length 0,
- the leaf of the incoming rotation. The difference was 1.06 to 3.0, at a scale of about
  24.6.

Mamba-1, Mamba-2, `Real1D` and `Complex2D` passed. The other comparisons of the
quaternion kinds agreed to about 5e-6. Ticket 10 says to stop at such a failure and to
fix it in a separate ticket. This is that ticket.

**The cause.** `rotate_bc_forward` ends with `quat_normalize(final_bhk4)`
(`src/mamba3/rotation/mod.rs`). At a unit quaternion `q`, the backward of that function
turns a gradient `g` into `g − (g·q)·q`. The part `(g·q)·q` is the radial part. An empty
row that runs alone makes no call, so its gradient is the full `g`.

**The values also move.** In a numpy simulation, a second normalization changed about 29%
of random unit quaternions. The largest change was 1.5e-3 in f16 and 1.2e-7 in f32. The
contract in the header of `src/padding/tests.rs` says that an empty row returns its cache
untouched.

**What the bug does not do.** It changes no parameter gradient in this repo. A rotation in
a cache is the constant identity or the output of an earlier `quat_normalize`. The
backward of that earlier call removes the radial part in any case. `cache_with_state`
trains only the SSM state. So only a caller that makes the rotation a leaf sees the bug.

**Packed calls have the same bug.** When the last segment of a row holds only padding, the
returned rotation is `cum ⊗ conj(base) ⊗ origin`, normalized. So the gradient of the
origin loses its radial part. The packed test does not show this today, because its
reference also runs a row of padding only and loses the same part.

**The other cache fields need no change.** On an empty row:

| Field | Why it is correct |
|---|---|
| `ssm_bhpr` | The decay is `1` and each write is `0`. The mass of the single-SSD boundary seed is also `0`. |
| `tap_fifo` | `RowEnd::read` gathers the slots of the start field, and their added decay is `exp(0) = 1`. |
| `log_precision_bh`, `tropical_bh` | `RowEnd::read` gathers the start field. |
| `Complex2D` angle | The gradient is the identity, because `wrap_angle` detaches the turn count. The new rule applies to it, so that one rule covers each kind. |

**Why the plant frame.** The two pathways and `step` all go through `plant_entry`. It holds
the row-end reader, the incoming cache and the origin. A fix in `rotate_bc_forward` needs
a new argument, and that function is `pub` while `RowEnd` is `pub(crate)`.

**No bench gate.** `step` and a forward with no padding run the same ops as before. The
benches give no padding.

## Rejected options

- **A mask of the rows with only padding.** It is wrong for a packed row, in two ways:
  - The row of the stream `[9, 2, 0]` in `src/packing/tests.rs` ends with a segment of
    padding only, after real tokens. The mask does not select that row, so the origin
    still loses the radial part. The reference row keeps it, and the packed test fails.
  - A call can hold only that last segment. The mask then selects the row, but the correct
    rotation is that of the origin, not that of the incoming cache.
- **A detached norm in the last normalization.** `quat_cumprod` detaches its norm, so this
  looks consistent. It fixes the gradient of the empty row, but it sends a gradient across a reset:
  - With the true norm, the gradient of the rotation `prev` before the reset cancels. With
    a detached norm, `prev` gets `2·(g·f)·prev`, where `f` is the returned rotation. A
    numpy check gave this value.
  - The header of `src/packing.rs` says that the previous segment gets no gradient through
    a reset.
  - The empty row still gets a new rounding at each call.
- **A detached norm in `quat_normalize` itself.** It has the same fault. It also changes
  the gradients of the rotation of `B` and `C` and of `quat_from_scaled_axis`.
- **`RowEnd::read` with `width = 1` on the cumulative rotation.** It gives correct results.
  But each padded call then copies the rotation of every write position. The new method
  reads one position.
- **A comparison of only the tangent part in the tests.** It hides the difference and
  weakens the contract. The helper of ticket 10 must also stay free of Mamba-3 cases,
  because ticket 11 uses it.
- **No last normalization.** The norm of the cached quaternion then drifts over a decode.

## Burn autodiff rules

These rules come from `../burn-stack/docs/burn/autodiff-semantics.md`:

- **§5.1, and §11 trap 10.** `require_grad()` panics on a non-leaf. The rotation of a
  returned cache is a non-leaf, so call `detach()` first.
- **§5.2, and §11 trap 11.** Burn permits one backward for each graph. `grad(&grads)` gives
  a plain tensor, or `None` for a leaf with no gradient.
- **§6.** One op can mix a plain input and an autodiff input. The plain input is a
  constant, so an incoming cache with no autodiff is correct. Two autodiff inputs need the
  same checkpointing strategy. The rotation op already mixes these tensors, so the new op
  adds no new condition.

That document does not describe `mask_where`. These facts come from `float_mask_where` in
`crates/burn-autodiff/src/ops/tensor.rs` of Burn 0.22.1. For `x.mask_where(mask, source)`:

- The forward takes `source` where the mask is `true`, else `x`.
- The backward gives `source` the gradient where the mask is `true`, and zeros elsewhere.
  It gives `x` the opposite entries. So an empty row sends its full gradient to its start
  rotation, and zeros to the rotation scan.
- The mask gets no gradient.
- The node keeps the mask, the two shapes and the device. It keeps no float tensor.
- The backward reduces the gradient of a broadcast input to the shape of that input. The
  tensors here have equal shapes. Expand the mask to that shape, as `origin_where_reset`
  does.

## References

- `src/row_end.rs`: the module header, `RowEnd::read`, `origin_where_reset`,
  `last_segment_start_b` and `row_end_b`.
- `src/mamba3/plant_frame.rs`: `plant_entry`, and its call of `save_tap_fifo`, which reads
  the same incoming and origin caches.
- `src/mamba3/rotation/mod.rs`: `RotationState`, `quat_normalize` and `rotate_bc_forward`.
- `src/packing.rs`: the header gives the contract of a reset.
- Tests to copy: `check` and `last_segment_of_padding_only` in `src/row_end/tests.rs`,
  `pad_mask` and `assert_close` in `src/padding/tests.rs`, and the `Leaf` map of
  `src/packing/tests.rs`.
- Seam in `docs/agents/testing.md`: "Mechanism against its direct form". The direct form
  of an empty row is its start rotation. Ticket 10 adds `src/padding/tests.rs` to that
  table row.

## Comments

- Committed on `hybrid` at `d99219af815d433c392d72c39456900c8c2f9184`, keeping
  version `0.96.0`.
- `./scripts/check.sh` passed with zero warnings (340 lib tests, all example
  tests, per-family builds, docs, host paths, and prose lint).
- Before-fix results on `empty_row_returns_its_start_rotation`:
  - `Quaternion4D`: gradient differed by 1.45 to 2.24 (limit about 0.003) in
    both padded and packed cases on both pathways, with value drift up to
    1.2e-7.
  - `Rotor4D`: gradient differed by 1.51 to 2.70 (limit about 0.003) in both
    padded and packed cases on both pathways, with value drift up to 1.2e-7.
  - `Complex2D`: gradient passed (difference 0), value failed in the packed
    case on both pathways (2e-8 to 1.2e-7), and value passed in the padded case
    (difference 0).
- Mutation results (each reverted cleanly and verified byte-identical):
  - Removing the call in `plant_entry` failed
    `empty_row_returns_its_start_rotation` (first at `Complex2D`, double-SSD,
    packed). The pre-fix run above proved `Quaternion4D` and `Rotor4D` fail
    too.
  - Making `start_where_empty` read only `end_b == 0` failed
    `packed_mamba3_streams_are_the_batch_of_their_sequences` on the stream with
    `[9, 2, 0]` (chunk 3, call 5, origin cache field 3 gradient off by 1.66)
    and failed `last_segment_of_padding_only` in `row_end`.
  - Using `incoming` as the start field of every row failed the packed case of
    `empty_row_returns_its_start_rotation` (gradient off by 2.82) and three
    `row_end` tests.
