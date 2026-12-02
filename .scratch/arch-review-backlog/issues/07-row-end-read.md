# 07: One row-end read for padded and packed rows

Status: resolved

Blocked by: `06-cache-field-lists.md`

From the architecture review of 2026-11-03. Line numbers are those of commit
`42ca3d0e`.

**Files:** `src/mamba3/mamba3.rs:645-709,1647,1856-1927`, `src/mamba2/mamba2.rs:840-868`,
`src/mamba1/mamba1.rs:442-453`, `src/packing.rs:288-315`, `src/padding.rs:39-57`.

**Problem:** `match packed { None => window(..), Some(p) => restart_window(..) }`
occurs at `M3:674-683`, `M3:1899-1912`, `M3:1913-1918` and `mamba2.rs:857-866`. Each
site also does `last_origin`, then `Tensor::cat`. A mistake reads a stale carry with
a correct shape.

**Direction:** One reader, built once per call from the padding and the resets. It
gives the last `L` real positions of a stream, from its carry and origin. 5 fields in
3 families read through it. It keeps the plain `narrow` when no row has padding,
because `cat` and gather cost memory.

**Also:** `src/mamba3/mamba3.rs:1647` has a private `Packed`, with the name of
`burn_stack::utils::Packed`. Give it another name in this work.

## Comments

The triage of ticket 06 added the blocker. Ticket 06 makes the two tap tensors of a
Mamba-3 cache one value, `Option<TapFifo>`. It does not change the row-end read inside
`save_tap_slots` (`window`, `restart_window`, `last_origin`). So after ticket 06, this
ticket reads one `TapFifo` and not two `Option`s. The status stays `needs-triage`.

### Triage notes

**Decisions of the maintainer:**

- One reader does each row-end read. It is the type `RowEnd`, in a new module
  `crate::row_end`. Its module header holds the mechanism and its math. The headers of
  `padding` and `packing` point to it.
- The term **Row end** is in `GLOSSARY.md`. Its _Avoid_ list has "real end", and
  "window" for the read at the row end.
- The decay of the slots of the tap FIFO goes through the same reader. Its earlier part
  is zeros.
- The private Mamba-3 `Packed` becomes `PackedCall`.
- The rename of the word "restart" is a follow-up, ticket 13
  (`13-restart-rename.md`). The other meaning of "reset" in
  `TapPattern::HorizontalReset` is ticket 14 (`14-horizontal-reset-term.md`).
- This ticket changes no public item, so the version does not change.
- No bench run.

**Checks against the code** (at `c2fb89b2`):

- The four sites of the ticket exist:
  - the conv window of Mamba-2,
  - the `ln Λ` and `c` carries of `Mamba3::positive_tail`,
  - the `B` and `x` of the tap FIFO in `Mamba3::save_tap_slots`,
  - the decay of the FIFO slots in `Mamba3::save_tap_slots`.
- Each site selects the origin with `last_origin`, joins it to the new samples with
  `Tensor::cat`, and reads with `window` or `restart_window`. The conv window of Mamba-1
  reads with `window` only, because Mamba-1 has no packed call.
- The 5 fields are the two conv windows, `ln Λ`, `c` and the tap FIFO. The decay of the
  FIFO slots is not a cache field.
- The packed tests and the padding tests compare each field of the last cache with the
  reference, through the cache traversal. So a stale carry fails a test now. This
  ticket removes repeated code. It does not close a gap in the tests.
- The direction of the ticket is not correct for Mamba-2. A packed Mamba-2 call with no
  padding still needs the gather. Its last segment can be shorter than `conv_kernel`,
  because a packed call requires only `chunk_len ≥ conv_kernel − 1`.
- Without padding, a Mamba-3 read cannot cross the last reset. A tap reads at most `u`
  positions back (`lag ≤ u`), and a positive carry reads 1 position. The last segment
  has at least 1 token, which is `u` positions.
- The helpers of this read (`window`, `real_end_b`, `last_origin`, `restart_window`,
  `last_start_b`, `Segments`) and the Mamba-3 `Packed` are `pub(crate)`, or are in the
  private module `padding`.
- `benches/layer.rs` uses no padding and no resets.
- No code does this work now. `.out-of-scope/` does not exist.

**Corrections to the text above:**

- The line numbers are those of `42ca3d0e`. The brief names items, not lines.
- After ticket 06, the tap FIFO is one value, `TapFifo`.

### Agent brief

**Category:** enhancement

**Summary:** One row-end reader, `RowEnd`, does each read of a "last samples" cache
field in the three families. The private Mamba-3 `Packed` becomes `PackedCall`.

**Current behaviour:**

- Each family reads a cache field that keeps the last samples of a row at the row end
  of that row. Examples are a conv window, the tap FIFO and a positive carry. Under padding,
  this read is a gather at an offset for each row (`padding::window`).
- In a packed call, the entries from before the last segment come from the origin
  (`packing::last_origin`, `packing::restart_window`).
- Four sites repeat the same steps. Each one selects the origin, does a `Tensor::cat`,
  then does `match packed { None => window, Some => restart_window }`. The sites are:
  - the conv window of Mamba-2,
  - the `ln Λ` and `c` carries of the Mamba-3 positive systems,
  - the `B` and `x` of the tap FIFO,
  - the decay of the FIFO slots.
- The conv window of Mamba-1 does a part of these steps.
- A site that gives the incoming field in place of the origin reads a stale carry with
  a correct shape. Only the packed tests show this mistake.
- The Mamba-3 plant frame carries the row end (`end_b`) and the packed call (`Packed`)
  as two separate fields. The private `Packed` has the name of
  `burn_stack::utils::Packed`.

**Desired behaviour:**

- The code builds one `RowEnd` for each call, from the padding and the resets of the
  call. It also knows the positions of one token: `u` for Mamba-3, 1 for Mamba-1 and
  Mamba-2.
- Each row-end read of the three families goes through `RowEnd`. These reads are of
  the two conv windows, `ln Λ`, `c`, the tap FIFO and the decay of the FIFO slots. No
  site matches on the padding or on the resets for this read.
- A read gives the last `width` samples of each row before its row end, along one
  axis, from `[start | new samples]`. For a row with a reset in the call, `start` is the
  origin field. For other rows, `start` is the incoming field.
- In a packed row, each entry from before the start of the last segment comes from
  `start`.
- A read in a call with resets requires the origin field. If the origin field is
  missing, the read panics with a message that gives the cause.
- A read is one `narrow`, with no gather, when both of these conditions are true:
  - No row of the call has padding.
  - The call has no resets, or `width` is not more than the positions of one token.
- When the new samples hold at least `width` positions, that `narrow` reads the new
  samples alone, with no `cat`.
- The Mamba-3 plant frame carries one `RowEnd` in place of `end_b`. `save_tap_slots`
  and `positive_tail` read through it.
- The private Mamba-3 `Packed` is `PackedCall`.
- The docs say "row end" where they now say that a row reads a field "at its own end".
- The outputs, the caches and the gradients do not change.

**Names:**

- `crate::row_end` and `RowEnd`: the new module and the reader. Its private helpers do
  not use "window" or "restart" in their names.
- `padding::real_end_b` goes into `RowEnd`, with a name that says "row end".
- `padding::window`, `packing::restart_window` and `packing::last_origin` become private
  helpers of `crate::row_end`, or they go. No other module calls them.
- `Packed` (Mamba-3, private) becomes `PackedCall`.

**Tests:**

- Add a test of `RowEnd` in the seam "Mechanism against its direct form" of
  `docs/agents/testing.md`. It compares each read with its direct form: a `narrow` on
  the host for each row, of `[start | samples of the last segment]`, at the row end.
  Its cases:
  - no padding and no resets (the `narrow` path),
  - padding,
  - a reset whose last segment is shorter than `width`,
  - a last segment that holds only padding,
  - a call that is shorter than `width`.
- Add a `should_panic` test: a read in a call with resets and no origin field.
- Change no other test. Do not change an expected value or a tolerance.

**Constraints:**

- Do not change burn-stack. The pin does not move.
- The bench paths have no padding and no resets. They keep one `narrow` for each read,
  so this ticket needs no bench run.

**Acceptance criteria:**

- [ ] `rg 'padding::window|packing::restart_window|packing::last_origin|real_end_b' src`
      finds nothing.
- [ ] `rg -w Packed src/mamba3` finds nothing.
- [ ] `rg -i 'own end' src` finds only the "own End latent" of the class tests.
- [ ] The File Map has a `row_end.rs` line. The seam table of
      `docs/agents/testing.md` lists the tests of `row_end`.
- [ ] `./scripts/check.sh` passes.
- [ ] `cargo test --lib -- --test-threads=1` gives 0 failed. The count of passed tests
      is the count before the work, plus the new tests of `RowEnd`.
- [ ] The version in `Cargo.toml` does not change.

**Benches:** none. The bench paths keep the same tensor ops.

**Out of scope:**

- The docs of burn-stack.
- The word "restart" outside `crate::row_end`: ticket 13.
- `TapPattern::HorizontalReset`: ticket 14.
- The word "window" for the conv cache field ("conv window").
- The math of the SSD scan, the segment masks (`chunk_heads`, `segment_start`) and the
  positive scans.

### Implementation state

`crate::row_end` holds `RowEnd`. Its module header holds the mechanism, the index math and
the condition for one `narrow`. `RowEnd::new(pad_bs, resets, micro_steps)` takes
`resets = (reset_bn, chunk_len)`. `micro_steps` is the positions of one token: `u` for
Mamba-3, `1` for Mamba-1 and Mamba-2. Each read goes through one of two methods:

- `read(samples, axis, width, incoming, origin)` reads a cache field: the two conv
  windows, `ln Λ`, `c`, and the `B` and `x` of the tap FIFO. In a call with resets, it
  panics before the choice of path if `origin` is `None`.
- `read_after_zeros(samples, axis, width)` reads the decay of the FIFO slots.
  `save_tap_slots` calls it only for `lag > 1`, because at `lag = 1` the one slot has no
  decay.

The private helpers are `row_end_b`, `last_segment_start_b`, `origin_where_reset` and
`gather_rows`. `padding::real_end_b`, `padding::window`, `packing::last_origin`,
`packing::last_start_b`, `packing::restart_window` and the two `Segments` methods that
called them are gone.

**All the acceptance criteria hold.**

1. The three `rg` checks find what the criteria say.
2. The File Map has a `row_end.rs` line. The seam row "Mechanism against its direct form"
   lists `src/row_end/tests.rs`.
3. `./scripts/check.sh` passes.
4. `cargo test --lib` gives 397 passed, 0 failed and 4 ignored. The base gave 390 passed.
   `src/row_end/tests.rs` adds 7 tests:
   - the 5 cases of the brief,
   - one case of resets with `width ≤ micro_steps` (the `narrow` path with resets),
   - the `should_panic` test.
5. The version in `Cargo.toml` did not change.

**Changes outside the list of the brief:**

- `src/mamba3/plant_frame/tests.rs` changes one line. Its `PlantTail` literal sets
  `row_end: RowEnd::new(None, None, u)` in place of `end_b: None`, because the field changed.
  That reader takes the same `narrow` path. No expected value or tolerance changed.
- `helpers::tail_decay` does not `narrow` an input of exactly `lag` positions. Without
  this, a FIFO read at `lag ≥ 2` does two `narrow`s. Because of it, the Mamba-3 `step` at
  `u ≥ 2` has one full-range `narrow` less. The values do not change.
- With no padding, Mamba-1 and Mamba-2 now `narrow` the conv input before the `cat`, not
  the padded `cat`. A call with `sequence < conv_kernel` adds one `cat`. No bench path has
  such a call.

**Review findings that did not change the code:**

- The pair `(reset_bn, chunk_len)` is `packing::Segments` without `start_bs`. Mamba-2 does
  not build `Segments`, because `start_bs` costs ops that it does not need.
- `positive_tail` takes the origin carries from `packed`, because the tropical register
  needs `packed` for its segment starts. `save_tap_slots` takes the incoming and the origin
  FIFO as arguments.
- `row_end_b` and `last_segment_start_b` have the same shape of ops (arange, mask, max).
  They stay two functions, because they give two different positions.
- `save_tap_slots` keeps its name, as this brief names it. The name uses "tap slots" for
  the whole FIFO, which `GLOSSARY.md` avoids. A rename is a follow-up.

**Benches:** none. Each read on a path with no padding and no resets is one `narrow`, as
before. At `lag = 1`, the decay of the FIFO has no op, as before.
