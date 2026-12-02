# 06: One traversal per cache, one fresh cache, one tap FIFO

Status: resolved

Blocked by: `../../block-family-choice/issues/04-block-enum.md`

From the architecture review of 2026-11-03. Line numbers are those of commit
`42ca3d0e`. Not compiled.

**Files:** `src/unified/cache.rs:308-383`, `src/unified/capture.rs:37-168`,
`src/mamba3/double_ssd/cache.rs:108-165,249-297`, `src/mamba3/single_ssd/cache.rs:108-152,234-282`,
`src/mamba3/cache.rs:189-213`, `../burn-stack/src/modules/cache.rs:36-102,138-173`.

**Problem:** One more cached tensor costs about 20 edits that carry no knowledge.
The Mamba-3 fields have 5 lists, and 12 struct literals name all 6 fields. A fresh
cache has 2 sources, and 2 config structs hold the same 12 fields. `tropical_bh` has
37 non-test mentions in 8 files. A field missing from `cache_to_inner` shows only
when a cut crosses a config that holds this field.

The tap slots are two `Option`s, "present or absent together". 2 asserts and 10
`.expect` calls hold that rule.

**Direction, in steps:**

1. One fresh-cache constructor and one cache config. This step is the strongest.
2. The `CacheTensors` traversal becomes the one hand-written list. `cache_to_inner`,
   `cache_from_inner` and `cache_device` follow from it. Zero caches take the batch
   and the device.
3. One tap FIFO value, optional as a whole. It owns its slot order and its zeros.
4. One field group inside both Mamba-3 cache types.

Split step 2 by repo at triage.

**Holds:** ADR-0003: the list stays by hand, and both cache types stay.

**Cost:** `CacheTensors` becomes mandatory. A map through the visitor costs a
refcount per tensor per cut, and no tensor op. A nested `#[derive(Module)]` group is
not compiled. 39 test lines name the tap fields.

## Comments

### Triage notes

**Decisions of the maintainer:**

- Step 2 splits into two new tickets:
  - burn-stack ticket 08 (`../burn-stack/.scratch/arch-review-backlog/issues/08-cache-traversal.md`):
    `CacheStack` requires `CacheTensors`, and the hop follows from the traversal. A family
    cannot override the hop. `Block::zero_cache(batch, device)` replaces
    `zero_caches_3d` and `zero_caches_2d`.
  - burn-mamba ticket 11 (`11-cache-traversal.md`): it follows burn-stack 08, moves the
    pin, and keeps the slot logic of each family only in `CacheStack`.
- This ticket keeps steps 1, 3 and 4. It changes only burn-mamba, and the pin does not
  move.
- Step 1 applies to all three families: one `zero_cache(batch, device)` per family, and
  no cache config in any family.
- Step 3: the term **Tap FIFO** is in `GLOSSARY.md`. The type is `TapFifo`, the cache
  field is `tap_fifo`, and its tensors are `b_bumhr` and `x_buhp`. It owns its layout.
  The masses and the row-end read stay where they are.
- Step 4: a field group, the **frame cache** (in `GLOSSARY.md`), is preferred. If the
  nested `#[derive(Module)]` fails, one generic struct with a pathway marker replaces it.
  If that also needs a change in Burn or burn-stack, the agent reverts step 4.
- `TestCache::map` in the packing tests uses `CacheTensors::zip_tensors`.
  `TestCache::visit` stays, because only it treats the rotation angle as an angle.
- This ticket blocks ticket 07. Ticket 07 then reads one `TapFifo`.
- A ticket that breaks the public API bumps the minor version (`CLAUDE.md`). This ticket
  also names the break of ticket 05, which had no bump.
- No ticket of this split runs the benches. No tensor op changes.

**Checks against the code** (at `fefae52c`):

- The claims hold. The Mamba-3 caches have 6 fields, and 11 struct literals name all of
  them. The two Mamba-3 cache configs hold the same 12 fields.
- Four places build a fresh Mamba-3 cache: the two `…CacheConfig::init`,
  `Mamba3::zero_cache` and the `fresh` closure of the plant frame. The `Block` adapter
  copies the 12 fields of the block into a config. Mamba-1 and Mamba-2 have the same
  pattern: a config `init`, and an inline builder in `forward` and in `step`.
- The rule "present or absent together" has 2 asserts (the two `sanity`) and 10
  non-test `.expect` calls.
- The plant frame writes exactly the four fields of the frame cache. Only the scan of
  each pathway writes `ssm_bhpr`.
- A third hand-written list of the Mamba-3 fields is `TestCache` in the packing tests.
- `TapPattern::tap_slots` equals `TapPattern::tap_lag`, so the config `init` and
  `Mamba3::zero_tap_slots` give the same number of slots.
- No code does this work already. `.out-of-scope/` does not exist.

**Corrections to the text above:**

- `src/unified/` is now `src/family/`. The hop is in `adapters.rs`, and the dispatch of
  the family enum is in `block.rs`. The brief names items, not lines.
- `tropical_bh` has 27 non-test mentions in 7 files at `fefae52c`.
- The blocker `04-block-enum.md` is `resolved`.

### Agent brief

**Category:** enhancement

**Summary:** One fresh-cache constructor per family (Part 1). One `TapFifo` value for the
two tap tensors of Mamba-3 (Part 2). One frame cache inside both Mamba-3 cache types
(Part 3, an experiment).

**Current behaviour:**

- **Fresh caches:**
  - Each family has a `…CacheConfig` and a `…CachesConfig`. Mamba-3 has both for each
    pathway, so there are 8 types. Each `…CacheConfig` copies the shape fields of the
    block (12 for Mamba-3), with `new_from_block_config` and `init`.
  - `forward` and `step` of each family also build a fresh cache inline when the caller
    gives none. Mamba-2 also builds the origin of a packed call this way. Mamba-3 builds
    it in `Mamba3::zero_cache` and in the `fresh` closure of `plant_entry`.
  - The `Block` adapters build their zero caches through the configs. The bench helper
    `double_ssd_cache` builds a double-SSD cache from a `Mamba3Config`.
- **Tap tensors:** both Mamba-3 cache types have `k_state_bumhr: Option<Tensor<5>>` and
  `v_state_buhp: Option<Tensor<4>>`. They are present or absent together. Two asserts and
  10 `.expect` calls hold that rule. `Mamba3::zero_tap_slots` and `save_tap_slots` return
  a pair of `Option`s. The forward of each pathway reads them, and `save_tap_slots` reads
  the incoming FIFO and the FIFO of the origin.
- **Mamba-3 fields:** both cache types have the same 6 fields: `ssm_bhpr`, the two tap
  tensors, `rotation`, `log_precision_bh` and `tropical_bh`. These places list all of
  them:
  - the two struct definitions, the two `From` impls and the two `sanity` methods,
  - the `CacheTensors` traversal, the hop in the `Block` adapters and the fresh caches,
  - `TestCache` in the packing tests.

  Only `ssm_bhpr` has a different meaning in the two types (ADR-0003). The plant frame
  writes the other fields.

**Desired behaviour, Part 1 (one fresh-cache constructor, required):**

- Each family has one constructor: `Mamba1::zero_cache(batch, device) -> Mamba1Cache`,
  `Mamba2::zero_cache(batch, device) -> Mamba2Cache` and
  `Mamba3::zero_cache(batch, device) -> Mamba3SingleSsdCache`.
- A caller that needs a fresh double-SSD cache converts it with `.into()`. A fresh cache
  is at a call boundary, so the move is lossless (ADR-0003).
- Each fresh cache of the crate comes from these constructors. This includes:
  - the inline builders of `forward` and `step`,
  - the origin of Mamba-2,
  - the `fresh` closure of the plant frame,
  - the `Block` adapters, which call `zero_cache` once for each slot,
  - the bench helper, which builds the block from its config.
- The 8 cache config types are gone, with `new_from_block_config` and their prelude
  re-exports.
- The crate goes from 0.76.0 to 0.77.0 in this commit. The commit message states two
  breaks:
  - the deleted cache configs,
  - the break of ticket 05, which had no bump: the 5 deleted marker traits, and the SSD
    ops that take `OpRestarts` and `OpSeeds`.

**Desired behaviour, Part 2 (one `TapFifo`, required):**

- `TapFifo` holds the tap FIFO (`GLOSSARY.md`), oldest first:
  - `b_bumhr`, shape `[batch, tap_slots, mimo_rank, nheads, state_rank]`,
  - `x_buhp`, shape `[batch, tap_slots, nheads, per_head_dim]`.
- Both Mamba-3 cache types have `tap_fifo: Option<TapFifo>`. It is `None` under
  `TapPattern::None`.
- `TapFifo` owns its layout:
  - its zeros, its `sanity` and its part of the `CacheTensors` traversal,
  - the docs of the slot order and of the decay pre-scale of `x`.
- `Mamba3::zero_tap_slots` and `save_tap_slots` return `Option<TapFifo>`. Each reader
  takes one `TapFifo`. No code checks that two tap tensors are both present or both
  absent.
- The masses and the tap terms stay in each pathway (ADR-0007). The row-end read inside
  `save_tap_slots` (`window`, `last_origin`) does not change, because ticket 07 owns it.
- The hand-written hop in the `Block` adapters follows the new field. Ticket 11 deletes
  it.
- Every doc that names `k_state_bumhr` or `v_state_buhp` names the new identifiers.
  - The "Tap cache" row of `docs/source-terms.md` names `TapFifo`, `b_bumhr` and `x_buhp`.
    `k_state` and `v_state` stay in that file only as the words of the official code.
  - A doc that says "tap slots" for the whole FIFO says "tap FIFO". "Slot" stays for one
    position.

**Desired behaviour, Part 3 (one frame cache, an experiment):**

Try these forms in this order. Keep the first one that meets the conditions below.

1. **A field group:** `Mamba3FrameCache` holds the frame cache (`GLOSSARY.md`):
   `tap_fifo`, `rotation`, `log_precision_bh` and `tropical_bh`. It derives `Module`, as
   the caches do today.
   - Both Mamba-3 cache types have `ssm_bhpr` and `frame: Mamba3FrameCache`.
   - The `From` impls move these two fields. The frame cache has one `sanity` and one
     traversal, and both cache types use them.
   - Test lines change from `cache.tropical_bh` to `cache.frame.tropical_bh`. The
     maintainer accepts that change.
2. **A generic struct**, if the nested `#[derive(Module)]` does not compile:
   - One struct, generic over a pathway marker, replaces the two cache structs.
     `Mamba3DoubleSsdCache` and `Mamba3SingleSsdCache` are the aliases of its two
     instantiations. They stay distinct types, so a chunked pass cannot mix them
     (ADR-0003).
   - The `From` impls become one re-tag. The doc of `ssm_bhpr` gives both meanings: the
     state and the accumulator.
   - If `#[derive(Module)]` rejects the marker, and no code needs `Module` on a Mamba-3
     cache, the struct derives only `Clone` and `Debug`.
   - `Mamba3FrameCache` does not exist. The **Frame cache** term stays in
     `GLOSSARY.md`, because it names the fields that the plant frame writes.
3. **A revert**, if form 2 needs a change in Burn or in burn-stack. Write the failed
   condition in this ticket, with the short form of the compiler error. Both outcomes
   meet this brief.

Keep a form only if all of these conditions hold:

- `cargo check` and `cargo doc --all --no-deps` give no warnings.
- All tests pass, with no change to an expected value or a tolerance.
- Burn and burn-stack do not change.

The plant frame keeps the double-SSD cache type in its signature in all three forms.

**Also in this ticket:** `TestCache::map` in the packing tests calls
`CacheTensors::zip_tensors`, because a map is a zip with the clone. `TestCache::visit`
stays.

**Constraints:**

- Part 1, Part 2 and Part 3 are separate commits, in this order. A revert of Part 3 does
  not touch Parts 1 and 2. The change of `TestCache` goes into a commit before Part 3.
- burn-stack and the pin do not change. `zero_caches_3d` and `zero_caches_2d` stay, and
  ticket 11 replaces them.
- No tensor op changes. The fresh caches hold the same tensors with the same values.

**Acceptance criteria:**

- [x] `rg 'CacheConfig|CachesConfig'` over `src`, `examples`, `benches`, `docs`, `info`
      and the Markdown files at the repo root finds nothing.
- [x] For a missing cache, the `forward`, `step` and plant frame of each family call
      the `zero_cache` of the family. Only `zero_cache` and the helpers that it calls
      build the tensors of a fresh cache.
- [x] `rg 'k_state_bumhr|v_state_buhp|present or absent together'` over the same paths
      finds nothing.
- [x] Part 3 keeps form 1 or form 2 and meets the three conditions. Or Part 3 is
      reverted, and the ticket states the failed condition.
- [x] `cargo test --lib -- --test-threads=1` passes, with no change to an expected value
      or a tolerance.
- [x] `./scripts/check.sh` passes.
- [x] `Cargo.toml` has the version 0.77.0 from the Part 1 commit onward.
- [x] The docs describe the code as it is:
  - the module headers of the cache files,
  - the conversion note of `src/mamba3/cache.rs` and the header of the plant frame,
  - ADR-0003, if form 2 makes the `From` impls one re-tag,
  - `examples/README.md` and the File Map.

**Benches:** none. No tensor op changes.

**Out of scope:**

- The backend hop and `zero_caches_3d`/`zero_caches_2d`: ticket 11, after burn-stack
  ticket 08.
- The inherent slot methods of the `…Caches` types: ticket 11.
- The row-end read (`window`, `restart_window`, `last_origin`): ticket 07.
- A narrower signature of the plant frame.
- The `…Caches` collection types and the `Mamba3Caches` enum.

### Implementation state

**Commits:** four. The base is `6e7a0082`.

1. `b996a1a5`: Part 1, one `zero_cache` per family, and the version 0.77.0.
2. `f5f9a3e0`: Part 2, one `TapFifo`.
3. `54a4c3a5`: `TestCache::map` through `CacheTensors::zip_tensors`.
4. The next commit: Part 3, form 1. It holds the fixes of the review.

**Part 1:** `Mamba1::zero_cache`, `Mamba2::zero_cache` and `Mamba3::zero_cache` are in the
`cache.rs` of each family. `Mamba3::zero_cache` returns a `Mamba3SingleSsdCache`. The plant
frame and the bench helper convert it with `.into()`. The bench helper builds the block of
its config for the shapes.

**Part 2:** `TapFifo` is in `src/mamba3/cache.rs`. `TapFifo::newest(slots)` gives the prefix
of a tap, so both double-SSD readers take one FIFO. `TapFifo::zeros` is `pub(crate)`, and
`Mamba3::zero_tap_slots` is its public entry. The test labels "k_state" and "v_state" are
"tap FIFO B" and "tap FIFO x".

**Part 3 keeps form 1. All three conditions hold.**

1. `cargo check` (all targets, and each family alone) and `cargo doc --all --no-deps` give
   no warnings.
2. `cargo test --lib` gives 390 passed, 0 failed and 4 ignored. This is the count of the
   base. `cargo test --examples` passes. No expected value or tolerance changed.
3. Burn and burn-stack did not change. The pin did not move.

`Mamba3FrameCache` is in `src/mamba3/cache.rs`, with one `sanity` and one traversal. Both
cache types are `{ ssm_bhpr, frame }`, and each `From` impl moves these two fields. ADR-0003
does not change, because form 2 did not happen. `plant_tail` writes the whole frame cache in
one struct literal. No code between `positive_tail` and that literal reads the frame cache.

**Review findings that did not change the code:**

- `Mamba3::zero_tap_slots` and `save_tap_slots` keep their names, as the brief says. Each
  name uses "tap slots" for the whole FIFO, which `GLOSSARY.md` avoids. A rename is a
  follow-up. Ticket 07 owns `save_tap_slots`.
- The two `CacheTensors` impls of the Mamba-3 cache types have the same two-line body. Each
  zips `ssm_bhpr` and calls the frame traversal.
- The three `make_zero` helpers of the adapters stay. Ticket 11 replaces them with
  `Block::zero_cache`.
- The "Tap cache" row of `docs/source-terms.md` has the concept name "The cached earlier
  samples (**Tap FIFO**)", because `GLOSSARY.md` avoids "tap cache".

**Benches:** none. No tensor op changes.
