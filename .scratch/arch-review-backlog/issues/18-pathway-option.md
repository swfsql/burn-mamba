# 18: The pathway is an option of the call, not a tag on the cache

Status: resolved

Blocked by: None

From the architecture review of 2026-11-16. Line numbers are those of commit
`7807d31b`. The review compiled nothing.

**Files:** `src/mamba3/cache.rs`, `src/mamba3/double_ssd/cache.rs`,
`src/mamba3/single_ssd/cache.rs`, `src/mamba3/mamba3.rs:1572-1630,1758-1787`,
`src/mamba3/plant_frame.rs:24`, `src/mamba3/ssd_path.rs`,
`src/family/adapters.rs` (`Mamba3Caches::from_slots`),
`src/family/cache_traversal.rs`, `src/family/tests/block_contract.rs:46-48`.

**Problem:** `Mamba3DoubleSsdCache` and `Mamba3SingleSsdCache` have the same fields.
`src/mamba3/cache.rs` says that they have the same values at each call boundary, and
that a cache exists only there. So the cache type holds no state of its own. It only
selects the pathway. The cost of this selector:

- 2 cache structs, the enums `Mamba3Cache` and `Mamba3Caches`, and 8 `From` impls.
- `Mamba3Caches::from_slots` guesses the pathway from slot 0.
- The origin of a packed call converts to the pathway of the cache.
- `plant_frame.rs:24` already uses one cache type for both pathways, and single-SSD
  converts at its entry and at its exit.
- `step` runs the double-SSD recurrence for both variants.
- The header of `src/family/tests/block_contract.rs` records a limit: "No contract
  starts from a double-SSD cache", so "no setting reaches the double-SSD pathway".
- More than ten tests call `.single_ssd().expect(…)` on a returned cache.

**Direction:** One `Mamba3Cache` struct (`ssm_bhpr` and the frame cache).
`Mamba3SsdPath`, the `Options` of the block, holds the pathway beside the SSD path.
The block contracts get settings for double-SSD. The default stays single-SSD.

**ADR:** This contradicts ADR-0003 ("selected by the cache type"). The ADR protects
against a mix of the two accumulators in the middle of a sequence. No cache exists in
the middle of a sequence, so a caller cannot reach that mix. The two pathways stay.
If the user agrees, a new ADR supersedes ADR-0003.

**Cost:** A break of the public API (the cache types and `Mamba3SsdPath`). Saved
caches are run-time state, so no record changes.

**Related:** Ticket 22 gives `Mamba3SsdPath` the struct form, which has a place for
the pathway. `../burn-stack/.scratch/arch-review-backlog/issues/12-one-cache-stack.md`
is smaller after this ticket.

## Triage notes

**Checks against the code** (at `cce87fe7`):

- Each claim of **Problem** holds. The two cache types have the fields `ssm_bhpr` and
  `frame`. `src/mamba3/cache.rs` has the 8 `From` impls: 4 put a cache in its enum, and
  4 convert between the pathways. With the two cache stacks, the types are 4 structs
  and 2 enums, not 2 structs.
- `Mamba3Caches::from_slots` reads slot 0. It panics when the slots mix the two
  pathways.
- The tests have 13 calls of `.single_ssd()`: 10 in `tap_pattern/tests.rs` and 3 in
  `rotation/tests.rs`.
- No caller can reach the mix that ADR-0003 stops:
  - A cache leaves the block only at a call boundary.
  - A packed reset is a call boundary.
  - A right-padded row keeps its last tap installment in the tap FIFO. So `h'` equals
    the state from the row end on.
- Double-SSD runs each setting that single-SSD runs: each SSD path, the resets of
  `Serial` and `SerialRecalculated`, and each rotation kind. So the comment "every
  rotation kind runs on it" in `Mamba3::forward_packed` is wrong.
- Only the tests of the crate call the pathway functions, with about 140 calls. No
  bench and no example calls them. No example selects double-SSD.
- The bench `mamba3/siso-double-ssd` has a forward case, a train case and a decode case.
- The pinned burn-stack has no `impl CacheStack for Vec<C>`. The orphan rule stops this
  crate from adding it for `Vec<Mamba3Cache>`. So `Mamba3Caches` stays as a wrapper
  until burn-stack ticket 12.
- The 13 block contracts run on all settings in 1.17 s, about 0.06 s for each setting.
- `cargo test --lib -- --list` lists 311 tests.
- A parity test of single-SSD starts both pathways from one cache
  (`build_cross_caches`). Both pathways give the same output and the same final cache.
- No `.out-of-scope/` directory exists in either repo.

**Decisions of the maintainer** (a grilling session):

1. ADR-0003 changes in place, and no new ADR supersedes it, because a doc describes the
   code as it is now. A **Considered Options** section keeps the rejected design: a
   cache type for each pathway.
2. The enum is `Pathway`, with the variants `DoubleSsd` and `SingleSsd`, in
   `mamba3::scan_options`. The other option enums of Mamba-3 have no `Mamba3` prefix.
3. One struct `Mamba3Cache` serves both pathways. `Mamba3Caches` becomes a `Vec`
   wrapper, as `Mamba2Caches` is. burn-stack ticket 12 deletes it later.
4. The pathway functions become `pub(crate)`. `step_single_ssd` goes.
5. The decode case `mamba3/siso-double-ssd` of the bench goes. Its forward and train
   cases start from no cache. No bench gate.
6. The examples get a flag for the pathway, because they have one flag for each field
   of the scan options.
7. Each Mamba-3 setting of the block contracts, except the untied setting, gets a
   double-SSD twin.
8. One new test checks that `forward` runs the pathway of the scan options.
9. The other tests change only where they name a removed item.
10. The docs say that a cache from one pathway continues its sequence on the other
    pathway. The parity tests already cover this, so no test is new for it.
11. The run records of the examples do not save the pathway.
12. Ticket 19 waits for this ticket, because both change `zero_cache`.
13. burn-stack ticket 12 gets a comment with the names after this ticket.
14. The triage commit gives the new meaning to the glossary entries **Pathway** and
    **Scan options**.

## Agent brief

**Category:** enhancement

**Summary:** The scan options of Mamba-3 select the pathway. One cache type serves both
pathways.

**Current behaviour:**

- `Mamba3Cache` and `Mamba3Caches` are enums with the variants `DoubleSsd` and
  `SingleSsd`. They hold `Mamba3DoubleSsdCache(s)` or `Mamba3SingleSsdCache(s)`. These
  types have the same fields: `ssm_bhpr` and the frame cache `frame`.
- The variant of the cache that the caller gives selects the pathway of
  `Mamba3::forward` and `Mamba3::forward_packed`. No cache selects single-SSD. The
  origin of a packed call converts to the pathway of the cache.
- `Mamba3::step` runs the double-SSD recurrence on both variants.
- `Mamba3::zero_cache` returns a `Mamba3SingleSsdCache`.
- `Mamba3Caches::from_slots` takes the pathway from slot 0.
- No block contract reaches double-SSD.
- The bench builds a double-SSD cache to select double-SSD.

**Desired behaviour:**

- For each pathway, `forward` computes the same values as before with a cache of that
  pathway. `step` computes the same values as before.
- `Mamba3ScanOptions::pathway` selects the pathway of `forward` and `forward_packed`.
  The default is single-SSD.
- `step` has no pathway. It runs the double-SSD recurrence.
- A cache from a forward of one pathway continues its sequence on either pathway.
- The types, the names, the flags and the docs are those of **Key interfaces**.

**Key interfaces:**

- **`mamba3::scan_options::Pathway`**, a new enum:
  - The variants are `DoubleSsd` and `SingleSsd`. The default is `SingleSsd`.
  - It derives `Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize,
    serde::Deserialize`, as `SsdPath` does.
  - The doc of each variant gives its SSD calls and the source that it follows. The doc
    of `SingleSsd` also gives its training memory.
  - The Mamba-3 prelude exports it.
- **`Mamba3ScanOptions`** gets a third field, `pub pathway: Pathway`, after `chunk_len`,
  with `#[config(default = "Pathway::SingleSsd")]`:
  - `new(ssd_path)` does not change. The derive gives `with_pathway(Pathway)`.
  - `Default` stays `Self::new(SsdPath::default())`.
  - A call reads
    `Mamba3ScanOptions::new(SsdPath::Serial).with_pathway(Pathway::DoubleSsd)`.
- **`mamba3::cache::Mamba3Cache`**, a struct with `#[derive(Module, Debug)]`:
  - Its fields are `pub ssm_bhpr: Tensor<4>` and `pub frame: Mamba3FrameCache`.
  - The doc of `ssm_bhpr` says that it holds the state at a call boundary. There, the
    accumulator of single-SSD equals the state.
  - It has `sanity()`, as each old struct has.
- **`mamba3::cache::Mamba3Caches`**, a struct `{ pub caches: Vec<Mamba3Cache> }`. It has
  the form of `Mamba2Caches`. Its `CacheStack` impl and its cache traversal also have
  the form of those of `Mamba2Caches`.
- **These items go:**
  - The enums `Mamba3Cache` and `Mamba3Caches`. The new structs take their names.
  - `Mamba3DoubleSsdCache`, `Mamba3DoubleSsdCaches`, `Mamba3SingleSsdCache` and
    `Mamba3SingleSsdCaches`, with the `cache` module of each pathway.
  - The 8 `From` impls, and the unwraps `double_ssd()` and `single_ssd()`.
  - `step_single_ssd`.
- **`Mamba3::zero_cache`** returns `Mamba3Cache`.
- **`Mamba3::forward`, `Mamba3::forward_packed` and `Mamba3::step`** keep their
  signatures, with the struct `Mamba3Cache`. `forward_packed` matches on
  `scan_options.pathway`, and `origin` needs no conversion. `step` calls
  `step_double_ssd`.
- **These become `pub(crate)`:** `forward_double_ssd`, `forward_double_ssd_packed`,
  `forward_single_ssd`, `forward_single_ssd_packed` and `step_double_ssd`. They take
  and return `Mamba3Cache`. A public rustdoc that links to one of them links to
  `forward` or `forward_packed`, or names it in prose.
- **The block contracts:**
  - Each Mamba-3 setting, except the untied setting, has a double-SSD twin. A twin has
    the same config, and the same scan options with `Pathway::DoubleSsd`. So
    `mamba3_settings` gives 23 settings.
  - The `MambaBlock` settings do not change.
  - The header lists the twins. The bullet of "The limits" about double-SSD goes.
- **The new test `forward_runs_the_pathway_of_the_scan_options`**, with the other
  Mamba-3 tests:
  - The block has a β tap (the default tap pattern). The input has more than one chunk.
  - A precondition: the outputs of `forward_double_ssd` and `forward_single_ssd` differ
    in at least one element. If they do not, the test panics. Its message says that
    the input cannot tell the two pathways apart.
  - `forward` with `Pathway::DoubleSsd` gives exactly the output and the final cache
    of `forward_double_ssd`. `forward` with `Pathway::SingleSsd` gives exactly those of
    `forward_single_ssd`. "Exactly" is a difference of 0.
- **The capture tests:**
  - `pathway_mismatch_panics` goes.
  - `two_caches` and its loop have no double-SSD case, because `step` has no pathway.
  - The header has no sentence about a double-SSD cache.
- **The benches:**
  - The decode case `mamba3/siso-double-ssd` goes.
  - The forward and train cases `mamba3/siso-double-ssd` keep their names. They give no
    cache, and their scan options have `Pathway::DoubleSsd`.
  - The helper `double_ssd_cache` goes. The docs of the runners have no sentence about
    a double-SSD cache.
- **The flags of the examples:**
  - tiny-stories and hnet-stories get `--pathway <p>`, with `single` (the default) or
    `double`. A parser `parse_pathway` in the common module of the examples returns
    `Pathway`. It has the form of `parse_ssd_path`.
  - hnet-stories also gets `--main-pathway` for the main stack. Its default is the
    value of the stages, as for `--main-ssd-path`.
  - The help strings, the README tables, `examples/README.md` and the docs of the
    fields describe the flags.
- **ADR-0003** changes in place:
  - The title is "Two Mamba-3 pathways, selected by the scan options".
  - The body gives the two pathways and the reason that both stay. The scan options
    select the pathway, and the default is single-SSD.
  - One cache type serves both pathways, because a cache exists only at a call
    boundary, where the accumulator equals the state. So a cache continues its
    sequence on either pathway.
  - **Considered Options**: a cache type for each pathway. It stops a mix of the two
    accumulators in the middle of a sequence, but no caller can reach that mix. It
    costs a guess of the pathway in `from_slots`, the `From` conversions, and block
    contracts that cannot reach double-SSD.
  - **Consequences**: `step` runs the double-SSD recurrence for both pathways.
- **The other docs:**
  - ADR-0007: the default scan options give single-SSD. A missing cache does not
    select it.
  - `README.md`: the scan options select the pathway.
  - `docs/source-terms.md`: the rows of the tap FIFO, of the SSD calls and of
    `ssm_state` name `Mamba3Cache` and the scan options. The row of `ssm_state` has no
    difference about two types.
  - Each module header, rustdoc and comment that names the cache variant, the two
    cache types or the selection by a missing cache. These include the headers of
    `mamba3`, `mamba3::cache`, `mamba3::scan_options`, `mamba3::plant_frame` and
    `mamba3::double_ssd`, the docs of `forward`, `forward_packed` and `step`, and the
    comments of the tests.
  - The File Map: `cache.rs` of `mamba3/` holds the cache, not the enum. The lines of
    `double_ssd/` and `single_ssd/` name no cache. The line of `scan_options.rs` gives
    the pathway.
  - `GLOSSARY.md` already has the new meaning. Change it only if a check finds a wrong
    word.

**Constraints:**

- Do not change a value, an expected value or a tolerance. A test changes only where it
  names a removed item, or where it has a double-SSD case of `step`.
- Add only the test of **Key interfaces**.
- The `Cargo.toml` version goes to 0.85.0 in the first commit that breaks the public
  API. The commit message states the breaks.
- Do not change burn-stack. The pin stays.
- The prose check of `scripts/check.sh` compares the hard violations of each changed
  file with `origin/main`. Split each moved sentence that is over the cap.

**Acceptance criteria:**

- [x] This command finds nothing:
      `rg -w 'Mamba3DoubleSsdCaches?|Mamba3SingleSsdCaches?|step_single_ssd|double_ssd_cache|pathway_mismatch_panics' --glob '!**/tmp/**' --glob '!.scratch/**'`
- [x] This command finds nothing:
      `rg -e 'Mamba3Caches?::(DoubleSsd|SingleSsd)' -e '\.(single|double)_ssd\(\)' --glob '!**/tmp/**' --glob '!.scratch/**'`
- [x] This command finds nothing:
      `rg -i -e 'cache variant' -e 'by (the )?cache type' -e '(fresh|missing|no) cache selects' -e 'two cache types' --glob '!**/tmp/**' --glob '!.scratch/**'`
- [x] The pathway modules `mamba3::double_ssd` and `mamba3::single_ssd` have no `cache`
      module.
- [x] `cargo test --lib -- --list` lists 311 tests, and one of them is
      `forward_runs_the_pathway_of_the_scan_options`.
- [x] `cargo test --lib -- --test-threads=1` passes. It gives the same counts of passed
      and ignored tests as the base `cce87fe7`.
- [x] A mutation check: swap the two arms of the pathway `match` of `forward_packed`.
      Then `forward_runs_the_pathway_of_the_scan_options` fails. Undo the swap. Write
      the result under `## Comments`.
- [x] `mamba3_settings` of the block contracts gives 23 settings.
- [x] `cargo test --examples -j 1 -- --test-threads=1` passes.
- [x] The help of tiny-stories (`-- --help`) lists `--pathway`. The help of hnet-stories
      lists `--pathway` and `--main-pathway`.
- [x] `./scripts/check.sh` passes.
- [x] `python3 ../burn-stack/scripts/coverage.py . --base cce87fe7` shows no lost
      condition. The base build takes some minutes, so run it in the background. Copy
      its lost items into a **Coverage result** under `## Comments`.
- [x] `Cargo.toml` has version 0.85.0.

**Benches:** none. No tensor op changes. The forward and train cases of
`mamba3/siso-double-ssd` start from no cache. So they pay the zero-fill of the cache in
the timed region, as each other case does.

**Out of scope:**

- The cache stack as one type of burn-stack: burn-stack ticket 12.
- The learnable initial state in the zero cache: ticket 19.
- The scan options as a setting of the block: burn-stack ticket 16.
- A save of the pathway in the run record of an example.
- A change to the math of either pathway or of `step`.
- The notes and the scripts under a `tmp/` directory.

## Comments

### Names after ticket 22

The maintainer put ticket 22 before this ticket. After ticket 22, the names of this
ticket change:

- `Mamba3SsdPath` is `Mamba3ScanOptions`, in `mamba3::scan_options`. It is a struct
  with `#[derive(Config, Debug)]`, and its fields are `ssd_path: SsdPath` and
  `chunk_len: Option<usize>`. Its constructor is `new(ssd_path)`.
- `MambaSsdPath` is `MambaScanOptions`.
- `GLOSSARY.md` has the term **Scan options**: the SSD path and the chunk length. This
  ticket adds the pathway to that entry.
- A `pathway` field with `#[config(default = …)]` keeps the signature of `new`. So the
  callers of ticket 22 do not change again.
- The examples have one flag for each field: `--ssd-path` and `--ssd-chunk-len`.
  hnet-stories also has `--main-ssd-path` and `--main-ssd-chunk-len`. A flag for the
  pathway changes no other flag.

### Implementation state

**Differences from the brief:**

- **Two wrappers exist only for the tests.** `forward_double_ssd` and
  `forward_single_ssd` (the forms with no resets) are `pub(crate)` and have
  `#[cfg(all(test, feature = "_dev-test"))]`. Only the tests call them, so without the
  gate they warn as dead code. `forward_packed` calls the `_packed` forms, and `step`
  calls `step_double_ssd`. The docs of the two wrappers moved onto the `_packed`
  forms, and the prose that names the forward of a pathway names the `_packed` form.
- **One renamed test keeps the count.** `the_zero_cache_of_mamba3_is_single_ssd`
  matched the removed variant `Mamba3Cache::SingleSsd`. It becomes
  `the_zero_cache_of_mamba3_has_the_mamba3_tag`, and it checks `MambaCache::Mamba3(_)`.
  A deletion would give 310 tests.
- **The conversion tests take the name of continuation.** The four tests
  `cache_conversion_parity*` named the removed `From` conversion. They become
  `cross_pathway_continuation_parity*`, with no value changed. They are the parity
  tests of decision 10.
- **Smaller changes in the tests:**
  - The tests that called `step_single_ssd` call `step`.
  - `src/packing/tests.rs` had a macro for the two old cache types. One direct `impl`
    for `Mamba3Cache` replaces it. The macro `mamba3_fields!` of `src/padding/tests.rs`
    stays, because its uses name no removed item.
- **The bench runners lose their cache parameter.** After the change, no case gives a
  cache. So `run_forward`, `run_train` and `run_step` lose the parameter, and the bench
  header says that `mamba3/siso-double-ssd` has no `step` case.
- **One call in `forward_packed`.** The `match` selects the packed forward of the
  pathway, and one call follows it. The mutation check swaps the two arms of this
  `match`.
- **ADR-0003 has a second consequence.** The block contracts run each `Mamba3`
  setting on both pathways, except the untied setting. The `MambaBlock` settings run
  single-SSD.
- **burn-stack ticket 12 needs no edit.** The triage already gave it the comment of
  decision 13, and that comment matches the code.

**Checks:**

1. The three `rg` commands find nothing. `mamba3::double_ssd` and `mamba3::single_ssd`
   have no `cache` module.
2. `cargo test --lib -- --list` lists 311 tests, and
   `mamba3::single_ssd::single_ssd::tests::forward_runs_the_pathway_of_the_scan_options`
   is one of them.
3. `cargo test --lib -- --test-threads=1` gives 308 passed, 0 failed and 3 ignored. The
   base `cce87fe7` gives the same counts.
4. Red, then green. Before the `match` existed, `forward` ran single-SSD for each call,
   and the new test failed: "DoubleSsd: the output of forward differs by
   0.000000059604645". With the `match`, it passes.
5. **Mutation check:** with the two arms of the pathway `match` of `forward_packed`
   swapped, `forward_runs_the_pathway_of_the_scan_options` fails with the message of
   check 4. With the arms restored, it passes. The check ran on both forms of the
   `match`: one call in each arm, and the selection of the function.
6. A temporary panic printed the names of `mamba3_settings`: 23 settings (1 default,
   10 with short chunks, 11 double-SSD twins, 1 untied). The 13 block contracts pass in
   1.74 s. The panic is gone.
7. `cargo test --examples -j 1 -- --test-threads=1` gives 56 passed and 2 ignored.
8. The help of tiny-stories lists `--pathway`. The help of hnet-stories lists
   `--pathway` and `--main-pathway`.
9. `./scripts/check.sh` passes.
10. `Cargo.toml` and `Cargo.lock` have version 0.85.0.

**Coverage result:** 0 lost lines, 0 lost branches and 0 lost conditions. The
lost-items list of the compare is "None.". 160 covered lines of the base are on
changed lines, for example the `From` impls, the enum arms of the cache traversal and
the old `from_slots`.

| measure | base `cce87fe7` | working tree |
|---|---|---|
| lines | 7005 of 7162 | 6904 of 7017 |
| branches | 193 of 220 | 193 of 220 |
| conditions | 84 of 110 | 84 of 110 |

The base report comes from a run at `cce87fe7` in the worktree `target/coverage-base`,
saved with `--save`. The compare reads that report with `--base`.

**Review findings that changed the work:**

- Stale prose: the header of a test in `src/mamba3/product/tests.rs` named the round
  trip through the double-SSD cache. Some comments of the single-SSD tests named
  "cache forms", "cache semantics" and a different meaning of the accumulator.
- ADR-0003 and the header of the block contracts did not name the `MambaBlock`
  settings, which run single-SSD only.
- The doc of `run_forward` said that the bench builds the cache once. The `cache`
  parameter of the runners had no user.
- An edit took one space from the `--pack-align` help line of tiny-stories.
- The docs of `Pathway` and `Mamba3ScanOptions`: "one SSD call for each tap pattern"
  read as one call per pattern, and one sentence was circular.
- The six arguments of `forward_packed` repeated in both arms of the `match`.
- The case of "double-SSD" and "single-SSD" in the new prose.
- The File Map line of `double_ssd/double_ssd/` said "the step of both pathways".

**Review findings that did not change the work:**

- `Pathway` states its default two times: `#[default]` on the variant and
  `#[config(default = …)]` on the field. **Key interfaces** asks for both.
- The example call of the `Mamba3ScanOptions` doc uses `SsdPath::Serial`. It is the call
  of **Key interfaces**.
- The macro `mamba3_fields!` of `src/padding/tests.rs` serves one type. A test changes
  only where it names a removed item, and its uses name none.
- Other comments of the single-SSD tests say "single-ssd cache". They name the cache of
  a single-SSD forward, so they stay.
