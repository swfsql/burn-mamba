# 22: The scan options are an SSD path and a chunk length

Status: resolved

Blocked by: None

From the architecture review of 2026-11-16. Line numbers are those of commit
`7807d31b`.

**Files:** `src/mamba3/ssd_path.rs:30-155`, `src/mamba2/ssd/ssd_path.rs:19-30`,
`src/family/mod.rs:82-112`, `src/family/adapters.rs` (the two `reset_align`).

**Problem:** `Mamba2SsdPath` and `Mamba3SsdPath` each have three variants with the
same payload: `Minimal(Option<usize>)`, `Serial(Option<usize>)` and
`SerialRecalculated(Option<usize>)`. That is a product written as a sum. So
`chunk_len()` matches all three variants to read one field, and a test passes a
variant as `fn(Option<usize>) -> Mamba3SsdPath` to set the chunk length
(`src/family/tests/block_contract.rs`, `m3_path`).

**Direction:** A struct with two fields: the kind (`Minimal`, `Serial`,
`SerialRecalculated`) and the chunk length. Ticket 18 then adds the pathway as a third
field of the Mamba-3 struct.

**Cost:** A break of the public API at each site that names a variant: the examples
(`--ssd-path`), the tests and the benches. The change is mechanical. Do it with
ticket 18, or directly before it, so that the callers change one time.

## Triage notes

**Checks against the code** (at `2fc34c38`):

- The problem is real. Each variant of `Mamba2SsdPath` and `Mamba3SsdPath` holds only
  an `Option<usize>`. Each `chunk_len()` matches all three variants. The two
  `reset_align` match only on `Minimal`. `m3_path` takes
  `fn(Option<usize>) -> Mamba3SsdPath`.
- The variants appear 146 times in 43 files. Of these, 33 are in the tests of the
  single-SSD pathway, and about 20 are in the examples.
- The benches use only `::default()`, so they do not break. The **Cost** line above is
  wrong on this point.
- `default_optimal_from_block` has no callers in either family.
- The module header of `src/mamba3/ssd_path.rs` says that the path converts into the
  path types of the pathways with `From`. No such `From` impl exists.
- `GLOSSARY.md` defines **SSD path** as the method alone. Its heading "Mamba-3 options"
  holds the options of the architecture in `Mamba3Config`, for example MambaProduct and
  MIMO. These options change the values.
- `#[derive(Config)]` of burn gives `new(..)` with the required fields. It also gives a
  `with_x(..)` for each `Option` field and for each field with
  `#[config(default = …)]`. The `with_x(..)` takes the type of the field. The derive
  also gives serde, `Clone`, `Display` and `Config`, but no `Default` and no `Debug`.
  On an enum, it copies the variants with their `#[cfg]`, as `MambaBlockConfig` uses
  it.
- A test matches the panic message of a wrong family:
  `#[should_panic(expected = "the SSD path family does not match the block")]`.
- `cargo test --lib -- --list` lists 311 tests.

**Decisions of the maintainer** (a grilling session):

1. The enum keeps the term **SSD path**. The struct takes the new term **Scan
   options**, which is in `GLOSSARY.md` now.
2. One enum `SsdPath` serves Mamba-2 and Mamba-3. Each family keeps its own struct,
   because the default chunk lengths of the two families are different.
3. This ticket lands alone, before ticket 18. Ticket 18 then adds the pathway as a field
   with a default, so it does not change the callers of this ticket again.
4. Both `default_optimal_from_block` helpers go.
5. The structs are `Mamba2ScanOptions` and `Mamba3ScanOptions`, and the family enum is
   `MambaScanOptions`. The name `…Options` alone reads as the "Mamba-3 options" of the
   glossary.
6. The structs and the family enum derive `Config`. `SsdPath` derives serde, as
   `RotationKind` does. A user of the library can save the scan options, and can always
   select other ones.
7. The flags of the examples can change. Their docs change with them. Notes and scripts
   under a `tmp/` directory do not change.
8. The input bundles take only the enum.
9. No new test, and no bench gate.
10. The structs go into modules named `scan_options`.

## Agent brief

**Category:** enhancement

**Summary:** One enum `SsdPath` gives the SSD path of Mamba-2 and Mamba-3. The scan
options of each family are a struct with two fields: the SSD path and the chunk length.

**Current behaviour:**

- `Mamba2SsdPath` and `Mamba3SsdPath` are enums with three variants. Each variant holds
  the same optional chunk length. The family enum `MambaSsdPath` holds one of them, or
  nothing for Mamba-1.
- Each one is the `Block::Options` of its block. The `forward` calls of the blocks take
  it, and `reset_align` reads its variant.
- `run` of the input bundles `Mamba2SsdInput`, `Mamba3SingleSsdInput` and
  `Mamba3DoubleSsdInput` takes the path type, but it reads only the variant.
- The examples tiny-stories and hnet-stories parse `--ssd-path <p>[:<l>]` into a
  `Mamba3SsdPath`. hnet-stories also has `--main-ssd-path`.

**Desired behaviour:**

- Each call computes the same values as before. Only the types, the names, the flags
  and the docs change.
- The types and the names are those of **Key interfaces**.

**Key interfaces:**

- **`crate::ssd_path::SsdPath`**, a new enum:
  - The variants are `Minimal`, `Serial` and `SerialRecalculated`. The default is
    `SerialRecalculated`.
  - It derives `Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize,
    serde::Deserialize`.
  - It exists when `mamba2` or `mamba3` is on, as `standard_ssd` does.
  - The doc of each variant joins the docs of the two old variants. It cites the
    functions of both families.
  - Each prelude that exports an old enum exports `SsdPath`.
- **`mamba2::scan_options::Mamba2ScanOptions`** and
  **`mamba3::scan_options::Mamba3ScanOptions`**, structs with
  `#[derive(Config, Debug)]`:
  - The field `pub ssd_path: SsdPath` is required. So the constructor is
    `new(ssd_path)`.
  - The field `pub chunk_len: Option<usize>` gets `with_chunk_len(Option<usize>)` from
    the derive. `None` gives the optimal chunk length of the block, as today.
  - A manual `impl Default` returns `Self::new(SsdPath::default())`.
  - `optimal_chunk_len` and `chunk_len_or_optimal` keep their signatures and their
    math.
  - `chunk_len()` and `default_optimal_from_block` go.
  - A call reads `Mamba3ScanOptions::new(SsdPath::Serial).with_chunk_len(Some(64))`.
  - The header of `mamba3::scan_options` has no sentence about `From` conversions.
  - The four tests of the chunk-length schedule go with the Mamba-3 struct.
- **`family::MambaScanOptions`**, the new name of `MambaSsdPath`:
  - It derives `Config` and `Debug`, as `MambaBlockConfig` does.
  - The variants are `Mamba1`, `Mamba2(Mamba2ScanOptions)` and
    `Mamba3(Mamba3ScanOptions)`. `mamba2_default()` and `mamba3_default()` stay.
  - If the derive does not compile on this enum, keep `#[derive(Debug, Clone)]`. Write
    the reason under `## Comments`.
- **`Block::Options`** of `Mamba2`, `Mamba3` and `MambaBlock` are these three types.
  Each `reset_align` compares `options.ssd_path == SsdPath::Minimal` and has no
  `match`.
- **`run`** of `Mamba2SsdInput`, `Mamba3SingleSsdInput` and `Mamba3DoubleSsdInput`
  takes `ssd_path: SsdPath` by value. `Mamba2SsdInput`, its `run` and its agreement
  tests stay in `mamba2::ssd::ssd_path`. The two Mamba-3 modules `…::ssd::ssd_path`
  keep their names.
- **Names:**
  - An identifier that holds a whole scan options value is `scan_options`, or it ends
    in `scan_options`. An identifier that holds only an `SsdPath` is `ssd_path`.
  - This rule covers the parameters of each `forward` and the fields of the example
    runs, for example `Run::ssd_path` and the `paths` pair of hnet-stories. It also
    covers the extractors of `MambaBlock` and the helper `m3_path` of the block
    contracts. That helper takes an `SsdPath`.
  - The panic of a wrong family says "the family of the scan options does not match
    the block". Its `should_panic(expected = …)` changes with it.
- **Flags of the examples:**
  - `--ssd-path <p>` takes `recalc` (the default), `serial` or `minimal`.
    `parse_ssd_path` returns `SsdPath`.
  - `--ssd-chunk-len <l>` sets the chunk length, in write positions. A value below 1
    is an error, as `:0` is today. With no flag, the shape of the block gives the
    chunk length.
  - In hnet-stories, `--main-ssd-path` and `--main-ssd-chunk-len` set the main stack.
    Each one defaults to the value of the stages.
  - The help strings, the README tables, `examples/README.md` and the docs of the
    fields describe the new flags.
- **Docs:**
  - The docs say "scan options" for the struct, and "SSD path" only for the enum.
  - The README links point to the new rustdoc pages.
  - The File Map has a line for `ssd_path.rs` under `src/`, and a line for
    `scan_options.rs` under `mamba2/` and under `mamba3/`.
  - `docs/agents/testing.md` gives the new path of the tests of the chunk-length
    schedule.
  - `info/mamba-3/architecture-deltas.md` uses the new constructor.

**Constraints:**

- Do not change a value. Do not add a test. Do not change an expected value or a
  tolerance. A test changes only where it names a renamed item.
- The names of the block-contract settings print the struct through `{:?}`. No
  assertion reads these names.
- The `Cargo.toml` version goes to 0.84.0 in the first commit that breaks the public
  API. The commit message states the break.
- Do not change burn-stack. The pin stays.
- The prose check of `scripts/check.sh` gives a new file a baseline of 0 hard
  violations. The moved docs go into new files, so split each moved sentence that is
  over the cap. Ticket 20 had the same case.

**Acceptance criteria:**

- [x] This command finds nothing:
      `rg -w 'Mamba2SsdPath|Mamba3SsdPath|MambaSsdPath|default_optimal_from_block' --glob '!**/tmp/**' --glob '!.scratch/**'`
- [x] This command finds nothing:
      `rg 'mamba3::ssd_path|mamba3/ssd_path' --glob '!**/tmp/**' --glob '!.scratch/**'`
- [x] This command finds nothing:
      `rg -e 'PATH\[:L\]' -e '<p>\[:<l>\]' -e '--ssd-path [a-z]+:' --glob '!**/tmp/**' --glob '!.scratch/**'`
- [x] `rg 'fn\(Option<usize>\)' src` finds nothing.
- [x] `cargo test --lib -- --list` lists 311 tests. The four tests of the chunk-length
      schedule are under `mamba3::scan_options::tests::`. (There are seven: see
      `## Comments`.)
- [x] `cargo test --lib -- --test-threads=1` passes. It gives the same counts of passed
      and ignored tests as the base `2fc34c38`.
- [x] `cargo test --examples -j 1 -- --test-threads=1` passes.
- [x] `./scripts/check.sh` passes.
- [x] `python3 ../burn-stack/scripts/coverage.py . --base 2fc34c38` shows no lost
      condition. The moved code shows as changed. The base build takes some minutes, so
      run it in the background. Copy its lost items into a **Coverage result** under
      `## Comments`.
- [x] `Cargo.toml` has version 0.84.0.

**Benches:** none. No tensor op changes.

**Out of scope:**

- The pathway and the Mamba-3 cache types: ticket 18. ADR-0003 stays.
- The learnable initial state: ticket 19. Only the docs that name an old type change.
- The options as a setting of the block, and `Block::Options` of burn-stack: burn-stack
  ticket 16.
- A save of the scan options in the run record of an example. The words "Not
  persisted" stay in the tiny-stories README.
- The notes and the scripts under a `tmp/` directory.
- A change to `optimal_chunk_len`, or to a default chunk length.

## Comments

### Implementation state

**Differences from the brief:**

- **Seven schedule tests, not four.** The base `2fc34c38` has seven tests under
  `mamba3::ssd_path::tests::`. All seven move to `mamba3::scan_options::tests::` with
  `git mv`. The count of lib tests stays at 311.
- **`MambaScanOptions` derives `Config` and `Debug`.** The derive compiles with each
  family alone, so the fallback to `#[derive(Debug, Clone)]` was not necessary.
- **Names.** The rule of **Names** covers each identifier that names a path: `ssd_path`,
  `path`, `paths`, `path_*` and `*_path` become `scan_options`, or end in
  `scan_options`, when they hold whole scan options. Three groups stay:
  - The `options` parameters of the `Block` impls, and of the generic helpers of
    `benches/layer.rs`. They hold a `Block::Options`, and they keep the name of the
    trait of burn-stack.
  - Short clone names in the tests, for example `pd_a`, `ps_a` and `single_ssd_b`. They
    do not name a path.
  - `run_path` of the agreement tests. It takes an `SsdPath`, as `run` does.
- **More renames.** These names name the old concept, so they change too:
  - `MambaBlockConfig::default_ssd_path` becomes `default_scan_options`.
  - The test `default_ssd_path_fits_the_family_of_the_block` becomes
    `default_scan_options_fit_the_family_of_the_block`.
  - The test `wrong_path_panics` becomes `wrong_scan_options_panic`.
- **The flag `--ssd-chunk-len`.** `examples/common/mod.rs` has a new parser
  `parse_ssd_chunk_len`. It gives the old error message for a value below 1.
- **The coverage base.** The base report comes from a run at `2fc34c38` in the worktree
  `target/coverage-base`, saved with `--save`. The compare reads that report with
  `--base`. The result is the same as `--base 2fc34c38`, and the base ran while the
  change was in progress.

**Checks:**

1. The four `rg` commands find nothing.
2. `cargo test --lib -- --list` lists 311 tests.
3. `cargo test --lib -- --test-threads=1` gives 308 passed, 0 failed and 3 ignored. The
   base gives the same counts.
4. `cargo test --examples -j 1 -- --test-threads=1` passes: 56 passed and 2 ignored.
5. `./scripts/check.sh` passes.
6. `Cargo.toml` and `Cargo.lock` have version 0.84.0.

**Coverage result:** 0 lost lines, 0 lost branches and 0 lost conditions. The lost-items
list of the compare is "None.". 96 covered lines of the base are on changed lines, for
example the moved `chunk_len_or_optimal` and the old `match` of each `reset_align`.

| measure | base `2fc34c38` | working tree |
|---|---|---|
| lines | 7013 of 7182 | 7005 of 7162 |
| branches | 189 of 216 | 193 of 220 |
| conditions | 82 of 108 | 84 of 110 |

**Review findings that changed the work:**

- `examples/tiny-stories/contrast/tests.rs` kept `path` for whole scan options. It
  uses `scan_options` now, as **Names** asks.
- Two sentences of `src/family/tests/block_contract.rs` gave a chunk length to an SSD
  path. They give it to the settings off the default scan options.
- ADR-0007 named the old form `SerialRecalculated(None)`.
- The scan options docs named `forward` as the place that computes the chunk length.
  They name `forward_packed` (Mamba-2) and the packed forward of each pathway
  (Mamba-3).
- `fn m2_scan_options` in the block contracts replaces a closure and a copy of its
  body.
- Smaller fixes:
  - the word "options" in two docs of the examples and in `MambaScanOptions`, which
    collided with the glossary term,
  - a phrasal verb (this ticket at `cce87fe7` quotes it),
  - the number of "scan options" in the `mnist-class` doc,
  - the placeholder of `parse_ssd_path`,
  - the place of the `Config` import,
  - two reflowed README lines.

**Review findings that did not change the work:**

- The three `--ssd-path`/`--ssd-chunk-len` parses of the two CLIs could share a helper.
  hnet-stories takes its `--main-*` defaults from the stages, so a helper would need
  that case too.
- `Mamba3ScanOptions::new(SsdPath::Minimal).with_chunk_len(Some(4))` repeats about 35
  times in the single-SSD tests. A test changes only where it names a renamed item,
  so no local builder replaces it.
- `src/ssd_path.rs` links to the items of both families. With one family alone,
  `cargo doc` warns on these links, as it already warns on `lib.rs`, `mamba2.rs` and
  `family/mod.rs`. No check builds the docs with one family alone.
- `MambaBlockConfig::default_ssd_path` becomes `default_scan_options`. This public
  rename is not in **Key interfaces**, so the commit message names it with the other
  breaks.
