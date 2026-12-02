# 20: The tests of the tap pattern move to `tap_pattern/tests.rs`

Status: resolved

Blocked by: None

From the architecture review of 2026-11-16. Line numbers are those of commit
`7807d31b`.

**Files:** `src/mamba3/tap_pattern.rs:363-1436`.

**Problem:** `tap_pattern.rs` holds its tests inline: a `mod tests { … }` of about
1070 lines with 24 tests, in a file of 1436 lines. The File Map rule of `CLAUDE.md`
puts the tests of `x.rs` in `x/tests.rs`. A reader of the tap pattern loads the tests
with it.

**Direction:** Move the module to `src/mamba3/tap_pattern/tests.rs`, with no change to
a test. `tap_pattern.rs` keeps `#[cfg(all(test, feature = "_dev-test"))] mod tests;`.

**Cost:** None in production. The coverage gate of `docs/agents/testing.md` must show
no lost condition.

## Triage notes

**Checks against the code** (at `88788f8e`):

- `src/mamba3/tap_pattern.rs` has 1436 lines. Line 363 is
  `#[cfg(all(test, feature = "_dev-test"))]`. Line 364 opens `mod tests {`, and line
  1436 closes it. The module has 24 `#[test]` functions.
- No other file of `src/` has an inline `mod tests { … }`. In `src/mamba3/`,
  `plant_frame.rs` and `helpers.rs` use `mod tests;`. Their tests are in
  `plant_frame/tests.rs` and `helpers/tests.rs`.
- `src/mamba3/tap_pattern/` does not exist. No file of the repo names
  `tap_pattern::tests` or a line number of `tap_pattern.rs`.
- Each line of the module body (lines 365–1435) is empty or starts with 4 spaces. The
  body has no raw string, no line continuation and no line of only spaces. So when the
  move deletes 4 spaces of indent, it changes only whitespace.
- `../burn-stack/scripts/coverage.py` does not count a test file: a `tests.rs`, or a
  file in a `tests/` directory. The inline module is in neither, so the report counts
  it as code of `src/`. After the move, its items leave the report, and the compare
  shows them as changed, not as lost. So the gate "no lost condition" applies to lines
  1–362, which the move does not change. The totals of the crate change.
- The File Map rule "A directory `x/` next to a file `x.rs` holds only the `tests.rs` of
  `x.rs`" covers the new file. The File Map has no line for `plant_frame/` or
  `helpers/`. So the File Map does not change.

## Agent brief

**Category:** enhancement

**Summary:** Move the inline test module of `src/mamba3/tap_pattern.rs` to
`src/mamba3/tap_pattern/tests.rs`, with no change to a test.

**Current behaviour:**

- `src/mamba3/tap_pattern.rs` holds its 24 tests inline, in lines 363–1436 of its 1436
  lines.

**Desired behaviour:**

- `src/mamba3/tap_pattern.rs` has lines 1–363 of the old file, then one line
  `mod tests;`. Line 363 is the `#[cfg(all(test, feature = "_dev-test"))]` attribute.
- `src/mamba3/tap_pattern/tests.rs` has the body of the old module (lines 365–1435),
  with 4 spaces of indent deleted from each line. It has no other line. The second
  commit of "Decision of the maintainer" under **Comments** then changes only comment
  lines.
- The path of each test stays `mamba3::tap_pattern::tests::<name>`.

**Constraints:**

- Write the two files with the Write tool. `CLAUDE.md` forbids a write through
  `sed -i` or a heredoc.
- Do not change a test, a helper or a `use` line of the module. The move commit
  changes no comment. A second commit changes only the comments that the prose check
  of `scripts/check.sh` needs (see "Decision of the maintainer" under **Comments**).
- Do not change lines 1–363 of `tap_pattern.rs`.
- Do not add a header to `tests.rs`. The `tests.rs` files of `plant_frame/` and
  `helpers/` have no header.

**Acceptance criteria:**

- [ ] At the move commit, this command prints nothing. At the last commit, it shows only
      comment lines (see "Decision of the maintainer" under **Comments**):
      `diff <(git show 88788f8e:src/mamba3/tap_pattern.rs | sed -n '365,1435p' | sed 's/^    //') src/mamba3/tap_pattern/tests.rs`
- [ ] This command prints nothing:
      `diff <(git show 88788f8e:src/mamba3/tap_pattern.rs | sed -n '1,363p') <(sed -n '1,363p' src/mamba3/tap_pattern.rs)`
- [ ] `tap_pattern.rs` has 364 lines, and line 364 is `mod tests;`.
- [ ] `cargo test --lib tap_pattern::tests:: -- --list` lists 24 tests.
- [ ] `cargo test --lib -- --test-threads=1` passes.
- [ ] `./scripts/check.sh` passes.
- [ ] `python3 ../burn-stack/scripts/coverage.py . --base 88788f8e` shows no lost
      condition. The base build takes some minutes, so run it in the background. Copy
      its lost items into a **Coverage result** under `## Comments`. If the box skips
      the coverage, write that in the **Coverage result**.

**Benches:** none. The move changes no production code.

**Out of scope:**

- A change to a test, or a new test.
- Ticket 21 (`21-block-spec.md`), which also touches `tap_pattern_spec`.
- A change to `../burn-stack/scripts/coverage.py`, for example to skip an inline test
  module.

## Comments

### Implementation state

**Decision of the maintainer:** the prose check of `scripts/check.sh` compares the hard
STE violations of each changed file with its copy on `origin/main`. A new file starts at
0. The exact move took 25 hard violations from `tap_pattern.rs` to `tests.rs`: the old
file had 35, and the two files now have 10 and 25. All 25 are sentences over the cap of
25 words. The maintainer chose two commits:

1. `f272fcac` is the exact move. At this commit, the two `diff` commands of the
   acceptance criteria print nothing.
2. The second commit splits those 25 sentences in the comments of `tests.rs`. It
   changes no code line and no test message. This command prints nothing:
   `diff <(git show f272fcac:src/mamba3/tap_pattern/tests.rs | grep -v '^\s*//') <(grep -v '^\s*//' src/mamba3/tap_pattern/tests.rs)`

**Acceptance criteria:**

1. Both `diff` commands print nothing at `f272fcac`. At the last commit, the second one
   still prints nothing. The first one shows only the comment lines of the second
   commit.
2. `tap_pattern.rs` has 364 lines, and line 364 is `mod tests;`.
3. `cargo test --lib tap_pattern::tests:: -- --list` lists 24 tests.
4. `cargo test --lib -- --test-threads=1` gives 308 passed, 0 failed and 3 ignored. The
   base gives the same counts.
5. `./scripts/check.sh` passes at the last commit.

**Coverage result:** `python3 ../burn-stack/scripts/coverage.py . --base 88788f8e` gives
0 lost lines, 0 lost branches and 0 lost conditions. The lines of `src/` go from 7898 to
7182: the 716 covered lines of the moved module are on deleted lines, so they show as
changed. The branches (189 of 216) and the conditions (82 of 108) do not change.

**Review findings that changed the comments or the ticket:**

- The split of the `two_tap_patterns_actually_spend_their_second_tap` doc dropped a
  "must". The two two-tap members "must also differ from each other", as the assert
  says.
- The doc of `lattice_multi_chunk_matches_step` has two paragraphs. It had 8 sentences
  in one paragraph.
- The doc of `tap_slots_follow_the_lag` uses **Tap FIFO**, not "tap buffer".
- The MIMO doc of the lattice uses "correction band", as `token_band.rs` does, not "band
  correction".
- Two smaller fixes:
  - "In each," starts the invariant of the section comment of the lattice.
  - The doc of `the_lag_u_patterns_are_the_carry_over_at_one_micro_step` has "the
    two-tap members" as its subject.
- **Desired behaviour** and the first acceptance criterion point to the decision.

**Benches:** none. No production code changes.
