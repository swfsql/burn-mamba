# 14: "In token", not "reset", in the names of two tap patterns

Status: resolved

Blocked by: None

From the triage of ticket 07 (`07-row-end-read.md`). In `../burn-stack/GLOSSARY.md`, a
**Reset** is the mark on the first token of a segment. The tap patterns
`TapPattern::HorizontalReset` and `TapPattern::VerticalPlusHorizontalReset` use "reset"
with another meaning: the lag-1 tap closes at the first micro-step of each token. A
packed Mamba-3 call can use these patterns, so both meanings can apply to the same call.

## Triage notes

**Decisions of the maintainer:**

- Rename the two variants. The new names end in `InToken`: the lag-1 tap stays inside
  the token. The partner variants `HorizontalCarryOver` and
  `VerticalPlusHorizontalCarryOver` keep their names.
- The `reset` ladder of the examples (`examples/reset/`) is out of scope. There, "reset"
  is a symbol of the task that tells the model to forget.

**Checks against the code** (at `40af69da`):

- Both variants are public. `TapPattern` derives `serde::Serialize` and
  `serde::Deserialize`, so the rename also changes the serialized names. No saved config
  in `examples/` or `tmp/` uses the two variants. The repo keeps no compatibility with
  saved configs.
- The module of `TapPattern` names the variants on 35 lines. Two test names use
  `horizontal_reset`. Each other "reset" in that module has the tap meaning. Examples are
  the test constant `RESET_AND_TWO_TAP`, the test variable `reset` and assert messages.
  A section comment and the row label `reset (j ≥ 1)` of the lattice diagram also use it.
- Six other files of `src` name the variants. These are the module header of `mamba3`,
  the doc of `helpers::tap_open_mask` and a comment of the double-SSD forward. The tests
  of `packing`, `padding` and `positive` also name them. Each other "reset" in `src`
  means a segment reset.
- The note `info/mamba-3/trapezoid-as-integration.md` names the variants on 3 lines. Its
  check `scripts/mamba-3/trapezoid_as_integration.py` names them on 5 lines. The check
  also uses "reset" for the tap in local names, comments and labels. Examples are
  `en_reset`, `gam_reset`, `nu_reset`, `lam_reset`, `en_reset_u1`, the suffix `_r` of
  `nu_int_r` and `nu_far_r`, and the `LATTICE` keys `"reset-horizontal (…)"`.
- The check gives 74 passed, 0 failed.
- No example, bench, `README.md`, file of `docs/` or entry of `GLOSSARY.md` names the
  variants.
- `GLOSSARY.md` uses the verb "close" for this meaning. **Tap pattern** says "whether the
  lag-1 tap closes at token boundaries".
- The crate version is `0.80.0`. Ticket 15 also breaks the public API.

## Agent brief

**Category:** enhancement

**Summary:** Rename the two tap patterns that use "reset" for a lag-1 tap that closes at
token boundaries. The new names end in `InToken`.

**Current behaviour:**

- The public enum `TapPattern` has the variants `HorizontalReset` and
  `VerticalPlusHorizontalReset`. Under each of them, the lag-1 tap closes at the first
  micro-step of each token.
- The docs and the tests of `TapPattern` use "reset" for these patterns or for their
  tap. The note of the tap lattice and its numpy check also do.
- In the glossaries, a **Reset** is the mark on the first token of a segment. A packed
  Mamba-3 call can use these patterns, so one call can have both meanings.

**Desired behaviour:**

- The two variants have the names in **Names**.
- Each identifier, comment, doc, message and label that uses "reset" for these patterns
  or for their tap changes:
  - For a pattern, use its variant name.
  - For the action of the tap, use the glossary verb "close". An example is "the lag-1
    tap closes at the first micro-step of each token".
- Each "reset" that means a segment reset keeps the word. Do not change a use of "reset"
  only because the word matches.
- The serialized names of the two variants change with them. Add no `#[serde(alias)]`.
- The _Avoid_ line of **Tap pattern** in `GLOSSARY.md` adds "reset (for a lag-1 tap that
  closes at token boundaries)".
- The outputs, the caches and the gradients do not change. No tensor op changes.
- The first commit that breaks the public API bumps the minor version of the crate.
  That commit message states the break.

**Names:**

- `TapPattern::HorizontalReset` becomes `TapPattern::HorizontalInToken`.
- `TapPattern::VerticalPlusHorizontalReset` becomes
  `TapPattern::VerticalPlusHorizontalInToken`.
- The test `horizontal_reset_is_none_at_one_micro_step` becomes
  `horizontal_in_token_is_none_at_one_micro_step`.
- The test `horizontal_reset_is_the_carry_over_with_lambda_saturated` becomes
  `horizontal_in_token_is_the_carry_over_with_lambda_saturated`.
- The test constant `RESET_AND_TWO_TAP` becomes `IN_TOKEN_AND_TWO_TAP`. The test
  variable `reset` becomes `in_token`.
- In the lattice diagram of `TapPattern`, the row label `reset (j ≥ 1)` becomes
  `in token (j ≥ 1)`. Keep the columns of the diagram aligned.
- In the numpy check, `reset` in a local name becomes `in_token`. For example,
  `en_reset` becomes `en_in_token`.
- In the numpy check, the suffix `_r` of `nu_int_r` and `nu_far_r` becomes `_i`. The
  suffix `_c` of the carry-over stays.
- In the numpy check, the `LATTICE` keys say "in-token horizontal" in place of
  "reset-horizontal".

**Constraints:**

- Do not change burn-stack. The pin does not move.
- In the tests, change only names, comments and messages. Do not change a check, an
  expected value or a tolerance.
- The numpy check keeps each check, its section numbers and its count. Only names,
  comments and labels change.

**Acceptance criteria:**

- [ ] `rg 'HorizontalReset|horizontal_reset|RESET_AND_TWO_TAP' src examples benches docs info scripts README.md GLOSSARY.md CLAUDE.md`
      finds nothing.
- [ ] `rg -i reset` finds nothing in the module of `TapPattern`, in
      `info/mamba-3/trapezoid-as-integration.md` and in
      `scripts/mamba-3/trapezoid_as_integration.py`.
- [ ] Each other "reset" in `src` means a segment reset.
- [ ] `python3 scripts/mamba-3/trapezoid_as_integration.py` gives 74 passed, 0 failed.
- [ ] `./scripts/check.sh` passes.
- [ ] `cargo test --lib -- --test-threads=1` gives 0 failed, and the same count of passed
      tests as before the work.
- [ ] The version in `Cargo.toml` is one minor version above the version at the start of
      the work.

**Benches:** none. No tensor op changes.

**Out of scope:**

- The `reset` ladder of the examples (`examples/reset/`) and its task symbol: ticket 16.
- Each "reset" that means a segment reset, for example in `packing`, `row_end`,
  `positive::scan::Resets` and the SSD paths.
- `Mamba3::zero_tap_slots` and `Mamba3::save_tap_slots`: ticket 15.
- The docs and the code of burn-stack.

## Comments

### Implementation state

The names of **Names** are in place:

- `TapPattern::HorizontalInToken` and `TapPattern::VerticalPlusHorizontalInToken`.
- The two tests, `IN_TOKEN_AND_TWO_TAP` and the local `in_token`.
- The row `in token (j ≥ 1)` of the lattice diagram.
- In the numpy check: `en_in_token`, `gam_in_token`, `nu_in_token`, `lam_in_token`,
  `en_in_token_u1`, `nu_int_i`, `nu_far_i` and the `LATTICE` keys "in-token horizontal".

The version is 0.81.0.

**All the acceptance criteria hold.**

1. `rg 'HorizontalReset|horizontal_reset|RESET_AND_TWO_TAP' src examples benches docs info scripts README.md GLOSSARY.md CLAUDE.md`
   finds nothing.
2. `rg -i reset` finds nothing in `src/mamba3/tap_pattern.rs`,
   `info/mamba-3/trapezoid-as-integration.md` and
   `scripts/mamba-3/trapezoid_as_integration.py`.
3. No other "reset" in `src` has the tap meaning. Most of them mean a segment reset.
   These uses have a third meaning and keep the word, as **Constraints** asks:
   - `src/mamba3/positive/mod.rs:34`: "overflows at a reset token" (the `1/α` of the
     Kalman member at a token that forgets the state).
   - `src/mamba3/positive/mod.rs:95` and `src/mamba3/positive/tropical.rs:17`: the
     tropical `(−∞, b)` is "a reset to `b`".
   - `src/mamba3/positive/tests.rs:692`: "the structural fields reset" (a plain verb).
   - `src/mamba3/mamba3.rs:121`: the example name `reset-rotor` (ticket 16).
4. `python3 scripts/mamba-3/trapezoid_as_integration.py` gives 74 passed, 0 failed.
5. `./scripts/check.sh` passes.
6. `cargo test --lib -- --test-threads=1` gives 397 passed, 0 failed and 4 ignored. The
   base listed the same 401 tests.
7. The version in `Cargo.toml` is 0.81.0. The base had 0.80.0.

**Changes outside the list of the brief:**

- In the numpy check, `Hr2` is `Hi`. Its `r` meant the tap pattern, and `Hr` is the
  state with rotations of §5. The short labels `"reset"` of the check "genuinely
  different models" are `"in-token"`.
- The two assert messages that said "the reset" name the variants. One `assert!` takes
  several lines, because its message is longer. No check, expected value or tolerance
  changes.
- In the doc of `VerticalPlusHorizontalCarryOver`, "under the reset" names
  `VerticalPlusHorizontalInToken`. The bullet is two sentences.
- Three comments of the numpy check have a new line wrap.

**Review findings that did not change the code:**

- `nu_int_i` can read as "interior, interior". **Names** sets the name.
- The new _Avoid_ entry of **Tap pattern** gives no preferred word. The glossary uses
  the phrase "closes at token boundaries" for it.

**Benches:** none. No tensor op changes: the diff changes only names, comments, docs and
messages.
