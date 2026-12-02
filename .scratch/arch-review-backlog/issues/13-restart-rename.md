# 13: "Reset", not "restart", in the packed SSD

Status: resolved

Blocked by: `07-row-end-read.md`

From the triage of ticket 07 (`07-row-end-read.md`). `../burn-stack/GLOSSARY.md` puts
"restart" under _Avoid_ for a **Reset**. Ticket 07 moves `restart_window` and
`last_origin` into `crate::row_end`, with other names. This ticket renames the other
uses of "restart" that mean a reset.

## Triage notes

**Decisions of the maintainer:**

- The new names are in **Names** below: `SsdResets`, `OpResets`, `resets`,
  `origin_heads` and "start state".
- The word "restart" can have more than one meaning in the code. The agent checks the
  meaning of each use before it renames that use.
- The rename breaks the public API, so this ticket bumps the minor version of the
  crate.
- No bench run. No tensor op changes.

**Checks against the code** (at `c2fb89b2`):

- "restart" is on 179 lines in 25 files of `src`. Ticket 07 removes some of them.
- `packing` is a public module. `packing::Restarts`, `packing::OpRestarts` and the
  `restarts` fields of `Mamba2SsdInput`, `Mamba3DoubleSsdInput` and
  `Mamba3SingleSsdInput` are public.
- The SSD ops of the backend extension traits take `restarts: OpRestarts<Self>`.
- No doc outside `src` uses "restart": `docs/`, `info/`, `README.md`, `GLOSSARY.md` and
  `CLAUDE.md`. The code of burn-stack does not use the word.
- `examples/tiny-stories` has `restart` for a data feed. That is another meaning.

## Agent brief

**Category:** enhancement

**Summary:** Rename each use of "restart" that means a reset, or the state that a
reset chunk starts from, with the terms of the glossaries.

**Current behaviour:**

- The public types `packing::Restarts` and `packing::OpRestarts` hold the resets of a
  packed call, as an SSD pass takes them. The SSD input structs have a `restarts`
  field. The SSD ops and kernels have a `restarts` parameter.
- `restart_heads` and `Segments::restart_heads` put the values of the origin at the
  first positions of each reset chunk.
- The SSD kernels and their backward call the state that a reset chunk starts from its
  "restart state" (`origin + seedᶜ`, or `origin`). Their local names also use the word.
  Examples are `restart_bn`, `restart_factor`, `d_restart_bnhpr`, `d_restart_vec_bhpr`
  and `restart_bhpr`.
- Comments say "a chunk that restarts" for a chunk with a reset.

**Desired behaviour:**

- Each use of "restart" that means a reset, the start state or the origin heads has a
  name from **Names**. This includes identifiers, comments and messages.
- A use with another meaning keeps the word. The report of this ticket lists it.
- The outputs, the caches and the gradients do not change. No tensor op changes.
- The first commit that breaks the public API bumps the minor version of the crate.
  That commit message states the break.

**The meanings of "restart":**

Before you rename a use of "restart", find its meaning:

- **A reset**: the mark at the first chunk of a segment, or a chunk with that mark.
  Rename it with "reset".
- **The start state**: the state that such a chunk starts from (`origin + seedᶜ`, or
  `origin`). Rename it with "start state".
- **The origin values at the heads of a reset chunk** (`restart_heads`). Rename it with
  "origin heads".
- **Another meaning**: keep the word. List the use (item and sentence) in the report
  of this ticket, for the maintainer.

Do not rename a use of "restart" only because the word matches.

**Names:**

- `packing::Restarts` becomes `packing::SsdResets`.
- `packing::OpRestarts` becomes `packing::OpResets`.
- The `restarts` fields and parameters become `resets`.
- `restart_heads` and `Segments::restart_heads` become `origin_heads` and
  `Segments::origin_heads`. The name of the test
  `restart_heads_gradient_sums_over_the_chunks` follows.
- The "restart state" of a chunk becomes its "start state".
- The local names of the SSD kernels and of their backward get "reset" or "start"
  names, by their meaning.

**Constraints:**

- Do not change burn-stack. The pin does not move.
- Change no test, except the name of the test above. Do not change an expected value
  or a tolerance.

**Acceptance criteria:**

- [ ] `rg -w 'Restarts|OpRestarts|restarts|restart_heads' src` finds nothing.
- [ ] `rg -i restart src benches docs info README.md GLOSSARY.md CLAUDE.md` finds only
      the uses with another meaning. The report of this ticket lists each one, with its
      item and its sentence.
- [ ] `./scripts/check.sh` passes.
- [ ] `cargo test --lib -- --test-threads=1` gives 0 failed, and the same count of
      passed tests as before the work.
- [ ] The version in `Cargo.toml` is one minor version above the version at the start
      of the work.

**Benches:** none. No tensor op changes.

**Out of scope:**

- `restart` in the `tiny-stories` example: it restarts a data feed.
- `TapPattern::HorizontalReset`: ticket 14.
- `positive::scan::Resets` keeps its name.
- The docs and the code of burn-stack.

## Comments

### Implementation state

The names of **Names** are in place: `packing::SsdResets`, `packing::OpResets`, the
`resets` fields and parameters, `packing::origin_heads`, `Segments::origin_heads`, the
test `origin_heads_gradient_sums_over_the_chunks` and "start state". The version is
0.80.0.

At the base, "restart" was on 169 lines of `src`. Each use meant a reset, the start
state or the origin heads. The local names of the SSD kernels and of their backward,
by meaning:

- `restart_factor` (`1 − keep`) is `start_weight`: the weight of the start state, `1`
  at a chunk with a reset. Its local `restart_bn` is `start_weight_bn`. The name
  `reset_factor` would collide: three docs call `keep_bn` "the constant reset factor".
- The closure `restart` is `start_state`. `restart_bhpr` is `start_state_bhpr`.
- `d_restart_bnhpr` and `d_restart_vec_bhpr` are `d_start_state_bnhpr` and
  `d_start_state_vec_bhpr`. In the docs, `restartᵢ` is `startᵢ`.

**Uses with another meaning:** none in `src`, `benches`, `docs`, `info`, `README.md`,
`GLOSSARY.md` and `CLAUDE.md`. Outside these paths, these uses keep the word:

- `examples/tiny-stories/contrast.rs`: `Feed::restart` ("Draw again from the start of a
  shuffle with `seed`, with these cut and negative kinds.") and its call
  `feed.restart(cut, negative, EVAL_SEED)`. It restarts a data feed.
- `examples/tiny-stories/tmp/1m-b/summ.py`, `examples/tiny-stories/tmp/1m-cased/summ.py`
  and `examples/hnet-stories/tmp/1m-a/summ.py`: the comment of line 27 says that the
  elapsed time "restarts" at each segment, and that the script sums the span of each
  segment. The elapsed time of a training log starts again at each run segment.

**All the acceptance criteria hold.**

1. `rg -w 'Restarts|OpRestarts|restarts|restart_heads' src` finds nothing.
2. `rg -i restart src benches docs info README.md GLOSSARY.md CLAUDE.md` finds nothing.
3. `./scripts/check.sh` passes.
4. `cargo test --lib -- --test-threads=1` gives 397 passed, 0 failed and 4 ignored, as
   at the base.
5. The version in `Cargo.toml` is 0.80.0. The base had 0.79.0.

**Changes outside the list of the brief:**

- The test files change more than the test name, but no check, expected value or
  tolerance changes. The other changes of the test files:
  - the doc link and the call `crate::packing::origin_heads`,
  - the field `resets: None` in the three `ssd_path/tests.rs` files,
  - two comments of `src/packing/tests.rs` (criterion 2).
- Two longer sentences are now two sentences each, for the STE length cap.
- The comment on the K4 backward of `src/standard_ssd/combined_backward.rs` says that
  the start state has no seed. Its K4 call gives `None` as the seed.
- `08-agreement-harness.md` names the field `resets: Some`.

**Review findings that did not change the code:**

- The brief asks for no glossary entry. After the review, the maintainer agreed to
  add **Start state** to `GLOSSARY.md` (through `/domain-modeling`). "Origin heads"
  names only a function, so it has no entry.
- Three docs call `keep_bn` "the constant reset factor", `kernels.rs` calls it "the
  reset as a factor", and the Mamba-2 recompute forward calls it "a keep factor". These
  lines have no "restart", so they did not change.
- The data clump `Option<(F<B, 2>, F<B, 4>)>` and the copies of the K4 loop were there
  before this ticket.

**Benches:** none. No expression changes: the diff changes only names, comments and
docs.
