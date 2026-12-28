# 03: Repeated multi-word entities in `--chunk-probe`

Repo: burn-mamba

Status: resolved

Spec: `../spec.md`

**What to build:** `--chunk-probe` of `examples/hnet-stories` gets probe
stories that repeat a new multi-word entity, and it counts the Stage-0 and
Stage-1 splits inside each mention of that entity. At `N=3/2` the champion cuts
Stage 1 after the space of each word (`word␣│`, 97% of its cuts). So each
single-word probe name (`Borvexila`, `Krixel`) is one Stage-1 chunk from its
first mention, and Stage 1 has nothing to merge. A 3-word entity spans 3
Stage-1 chunks at its first mention (`s1_splits = 2`). In-context merging
(Cartesia Part 1, Fig 11) then shows as `s1_splits` that fall over the
mentions.

### Matching

- [ ] `word_occurrences(text, word)` matches one letter-word. Add matching of a
  key of several words: the key matches where its words follow each other as
  whole words, with the separators of the key (one space between the words of
  the key). A one-word key keeps the current behavior. Choose one function or
  two (for example `phrase_occurrences`), and keep the name of each current
  function.
- [ ] `ProbeRouting::name_spans` uses the new matching, so each key of
  `CHUNK_PROBE_STORIES` can hold several words. `splits_in` does not change: in
  `End` mode the last character of the span does not count. So a mention cut
  as `New␣│Borvexila␣│Bay` gives `s1_splits = 2` (the cuts after the two inner
  spaces), and the cut after `Bay` does not count.

### Probe stories

- [ ] Add 3 stories to `CHUNK_PROBE_STORIES`, in the TinyStories style of the
  current ones (simple words, about 400–700 characters). Each story repeats
  its entity at least 6 times, with at least 2 mentions inside a sentence
  (not after `.`, `!` or `?`). Each entity has 3 words or more and at least
  one new word that TinyStories does not hold:
  - a place: `New Borvexila Bay` (an earlier ad-hoc probe of the research used
    it, and it stayed 3 Stage-1 chunks on all 5 mentions),
  - a person with a title: for example `Captain Zorbly Vantrell`,
  - a thing: for example `the Glimmerfen Moon Lantern` (a lower-case first
    word, so a mention can follow `the` inside a sentence).
  Use labels in the style of the current ones (for example
  `ts_multiword_place`, `ts_multiword_title`, `ts_multiword_thing`).
- [ ] The trend line of the per-mention splits prints for each multi-word key
  as for a one-word key. The format of every current output line stays, so
  `tmp/1m-b/bclass.py` still parses a `cprobe.txt`.

### Tests

The seam is "Example data and hand-set solutions" (`docs/agents/testing.md`):
`examples/hnet-stories/tests.rs`.

- [ ] Multi-word matching: a key of 3 words matches each whole-word mention, and
  does not match inside a longer word (`New Borvexila Bayside`) or across a
  sentence end that breaks the key. Copy `word_occurrences_match_whole_words`.
- [ ] Each multi-word story holds its key at least 6 times, with at least 2
  mentions inside a sentence.
- [ ] `name_spans` of a multi-word key gives the position range of each
  mention, and `splits_in` on a hand-set routing of `New␣│Borvexila␣│Bay` gives
  2 in `End` mode. Copy
  `probe_routing_spans_are_positions_and_short_ranges_have_no_splits`.

### A probe of the champion

- [ ] Run `--chunk-probe --chunk-probe-valid 0` on `BURN_DEVICE=flex` (a CPU
  job, and the local GPU runs nothing) against the champion checkpoint
  `examples/hnet-stories/tmp/1m-b/runs/s2-n32-a003-mlp-s1enc2-dec2-9600-d/`
  (`model.bpk`, `model_config.json`, `training_config.json`). Copy these 3 files
  into a new directory under `tmp/hybrid-hnet/` and pass it with `-a`, as
  `tmp/1m-b/cprobe.sh` does (that script calls `bin/hn-cuda`, which this host
  does not have, so call the example with `cargo run --release --example
  hnet-stories --` and the flags of `cprobe.sh`). Write the output to
  `tmp/hybrid-hnet/cprobe-champion-9600.txt`, with a sibling `.discard` tag.
- [ ] Under **Comments**, give the `s0_splits` and `s1_splits` of each mention
  of each multi-word entity. If an entity is fewer than 3 Stage-1 chunks at
  its first mention, change that entity (a longer or rarer word) and probe
  again. The goal: each entity spans at least 3 Stage-1 chunks at mention 1 on
  the champion.

### Close

- [ ] `cargo test --examples -j 1 -- --test-threads=1` and `./scripts/check.sh`
  pass.
- [ ] Commit (title, short body, `Co-Authored-By:` trailer). Run
  `/mattpocock-skills:code-review` on the commits of this ticket, and commit the
  fixes on top.
- [ ] Set `Status: resolved` and commit this file.

## Context

The tickets of the spec (`../spec.md`), in order: burn-stack 01 and burn-mamba
02 (the hybrid H-Net), this ticket, 04 (`hnet-stories` on the hybrid H-Net),
05 (`gen.py`).

This ticket must land before ticket 04. Ticket 04 changes the record paths of
the example network, so a binary after it cannot load the champion
checkpoints. A binary at this ticket probes the champion with the same probe
stories as the new hybrid runs.

The research notes behind this ticket: `tmp/1m-b/handoff.md` §4, Track A.1, and
`tmp/1m-b/notes.md`, "Batch-5 results" (the names are one Stage-1 chunk from
the first mention).

## References

- `examples/hnet-stories/inference.rs`: `CHUNK_PROBE_STORIES`,
  `PHRASE_PROBE_STORIES`, `word_occurrences`, `letter_words`,
  `ProbeRouting::name_spans`, `splits_in`, `chunk_probe`.
- `examples/hnet-stories/tests.rs`: the probe tests to copy.
- `examples/hnet-stories/tmp/1m-b/cprobe.sh`, `bclass.py` (the output format).

## Comments

### Probe result: the champion

The champion is `s2-n32-a003-mlp-s1enc2-dec2-9600-d`. Every new entity spans
3 Stage-1 chunks at mention 1, so no story needs a change.

| story | entity | `s0_splits` | `s1_splits` |
|---|---|---|---|
| `ts_multiword_place` | `New Borvexila Bay` | 5 at each of 6 mentions | 2 at each of 6 mentions |
| `ts_multiword_title` | `Captain Zorbly Vantrell` | 5 at each of 6 mentions | 2 at each of 6 mentions |
| `ts_multiword_thing` | `the Glimmerfen Moon Lantern` | 7 at each of 6 mentions | 2 at each of 6 mentions |

- **Stage 1 cuts at each word start.** The entity keeps 3 Stage-1 chunks
  (one for each capitalized word) at every mention, so the champion does not
  merge a repeated multi-word entity at Stage 1. In `thing`, the article
  `the` shares the chunk of the word before it.
- **The single-word baseline is unchanged.** The 7 `per occurrence:` lines
  of the old stories are the same as the first 7 lines of the old
  `cprobe.txt` of the run. The other 5 lines of that file come from the
  validation stories, which `--chunk-probe-valid 0` skips.

How the probe ran:

1. The `.bpk` files of the run had been deleted to free disk space.
   `kaggle/kpull.sh` downloaded them again from the last output of
   `hnet-1m-b-runner` (8 runs of the 2026-12-18 batch). Their
   `model_config.json` and `progress.json` are the same as the local copies.
2. A binary at `6d60e5c9f` cannot load the champion. Its `model_config.json`
   holds `"rotation": "Quaternion4D"`, and the Mamba-3 rotation config now
   takes `Proportions` or `Blocks`. So the probe ran on the build commit of
   the champion (`c083c3501`, v0.94.0) with the `inference.rs` of
   `6d60e5c9f`. That file does not change between `c083c3501` and the base
   of this ticket, so the probe code is the code of this ticket.
3. `BURN_DEVICE=flex … -a <dir> -- --chunk-probe --chunk-probe-valid 0`. The
   output is in `tmp/hybrid-hnet/cprobe-champion-9600.txt`.

### Test result

- `cargo test --example hnet-stories`: 17 passed (14 before, plus 3 new
  tests).
- `cargo test --lib -- --test-threads=1`: 410 passed, 0 failed, 3 ignored.
- `cargo test --examples -j 1 -- --test-threads=1`: 73 passed, 0 failed, 2
  ignored. Exit 0. The ignored tests are in `tiny-stories` and
  `reset/quintic`.
- `./scripts/check.sh`: exit 0, before and after the review fixes.

The new tests:

- `word_occurrences_match_whole_word_keys_of_several_words` failed first
  and passed after the change of `word_occurrences`.
- `multiword_probe_stories_repeat_their_key_inside_sentences` failed first
  (no `ts_multiword_*` story) and passed after the 3 stories.
- `probe_routing_spans_of_a_key_of_several_words_count_the_inner_cuts`
  passed at its first run, because `name_spans` calls `word_occurrences`.
  The mutation runs below check it.

### Mutation result

Each break was undone after its run.

- **M1. `word_occurrences` does not compare the characters between the
  words.** `word_occurrences_match_whole_word_keys_of_several_words` fails
  (`[0, 65, 88, 114]` against `[0, 114]`: the matches across
  `Borvexila. Bay` and across two spaces).
- **M2. `name_spans` takes the length of the first word of the key.**
  `probe_routing_spans_of_a_key_of_several_words_count_the_inner_cuts` fails
  (`[1..4, 23..26]`).
- **M3. `word_occurrences` gets its one-word body back.** All 3 new tests
  fail.
- **M4. `splits_in` counts the last character in `End` mode.** The new spans
  test fails (`[4, 3]` against `[3, 2]`), and so does
  `probe_routing_spans_are_positions_and_short_ranges_have_no_splits`.

### Decisions

- One function. `word_occurrences(text, key)` takes a key of one word or of
  several words. An occurrence is a run of whole words of the text that
  equal the words of the key, with the same characters between them as in
  the key. So a key with one space between its words matches only one space.
  A one-word key gives the results of the old function. The parameter is
  `key`, and the name of each function stays.
- `word_occurrences` panics on a key that does not start and end with a
  letter. The span of `name_spans` is `start..start + key.len()`, so such a
  key would give a wrong span. Each caller gives a key of letters.
- The thing key is `the Glimmerfen Moon Lantern` (4 words, with `the`), as
  in the ticket. Each of its 6 mentions is inside a sentence. Stage 1 can
  merge `the` into the entity too.
- The 3 stories come after the 6 current stories. The output of the current
  stories keeps its order, and each output line keeps its format.
  `bclass.py` reads 16 texts now, so its shares are not comparable with the
  shares of the 13 texts of the research notes.
- `CHUNK_PROBE_STORIES` is `pub`, so the stories test can read it.
- The test of the stories uses the rule of the ticket ("not after `.`, `!`
  or `?`"). It does not call the rule of `repeated_names`.
- The new words (`Borvexila`, `Zorbly`, `Vantrell`, `Glimmerfen`) are made
  up. No check against the corpus ran: the corpus cache
  (`~/.cache/burn-dataset/`) is outside the access allowlist.
- The README of the example names the multi-word entities. Its result
  claims (97.1% eager Stage-1 cuts, "No in-context merging") stay, because
  they describe the probe of the research at 9600 steps.

### Review result

`/mattpocock-skills:code-review` of the commits since `0d313d0b2`. The two
agents ran one after the other. Neither found a hard violation, and the spec
agent found no wrong implementation.

Standards, fixed:

- The README said "an entity of 3 words". The thing key has 4 words. The
  README says "3 words or more".
- The test of the stories states why its sentence rule differs from the
  rule of `repeated_names`.

Standards, not changed:

- "Key", "entity" and "name". The ticket uses "key" for the matching and
  "entity" for the stories. `name_spans`, `print_name_mentions` and `names`
  keep their names, and their docs say that a name can have several words.
- The tuple of `CHUNK_PROBE_STORIES` and the `(start, word)` tuples of
  `letter_words` stay. They are the current shapes, and the ticket does not
  ask for a new type.

Spec, fixed:

- The doc of `word_occurrences` states the panic on a key that does not
  start and end with a letter.

Spec, not changed:

- The rule of the characters between the words is wider than "one space":
  it compares them with the key. The doc says so. Each key of the probe has
  one space between its words.
- The probe of the champion is open (see **Open** above). So the status is
  `needs-info`, not `resolved`.
