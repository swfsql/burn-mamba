# 03: Repeated multi-word entities in `--chunk-probe`

Repo: burn-mamba

Status: ready-for-agent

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
