# 23: The caches of a layer stack are a `Vec` of block caches

Status: resolved

Blocked by: `../burn-stack/.scratch/arch-review-backlog/issues/12-one-cache-stack.md`

This ticket is the burn-mamba half of burn-stack ticket 12. That ticket was split by
repo at its triage. Its **Triage notes** give the checks against the code and the
decisions of the maintainer. This ticket starts after the burn-stack commits of
ticket 12 are pushed, because each burn-mamba commit builds against the pin.

**Files:** `src/family/adapters.rs`, `src/family/block.rs` (`MambaCaches`, the
`Block` impl of `MambaBlock`), `src/family/cache_traversal.rs`, `src/family/mod.rs`,
the `cache.rs` of each family, `src/lib.rs`, `src/family/tests/block_contract.rs`,
`src/family/tests/block.rs`, `src/family/tests/capture.rs`, `benches/layer.rs`,
`examples/tiny-stories/`, `examples/hnet-stories/training.rs`,
`docs/adr/0003-two-mamba3-pathways.md`, `docs/adr/0009-family-choice-at-the-block.md`,
`docs/source-terms.md`, `CLAUDE.md`.

## Agent brief

**Category:** enhancement

**Summary:** burn-mamba follows burn-stack ticket 12. The four types of the caches of
a stack go, and each `Block` impl always gets a cache.

**Current behaviour:**

- `Mamba1Caches`, `Mamba2Caches` and `Mamba3Caches` are structs
  `{ caches: Vec<…> }`. Each has a `CacheStack` impl and a cache traversal that
  forwards to the `Vec`.
- `MambaCaches` is a struct `{ slots: Vec<Option<MambaCache>> }`. Its `from_slots`
  keeps an empty slot, and its cache traversal matches the empty slots.
- The `Block` impls of `Mamba1`, `Mamba2`, `Mamba3` and `MambaBlock` name
  `type Caches`. Their `block_forward`, `block_forward_packed` and `block_step` take
  `Option<…>`.
- The block contract tests run `zero_cache_equals_no_cache` and
  `cache_stack_moves_every_slot`. Their helpers need the bound
  `<C::Block as Block>::Caches: CacheTensors`.
- The bench gives `None` to `block_forward` and `block_step`.
- The examples name `MambaCaches` and call `caches.detach()`.

**Desired behaviour:**

- Each block, each container and each example gives the same values as before.
- The caches of a stack are `Vec<Mamba1Cache>`, `Vec<Mamba2Cache>`, `Vec<Mamba3Cache>`
  or `Vec<MambaCache>`.
- The family API keeps its `Option`. `forward`, `forward_packed` and `step` of
  `Mamba1`, `Mamba2` and `Mamba3` take `Option<…Cache>`. A `None` starts from
  `zero_cache`, as before.

**Key interfaces:**

- **The pin**: both `rev` values of burn-stack in `Cargo.toml` are the pushed commit
  of burn-stack ticket 12 (burn-stack version 0.44.0). The `[patch]` is a comment.
- **These items go**: `Mamba1Caches`, `Mamba2Caches`, `Mamba3Caches` and
  `MambaCaches`, with their `CacheStack` impls, their cache traversals and their
  exports in the preludes and in `lib.rs`.
- **The `Block` impls of `Mamba1`, `Mamba2` and `Mamba3`** have no `type Caches`. Their
  three calls take the cache, and they give `Some(cache)` to the family API.
- **The `Block` impl of `MambaBlock`** has no `type Caches`. Its three calls take a
  `MambaCache` and unwrap the family of the block. A cache of another family still
  panics with "the cache family does not match the block".
- `impl CacheTensors for MambaCache` does not change.
- **The module docs**:
  - The headers of `mamba1::cache`, `mamba2::cache` and `mamba3::cache` describe the
    cache of one layer. They say that the caches of a layer stack are a `Vec` of it.
  - The headers of `family` and `family::adapters` name no `CacheStack`.
- **The tests**:
  - The contract tests `zero_cache_equals_no_cache` and
    `cache_stack_moves_every_slot` go. The bound
    `<C::Block as Block>::Caches: CacheTensors` goes from each helper.
  - `the_flat_caches_keep_empty_slots` goes.
  - `mixed_stack_rules` builds a `Vec<MambaCache>`. Its assertions do not change.
  - `owned_buffers_keep_values_and_assign_moves_them` keeps its stacked form and its
    flat form, on `Vec<Mamba3Cache>` and on `Vec<MambaCache>`.
  - Each test that gives `None` to a `Block` call gives `zero_cache(…)`.
- **The bench**: the runners give a cache to each `Block` call.
  - The forward and train runners build the zero cache inside the timed work. A
    `None` builds it inside the block, so the timed work does not change.
  - The step runner builds the zero cache before the warm-up, which is not timed.
- **The examples**:
  - tiny-stories names `Vec<MambaCache>`. Its `detach_caches` calls
    `cache_detach(caches)`.
  - hnet-stories calls `cache_detach(caches)` on its `HNetCaches`.
  - The docs of the examples name the caches of the network, not `MambaCaches`.
- **The docs**:
  - ADR-0009: the consequence about `MambaCaches` says that the caches of a stack are
    a `Vec<MambaCache>`, and that each cache has its family tag. It names no
    `from_slots`.
  - ADR-0003: the costs in **Considered Options** name no `from_slots`. The clause
    about the guess of the pathway goes. The other costs stay.
  - `docs/source-terms.md`: the row of `InferenceParams` gives `Vec<MambaCache>`, the
    caches of a layer stack, as our closest form.
  - `CLAUDE.md`: the File Map lines of `block.rs` and `adapters.rs` name no
    `MambaCaches` and no `CacheStack`.
  - `GLOSSARY.md` does not change.

**Constraints:**

- Do not change a value, an expected value or a tolerance.
- Add no test.
- The `Cargo.toml` version goes to 0.86.0 in the first commit that breaks the public
  API. The pin move to a new minor version of burn-stack is such a break. The commit
  message states the breaks.
- Use "The burn-stack pin" of the issue-tracker config for the `[patch]` and the
  `rev` values.
- Do not change burn-stack.
- The prose check of `scripts/check.sh` compares the hard violations of each changed
  file with `origin/main`. Split each moved sentence that is over the cap.

**Acceptance criteria:**

- [x] This command finds nothing:
      `rg -w 'Mamba1Caches|Mamba2Caches|Mamba3Caches|MambaCaches|CacheStack|from_slots|into_slots|slot_count|zero_cache_equals_no_cache|cache_stack_moves_every_slot|the_flat_caches_keep_empty_slots' --glob '!**/tmp/**' --glob '!.scratch/**'`
- [x] This command finds nothing:
      `rg -e 'caches\.detach\(\)' -e '::Caches\b' --glob '!**/tmp/**' --glob '!.scratch/**' src benches`
- [x] Both `rev` values of burn-stack in `Cargo.toml` are the pushed commit of
      burn-stack ticket 12, and the `[patch]` is a comment.
- [x] `cargo test --lib -- --list` lists 3 tests fewer than BASE.
- [x] `cargo test --lib -- --test-threads=1` passes. It has 3 passed tests fewer than
      BASE, and the same count of ignored tests.
- [x] `cargo test --examples -j 1 -- --test-threads=1` passes.
- [x] `cargo check --benches` has no warning.
- [x] `./scripts/check.sh` passes.
- [x] `python3 ../burn-stack/scripts/coverage.py . --base BASE` shows no lost
      condition. The base build takes some minutes, so run it in the background. Copy
      its lost items into a **Coverage result** under `## Comments`.
- [x] `Cargo.toml` has version 0.86.0.

BASE is the last commit before the first commit of this ticket. It builds against the
old pin.

**Benches:** no gate. No tensor op changes. The forward and train cases build the zero
cache inside the timed work, as a `None` does now. The step case builds it before the
warm-up.

**Out of scope:**

- The `Option` of the family API: `forward`, `forward_packed` and `step` of each
  family keep it.
- The learnable initial state in the zero cache, and a slot built from its own real
  layer and application: ticket 19.
- `Block::Options`: burn-stack ticket 16.
- The LM loop: burn-stack ticket 15.
- The notes and the scripts under a `tmp/` directory.

## Comments

### Implementation notes

BASE is `a41d647d`. Its lib tests: 311 listed, 308 passed, 3 ignored. After the change:
308 listed, 305 passed, 3 ignored. The pin is burn-stack `507084b`, which is on its
`origin/main`.

Choices that **Key interfaces** does not name:

- `src/padding/tests.rs` read the `caches` field of `Mamba3Caches`. It now iterates the
  `Vec` of the two runs. Its checks do not change.
- The doc of `MambaCache` takes the paragraph "This is run-time state, and not a
  `Module`" of the deleted `MambaCaches`. It also says that the caches of a layer stack
  are a `Vec<MambaCache>`.
- The step runner of the bench keeps an `Option` around the carried cache. Each step
  takes the cache with `take()`, so no step clones it.
- The headers of the three `cache.rs` files say "one block", the term of the glossary.
  They say that the caches of a layer stack are a `Vec` of that cache, with one cache
  for each virtual layer.

### Coverage result

`python3 ../burn-stack/scripts/coverage.py . --base tmp/t23-coverage-base-a41d647d.json`.
The report is the `--save` report of BASE `a41d647d`, from its git worktree in
`target/coverage-base`.

| measure | base | working tree |
|---|---|---|
| lines | 6904 of 7017 (98.4%) | 6836 of 6947 (98.4%) |
| branches | 193 of 220 (87.7%) | 193 of 220 (87.7%) |
| conditions | 84 of 110 (76.4%) | 84 of 110 (76.4%) |

Lost items: 0 lines, 0 branches, 0 conditions. The line count decreases because the
change deletes covered code: the `CacheStack` impls, the four types and their cache
traversals.

### Review

`/code-review` ran on `git diff a41d647d`, with one Standards agent and then one Spec
agent. The reports are `tmp/review-t23-standards.md` and `tmp/review-t23-spec.md`. The
Spec agent found no missing requirement and no wrong implementation.

Fixed:

- The `expect` message of the step runner had a phrasal verb. It is now "each step
  stores the cache of the next step". This ticket at `bf81d7cd` quotes the old verb.
- The module doc of `examples/tiny-stories/training.rs` had a sentence of about 33
  words. It is two sentences.
- The headers of the three `cache.rs` files said "one layer", and their item docs said
  "one block". The headers now say "one block", as the glossary does.

Not fixed:

- The closure `flat` and the label `"flat"` of
  `owned_buffers_keep_values_and_assign_moves_them`. **Key interfaces** names that form
  "its flat form".
- The two runners `run_forward` and `run_train` both build the zero cache in one line.
  Two sites are too few for a helper.
- The header of `src/family/mod.rs` has one sentence about the caches and the
  `Options` of the enum. The sentence had the same shape before.
- The titles `# Mamba-1 Inference Caches` and `# Mamba-2 Inference Caches` stay plural.
  A heading text is a link anchor.

`./scripts/check.sh` passed before the review fixes. After them, the changed files pass
the prose check, `cargo check --benches --examples` and `cargo doc --all --no-deps`
with no warning.
