# 12: The cache traversal module, and the type-qualified delegations

Status: resolved

Blocked by: None

Related: `../burn-stack/.scratch/arch-review-backlog/issues/04-capture-rules.md` (the
captured-step rules of burn-stack). It does not block this ticket, and this ticket does
not block it.

From the review of ticket 11 (`11-cache-traversal.md`) and the `/domain-modeling`
session after it. The term **Cache traversal** is in `../burn-stack/GLOSSARY.md`
(burn-stack commit `39d5a19`).

**What to build:** The `CacheTensors` impls of each family live in a module with the
name of the glossary term: `family::cache_traversal`. The docs of burn-mamba call these
impls the cache traversal, and they say that it is the one list of the *tensors* of a
cache. In the adapters, some methods of `Block` and `BlockConfig` have the name of an
inherent method of their family. Each one calls that method by its type path. The
behaviour of the crate does not change.

**Current behaviour:**

- The module `family::capture` holds the cache traversal of each family. Its name gives
  only one of the operations that follow from the traversal. In the burn-stack glossary,
  **Captured step** is another term.
- Three docs of burn-mamba say "the one list of the fields" of a cache. The File Map
  line of the module says "the one field list". The glossary puts "field list" under
  _Avoid_, and the traversal visits tensors, not fields.
- Nine adapter methods call `self.x(..)`, and `x` is also the name of the trait method:
  `zero_cache`, `untied_params` and `muon_projections`, in each of the three families.
  Rust selects the inherent method, so the code is correct. But each call reads like an
  endless recursion.

**Desired behaviour:**

- The module is `family::cache_traversal`. The File Map line, the module docs and each
  doc link give this name.
- The docs say "cache traversal" and "the one list of the tensors". No doc of
  burn-mamba outside `.scratch/` says "field list".
- The nine delegations use the type path, for example
  `Mamba1::zero_cache(self, batch, device)`.
- The crate goes to 0.79.0, because the old public module path breaks (the decision of
  the user). The commit message states the break.

**Names:**

- `family::cache_traversal`: the new name of `family::capture`.
- The captured-step tests (`family::tests::capture`) keep their name. They test a
  captured step, which is the meaning of the word in the glossary.
- `CacheTensors`, `zip_tensors` and `TensorZip` keep their names. They are burn-stack
  identifiers, and "zip" is not under _Avoid_.

**Constraints:**

- No test changes: no new test, no change to an expected value or a tolerance.
- Do not change burn-stack. The pin stays at `12ddd43`, because `39d5a19` changes only
  docs.

**Acceptance criteria:**

- [ ] ``rg 'family::capture\b|\[`capture`\]' src CLAUDE.md docs README.md examples``
      finds nothing.
- [ ] `rg -i 'field list'` over `src`, `examples`, `benches`, `docs`, `info` and the
      Markdown files at the repo root finds nothing. A multiline search for
      "list of the fields" or "list of its fields" also finds nothing.
- [ ] `rg 'self\.(zero_cache|untied_params|muon_projections)\(' src/family/adapters.rs`
      finds nothing.
- [ ] The File Map has a `cache_traversal.rs` line under `family/`, and no `capture.rs`
      line there.
- [ ] `./scripts/check.sh` passes. `cargo test --lib -- --test-threads=1` gives the
      count of today: 390 passed, 0 failed, 4 ignored.
- [ ] `Cargo.toml` has version 0.79.0.

**Benches:** none. No tensor op changes.

**Out of scope:**

- The captured-step rules of burn-stack: its ticket 04.
- The two pathway arms of the Mamba-3 slot methods, which are the same code. Ticket 11
  moved them without a change.
- The docs of burn-stack: `39d5a19` aligned them.
