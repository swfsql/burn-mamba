# 11: Follow the derived cache hop and the one zero cache of burn-stack

Status: resolved

Blocked by: `06-cache-field-lists.md`, `../burn-stack/.scratch/arch-review-backlog/issues/08-cache-traversal.md`

From the architecture review of 2026-11-03, through ticket `06-cache-field-lists.md`.
That ticket asked to split its step 2 by repo. This ticket is the burn-mamba half. The
burn-stack half is burn-stack ticket 08.

## Agent brief

**Category:** enhancement

**Summary:**

- Move the burn-stack pin to burn-stack ticket 08.
- Delete the hand-written backend hop of each cache.
- Implement `Block::zero_cache`.
- Keep the slot logic of each family only in `CacheStack`.

**Current behaviour (with the pin of today, after ticket 06):**

- The `CacheStack` impls of `Mamba1Caches`, `Mamba2Caches`, `Mamba3Caches` and
  `MambaCaches` write `cache_to_inner`, `cache_from_inner` and `cache_device` by hand.
  The Mamba-3 impl lists every field for both pathways and both directions. The
  `CacheTensors` impls list the same fields again.
- Each `Block` impl (the three families and `MambaBlock`) has `zero_caches_3d` and
  `zero_caches_2d`. Each one builds `n` caches with the `zero_cache` of its family.
- `Mamba1Caches` and `Mamba2Caches` have inherent `caches_len`, `from_vec`,
  `into_options` and `from_options`, and no code calls them. Their `CacheStack` impls
  write the same logic again.
- `Mamba3Caches` has the same four inherent methods. Its `CacheStack` impl calls them,
  and so does one capture test.
- The test `the_fields_survive_a_no_grad_round_trip` and its doc say that the hop is
  written by hand.

**Desired behaviour:**

- `Cargo.toml` pins burn-stack at the commit of burn-stack ticket 08, or later. Follow
  "The burn-stack pin" in `docs/agents/issue-tracker.md`.
- No cache type of this crate writes a backend hop. The `CacheTensors` traversals are
  the only lists of the cache fields.
- Each `Block::zero_cache` impl of a family calls the `zero_cache` of that family.
  `MambaBlock` tags the cache with its family.
- Each family keeps its slot logic only in its `CacheStack` impl:
  - The eight inherent slot methods of `Mamba1Caches` and `Mamba2Caches` are gone.
  - The bodies of the four inherent slot methods of `Mamba3Caches` move into its
    `CacheStack` impl. The capture test calls `CacheStack`.
  - `Mamba3Caches::double_ssd` and `Mamba3Caches::single_ssd` stay.
- The test `the_fields_survive_a_no_grad_round_trip` stays. Its doc says that the hop
  follows from the traversal.
- The crate goes to the next minor version, in the first breaking commit. The commit
  message states the breaks: the new burn-stack version, `Block::zero_cache`, and the
  deleted inherent slot methods.

**Acceptance criteria:**

- [ ] `rg 'fn cache_to_inner|fn cache_from_inner|fn cache_device'` over this repo
      finds nothing.
- [ ] `rg 'zero_caches_[23]d'` over `src`, `examples`, `benches`, `docs`, `info` and the
      Markdown files at the repo root finds nothing.
- [ ] `rg 'fn caches_len|fn from_vec|fn into_options|fn from_options' src` finds
      nothing.
- [ ] Both `rev` values of burn-stack name the commit of ticket 08 or a later pushed
      commit. The `[patch]` is a comment. `Cargo.lock` is current.
- [ ] `cargo test --lib -- --test-threads=1` passes, with no change to an expected value
      or a tolerance.
- [ ] `./scripts/check.sh` passes.
- [ ] `Cargo.toml` has the next minor version.
- [ ] The docs describe the code as it is:
  - the module headers of the adapters and of the capture traversals,
  - `src/family/mod.rs`,
  - the File Map line of `capture.rs`,
  - each doc that names a deleted item.

**Benches:** none. No tensor op changes.

**Out of scope:**

- The shared `Vec` body of the slot methods of Mamba-1, Mamba-2 and `RefCaches`.
- The fields of the caches and the fresh-cache constructors: ticket 06.
- The move of the container tests to burn-stack: burn-stack ticket 05.
