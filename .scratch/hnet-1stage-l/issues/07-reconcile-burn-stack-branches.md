# 07: Reconcile the burn-stack branches

Repo: burn-stack

Status: resolved

Blocked by: None (can start immediately)

Spec: `../spec.md`

**What to build:** One burn-stack history that holds the work of `main` and of
`hybrid`. The two branches point at the same commit, at version 0.53.0. Every
caller uses `fresh_cache`, and `./scripts/check.sh` passes. The change adds no
feature.

- [ ] Merge `hybrid` into `main` with a merge commit. Do not rebase, because
  consumers pin commits of both branches.
- [ ] Change the five `zero_cache` calls in `src/modules/activation/tests.rs`
  to `fresh_cache`. Two are on a router, and three are on a block.
- [ ] Change `zero_cache` to `fresh_cache` in
  `docs/adr/0011-a-causal-block-is-a-block-with-a-step.md`.
- [ ] `rg -n "zero_cache" src docs README.md AGENTS.md` finds nothing.
- [ ] Bump the version in `Cargo.toml` from `0.52.0` to `0.53.0`, in the commit
  that completes the merge.
- [ ] The activation tests pass with their current tolerances:
  `cargo test --lib activation -- --test-threads=1`.
- [ ] The complete check passes: `./scripts/check.sh`.
- [ ] Fast-forward `hybrid` to the new commit of `main`. Then
  `git rev-parse main hybrid` gives the same hash two times.
- [ ] After the review, push both branches with no force-push. Write the pushed
  hash under `## Comments`, because ticket 08 starts from it.

## Context

The order of the tickets of this effort is below. They all stay in
`.scratch/hnet-1stage-l/issues/` of burn-mamba, and each one changes one repo.

| Ticket | Repo | Blocked by |
|---|---|---|
| `07-reconcile-burn-stack-branches.md` (this ticket) | burn-stack | none |
| `08-burn-stack-grad-horizon-hook.md` | burn-stack | 07 |
| `09-mamba3-rope-trick-rename.md` | burn-mamba | none |
| `10-burn-mamba-pin-gates-and-padding-prep.md` | burn-mamba | 08, 09 |
| `11-softmax-attention-family-and-contracts.md` | burn-mamba | 10 |
| `12-softmax-attention-fast-path.md` | burn-mamba | 11 |
| `13-example-migrate-to-current-api.md` | burn-mamba-example | 12 |
| `14-example-enums-byte-tokenizer-and-sampler.md` | burn-mamba-example | 13 |
| `15-example-hnet-1stage-l-checkpoint.md` | burn-mamba-example | 14 |

- **Why the branches differ.** Their merge base is `98a6d65`. `main` (`dfe8078`)
  added the chunk cap, `force_keep_all` and the activation bias. `hybrid`
  (`bd8f50c`) renamed `zero_cache` to `fresh_cache` and added glossary entries.
- **Why the version changes.** Both branches are at 0.52.0, with different
  content. One new number names the merged content.
- **What a trial merge showed.** Git reports no conflict. The merged code does not
  compile, because the activation tests of `main` still call `zero_cache`. With
  those five calls changed, this command passes:
  `cargo check --all-targets --features examples-common`.
- The trial ran only that command. It did not run the tests.
- If a branch moved after these commits, merge its current head and search for
  `zero_cache` again.

## Names that stay

| Name | What it is |
|---|---|
| "zero cache" after `_Avoid_` in `GLOSSARY.md` | The entry that tells a writer not to use the term |
| `zero_state` in `src/reference.rs` | The zero state of the reference block, not a cache |
| `RouterCache::zeros` in `src/modules/hnet/routing.rs` | The constructor that `Router::fresh_cache` calls |

Only the method name `zero_cache` goes, in the two files above.

## References

- `src/modules/activation/tests.rs`: the callers to change. The seam is "One
  module alone" in `docs/agents/testing.md` of burn-stack.
- `Block::fresh_cache` in `src/modules/mod.rs`, and `Router::fresh_cache` in
  `src/modules/hnet/routing.rs`: the methods to call.
- `AGENTS.md` of burn-stack, "Workspace rules": the rules for a commit, a push
  and a version bump.

## Comments

- Pushed burn-stack merge commit `bd5f5cead2640b854ee7d8da5e649758a9c3129d` to
  `main` and fast-forwarded `hybrid` to the same hash, at version `0.53.0`.
- `rg -n "zero_cache" src docs README.md AGENTS.md` gave no matches.
- `cargo test --lib activation -- --test-threads=1` and `./scripts/check.sh`
  (345 passed, 0 failed, 4 ignored) passed.
