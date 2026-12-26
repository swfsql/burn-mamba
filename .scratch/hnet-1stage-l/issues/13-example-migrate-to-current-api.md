# 13: Move burn-mamba-example to the current API

Repo: burn-mamba-example

Status: ready-for-agent

Blocked by: `12-softmax-attention-fast-path.md`

Spec: `../spec.md`

**What to build:** burn-mamba-example builds on the current burn-mamba, and through it
on the current burn-stack. The four checkpoints `mamba1-130m`, `mamba2-130m`,
`mamba3-siso-187m` and `mamba3-mimo-187m` give the same text as before, natively and in
the browser. This ticket adds no checkpoint and no feature.

### Pin and version

- [ ] Take the hash of the pushed commit of ticket 12. If it is not pushed, push it from
  burn-mamba first.
- [ ] Set the `burn-mamba` rev in `Cargo.toml` to that hash. Follow the pin steps of
  `docs/agents/issue-tracker.md`, "The burn-mamba pin". Leave the `path` lines commented
  out.
- [ ] Keep the `burn` line at `0.22.1`, which is the active line of burn-mamba.
- [ ] Do not add a `burn-stack` line. The burn-stack rev comes from the pin of burn-mamba,
  and the app reaches burn-stack through `burn_mamba::burn_stack`. `Cargo.lock` then has
  one `burn-stack` entry, at 0.53.0 or later.
- [ ] Bump the version from `0.10.0` to `0.11.0`, because the pin moves to a new minor
  version of burn-mamba.

### API changes

- [ ] Change these items in `src/common/mod.rs`, `src/common/assets.rs` and
  `benches/model.rs`:

  | Now | New |
  |---|---|
  | `MambaSsdPath` | `MambaScanOptions` |
  | `MambaSsdPath::Mamba2(Mamba2SsdPath::SerialRecalculated(None))` | `MambaScanOptions::Mamba2(Mamba2ScanOptions::new(SsdPath::SerialRecalculated))` |
  | `MambaSsdPath::Mamba3(Mamba3SsdPath::SerialRecalculated(Some(CHUNK_LEN)))` | `MambaScanOptions::Mamba3(…)` over `Mamba3ScanOptions::new(SsdPath::SerialRecalculated)`, with the chunk length and the pathway set |
  | `MambaCaches` | `Vec<MambaCache>` |
  | `mamba.layers.zero_caches_2d(&x_bd)` | `mamba.layers.fresh_caches(batch, &device)` |
  | `.with_has_learnable_init_state(false)` on Mamba-2 and Mamba-3 | no call |
  | the assert on `has_learnable_init_state` in `each_mamba3_checkpoint_keeps_the_reference_rotation` | no assert |

- [ ] For the two Mamba-3 checkpoints, call `.with_chunk_len(Some(CHUNK_LEN))` and
  `.with_pathway(Pathway::SingleSsd)`. The pathway is the default. The explicit value keeps
  a later default of burn-mamba from changing a checkpoint.
- [ ] `each_mamba3_checkpoint_keeps_its_own_chunk_len` reads `chunk_len` and `ssd_path` from
  the `Mamba3ScanOptions`. It still expects 64 for SISO and 16 for MIMO.
- [ ] Rename our own items to the current terms: `CheckpointSpec::ssd_path` and the
  `ssd_path()` functions become `scan_options`, and `empty_caches` becomes `fresh_caches`.
- [ ] Update the prose that says "zero caches" to "fresh caches", in comments, docs and
  `README.md`. Update the "Add a checkpoint" checklist for `scan_options()`.
- [ ] `rg -n "MambaSsdPath|MambaCaches|SsdPath::SerialRecalculated\(|zero_cache|empty_caches|learnable_init_state" src benches docs README.md`
  finds nothing.

### No change of behavior

- [ ] Each topology keeps each of its values. The other calls of each topology stay
  unchanged, and so do the key remapping, the manifests and `ALLOWED_MISSING`.
- [ ] The sampler, the prompt and the run lengths stay unchanged: a repeat penalty of `1.1`
  over 1024 tokens, 80 tokens in the sequential run and 20 in the parallel run.
- [ ] The manifest tests pass with no edit of a manifest or of a rule:
  `checkpoints_and_modules_hold_the_same_tensors` and `remapping_rules_all_fire`. They are
  exact comparisons, with no float tolerance.
- [ ] The bench compiles:
  `cargo check --benches --no-default-features --features "native,backend-flex,backend-simd,mamba1-130m,mamba2-130m,mamba3-siso-187m,mamba3-mimo-187m"`.
  `scripts/check.sh` builds no bench, so this command is separate.
- [ ] The complete check passes, with the native build, the tests and the two wasm builds:
  `./scripts/check.sh`.

### Manual gate

- [ ] Only the user runs a checkpoint. Ask the user to run the native binary for each of the
  four checkpoints on `flex`, before and after this change, with `MAMBA_CHECKPOINT=<id>`. For
  each checkpoint, the sequential text and the parallel text are the same before and after.
  Record the result under `## Comments`.
- [ ] A push to `main` deploys the browser pages. Push only when the user asks.

## Context

The order of the tickets of this effort is below. They all stay in
`.scratch/hnet-1stage-l/issues/` of burn-mamba, and each one changes one repo.

| Ticket | Repo | Blocked by |
|---|---|---|
| `07-reconcile-burn-stack-branches.md` | burn-stack | none |
| `08-burn-stack-grad-horizon-hook.md` | burn-stack | 07 |
| `09-mamba3-rope-trick-rename.md` | burn-mamba | none |
| `10-burn-mamba-pin-gates-and-padding-prep.md` | burn-mamba | 08, 09 |
| `11-softmax-attention-family-and-contracts.md` | burn-mamba | 10 |
| `12-softmax-attention-fast-path.md` | burn-mamba | 11 |
| `13-example-migrate-to-current-api.md` (this ticket) | burn-mamba-example | 12 |
| `14-example-enums-byte-tokenizer-and-sampler.md` | burn-mamba-example | 13 |
| `15-example-hnet-1stage-l-checkpoint.md` | burn-mamba-example | 14 |

- **Why this ticket waits for ticket 12.** burn-mamba-example then moves its burn-mamba pin
  one time for this effort, and not two times.
- **What ticket 12 delivers.** A pushed burn-mamba commit, at 0.97.0 or later, with the
  softmax attention family and its fast path. It pins burn-stack 0.53.0 or later. This
  ticket uses neither the family nor the hook of ticket 08.
- **The start.** The example is at burn-mamba 0.76.0 (`fefae52c`), which pins burn-stack
  0.38.0.
- **What a trial showed.** The table above comes from a trial build against burn-mamba
  0.95.0. With only those changes, the native build, the browser page and the bench
  compiled. The tests passed (38 passed, 2 ignored). The trial did not include tickets 07
  to 12, and it did not build the browser console.
- **Changed defaults.** Between the two versions, the block configs lost only
  `has_learnable_init_state`. They got no new field and no new default.
- **Why a separate ticket.** Tickets 14 and 15 change the structure of the app. This ticket
  is only the move, so its review stays small.

## Names that stay

| Name | What it is |
|---|---|
| `SsdPath` | The current enum of burn-mamba: the SSD path, with no chunk length |
| "SSD path" in prose | The current term for the method of the scan. The scan options hold it. |
| `MambaVocabNet`, `MambaVocabNetConfig`, `MambaBlockConfig` | Current types of burn-mamba |
| `tie_lm_head`, `token_pairs`, `padded_vocab_size` | Our own functions, with no change |

The items that go are those of the left column of the table in "API changes", and our own
names `ssd_path` and `empty_caches`.

## References

- `src/common/mod.rs`: `CheckpointSpec`, `hf`, `MambaWrapper` and the tests.
- `src/common/assets.rs`: `Wrapper::caches`. `src/wasm/yew_ui/update.rs` and
  `src/wasm/console.rs` call `empty_caches`.
- `../burn-mamba/src/mamba2/scan_options.rs` and
  `../burn-mamba/src/mamba3/scan_options.rs`: the scan options.
- `../burn-mamba/src/family/block.rs`: `MambaCache` and the network aliases.
- `docs/adr/0002-hardcoded-topologies.md`: why each value of a topology is explicit.
- Seams in `docs/agents/testing.md` of burn-mamba-example: "Compiled-in checkpoint list",
  "Checkpoint against module" and "Sequential against parallel".

## Comments

- Committed locally on `main` in `burn-mamba-example` at
  `70f24b6066ddd668d82b14c76da6d78ddca591ab` (version `0.11.0`, pinning
  `burn-mamba` to `d2c7a06424c15d5e66f7d7e27a200f4ce555aba1`, single
  `burn-stack` `0.53.0` in `Cargo.lock`). Not pushed.
- Added `activation_bias: None` to the `GatedMlpConfig` struct literal in
  `mamba3_187m::mlp` to satisfy burn-stack `0.53.0` while keeping plain SiLU.
- `rg` check for old names found 0 matches, bench `cargo check` passed, and
  `./scripts/check.sh` passed (38 tests passed, 2 ignored, both wasm builds
  clean, zero warnings).
- Manual gate pending: before (`120d533`) and after (`70f24b6`) native `flex`
  runs of all four checkpoints by the user. Note that burn-stack ADR-0010
  changed RMS norm to `sqrt(max(mean(x^2), eps))` between the two pins.
