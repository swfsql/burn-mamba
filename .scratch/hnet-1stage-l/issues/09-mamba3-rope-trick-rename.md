# 09: Rename the RoPE-trick code of Mamba-3

Repo: burn-mamba

Status: resolved

Blocked by: None (can start immediately)

Spec: `../spec.md`

**What to build:** The code of the RoPE trick has `rope_trick` in its names. So no
reader mixes it with the rotary position embedding that ticket 11 adds. This is a
mechanical rename. It changes no value, no gradient and no cache.

- [ ] Rename these items:

  | Now | New |
  |---|---|
  | file `src/mamba3/rotation/rope.rs`, module `mamba3::rotation::rope` | file `src/mamba3/rotation/rope_trick.rs`, module `mamba3::rotation::rope_trick` |
  | `apply_rope` | `apply_rope_trick` |
  | `apply_rope_partial` | `apply_rope_trick_partial` |
  | `mamba3::rotation::rope::wrap_angle` | `mamba3::rotation::wrap_angle`, in `src/mamba3/rotation/mod.rs` |

- [ ] Leave no alias and no re-export under an old name.
- [ ] Rename the matching locals: `x_rope`, `x_rope_rotated`, `x_h1_rope` and
  `x_h2_rope` in the module, and `b_rope` in `src/mamba3/rotation/tests.rs`. Put
  `rope_trick` in place of `rope`.
- [ ] Rename `rope_pairs` and the `rope(...)` of the header formulas in
  `scripts/mamba-3/architecture_deltas.py` in the same way. Do the same with the
  `\mathrm{rope}` of `info/mamba-3/architecture-deltas.md`.
- [ ] Update each doc link, comment, message and import that uses an old name. This
  includes the headers of `src/mamba3/mamba3.rs` and `src/mamba3/rotation/mod.rs`.
- [ ] In `docs/source-terms.md`, rename our functions in the last column, "Our code
  follows", of two rows:
  - line 134, "Cumulative angle": `apply_rope_partial` becomes
    `apply_rope_trick_partial`. The `apply_rope` of the mamba3-minimal column of the same
    line stays.
  - line 137, "Pair layout": `apply_rope` becomes `apply_rope_trick`, and
    `apply_rope_partial` becomes `apply_rope_trick_partial`.
- [ ] Update `docs/file-map.md`: `rope.rs` becomes `rope_trick.rs`. The function
  `wrap_angle` is now in the entry of `rotation/`.
- [ ] Bump the version in `Cargo.toml` from `0.95.0` to `0.96.0`, because public
  paths break. Run `cargo check` to update `Cargo.lock`.
- [ ] This search finds only names of the table "Names that stay":
  `rg -n "apply_rope\b|apply_rope_partial|rotation::rope\b|rope\.rs|_rope\b" src examples docs info scripts README.md`.
- [ ] The rotation tests and the helper tests pass with their tolerances unchanged:
  `dtype_tol(1e-4)` (`VAL_TOL`) for values and `dtype_tol(1e-3)` (`GRAD_TOL`) for
  gradients. Commands:
  - `cargo test --lib mamba3::rotation -- --test-threads=1`
  - `cargo test --lib mamba3::helpers -- --test-threads=1`
- [ ] The script of the note still passes:
  `python3 scripts/mamba-3/architecture_deltas.py`.
- [ ] The diff changes no numeric literal, no op and no tolerance.
- [ ] The complete check passes: `./scripts/check.sh`.

## Context

The order of the tickets of this effort is below. They all stay in
`.scratch/hnet-1stage-l/issues/` of burn-mamba, and each one changes one repo.

| Ticket | Repo | Blocked by |
|---|---|---|
| `07-reconcile-burn-stack-branches.md` | burn-stack | none |
| `08-burn-stack-grad-horizon-hook.md` | burn-stack | 07 |
| `09-mamba3-rope-trick-rename.md` (this ticket) | burn-mamba | none |
| `10-burn-mamba-pin-gates-and-padding-prep.md` | burn-mamba | 08, 09 |
| `11-softmax-attention-family-and-contracts.md` | burn-mamba | 10 |
| `12-softmax-attention-fast-path.md` | burn-mamba | 11 |
| `13-example-migrate-to-current-api.md` | burn-mamba-example | 12 |
| `14-example-enums-byte-tokenizer-and-sampler.md` | burn-mamba-example | 13 |
| `15-example-hnet-1stage-l-checkpoint.md` | burn-mamba-example | 14 |

- **Two different rotations (ADR-0013).** The **rotation** of Mamba-3 is a factor
  of the state transition, with a data-dependent angle. The **RoPE trick** moves it
  into B and C. The **rotary position embedding** turns q and k by a fixed angle
  for each position. The two share no code.
- **Why `wrap_angle` moves.** It reduces any rotation angle modulo `2π`, and the
  angle cache also uses it. It is not a part of the RoPE trick.
- This ticket needs no burn-stack change, so the burn-stack pin does not move.

## Names that stay

| Name | What it is |
|---|---|
| "RoPE trick" | Our term in `GLOSSARY.md`. The new names come from it. |
| `rope_fraction`, `rotary_dim_divisor` | Fields of the official code, quoted in `docs/source-terms.md` |
| `num_rope_angles` | A name of the official code, in `docs/notation.md`, `src/mamba3/spec.rs` and `src/mamba3/mamba3.rs` |
| `rope`, `rotary` and `apply_rope` in `docs/source-terms.md`, only where the text quotes the official code or mamba3-minimal | Names of the sources: the first column of an entry, and the source columns of the last table. The column "Our code follows" has our names, so it changes. |
| "data-dependent RoPE", "Data-Dependent RoPE Equivalence" | Quotes from the Mamba-3 paper, in `README.md` and in module headers |
| "RoPE" after `_Avoid_` in `GLOSSARY.md` | Entries that tell a writer not to use the word |
| "rotary position embedding" | Our term for the positional encoding. Ticket 11 uses it. |
| `rotate_bc_forward`, `RotationKind`, `rotation_fraction` | Names of the rotation, not of the RoPE trick |
| `rotate_pairwise` | An argument of the renamed functions. Its name comes from the official code. |
| "RoPE" in `docs/adr/0013-*.md` and `docs/adr/0015-*.md` | ADR text about the rotary position embedding |

The items that go are only those of the rename table, the listed locals, and the two
names in the script and the note. Each mention of them in our own prose changes too.

## References

- `src/mamba3/rotation/rope.rs`: the module to rename.
- `src/mamba3/rotation/mod.rs`: the module header, the `pub mod` line and the
  callers in `rotate_bc_forward`.
- `src/mamba3/helpers/tests.rs`: a test that imports `wrap_angle`.
- `examples/reset/README.md` and `examples/reset/rotor/model.rs`: prose that names
  `wrap_angle` with no path. It stays correct.
- `docs/adr/0013-burn-mamba-also-hosts-softmax-attention.md`: the reason for the
  rename.
- Seam in `docs/agents/testing.md`: "Mechanism against its direct form". The
  existing tests are the proof, and no new test is necessary.

## Comments

- Committed on `hybrid` at `c39d48cd2e860051086b0414533c7ffb7bb01767`, at
  version `0.96.0`.
- `rg -n "apply_rope\b|apply_rope_partial|rotation::rope\b|rope\.rs|_rope\b" src examples docs info scripts README.md`
  matched only the three quoted `apply_rope` entries in `docs/source-terms.md`.
- `cargo test --lib mamba3::rotation -- --test-threads=1`,
  `cargo test --lib mamba3::helpers -- --test-threads=1`,
  `python3 scripts/mamba-3/architecture_deltas.py` (35 passed, 0 failed), and
  `./scripts/check.sh` passed with zero warnings.
