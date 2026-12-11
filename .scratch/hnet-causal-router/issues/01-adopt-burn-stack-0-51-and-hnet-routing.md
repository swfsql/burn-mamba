# 01: Adopt burn-stack 0.51.0, kept_bs and hnet-stories routing controls

Status: resolved

Blocked by: `../burn-stack/.scratch/hnet-causal-router/issues/01-paired-routing-mode-and-kept-bs.md`, `../burn-stack/.scratch/hnet-causal-router/issues/02-per-stage-router-kind.md`, `../burn-stack/.scratch/hnet-causal-router/issues/03-relax-hnet-forward-to-block.md`, `../burn-stack/.scratch/hnet-causal-router/issues/04-optional-decoder-and-forward-main.md`

Spec: `../spec.md`

**What to build:** `burn-mamba` builds and passes tests against the pushed
`burn-stack` 0.51.0 commit. Every consumer call site uses `kept_bs` instead of
`chunk_boundary_bs`. `MambaHNetVocabNet` tests cover `End` mode with both
`Cosine` and `Predictor` routers on a real Mamba family. `hnet-stories` exposes
CLI and config options for routing mode and router kind while keeping existing
defaults unchanged.

- [x] Push the completed `burn-stack` 0.51.0 commits, update both `burn-stack`
  `rev` pins in `burn-mamba` (leaving `[patch]` commented out), and update the
  lockfile.
- [x] Update `hnet-stories` and any other `burn-mamba` references from
  `chunk_boundary_bs` to `kept_bs`.
- [x] Expose routing mode (`Start` default, `End`) and router kind (`Cosine`
  default, `Predictor`) in `hnet-stories` config and CLI flags without breaking
  default runs.
- [x] Add family tests checking `MambaHNetVocabNet` config round-trip and
  forward-versus-step parity in `End` mode with `Cosine` and `Predictor`
  routers.
- [x] Run `./scripts/check.sh` (including `cargo test --lib` and
  `cargo test --examples`) with zero warnings.

## Context

Final ticket of Direction 1. Starts after `burn-stack` tickets `01` to `04` are
resolved and pushed. Follow the burn-stack pin procedure in
`docs/agents/issue-tracker.md` before committing.

## Names that stay

- Fixed-length scan wording in `src/family/tests/` ("chunk boundary" between
  fixed SSD scan chunks) stays unchanged. Rename only H-Net's `chunk_boundary_bs`
  in `examples/hnet-stories/inference.rs`.

## References

- Consumer call sites: `examples/hnet-stories/inference.rs`,
  `examples/hnet-stories/model.rs`, `src/family/tests/block.rs`,
  `src/family/tests/config.rs`.
- Test seams (`docs/agents/testing.md`): family tests in `src/family/tests/`
  and example tests (`cargo test --examples -j 1 -- --test-threads=1`).
- Verification commands: `cargo test --lib -- --test-threads=1`,
  `cargo test --examples -j 1 -- --test-threads=1` and `./scripts/check.sh`.

## Comments

### Mutation result

- `show_chunks_marks_before_in_start_mode_and_after_in_end_mode` failed first
  before updating `show_chunks` (`"hell|o"` instead of `"hello|"`).
- Defaulting `routing_mode` to `End` and removing the `End`-mode guards in
  `ModelFlags::parse` plus omitting stage routing setters in `model_config`
  failed `default_model_flags_preserve_start_cosine_config`,
  `invalid_routing_flags_panic`, and `routing_flags_configure_end_mode_and_knobs`.

