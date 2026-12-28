# Coding standards

Review standards for `burn-mamba`. Mechanical checks (warnings, doc links, host
paths, banned test patterns and STE-100 lint) run in `scripts/check.sh`.

## Code

- Keep `burn-stack` block-agnostic by default and keep Mamba-specific code in
  `burn-mamba` (ADR-0002).
- `#![warn(missing_docs)]` is on. Document every new public item. Keep
  `cargo check` and `cargo doc --all --no-deps` free of warnings.
- In `Cargo.toml`, if `burn-stack` also has a feature, forward that feature to
  it (ADR-0002). Add every new cubecl backend feature to `build.rs` as well.
- Write a contraction, outer product, multi-axis reduction, axis reorder or
  broadcast scale (one that needs an `unsqueeze` or an `expand`) as one
  `burn::tensor::einsum!` call (the literal macro, never `Tensor::einsum`). On
  `F<B, D>`, use `f_einsum!` of burn-stack, with the same rules.
  - The subscripts are the shape-suffix letters of the operands
    (`einsum!("bnlhr,bnhpr->bnlhp", c_bnlhr, state_bnhpr)`). A suffix that
    repeats a letter for two axes takes the subscripts of "Einsum subscripts"
    in `docs/notation.md`. A comment at the call or the doc comment of the
    function names each subscript that `docs/notation.md` does not give, or
    gives with another meaning.
  - In a call with three or more operands, order the operands so that no
    intermediate is larger than necessary: `einsum!` contracts from left to
    right.

  Exceptions:
  - The SISO twins: `mimo_outer_sum_siso`, `step_readout_siso` and the `qk`
    dot of `y_diag_correction_siso` and of its `F` twin. `einsum!` changes a
    contracted axis of size 1 into a `matmul`, and the twin exists to prevent
    that `matmul`.
  - A test oracle that computes the direct form of a contraction, when the
    code under test uses `einsum!` for that contraction. Then the test and the
    code do not share one executor.
- Do not run `cargo fmt`. Edit files with Edit and Write tools only.

## Test devices and assertions

- Take every test device from burn-stack's `test_device()` (fp16 under
  `dev-f16`), never from `Device::default()`. Dtype defaults are global, and the
  first tensor sets them for the process.
- Pass every float tolerance through `dtype_tol` (the fp32 value stays exact).
- Compare values that can grow large with `max_rel_diff`.
- Read tensors back to the host with `try_into_vec_as`, not `try_to_vec`.

## Docs and prose

- Load the `asd-ste100` skill before writing code comments, rustdoc or Markdown
  docs, and write in its style.
- Write every local path in a repo file relative to the repo.
- Use the terms of `GLOSSARY.md` and `../burn-stack/GLOSSARY.md`. `_Avoid_`
  applies to our own words. A doc can use a source word in quotes or backticks
  when it cites that source (ADR-0008).
- Describe the code as it works now. Delete changelog prose where you find it:
  old states beside the current state, "verified by", dates and PR history.
- Update `docs/file-map.md` in any change that adds, deletes or renames a listed
  file or directory.
- Keep names and docs in sync in the same change. A rename of an identifier
  updates comments, messages, READMEs, `info/`, `GLOSSARY.md` and ADRs. A term
  change renames every matching identifier.
- Add new domain terms to `GLOSSARY.md` through
  `/mattpocock-skills:domain-modeling`. Record architectural trade-offs in
  `docs/adr/`, and put mechanisms and math in file module headers.
