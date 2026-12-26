# 14: Enums for the network and the tokenizer, and a sampler for each checkpoint

Repo: burn-mamba-example

Status: ready-for-agent

Blocked by: `13-example-migrate-to-current-api.md`

Spec: `../spec.md`

**What to build:** The run wrapper no longer assumes a Mamba network, a tokenizer file or
a repeat penalty of `1.1`. Each checkpoint spec states its network, its tokenizer, its
sampler and its run lengths. A byte tokenizer exists, with no asset. A run stops with an
error on logits that are not finite. The four current checkpoints give the same text as
before. Ticket 15 then adds a checkpoint, with no change to the two run modes.

The type names below are a proposal. Keep the split between them.

### Checkpoint spec

- [ ] `CheckpointSpec` has these fields. They replace `topology`, `scan_options`,
  `tokenizer_repo_id` and `file_path_tokenizer_json`:

  | Field | Type | Content |
  |---|---|---|
  | `network` | `NetworkSpec` | `Mamba { topology, scan_options }`, the only arm in this ticket |
  | `tokenizer` | `TokenizerSpec` | `File { repo_id, file_path }`, or `Byte` |
  | `sampler` | `SamplerSettings` | `seed`, `temperature`, `top_p`, `repeat_penalty`, `repeat_last_n` |
  | `run` | `RunSettings` | `prompt`, `sequential_len`, `parallel_len` |

- [ ] The four current checkpoints have these values, which are those of the code today:
  - The sampler has the seed `299792458`, no temperature, no top-p, a repeat penalty of
    `1.1` and a `repeat_last_n` of 1024.
  - The run has the prompt `"Mamba is the"`, 80 tokens in the sequential run and 20 in the
    parallel run.
- [ ] A test compares these values for each of the four specs with the literals above.
- [ ] `NetworkSpec` has a method that gives the Mamba topology and its scan options as an
  `Option`. The bench and the manifest tests use it.

### Run wrapper

- [ ] A `Network` enum has the arm `Mamba(MambaVocabNet)`, and a `Caches` enum has the arm
  `Mamba(Vec<MambaCache>)`. `Caches` is `Clone`, because the browser page clones it.
- [ ] `Network` holds each call that depends on the arm:
  - the device,
  - the fresh caches for a batch,
  - the forward over a token list with no cache,
  - one step,
  - the width of the vocab logits, and the drop of the flag logit.
- [ ] `run_sequential` and `run_parallel` stay one copy each. They call only the methods of
  the enums, and they contain no `match` on an arm.
- [ ] A `match` on an arm has no catch-all arm (ADR-0004).
- [ ] The browser `MambaWrapperBuilder` still builds a `MambaVocabNet`. It puts it into
  `Network::Mamba` when it makes the wrapper.
- [ ] `src/common/assets.rs` reads the tokenizer file from `TokenizerSpec::File`.
  `Assets::new` panics on a spec with a byte tokenizer or with a network that is not Mamba.
  The message says that a browser front-end supports only a tokenizer file and a Mamba
  network.

### Byte tokenizer

- [ ] `Tokenizer` becomes an enum: the current reader of `tokenizer.json` in one arm, and
  `Byte` in the other. `Byte` holds no data and has no asset. The native `build_wrapper`
  fetches a tokenizer file only for `TokenizerSpec::File`.
- [ ] **Encode** gives `[254] + utf8(text)`. BOS is 254.
- [ ] **EOS.** A new method of `Tokenizer` gives the EOS id. `Byte` gives `255` directly. The
  other arm searches for the names of `EOS_TOKENS`, as `reset_prompt` does today.
- [ ] **Decode** removes the ids `254` and `255`, and then calls
  `String::from_utf8_lossy`. It does this for each value of `skip_special_tokens`.
- [ ] `src/common/token_output_stream.rs` does not change, except for its docs.

### Sampler

- [ ] `LogitsProcessorWrapper` has a constructor that takes `SamplerSettings`.
- [ ] No code outside the four specs holds the literal repeat penalty `1.1`. Today it is in
  five places:
  - two in `src/native/mod.rs`,
  - one in `src/common/assets.rs` (`Wrapper::new`),
  - one in `src/wasm/console.rs`,
  - one in `src/wasm/yew_ui/update.rs` (`Msg::ResetCaches`).
- [ ] The native binary reads the prompt and the two run lengths from `RunSettings`. The
  browser console keeps its own length of 30 tokens.
- [ ] **Finite check.** `add_logits` returns an error when it must sample and a vocab logit is
  not finite. The check comes before the repeat penalty and before the sampler. The error
  gives the position and the count of the logits that are not finite.

### Tests

These tests need no weights and no file. Each comparison is exact.

- [ ] **Byte tokenizer:**
  - `encode("Mamba is the")` gives 254, and then the 12 bytes of the text.
  - The EOS id is 255.
  - `decode(&[254, 72, 105, 255], …)` gives `"Hi"`.
- [ ] **Streaming of complete characters**, through `TokenOutputStream` with the byte
  tokenizer. No returned text of these cases holds U+FFFD:
  - The first token, 254, gives `None`.
  - `é` (`[195, 169]`): the first byte gives `None`, and the second byte gives `"é"`.
  - `蛇` (three bytes): only the third byte gives text, `"蛇"`.
  - `🐍` (four bytes) and then `a`: the four bytes give `None`, and `a` gives `"🐍a"`.
  - `🐍` alone: `decode_rest` gives `"🐍"`.
- [ ] **Accepted U+FFFD.** `String::from_utf8_lossy` gives U+FFFD in two cases, and the app
  accepts it. The tests fix this behavior:
  - The run stops inside a character. After `a`, the byte 195 gives `None`, and then
    `decode_rest` gives `"\u{FFFD}"`.
  - The model gives an invalid byte before a letter. The byte 195 gives `None`, and then `a`
    gives `"\u{FFFD}a"`.
- [ ] **Finite check:**
  - With a greedy sampler and 256 NaN logits, `add_logits` returns an error, not 255.
  - One `+∞` in 256 finite logits also gives an error.
  - Logits that are not finite at a position inside the prompt give no error, because no
    sample occurs there.
  - 256 finite logits give the index of the largest one.
- [ ] The asset tests, the manifest tests and the tokenizer tests still pass. Edit them only
  for the new field names.
- [ ] The tests pass:
  `cargo test --no-default-features --features "native,backend-flex,backend-simd,mamba1-130m,mamba2-130m,mamba3-siso-187m,mamba3-mimo-187m" -- --test-threads=1`.

### Bench and close

- [ ] `benches/model.rs` skips each entry of `CHECKPOINTS` whose network is not Mamba, through
  the `Option` method above. It compiles with no warning:
  `cargo check --benches --no-default-features --features "native,backend-flex,backend-simd,mamba1-130m,mamba2-130m,mamba3-siso-187m,mamba3-mimo-187m"`.
- [ ] Update the "Add a checkpoint" checklist and the module docs of `src/common/mod.rs` for
  the new fields. Update `docs/file-map.md` if a file moves.
- [ ] Add the byte tokenizer to `GLOSSARY.md` under "Tokenizers", through the
  `domain-modeling` skill.
- [ ] Bump the version from `0.11.0` to `0.12.0`, because public items of the library change.
- [ ] The complete check passes, with the native build, the tests and the two wasm builds:
  `./scripts/check.sh`.
- [ ] **Manual gate.** Ask the user to run one checkpoint on `flex`. Its sequential text and
  its parallel text are the same as after ticket 13. Only the user runs a checkpoint.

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
| `13-example-migrate-to-current-api.md` | burn-mamba-example | 12 |
| `14-example-enums-byte-tokenizer-and-sampler.md` (this ticket) | burn-mamba-example | 13 |
| `15-example-hnet-1stage-l-checkpoint.md` | burn-mamba-example | 14 |

- **What ticket 13 delivers.** The app at version 0.11.0, on the current API of burn-mamba:
  `MambaScanOptions`, `Vec<MambaCache>`, `fresh_caches` and
  `CheckpointSpec::scan_options`.
- **What ticket 15 adds.** A pretrained H-Net, `hnet-1stage-l`. It is a byte model with a
  greedy sampler and no tokenizer file. It adds the arm `HNet` to `NetworkSpec`, `Network`
  and `Caches`.
- **Why the finite check.** The softmax attention block gives NaN when its KV cache
  overflows. The argmax of 256 NaN logits is 255, which is the EOS of a byte model. So
  without the check, an overflow looks like a normal stop.
- **Why the stream needs no change.** A part of a character decodes to U+FFFD, which is not a
  letter. `next_token` gives text only when the text ends with a letter, so it holds the bytes
  until the character is complete. So a character that the model completes never shows a U+FFFD
  in the middle of a run.
- **Why U+FFFD at a cut is acceptable.** A run has a fixed count of bytes, so it can stop inside a
  character. The model can also give an invalid byte. U+FFFD shows both cases to the user.
- **Why 254 and 255 are safe.** No valid UTF-8 text has these bytes.

## Names that stay

| Name | What it is |
|---|---|
| `MambaWrapper`, `MambaWrapperBuilder` | The run wrapper and the builder of the browser page. The builder is for Mamba only. |
| `build_network`, `tie_lm_head`, `ALLOWED_MISSING` | The load of the Mamba checkpoints, with no change |
| `src/common/tokenizer/byte_level.rs` | The byte alphabet of the BPE tokenizers. It is not the byte tokenizer. |
| `AssetKind::Tokenizer` | The asset card of a tokenizer file in the browser page |
| `sampling::Sampling`, `LogitsProcessor` | The sampler itself. `SamplerSettings` only holds its settings. |

## References

- `src/common/mod.rs`: `CheckpointSpec`, `hf`, `MambaWrapper`, `LogitsProcessorWrapper` and the
  tests of the checkpoint list.
- `src/common/tokenizer/mod.rs`, `src/common/token_output_stream.rs`, `src/common/sampling.rs`
  and `src/common/assets.rs`.
- `src/native/mod.rs`, `src/wasm/console.rs` and `src/wasm/yew_ui/update.rs`: the callers.
- `docs/adr/0001-standalone-glue.md` and
  `docs/adr/0004-compile-time-list-run-time-pick.md`.
- Seams in `docs/agents/testing.md` of burn-mamba-example: "Tokenizer pieces", "Compiled-in
  checkpoint list", "Checkpoint against module" and "Asset state". The finite check has no
  row. Its test goes next to `LogitsProcessorWrapper`, and this ticket adds a row for it.

## Comments

- Committed locally on `main` in `burn-mamba-example` at
  `24861813c713f7160c4a3e5c3cc1774e2e37c903` (version `0.12.0`). Not pushed.
- Bench `cargo check` passed and `./scripts/check.sh` passed (52 tests passed,
  2 ignored, both wasm builds clean, zero warnings).
- Manual gate pending: native `flex` run of one checkpoint by the user to
  check that sequential and parallel text match Ticket 13 (`70f24b6`).
