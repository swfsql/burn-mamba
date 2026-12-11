# hnet-stories

A character-level [H-Net](https://arxiv.org/abs/2507.07955) on the
TinyStories corpus of the [`tiny-stories`](../tiny-stories/README.md)
example. This example is a work in progress: its sizes and hyperparameters
are placeholders until a parameter search.

An H-Net does not read a fixed tokenization. Each **stage** runs a stack at
the resolution of its input, and a router marks each chunk start or chunk end.
The stage keeps only the marked positions, its inner H-Net runs on that shorter
sequence, and the stage expands the result back. The innermost stack is the
**main stack**. The H-Net itself is block-generic and lives in
`burn_stack::modules::hnet` (its module header holds the math). This example
selects the families through `MambaHNetVocabNet`.

```bash
# train and then sample (downloads the 673MB parquet once, if not cached yet)
cargo run --release --example hnet-stories --features backend-flex -- --training --inference
# sample the trained model, with the chunk starts marked
cargo run --release --example hnet-stories --features backend-flex -- --inference \
    --artifacts-path <DIR> -- --show-chunks
```

## The model

`model.rs` holds the config. One stage is the default:

| Part | Width | State rank | Stack |
|---|---|---|---|
| stage 0 (characters) | 32 | 32 | 2 encoder layers, 2 decoder layers, no MLP |
| stage 1 (`--stages 2`) | 48 | 32 | 2 encoder layers, 2 decoder layers, no MLP |
| main stack | 64 | 64 | 4 layers with a SwiGLU MLP |

- Every stack is Mamba-3, with the complex (`Complex2D`) rotation, as in
  `tiny-stories`. The reference has Mamba-2 in the stages and attention in the
  main stack.
- The embedding is tied to the LM head, and a token is the pair (character,
  case flag), as in `tiny-stories`.
- Four learnable **start embeddings** open every story (`n_start_embeddings`).
  They go in front of the H-Net, so it routes them like characters. The output
  of the last start embedding predicts the first character. So an unprompted
  sample needs no seed character. The stacks of an H-Net take no class
  latents.
- For a new model, `-- --routing-mode <start|end>` selects chunk-start
  (`start`, default) or chunk-end (`end`) routing on every stage, and
  `-- --router-kind <cosine|predictor>` selects the cosine (`cosine`, default)
  or single-position predictor (`predictor`, requires `end` mode) router.
  `-- --learnable-init-smooth` enables a learnable initial smooth vector per
  stage, and `-- --force-end-on-start` forces a chunk end on the last start
  embedding at stage 0 (requires `end` mode).

## The training recipe

The model config (`HNetStoriesConfig`) also holds the recipe, so a resumed
run keeps it:

- **The ratio loss** of each stage steers the share of positions that start a
  chunk toward `1/Nˢ` (`ratio_targets`, 4 characters per chunk at stage 0).
  Its weight is `ratio_weight`: `0.3`, ten times the reference value. Early
  in training, the router of a model this small can start almost no chunk.
  It is an extra loss: the backward adds it to the next-character loss. The
  metrics report the next-character loss alone.
  `-- --chunk-log N` prints the chunk ratio of each stage every `N` training
  windows.
- **A learning rate per stage.** Each stage trains at the rate of the
  LR schedule times `λˢ` (`lr_multipliers`). The default is the heuristic of the
  paper, normalised to `1` at the main stack. A stage sees more positions
  per training step and is narrower, so it takes a larger rate.
- **Runs of windows.** A story trains window by window, and the state carries
  from one window to the next (see "Runs and the frontier" in the
  `tiny-stories` README). A window holds 1024 characters (`-- --seq-len`), so
  most stories fit in one window. The first window of a story opens with the
  start embeddings. An H-Net takes no packed rows (`--pack`): its chunks would
  move the resets.

## Sampling

`--inference` prints one story per temperature and a continuation of each
prompt (`-- --prompt <TEXT>`, repeatable).

- `-- --show-chunks` marks each kept character: before the character in
  `start` mode and after it in `end` mode (`|` for one stage, `‖` for two).
- `-- --step-mode masked` (the default) steps the inner H-Net of a stage on
  every row. It keeps the old inner state on rows whose position is not kept.
  Every step then runs the same kernels, so on CUDA the decode replays one
  recording. `-- --step-mode gathered` steps the inner H-Net only on rows
  whose position is kept. It reads the decisions on the host, so it runs
  eagerly.

## Scaling up

The defaults are small enough for a CPU (`backend-flex`). For a larger model,
change the widths and depths in `model.rs` (a new artifacts directory takes
them), and train on `backend-cuda`.
