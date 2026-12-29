# hnet-stories

A character-level [H-Net](https://arxiv.org/abs/2507.07955) on the cased
TinyStories corpus of the [`tiny-stories`](../tiny-stories/README.md)
example. The default is a 2-stage H-Net of 984,479 parameters. A parameter
search below 1,000,000 parameters chose it and its training recipe. Its second
stage ends its chunks after the space of a word (`word␣│`). But it does not
chunk as the Cartesia H-Net does. It keeps a new word whole from its first
mention (see [What the chunks learn](#what-the-chunks-learn)).

An H-Net does not read a fixed tokenization. Each **stage** runs a stack at
the resolution of its input, and a router marks each chunk end (or chunk
start). The stage keeps only the marked positions, its inner H-Net runs on
that shorter sequence, and the stage expands the result back. The innermost
stack is the **main stack**.

The H-Net itself is block-generic and lives in
`burn_stack::modules::hnet` (its module header holds the math). This example
builds a hybrid H-Net (`MambaHybridHNetVocabNet`): each stack can hold
Mamba-3 layers and causal softmax attention layers. Every stack of the two
defaults is Mamba-3 (see [Hybrid configs](#hybrid-configs)).

```bash
# train the default for the 9600 steps of the recipe (downloads the 673MB
# parquet once, if not cached yet), then sample with the chunks marked
cargo run --release --example hnet-stories --features backend-cuda -- --training --inference \
    -b 9600 -- --grad-checkpointing --show-chunks
# sample a trained model again, with the chunk ends marked
cargo run --release --example hnet-stories --features backend-cuda -- --inference \
    --artifacts-path <DIR> -- --show-chunks
# inspect the chunks of the trained model on the probe texts
cargo run --release --example hnet-stories --features backend-cuda -- \
    --artifacts-path <DIR> -- --chunk-probe
```

The recipe has 9600 training steps. Pass `-b 9600`: after the decay, the
learning rate stays at its floor until the end of the epoch, which is longer.
A T4 runs the default at ~1.25 s per step (~3.4 h). `backend-flex` also runs
it, but slowly.

## The model

`model.rs` holds the config. All widths are 128, every stack joins its layers
with 4-stream Multi-Gate Residuals, and the LM head is untied from the
embedding. `×2` is one real layer that the stack applies twice (a virtual
layer, with no extra parameters except its own pre-norm and the untied block
parameters).

| Part | Default (2 stages) | `--stages 1` |
|---|---|---|
| stage 0 encoder / decoder | 1 real layer ×2 / 2 real layers | 1 real layer ×2 / 1 real layer ×2 |
| stage 0 block | state rank 96, head 32, `Quaternion4D` on 4.2% of the state | state rank 128, head 16, `Real1D` |
| stage 1 encoder / decoder | 2 real layers / 1 real layer ×2 | – |
| stage 1 block | state rank 64, head 32, `Quaternion4D` on 6.25% | – |
| main stack | 2 real layers ×6 | 5 real layers |
| main block | expand 1, state rank 48, head 16, `Quaternion4D` on 8.4% | expand 2, state rank 64, head 16, `Quaternion4D` on 6.25% |
| router | `MlpPredictor` (reads one position), `End` mode | `DeltaMlp` (reads a position and its change), `End` mode |
| target chunk length `Nˢ` | 3 characters, then 2 stage-0 chunks (6× in total) | 1.25 characters |
| ratio loss weight `αˢ` | 0.03, 0.01 | 0.3 |
| LR multipliers `λˢ` | 1.2, 1.1, 1.0 | 1.118, 1.0 |
| parameters | 984,479 | 998,776 |

- **`End` routing.** A router marks the last position of a chunk.
- **Start embeddings.** Four learnable start embeddings open every story
  (`n_start_embeddings`). The H-Net routes them like characters, and stage
  0 always ends a chunk on the last of them (`force_end_on_start`). The
  output of the last one predicts the first character, so an unprompted
  sample needs no seed character.
- **Gated dechunking.** Each stage scales its expanded output and its
  residual with a learned gate, which starts at 1 (`gated_dechunk`).
- **Learnable initial smoothing.** A fresh row starts the smoothing of each
  stage from a learnable vector (`learnable_init_smooth`).
- **The routing flags** change only the routing of a new model, not its
  sizes: `-- --routing-mode <end|start>`, `-- --router-kind <kind>` (the
  predictor kinds require `end`), `-- --no-learnable-init-smooth` and
  `-- --no-force-end-on-start`. `start` mode defaults to the `cosine`
  router, and its projections take the 2-stage H-Net above 1,000,000
  parameters.

## The training recipe

`main.rs` (`training_recipe`) holds the training config of a new run, and
the model config (`HNetStoriesConfig`) holds the rest of the recipe. A
resumed run keeps both.

- **Optimizer.** Muon on the hidden weight matrices of every stack, AdamW on
  everything else, both with a weight decay of 0.1. `--adamw` selects plain
  AdamW.
- **Length buckets.** One batch holds stories of similar length (buckets of
  1024, 1536, 2048, 3072 and 4160 characters), about 7450 scored characters
  per batch. A batch is one window, so every story trains whole, from its
  start embeddings to its end. A training step is one batch.
- **LR schedule.** A linear warmup to `4·10⁻³` over 128 steps, `4·10⁻³` to
  step 4630, `10⁻³` to step 8000, then a cosine to `10⁻⁵` at step 9440.
  Each stage trains at that rate times `λˢ`.
- **The ratio loss** of each stage steers the share of kept positions toward
  `1/Nˢ`, with the weight `αˢ`. The backward adds it to the next-character
  loss. The metrics report the next-character loss alone.
  `-- --chunk-log N` prints the chunk ratios of each stage every `N`
  training steps.
- **Scan.** Every chunkwise forward takes chunks of 32 positions
  (`-- --ssd-chunk-len`). `-- --grad-checkpointing` saves VRAM at a small
  cost in time, with the same losses.
- An H-Net takes no packed rows (`--pack`): its chunks would move the resets.

## Results of the search

One seed per H-Net, on CUDA (T4). The validation score is bits per character
(the character plus its case flag) over 256 whole validation stories
(207,187 characters). The scores at 3230 and 5630 steps come from branches of
the same run that start the final cosine earlier (at steps 2630 and 4630).

| Model | Parameters | 3230 | 5630 | 9600 | VRAM peak |
|---|---:|---:|---:|---:|---:|
| 2 stages (default) | 984,479 | 0.9232 | 0.8441 | **0.7792** | 2333 MB |
| `--stages 1` | 998,776 | 0.8597 | 0.8000 | **0.7444** | 3095–3192 MB |
| a flat Mamba-3 LM of an earlier search (mean of 2 seeds, for comparison) | ~996k | 0.8602 | 0.8022 | 0.7459 | 3455 MB |

The VRAM peak is the peak of the `--profile` lines with
`-- --grad-checkpointing --vram-cleanup-every 1`. The process adds ~140 MiB
of CUDA context.

The 2-stage H-Net pays ~0.035 bits per character for its chunks against the
1-stage H-Net. In return, its stage 1 cuts at word ends, but by a whitespace
rule, not by the context-based chunking of the Cartesia H-Net (next section).

### What the chunks learn

With `-- --show-chunks`, `|` marks a chunk end of stage 0 alone and `‖` a
chunk end of both stages. A sample of the default at 9600 steps
(temperature 0.5):

```text
O|n|ce |upon |a |time, |th|ere ‖was ‖a |little |girl ‖named| ‖L|ily.| ‖She ‖had ‖a |big| |red |ball ‖th|at ‖she ‖loved ‖to |play ‖with|.|
```

- **Stage 1 cuts after the space of a word.** Of the stage-1 chunk ends in
  the `--chunk-probe` texts, 97.1% follow the space after a word
  (`word␣‖`). 0.2% fall after the first letter of a word (the lookahead cut
  `␣w‖ord`), and 0.7% fall inside a word. These shares hold from 3230 to
  9600 steps.
- **The cuts follow the spaces, not the context. This is a failure.** At its
  first mention, the Cartesia H-Net splits a new word into several chunks,
  as a tokenizer splits an unknown string (`borv‖ex|ila`). Over the next
  mentions, it merges the word into fewer chunks.

  The default keeps a new word whole from its first mention: `borvexila` has
  no cut inside it at any of its 5 mentions. Its router probabilities inside
  a name do not change over the mentions. On text with no spaces, stage 1
  makes no cut. So stage 1 learned which spaces to keep, and the in-context
  behavior below has nothing to start from.
- **Stage 0** ends 60% of its chunks after a space. It splits a capital or a
  common first letter from the rest of a word (`L|ily`, `th|e`, `T|h|e`).
- **Early collapse and recovery.** At the first training steps, both stages
  keep about 1 position per story. Stage 0 recovers by step 30. Stage 1
  keeps ~2 chunks per story at step 30, while stage 0 is active, and it
  recovers by step 40 (`-- --chunk-log 10` shows it). The Cartesia H-Net posts
  describe the same shape, at a much larger size. Here the stage-1 collapse
  is short: 10–20 steps.
- **No in-context merging.** The posts also show a model that tokenizes a
  new name more coarsely after a few mentions in the same text. This model
  does not. A name is one stage-1 chunk from its first mention on
  (`‖B|orvexila ‖`), and its stage-0 cuts do not change over the mentions.
  No `< 1M` configuration of the search, 1 or 2 stages, showed this
  behavior.

## Sampling

`--inference` prints one story per temperature and a continuation of each
prompt (`-- --prompt <TEXT>`, repeatable).

- `-- --show-chunks` marks each kept position: before the character in
  `start` mode and after it in `end` mode (`|` for stage 0, `‖` where stage
  1 keeps the position too).
- `-- --step-mode masked` (the default) steps the inner H-Net of a stage on
  every row. It keeps the old inner state on rows whose position is not kept.
  Every step then runs the same kernels, so on CUDA the decode replays one
  recording. `-- --step-mode gathered` steps the inner H-Net only on rows
  whose position is kept. It reads the decisions on the host, so it runs
  eagerly.
- `-- --chunk-probe` prints the chunks of both stages and the router
  probabilities. It reads built-in texts that repeat a new name, a new
  entity of 3 words or more (`New Borvexila Bay`) or a phrase.
  It also reads validation stories that repeat a character name
  (`-- --chunk-probe-valid N`, default 5). The `bits` of each mention and
  each repetition is its mean validation loss per character. A lower value at
  a later mention shows that the model copies the earlier mention.

## Changing the model

The sizes are in `model.rs`. A new artifacts directory takes a changed
config. `RotationConfig` assigns the state dimensions across the four rotation
kinds, and any unused dimensions fall back to `Real1D`.

## Hybrid configs

The `model` of `model_config.json` is a `MambaHybridHNetVocabNetConfig`. It
has three fields:

- `shape`: the stacks, the vocabulary and the routing, as in a pure-Mamba
  config.
- `stage_blocks`: one `HNetStageBlocks` for each stage, outermost first. Its
  `encoder` list builds the encoder of the stage, and its `decoder` list
  builds the decoder.
- `main_blocks`: the list of the main stack.

Each list holds one block config for each real layer of its stack, or one
config for all of them. A block config is a variant of `EitherBlockConfig`:

- `{"Left": {"Mamba3": {...}}}`: a Mamba-3 layer.
- `{"Right": {"attention": {...}, "sliding_window": null}}`: a causal softmax
  attention layer (`CausalSoftmaxAttentionConfig`).

The schedule of a stack (`n_virtual_layers` of its `NetworkShape`) sets the
applied order of its real layers. `[7, {"Custom": [0, 1, 0, 2, 1, 0, 1]}]`
applies 7 layers, and each index names a real layer. So an attention layer
with the real index 2 runs fourth. With no schedule, the stack applies its
real layers once, in order. Each block of the two defaults is `Left`.

**The options and the two paths.** The options of the network are a pair:
the options of the stages, then those of the main stack. Each half holds the
scan options of the Mamba layers (from `-- --ssd-path`, `-- --main-ssd-path`
and the other scan flags) and the options of the attention layers.

- A forward from fresh caches runs the fast path of attention
  (`read_kv_cache = false`). It reads only the pairs of its own window, so it
  costs `s × s` scores per head. From an empty KV cache, its outputs are those
  of the general path. On cubecl, a call with no mask can use a flash kernel.
  Training (each first window of a story), the validation, the prompt of a
  sample, the chunk view, `-- --chunk-probe`, `-- --context-use` and
  `-- --long-stories` run this path.
- A forward from carried caches (the later windows of a story, with no
  bucketing and `--run-len` above 1) runs the general path
  (`read_kv_cache = true`). It also reads the KV pairs of the earlier
  windows, and it costs `s × (c + s)` scores per head.
- The decode step of an attention layer reads its KV cache.

**The attention capacity.** With no sliding window, a call of `s` positions
needs `s ≤ c` and `s ≤ L`. `c` is `default_attention_capacity` (the slots of
the KV cache) and `L` is `default_max_window` (the rows of the rotary table).
A stage can keep each position, mostly early in training. So each stack takes
the longest outer sequence: the 4 start embeddings and the characters,
rounded up to `chunk_multiple`.

The default buckets give `4160 + 4`. The 2-stage default (`chunk_multiple`
32) rounds it up to 4192, and the 1-stage default (`chunk_multiple` 64) to
4224. The KV cache of a story holds each of its pairs, so
with carried caches `c` also covers the whole run of windows.

- At start, a training run checks `c` and `L` of each attention layer of each
  stack. The longest sequence is the largest bucket (or the run of
  `--run-len` windows of `--seq-len` characters), or a training sample if it
  is longer. The message names the stack, the real layer, the two values and
  the `--attn-capacity` value to give.
- A sample (`--inference`), `-- --chunk-probe`, `-- --context-use` and
  `-- --long-stories` check their longest input before their first call.
  `-- --long-stories` reads stories of more than 2048 characters, so it can
  need a larger attention capacity than the training.
- `-- --attn-capacity <n>` sets `c` and `L` of each attention layer to `n` for
  this run. `c` and `L` are fields of the config, not parameters, so a
  checkpoint loads with the new values. The saved `model_config.json` keeps its
  own values.
- A config with no attention layer skips each check.

**VRAM.** A global attention layer in stage 0 costs `s²` scores per head on
the fast path, with `s` the outer sequence (4164 positions for the largest
bucket). A sliding window saves no memory here, because the mask of a
windowed call is dense (`[b, h, s, s]`).

**The format change.** This format replaces the format of the pure-Mamba
configs (`stage_blocks` of one block config for each stage, and
`main_block`). An old `model_config.json` does not load. An old checkpoint
also does not load, because each block path has a `Left` segment
(`….block.Left.Mamba3.…`). The example has no loader for the old formats. The
old runs keep their tagged binaries
(`examples/hnet-stories/tmp/1m-b/build.sh`), and a binary at an older commit
loads them.
