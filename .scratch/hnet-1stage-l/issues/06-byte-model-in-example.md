# 06: A byte model in burn-mamba-example

Type: grilling

Status: open

Map: `../map.md`

## Question

How does burn-mamba-example run a model that has no tokenizer file?

- The model has one asset (the weights). The other examples have two assets.
- BOS (254) goes before the prompt. EOS (255) stops the generation.
- UTF-8 streaming decode: hold back the bytes until they decode, as goombalab's
  `generate.py` does.
- Fetch the `refs/pr/1` revision from the hub.
- A native-only feature (like `mamba2-130m`). The shared code must still compile
  for wasm when this feature is off.
- How the example shows forward/step agreement, as the other examples do.
