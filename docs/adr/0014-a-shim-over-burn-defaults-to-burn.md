# A shim over Burn defaults to the behavior of Burn

A shim of burn-mamba sits between a part of Burn and the burn-stack
containers. It uses as much of Burn as it can, and its default behavior is the
behavior of Burn. Where the behavior of Burn does not meet a burn-stack block
contract, the shim extends it. The extension gives the result of Burn in each
case that Burn covers. The conventions of a reference checkpoint are not
defaults. A consumer gets them with an opt-in config field or with a transform
at load time, in its own code.

The other option was defaults that match the reference checkpoint. Then the
crate would carry the conventions of one source, and a new reader would expect
the behavior of Burn. Burn config defaults go into saved JSON, so a default is
hard to change later.

## Examples

The softmax attention family (ADR-0013) for pretrained `hnet_1stage_L`:

- **Pairing.** Burn's `RotaryEncoding` turns adjacent pairs. goombalab turns
  halves. burn-mamba-example permutes the rows of Wq and Wk at load time, and
  the family has no pairing option.
- **Rotary width.** By default, the rotation covers the whole head dim, as in
  Burn. burn-mamba-example sets a rotary width of 48 of 96.
- **Start of each row.** Burn takes one start for the whole batch. The
  contract `padded_rows_equal_each_row_alone` needs rows of different lengths
  in one batch, so the family takes a `[batch]` start. With equal starts, it
  gives the result of `RotaryEncoding::apply`, and a test checks this.
- **Sliding window.** Burn has none, so the family adds it as an opt-in
  setting. The default is no sliding window.

## Consequences

- A test of the family checks that the extension reduces to Burn.
- A test of a quirk of a reference checkpoint lives with its consumer.
