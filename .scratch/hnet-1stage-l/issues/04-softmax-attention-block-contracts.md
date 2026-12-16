# 04: The block contracts of softmax attention

Type: grilling

Status: open

Blocked by: 01, 02, 03

Map: `../map.md`

## Question

How does the softmax attention block meet each burn-stack block contract, for
the forward (training) and for the step (inference)?

- The shape of the cache, its zero cache, and how the KV cache fills up to its
  attention capacity.
- Right padding (`pad` of `Block::block_forward`).
- The forward equals the step, unrolled.
- `CacheTensors` (backend hop, detach) and the gradient horizon.
- Portable ops (ADR-0001). Use what ticket 02 found in Burn.

Ticket 03 fixed these inputs (see its answer, ADR-0013 and ADR-0014):

- The default pairing is the interleaved pairing of Burn. burn-mamba-example
  permutes the rows of Wq and Wk at load time. A rotary width field defaults
  to the whole head dim.
- The start of each row is a `[batch]` tensor in the cache, with no scalar
  path. Equal starts give the result of `RotaryEncoding::apply`.
- The attention capacity is a run-time setting. A full KV cache is an error.
  The sliding window is opt-in, and with it the attention capacity is its size.
- Two forms: with the causal mask (`Block` + `CausalBlock`) and without it
  (`Block` only).
- No packed rows.
- Tests: the block contracts and the reduction to Burn in burn-mamba. One small
  test on random data of the pairing in burn-mamba-example.

Still open here:

- The source of the angles: Burn's table with `shift`, or cos and sin from
  position × `theta` on the fly. `shift` takes `&mut self`, and
  `block_step` takes `&self`. The starts of the rows drift apart with no bound.
  Positions in f32 are exact only up to 2²⁴, and `wrap_angle` can serve.
- A shift or a ring for the KV cache under a sliding window.
- The config shape and the field names.
- The form of the two types: a marker type parameter, or two types over shared
  internals.
