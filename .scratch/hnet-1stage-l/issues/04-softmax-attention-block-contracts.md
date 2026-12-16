# 04: The block contracts of softmax attention

Type: grilling

Status: open

Blocked by: 01, 02, 03

Map: `../map.md`

## Question

How does the softmax attention block meet each burn-stack block contract, for
the forward (training) and for the step (inference)?

- The shape of the KV cache, how it grows, and its zero cache.
- Right padding (`pad` of `Block::block_forward`).
- The forward equals the step, unrolled.
- `CacheTensors` (backend hop, detach) and the gradient horizon.
- Portable ops (ADR-0001). Use what ticket 02 found in Burn.
- The rotary: permute the rows of `Wq` and `Wk` at load time and use Burn's
  `RotaryEncoding`, or write a partial half-split rotary. Which check proves the
  layout? An option is an `info/` note with a float64 `numpy` check.
- A window field, for the sliding-window attention of the 2-stage model.
