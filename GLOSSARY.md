# burn-mamba

The Mamba-1, Mamba-2 and Mamba-3 blocks and the softmax attention block for
burn-stack, written only with portable Burn tensor ops.

The terms of the containers (family, sequence, token, row, cache, segment, …)
are in the [burn-stack glossary](../burn-stack/GLOSSARY.md). The families of
this crate are Mamba-1, Mamba-2, Mamba-3 and softmax attention.

A source can use another word for a term here, or use one of our words with another
meaning. These docs map the words of the sources to our terms:

- The Mamba papers, the Mamba blog, the official code and mamba3-minimal:
  [`docs/source-terms.md`](docs/source-terms.md).
- The H-Net and Multi-Gate Residuals papers:
  [`../burn-stack/docs/source-terms.md`](../burn-stack/docs/source-terms.md).

## Language

### The plant

**Plant**:
The state recurrence of a block: its transition, its write and its readout.
_Avoid_: SSM core, system (alone)

**Head**:
One of the parallel recurrences of a Mamba-2 or Mamba-3 plant. Each head has
its own state, step size and decay.
_Avoid_: SSM (for one head)

**B/C group**:
A set of heads that share one `B` and one `C`.
_Avoid_: group (alone)

**State**:
The `hₜ` of the plant: what the plant carries from one micro-step to the next.
_Avoid_: hidden state, latent state, SSM state, recurrent state

**Transition**:
The part of the plant that carries the state to the next micro-step. Its
factors are the decay and, in Mamba-3, the rotation.

**Write**:
The part of the plant that adds samples to the state.
_Avoid_: state projection

**Sample**:
The product `B xᵀ` of one write position, before its mass.
_Avoid_: state-input

**Readout**:
The part of the plant that reads the state through `C`.
_Avoid_: state emission, contraction

**Step size**:
The data-dependent `Δ` of one micro-step. It scales the write, sets the decay
and paces the rotation.

**Decay**:
The factor `α = exp(Δ·A)` of the transition, with `A < 0`. A gain can set it.

**In-projection**:
The fused projection at the entry of a block. It gives `x`, the gate and, in
Mamba-2 and Mamba-3, the data-dependent parameters of the plant.

**Channel group**:
One named part of the output of the in-projection. A per-micro-step group holds
`u` sub-projections. A per-token group holds one.

**Learnable initial state**:
A state `h₀` that the caller trains. The caller gives it as the state of a
cache. The cache of a call gives the start of each row, and the origin gives the
start of each segment. The block holds no parameter for it. Every SSD path of
Mamba-2 and Mamba-3 takes it.
_Avoid_: origin

**Gate**:
The SiLU output gate `z` of a block.
_Avoid_: gate (for the gain, or for a tap that closes at token boundaries)

**Plant frame**:
The work of a Mamba-3 block around the plant. The entry ends at the rotated `B`
and `C`, the masses and the tap FIFO. The tail starts after the readout and
ends at `out_proj`.

**Block spec**:
The sizes and the settings of one block, apart from its parameters. The config
of the block computes it, and the block keeps it. The shape of each parameter
agrees with it.
_Avoid_: geometry, shape (for the block spec)

### SSD evaluation

**SSD**:
Structured State Space Duality: the matrix form of the recurrence. An SSD scan
computes it chunk by chunk.
_Avoid_: SSD core

**Standard SSD scan**:
The SSD scan of one recurrence with a scalar decay and no trapezoid inside it.
Mamba-2 makes one call of it. Double-SSD makes one call for each term of the
trapezoid. Single-SSD has its own forward scan, and its backward uses the
backwards of the kernels of this scan.
_Avoid_: SSD core

**SSD path**:
The method that computes the chunkwise SSD scan: `Minimal`, `Serial` or
`SerialRecalculated`. All SSD paths give the same values and gradients.
_Avoid_: algorithm, variant, mode

**Pathway**:
How Mamba-3 maps its trapezoidal recurrence onto SSD calls. Double-SSD makes
one SSD call for each term of the trapezoid. Single-SSD makes one SSD call for
all terms. Each pathway works with each SSD path. The scan options of the call
select the pathway.
_Avoid_: algorithm, variant, mode, path

**Scan options**:
The choices of how a block computes its chunkwise SSD scan: the SSD path, the
chunk length and, in Mamba-3, the pathway. All scan options give the same
values and gradients.
_Avoid_: SSD path (for all of the choices), Mamba-3 options

**Accumulator**:
The running sum that single-SSD keeps in place of the state. It is equal to the
state only at call boundaries.
_Avoid_: state (for the accumulator)

### Mamba-3 options

**MambaProduct**:
The Mamba-3 option that runs `u` micro-steps for each token.
_Avoid_: DeltaProduct (a different mechanism)

**MIMO**:
The Mamba-3 option in which the write and the readout of each head have rank
`m > 1` and share one state.

**MIMO rank**:
The rank `m` of the write and of the readout of each head.

**SISO**:
MIMO with rank 1. It is not a separate form.

### Time axes

**Micro-step**:
One recurrence step of the plant. Under MambaProduct, a token has `u`
micro-steps. Every other token has one.
_Avoid_: sub-step, inner step, step (alone)

**Write axis**:
The time axis with one entry for each micro-step.
_Avoid_: folded axis, sequence axis

**Read axis**:
The time axis with one entry for each token.

### The trapezoid

**Trapezoid**:
The discretisation rule of Mamba-3. It writes the current sample and the
samples at its taps into the state.

**Tap**:
An earlier sample that the `β` term of the write reads.

**Lag**:
The number of write positions between a tap and the current sample.

**Lag-1 tap**:
The tap one write position back: the previous micro-step.
_Avoid_: horizontal tap, interior tap, near tap

**Lag-`u` tap**:
The tap `u` write positions back: the same micro-step of the previous token. At
`u = 1`, it is the lag-1 tap.
_Avoid_: vertical tap, far tap

**Tap pattern**:
The choice of which taps exist, and whether the lag-1 tap closes at token
boundaries.
_Avoid_: trapezoid (for the choice), reset (for a lag-1 tap that closes at
token boundaries)

**Tap FIFO**:
The factors `B` and `x` of the last samples, which a cache keeps for the taps
of the next call, oldest first. One slot holds one write position.
_Avoid_: tap cache, tap slots (for the whole FIFO)

**Frame cache**:
The part of a Mamba-3 cache that the plant frame writes. It holds the tap FIFO,
the cumulative rotation and the registers of the positive systems. It has the
same meaning in both pathways.

**Mass**:
The share of the step size `Δ` that the write of one micro-step gives to one
sample. The masses of a micro-step add up to `Δ`.
_Avoid_: weight, coefficient (for a mass)

**Trapezoid coefficient**:
One of `α`, `β`, `γ` in the recurrence of the trapezoid. `γ` is a mass. `β` is
a tap mass times the decay, so it is not a mass.

### Rotation

**Rotation**:
The orthogonal factor of the Mamba-3 state transition. It turns the state by a
data-dependent amount at each micro-step. It is not a positional encoding.
_Avoid_: RoPE, positional encoding, complex transition

**RoPE trick**:
The technique that moves the accumulated rotation out of the state and into B
and C. The SSD scan then sees only a scalar decay.
_Avoid_: RoPE (as a name for the rotation)

**Rotary position embedding**:
The positional encoding of transformers: a fixed rotation whose angle counts
positions. The rotation of Mamba-3 is different, because its angle depends on
the data.
_Avoid_: vanilla RoPE, standard RoPE, RoPE

**Rotation kind**:
One of the four rotation groups that can act on a slice of the state:
`Rotor4D` (4D), `Quaternion4D` (4D), `Complex2D` (2D) or `Real1D` (1D,
trivial). A block can mix all four kinds across `state_rank`.
_Avoid_: RoPE kind

**Rotation config**:
The setting (`RotationConfig`) that assigns `state_rank` across
`[Rotor4D, Quaternion4D, Complex2D, Real1D]` by relative proportions or by
explicit block counts (with at most one `-1` wildcard). Zero entries skip
that kind completely. Any unused dimensions go to `Real1D`.
_Avoid_: RoPE fraction, rotation fraction

**Rotation range**:
The bound on the angle of one micro-step, in units of `π·Δ`.

### Positive systems

**Positive system**:
A scalar recurrence for each head, next to the plant. It reads only the
in-projection and sets coefficients of the plant.
_Avoid_: side system, gate

**Gain**:
The positive system that sets the decay of the plant.
_Avoid_: gate, Kalman gate

**Tropical register**:
The positive system that adds a soft maximum `max(c + a, b)` to the readout.
_Avoid_: max-plus gate

### Padding

**Row end**:
The position after the last token of a row. A cache field that keeps the last
samples of a row reads them before this position.
_Avoid_: real end, window (for the read at the row end)

### Packing

**Start state**:
The state that a segment starts from at its reset. It is the state at the start
of a call from the origin. In single-SSD, it is the accumulator at that start.
_Avoid_: restart state, initial state (for a start state)

### Softmax attention

**KV cache**:
The part of the cache of a softmax attention block that holds the keys and
values of the earlier positions of a row.
_Avoid_: cache (alone, for a KV cache)

**Empty KV cache**:
A KV cache that holds no key-value pair. The fresh cache of a softmax attention
block has an empty KV cache.
_Avoid_: zero KV cache, fresh KV cache

**Attention capacity**:
The count of positions that a KV cache holds for each row.
_Avoid_: capacity (alone), max sequence length, context length

**Sliding window**:
A bound on the positions that a softmax attention block reads. At each
position, the block reads at most the size of the sliding window. That set of
positions moves along the sequence with the position. The mask, not the
sliding window, decides which positions inside it the block reads.
_Avoid_: window (alone, for a sliding window), lookback, attention span, full
attention (for no sliding window)

**Causal mask**:
The mask of a softmax attention block that keeps, at each position, only that
position and the positions before it. It chooses the set of positions that the
block reads, not a direction. With it, the block is a causal block.
_Avoid_: unidirectional, bidirectional (both for softmax attention), full
attention (for no causal mask)

### Stacks

**Hybrid stack**:
A layer stack whose real layers hold blocks of more than one family.
_Avoid_: mixed model, hybrid model, mixed stack
