# The learnable initial state is a cache that the caller gives

A learnable initial state `h₀` is the state at the start of a fresh sequence. The
Mamba-2 and Mamba-3 blocks hold no parameter for it, and their configs have no
option for it. The caller holds `h₀`, for example as a `Param` of its own module. It
builds a cache from `h₀` with `cache_with_state`, and it gives that cache as the
`cache` of a call, as the `origin` of a packed call, or as both.

No call adds `h₀` to a cache. A cache that a call returns already holds what `h₀`
became. Autodiff is a property of each tensor, so the tensor decides whether `h₀`
trains.

The official code holds `init_states` as a parameter of the module, at zeros
(`../py/state-spaces/mamba/mamba_ssm/modules/mamba2_simple.py`). Its forward gives
it as `initial_states`, broadcast over the batch. That module has no inference
cache, so each forward starts from `init_states`. With `seq_idx`, the state passing
sets the carry to zero at a new sequence, and it does not load `initial_states`
again (`../py/state-spaces/mamba/mamba_ssm/ops/triton/ssd_state_passing.py`). So
only the first sequence of a packed row starts from `init_states`.

The cost is the work of the caller. A model with a learnable initial state holds
the parameter, builds the cache in each step and sets the optimizer settings of the
parameter itself.

## Considered Options

- **A block parameter that each forward adds to its incoming cache**:
  - `step` has no consistent meaning. A `step` is a call of one token. If it adds
    `h₀`, the state gets `h₀` at each token, which is an input and not a start. If
    it does not add `h₀`, the forward is not equal to the step unrolled.
  - It breaks three block contracts of burn-stack:
    `forward_equals_step_unrolled`, `forward_splits_into_windows_through_the_cache`
    and the empty row of `padded_rows_equal_each_row_alone`. The final cache of
    that row becomes the incoming cache plus `h₀`.
  - A training run that carries the cache from one window to the next adds `h₀` at
    each window.
- **A block parameter that the zero cache holds**:
  - After training, the zero cache is not all zeros. The name `zero_cache` then
    needs a rename in both repos.
  - Each slot of a stack needs the zero cache of its own application, because the
    parameter can be untied. `zero_caches_for` of burn-stack builds each slot from
    application 0.
  - The block contracts build each block from a config, and the parameter starts
    at zero. So most contracts never see it.
- **A cache from the caller** (the decision):
  - The family API already takes `cache` and `origin`, and the gradient of each
    one already works on every SSD path.
  - The tensor decides whether `h₀` trains, so no config option is necessary.

## Consequences

- The caller owns the tensor, its trainability and its optimizer settings. The
  official code sets no weight decay on `init_states`.
- The rules of Burn for a trainable tensor apply to `h₀`.
  `../burn-stack/docs/burn/autodiff-semantics.md` gives them.
- Every SSD path, `step`, a split into windows and packed rows give `h₀` one
  meaning.
- Each packed segment starts from the origin. The official code starts only the
  first sequence of a packed row from `init_states`.
- A record of a block with the parameter of a learnable initial state does not
  load. There is no migration.
