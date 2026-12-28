# Spec: einsum adoption in burn-stack and burn-mamba

Repos: burn-stack (tickets 01-03), burn-mamba (tickets 04-11).

## Problem Statement

Many contractions in burn-stack and burn-mamba are chains of low-level tensor
ops: `unsqueeze`/`expand` + `mul` + `sum_dim` + `squeeze`, or `swap_dims`/
`permute` + `matmul` + `swap_dims` back, or a reshape that exists only to feed
`matmul`. A reader must rebuild the contraction from the chain. The shape
suffixes of the names (`docs/notation.md`) already state each axis, and some
comments already cite the einsum that the chain stands for
(`einsum('bmhp,bmhr->bhpr')`). The code does not state it.

Burn 0.22.1 (already pinned by both repos) ships `burn::tensor::einsum!`. Its
equation planning is the `burn-einsum` crate.

## Solution

Write each contraction, outer product, multi-axis reduction, broadcast scale
and axis reorder as one `einsum!` call whose subscripts are the shape-suffix
letters of its operands, for example
`einsum!("bmhp,bmhr->bhpr", v_bmhp, k_bmhr)`.

The custom-backward math runs on the `F<B, D>` primitive wrapper of burn-stack,
where `einsum!` cannot run. burn-stack adds `f_einsum!`, which plans each
equation once per call site with the `burn-einsum` crate and runs the plan on
the backend primitives. The `F` sites then use it.

The survey of candidate sites is in `.scratch/einsum-adoption/inventory/`
(burn-mamba repo): `S1.md` (burn-stack), `M1.md` (`standard_ssd`, Mamba-2),
`M2.md` (Mamba-3 SSD paths, helpers), `M3.md` (Mamba-3 rest), `M4.md`
(Mamba-1, softmax attention, the rest, examples). Each site has an id
(`M1-05`), a location, the proposed equation, its lowering and its oracle test.
The tickets cite these ids. Nothing in the inventory was compiled: an
implementer checks each equation.

## User Stories

1. As a reader of an SSD kernel, I want each contraction written as one
   `einsum!` call with shape-suffix subscripts, so that I read the math, not
   the axis bookkeeping.
2. As a reader, I want the subscripts to be the letters of the operand names,
   so that the name and the equation agree and a mismatch is visible.
3. As a reader of a comment that cites an einsum, I want the code to be that
   einsum, so that the comment cannot drift from the code.
4. As an author of a custom backward, I want `f_einsum!` on `F<B, D>`, so that
   the backward reads like the forward.
5. As an author of a custom backward, I want `f_einsum!` to parse and plan its
   equation once per call site, so that a decode step does not parse a string
   each token.
6. As an implementer, I want a fixed rule for operands whose suffix repeats a
   letter for two axes (`_bnhll`), so that two tickets do not choose different
   subscripts.
7. As a reviewer, I want each ticket to keep its existing tests green at their
   existing tolerances, so that a change of summation order that breaks a test
   is visible.
8. As a reviewer, I want each test oracle that computes the direct form to stay
   hand-written when the code under test uses `einsum!` for the same
   contraction. Then the test and the code do not share one executor.
9. As a maintainer, I want the SISO specializations to stay hand-written, so
   that the per-backend speed choice of the decode step survives.
10. As a user of the crates, I want each change of a public signature or
    contract to come with a minor version bump, so that no change is silent.
11. As the user who runs the benches, I want a list of the sites whose lowering
    changes (broadcast `mul` + `sum` to `matmul`, extra permutes), so that I
    know where to look if the example runs show a slowdown.
12. As an implementer of a burn-stack ticket, I want burn-stack to go first, so
    that the coding standard and `f_einsum!` exist when the burn-mamba tickets
    start.
13. As a test author, I want gradient-seed losses such as `(y * w).sum()` in
    tests written as `einsum!("bsd,bsd->", y, w)`, so that tests follow the same
    rule.

## Implementation Decisions

- **The literal macro only.** Use `burn::tensor::einsum!`, never the runtime
  `Tensor::einsum(&str, ..)`. The macro plans at compile time and checks the
  operand count and fixed ranks at compile time.
- **Subscripts are shape-suffix letters.** The subscript of each operand is the
  suffix of its name. A name with no suffix gets one in the same change, when
  the change touches that name.
- **Repeated letters.** A repeated label inside one operand means a diagonal in
  einsum. So an operand whose suffix repeats a letter for two distinct axes
  uses these subscripts, and `docs/notation.md` (burn-mamba) records them:
  - Intra-chunk target and source positions: target `t`, source `l` (Mamba-2
    and the unfused Mamba-3 forms). Where a shared kernel keeps `chunk_len` and
    `mimo_rank` fused: target `T` = `t·m`, source `L` = `l·m`.
  - Read rank and write rank of Mamba-3 MIMO: read `m`, write `M` (as in
    `qk_dot_bnlhmM`).
  - The chunk-to-chunk state scan: `K` and `N`, each `nchunks + 1`.
  - Token-band taps: `J`.
  - Small fixed matrices in burn-stack and in tests, which have no notation
    letter: `i`, `j` (and `k` for a third), local to the call.
  - Burn-stack letters outside `docs/notation.md` (stream count, marker count,
    vocabulary) are stated in the doc comment of the function that uses them.
  The variable names keep their current suffixes. Only the subscripts differ.
- **Classes in scope.** Contractions, outer products, multi-axis reductions,
  broadcast scales with no sum (`"h,bnlhp->bnlhp"` in place of an
  `unsqueeze`/`expand` chain), single-operand axis reorders
  (`einsum!("bsv->bvs", x)`), and gradient-seed losses in tests.
- **Excluded sites.**
  - The `Int` splice of burn-stack `padding.rs` (S1-08, S1-09, S1-10): it would
    become an `Int` matmul, which `backend-tch-gpu` may not support.
  - The SISO twins: `mimo_outer_sum_siso` (M2-13), `step_readout_siso` (M2-16),
    and the `qk` dot of `y_diag_correction_siso` and its `F` twin (M2-08,
    M2-20, whose scale parts are in scope). `einsum!` lowers a contracted
    singleton axis to `matmul`, which removes the point of the twin.
  - Test oracles that compute the direct form of a contraction which the code
    under test computes with `einsum!` (S1-15, M1-28, M2-25, M2-26, M3-05,
    M3-06, M3-08, M3-09). An oracle of code that does not use `einsum!` (M3-07)
    can convert.
  - Lone reductions with a kept axis, `mean_dim`, masks, `gather`, cumsum,
    split/merge reshapes and the quaternion/rotation sign patterns (the "Not
    candidates" sections of the inventory).
  - Softmax attention `QKᵀ` and `PV`: Burn's `module::attention` computes them.
- **Fused shared kernels.** The `standard_ssd` kernels keep their fused
  operands (`chunk_len·mimo_rank`): Mamba-2 and Mamba-3 share them. Mamba-3
  `Tensor` code that does not call a shared kernel can take the unfused
  operands and drop its fuse reshapes (M2 summary).
- **Operand order.** `einsum!` contracts left to right with no order search.
  In a call with three or more operands, order the operands so that no
  intermediate is larger than the one in the current code. The inventory gives
  such an order for each site.
- **Public API.** By default, `pub fn` signatures and contracts stay, for
  example `Mamba1::selective_scan` (M4-01): only the body changes. The user
  allows a version bump. So a ticket can change a public signature or contract
  when the new one is clearly better. That ticket bumps the minor version, as
  `AGENTS.md` says, and states the change under `## Comments`. A silent
  narrowing of a contract is a bug.
- **`f_einsum!` (burn-stack).** A `macro_rules!` macro beside `F<B, D>` in
  `utils/fprim`:
  - `f_einsum!("<equation>", a, b, ...)` returns `F<B, D>`, with `D` from the
    type of the result.
  - The expansion holds a `static` lazily built `burn_einsum::Plan`, so each
    call site parses and plans its equation once.
  - An executor runs the plan on `FloatTensor<B>` with `B::float_*` ops:
    alignment permutes, diagonals, last-use reductions, batched `matmul`, the
    broadcast fallback and the output permute. It follows
    `burn-tensor/src/tensor/api/einsum/execution.rs`. It uses the pure shape
    functions that `burn::tensor::__einsum` exports where they fit.
  - `burn-einsum = "0.22.1"` becomes a direct dependency of burn-stack, at the
    version of the Burn pin.
  - It panics with the equation and the operand shapes on a rank or size
    mismatch, as `einsum!` does.
  - It adds API, so burn-stack stays at 0.54.0.
- **Coding standard.** Both `CODING_STANDARDS.md` files get one rule under
  `## Code`: write a contraction, outer product, multi-axis reduction,
  broadcast scale or axis reorder as `einsum!` (or `f_einsum!` on `F`), with
  shape-suffix subscripts. The SISO twins and the oracles above are the
  exceptions. burn-mamba's rule points at the repeated-letter rules in
  `docs/notation.md`.
- **Comments.** A comment that cites an einsum string for code that is now that
  einsum is removed or shortened. The doc comment keeps the math formula.

## Testing Decisions

- These are refactors: each ticket keeps the outputs, the final caches and the
  gradients of its code. The existing tests at the seams below are the checks.
  A ticket adds a test only where a site has no test (M3-03 has no direct
  numeric test of the tropical `c·e` readout, and S1-04 has no direct test of
  `cos_distance`).
- Existing tolerances stay. If a test fails only by tolerance after a change of
  summation order, the ticket records the test, the old and new differences,
  and the reason under `## Comments`, and asks before it loosens the tolerance.
- Seams, from `docs/agents/testing.md` of each repo:
  - burn-stack: "One module alone" (the sibling `tests.rs` of the module) and
    "Containers with `RefBlock`".
  - burn-mamba: "Form agreement" (`ssd_path/tests.rs` of each SSD directory:
    the minimal form is the oracle of the serial and serial-recalculated forms,
    including gradients), "Forward/step parity", and "Mechanism against its
    direct form".
  - `f_einsum!`: a new test module beside `fprim`, in the "One module alone"
    seam. Each case runs one equation through `f_einsum!` on the primitives of
    the test backend and through `einsum!` on `Tensor`, and compares the
    values. Cases: matmul, batched matmul with broadcast batch axes, outer
    product, multi-axis reduction, a diagonal, an ellipsis, three operands, a
    reorder, a singleton contracted axis and an empty output (`->`).
- Mamba-1 has no independent numeric oracle: its tests compare step with
  forward. So the scan (M4-01..03) and the step (M4-05..07) change in separate
  commits, each checked against the other unchanged path.
- Commands: `cargo test --lib -- --test-threads=1` in each changed repo, and
  `./scripts/check.sh` before each commit.

## Out of Scope

- Performance. The user re-runs the examples after the last ticket. A
  slowdown becomes a follow-up spec. These sites change their lowering:
  - Broadcast `mul` + `sum` to `matmul`: S1-01, S1-02, S1-03, S1-04 (dots
    become 1×1 matmuls), S1-12, S1-13, M1-02, M1-04, M3-01, M4-02, M4-05 (decode
    step), M4-07, the test loss seeds.
  - Extra permutes from the canonical axis order: S1-05, S1-06, M3-01 (5-D),
    and each site whose output axis order differs from the operand order.
  - `mimo_outer_sum_mimo` at `mimo_rank == 1` keeps its matmul form.
- The runtime `Tensor::einsum`.
- Upstream changes to Burn.
- The `Int` splice of `padding.rs`, the SISO twins and the oracles above.

## Further Notes

- `einsum!` gives a scalar result as shape `[1]`, as `.sum()` does.
- An equation with an ellipsis and a const-generic rank (S1-01..03, M2-11,
  M3-04) needs the output type written out. The inventory did not
  compile-check these.
- Other sessions work in both repos. Follow "The burn-stack pin" of
  `docs/agents/issue-tracker.md`: push each burn-stack commit and move the pin,
  and do not leave the `[patch]` on in a commit.
