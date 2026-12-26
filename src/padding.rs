//! Right padding inside a block: the part of the
//! [`burn_stack::utils::padding`] contract that a family keeps.
//!
//! A padded position is absent. The outputs of the real tokens and the
//! returned cache are those of the real tokens of each row, run alone. The
//! families meet this contract in three ways. Each family uses the first two,
//! and only Mamba-3 has a field of the third kind:
//!
//! - **The state** goes through a padded position unchanged. The family zeroes
//!   `Δ·A` and the writes of that micro-step where the discretisation forms
//!   them. So the decay is 1, and it is a no-op. `Δ = 0` gives `Ā = 1, B̄ = 0`,
//!   the same transparency that the internal chunk padding uses. With right
//!   padding, no real token reads a padded one, so nothing else has to know.
//! - **Every cache field that holds the last few samples of a row** reads them
//!   at the row end of each row ([`crate::row_end`]). These fields are a conv
//!   window, a tap FIFO and the carry of a scan.
//! - **The cumulative rotation of Mamba-3** does not turn at a padded position,
//!   because `Δ = 0` there. A row whose last segment has no real token returns
//!   its start rotation untouched, in value and in gradient
//!   ([`crate::row_end`]).

use burn::prelude::*;

/// `pad_bt` with every position repeated `u` times in place: the padding of a
/// token spread over its `u` micro-steps on the write axis (`[batch, tokens]`
/// → `[batch, tokens·u]`).
#[cfg_attr(not(feature = "mamba3"), allow(dead_code))]
pub(crate) fn repeat_positions(pad_bt: Tensor<2, Bool>, u: usize) -> Tensor<2, Bool> {
    let [batch, tokens] = pad_bt.dims();
    pad_bt
        .unsqueeze_dim::<3>(2)
        .expand([batch, tokens, u])
        .reshape([batch, tokens * u])
}

/// `x` with the entries of every padded position replaced by `value`. `x` is
/// `[batch, sequence, …]` and `pad_bs` is `[batch, sequence]`.
pub(crate) fn fill_padded<const D: usize>(x: Tensor<D>, pad_bs: &Tensor<2, Bool>, value: f32) -> Tensor<D> {
    let [batch, sequence] = pad_bs.dims();
    let mut shape = [1usize; D];
    shape[0] = batch;
    shape[1] = sequence;
    let dims = x.dims();
    x.mask_fill(pad_bs.clone().reshape(shape).expand(dims), value)
}

#[cfg(all(test, feature = "_dev-test"))]
mod tests;
