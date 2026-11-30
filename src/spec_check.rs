//! # The check of a block spec against the shapes of the parameters
//!
//! A block reads each size from its block spec (ADR-0012). The parameters
//! also carry the sizes, so the block checks its spec against them. Two kinds
//! of check use this file:
//!
//! - A read of the shape of a parameter checks each dimension that it reads
//!   and that the spec holds. It reads with `.dims()`, so the draw order of
//!   the lazy parameters stays the same.
//! - The full check of a block (`check_spec`) compares each fact of the spec
//!   with one parameter that carries it, and the width of `in_proj` with the
//!   spec. It reads `Param::lazy_shape`, so it draws no lazy parameter.
//!
//! Each check is exact. An untie choice tiles a parameter along one axis, and
//! a block does not know the count of applications. So a size read on a
//! stored tiled block panics, and the message says so.

/// Check the shape of the parameter `param` against the spec. Each item of
/// `facts` is `(axis, fact, value)`: the axis of the shape, the name of the
/// fact in the spec, and its value in the spec.
///
/// # Panics
/// At the first fact whose axis has another size. The message names the
/// parameter, its shape, the fact and the value in the spec. It ends with a
/// hint about the tiling.
#[track_caller]
pub(crate) fn check_shape(param: &str, shape: &[usize], facts: &[(usize, &str, usize)]) {
    for &(axis, fact, value) in facts {
        assert!(
            shape[axis] == value,
            "`{param}` has shape {shape:?}, and the spec gives `{fact}` = {value}. A tiled block runs only through \
             `Layer::application`."
        );
    }
}

/// Check the widths of `in_proj` and `in_proj_tail` against the spec, with
/// `lazy_shape`. `d_in_proj` and `d_in_proj_tail` are the widths of the spec.
/// `unties_tail` is `true` when the untie list of the spec has `InProjTail`:
///
/// - `true`: `in_proj` has the width `d_in_proj − d_in_proj_tail`, and
///   `in_proj_tail` has the width `d_in_proj_tail`.
/// - `false`: `in_proj` has the width `d_in_proj`, and `in_proj_tail` is
///   `None`.
///
/// # Panics
/// If a width differs from the spec, or if `in_proj_tail` is present and the
/// spec does not untie it, or the reverse. A message of a presence names the
/// parameter and the fact of the spec. It has no hint about the tiling,
/// because a tiling changes no presence.
#[cfg(any(feature = "mamba2", feature = "mamba3"))]
#[track_caller]
pub(crate) fn check_in_proj(
    in_proj: &burn::nn::Linear,
    in_proj_tail: Option<&burn::nn::Linear>,
    d_in_proj: usize,
    d_in_proj_tail: usize,
    unties_tail: bool,
) {
    let in_proj_shape = in_proj.weight.lazy_shape();
    match (unties_tail, in_proj_tail) {
        (false, None) => check_shape("in_proj.weight", &in_proj_shape, &[(1, "d_in_proj()", d_in_proj)]),
        (true, Some(tail)) => {
            check_shape(
                "in_proj.weight",
                &in_proj_shape,
                &[(1, "d_in_proj() − d_in_proj_tail()", d_in_proj - d_in_proj_tail)],
            );
            check_shape(
                "in_proj_tail.weight",
                &tail.weight.lazy_shape(),
                &[(1, "d_in_proj_tail()", d_in_proj_tail)],
            );
        }
        (true, None) => panic!(
            "`in_proj_tail.weight` is absent, and the spec unties `InProjTail` with `d_in_proj_tail()` = \
             {d_in_proj_tail}."
        ),
        (false, Some(tail)) => panic!(
            "`in_proj_tail.weight` has shape {:?}, and the spec does not untie `InProjTail`.",
            &*tail.weight.lazy_shape()
        ),
    }
}
