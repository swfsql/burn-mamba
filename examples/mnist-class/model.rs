//! The model configuration for the `mnist-class` example: a tiny Mamba-3
//! classifier (one real layer, applied as 4 virtual layers). See
//! [`model_config`].

use burn_mamba::prelude::{
    ClassLatent, LatentShape, LayerUntied, Mamba3Config, Mamba3Untied, MambaBlockConfig,
    MambaLatentNetConfig, MultiGateResidualConfig, NetworkShape, ResidualsConfig, RotationKind,
};
use burn_stack::utils::{GradHorizon, Schedule};

/// Depth of the stack: the number of applications of the single real layer.
/// Virtual layers reuse the weights of the real layer (except its untied
/// tensors, see [`model_config`]), so depth costs compute, not parameters.
const N_VIRTUAL_LAYERS: usize = 4;

/// The count of the residual streams of the Multi-Gate Residuals. The first
/// `N_STREAM − 1` virtual layers append a stream. Each later virtual layer
/// lerps the streams through their β gates.
const N_STREAM: usize = 4;

/// Back-propagate only the last `K` applications of **each real layer**
/// ([`GradHorizon::Depth`], counted per real layer). Everything below runs on
/// the inner backend. `None` tracks the whole stack. Truncation trades
/// gradient for vram, and a stack this shallow does not need that.
const GRAD_HORIZON: Option<GradHorizon> = None;

/// Stack-level class latents: learnable class markers (width
/// `d_model`) prepended to the pixel sequence of every image. This example uses
/// none.
pub const N_CLASS_LATENTS: usize = 0;

/// How much longer the output of the model is than its pixel input, in
/// timesteps. The class latents are all at the **front** (`Start`), so the
/// classification readout is still the last position of the sequence, but not
/// at index `784 - 1`.
pub const OUTPUT_SEQUENCE_EXTRA: usize = N_CLASS_LATENTS;

/// A 954-parameter classifier. The training config in `main.rs` is batch 16,
/// fp32 and one cosine LR schedule over 4 epochs. With it, the classifier
/// reaches ~90% validation accuracy by the end of the 4th epoch.
pub fn model_config() -> MambaLatentNetConfig {
    let d_model = 6;
    let mamba_block = Mamba3Config::new(d_model)
        .with_state_rank(8)
        .with_expand(2)
        // d_inner = expand·d_model = 2·6 = 12
        // per_head_dim = 6
        // nheads = d_inner/per_head_dim = 12/6 = 2
        .with_per_head_dim(6)
        // The block projects B/C once per group. With ngroups = nheads, every
        // head writes and reads its state through its own B/C.
        .with_ngroups(2)
        .with_mimo_rank(1)
        // The rotation of the transition: Real1D | Complex2D | Quaternion4D |
        // Rotor4D. `rotation_fraction = 0.5` turns half of the state rank (one
        // quaternion block per head), and the other half stays unrotated.
        .with_rotation_fraction(0.5)
        .with_has_proj_bias(false)
        .with_has_outproj_norm(true)
        .with_rotation(RotationKind::Quaternion4D)
        // Each virtual layer holds its own copy of these tensors:
        // - the per-head tail of the in-projection (Δ, A, λ and the rotation),
        // - the small per-head and norm tensors.
        .with_untied(vec![
            Mamba3Untied::InProjTail,
            Mamba3Untied::DtBias,
            Mamba3Untied::D,
            Mamba3Untied::BNorm,
            Mamba3Untied::CNorm,
            Mamba3Untied::OutNorm,
        ]);

    // `L`, the count of the residual joins that lerp, for the depth init of
    // the β gate. Each virtual layer is one join. The first `N_STREAM − 1`
    // joins append a stream and do not lerp. With a suppressed first or last
    // skip (below), one join less lerps, but this stack keeps both.
    let n_mixing_layers = N_VIRTUAL_LAYERS - (N_STREAM - 1);

    // one real layer, applied `N_VIRTUAL_LAYERS` times
    let stack = NetworkShape::new(1)
        .with_n_virtual_layers(Some((N_VIRTUAL_LAYERS, Schedule::Stretched)))
        .with_grad_horizon(GRAD_HORIZON)
        // The stack-level latents are `d_model` wide.
        .with_class_latents(vec![ClassLatent::Start; N_CLASS_LATENTS])
        // the first input/last output could skip their residual here too
        .with_ignore_first_residual(false)
        .with_ignore_last_residual(false)
        // Multi-Gate residuals: `n_stream` gated residual streams, pooled into
        // the input of each layer, instead of one additive skip
        // (`ResidualsConfig::Standard`).
        .with_residuals(ResidualsConfig::MultiGate {
            n_stream: N_STREAM,
            // The depth init of the β gate, the carry bias of the Multi-Gate
            // Residuals paper. Each gate starts at `β₀(L) = σ(−3)·√(21/L)`,
            // biased towards carry.
            init_bias: MultiGateResidualConfig::depth_init_bias(n_mixing_layers),
            init_bias_offset: 0.0,
            // one gate module per real layer, reused by its virtual passes
            per_virtual_layer: false,
        })
        // No feed-forward interleave: these examples are block-only.
        .with_mlp(None)
        // The untied tensors of the layer itself (the tensors of the block are
        // in `mamba_block`, above): the pre-norm of the block.
        // `LayerUntied::Norm2` needs an `mlp`.
        .with_untied(vec![LayerUntied::Norm]);
    let shape = LatentShape::new(
        // input  [batch_size, sequence_len = HEIGHT * WIDTH, input_size = 1]
        1,
        // output [batch_size, HEIGHT * WIDTH + OUTPUT_SEQUENCE_EXTRA, output_size = 10]
        // (later narrowed to the last timestep for the 10-bin classification)
        10,
        stack,
    )
    // Network-level class tokens have `input_size = 1` (one learnable scalar
    // each).
    .with_class_tokens(Vec::new());
    MambaLatentNetConfig::new(shape, MambaBlockConfig::Mamba3(mamba_block))
}
