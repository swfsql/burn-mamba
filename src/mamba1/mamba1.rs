//! # Mamba-1 SSM Block — Selective State Space Model
//!
//! This module implements the original selective SSM block from the paper
//! *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces"*
//! (Gu & Dao, 2023).
//!
//! ## Pipeline
//!
//! ```text
//!   in_proj      d_model → [x | res]              (two d_inner halves; `res` is the paper's z)
//!   conv1d       causal depthwise conv over x, then SiLU
//!   x_proj       x → [Δ_raw | B | C]
//!   dt_proj      Δ = softplus(dt_proj(Δ_raw))
//!   scan         selective scan (ZOH for A, Euler for B) → y
//!   gate         y = y · SiLU(res)
//!   out_proj     d_inner → d_model
//! ```
//!
//! `A = −exp(a_log)` is a parameter and does not depend on the input. Its
//! init is `A = −(1, 2, …, state_rank)` in each channel.
//!
//! Unlike Mamba-2/3, the recurrence is a plain **sequential selective scan**,
//! not a chunkwise SSD. There is no pluggable SSD path. [`Mamba1::forward`]
//! (full sequence) and [`Mamba1::step`] (single token) carry the same
//! [`Mamba1Cache`] (convolution window + state).
//!
//! ## Notation / Dimension Keys
//!
//! Tensor names carry a shape suffix (see the notation table of
//! [`mamba2`](crate::mamba2::mamba2)). This module uses these letters:
//!
//! | Letter | Dimension                         | Typical |
//! |--------|-----------------------------------|---------|
//! | `b`    | `batch`                           | varies  |
//! | `s`    | `sequence` length                 | varies  |
//! | `d`    | `d_model`                         | 768     |
//! | `i`    | `d_inner` = `expand`·`d_model`     | 2·d_model |
//! | `k`    | `conv_kernel`                     | 4       |
//! | `r`    | `state_rank` (rank of the state)  | 16      |
//!
//! The Δ-projection rank `dt_rank` has no single-letter key. A tensor with a
//! `dt_rank` axis has an explicit shape comment.

use crate::mamba1::prelude::*;
use crate::spec_check::check_shape;
use burn_stack::modules::{ActivationBias, Silu};
use burn_stack::modules::sanity as san;
use burn_stack::modules::split_into;
use burn_stack::utils::UntiedParam;
use burn::prelude::*;
use burn::{
    module::{Module, Param},
    nn::conv::{Conv1d, Conv1dConfig},
    nn::{Initializer, Linear, LinearConfig, PaddingConfig1d},
};

/// The Mamba-1 selective SSM block.
#[derive(Module, Debug)]
pub struct Mamba1 {
    /// Input channel: d_model.
    /// Output channel: 2 * d_inner.
    pub in_proj: Linear,

    /// Input channel: d_inner.
    /// Output channel: d_inner.
    pub conv1d: Conv1d,

    /// Input channel: d_inner.
    /// Output channel: dt_rank + 2 * state_rank.
    pub x_proj: Linear,

    /// Input channel: dt_rank.
    /// Output channel: d_inner.
    pub dt_proj: Linear,

    /// Dims: `[d_inner, state_rank]`.
    pub a_log: Param<Tensor<2>>,

    /// Dims: `[d_inner]`.
    pub d: Param<Tensor<1>>,

    /// Input channel: d_inner.
    /// Output channel: d_model.
    pub out_proj: Linear,

    /// The block spec: the sizes and the settings of this block, apart from
    /// its parameters ([`Mamba1Config::spec`]). The block reads each size from
    /// it. A non-parameter constant: the `skip` attribute of the `Module`
    /// derive excludes it from the record and keeps it unchanged through
    /// `load_record`/`to_device`/….
    #[module(skip)]
    pub spec: Mamba1Spec,
}

/// A [`Mamba1`] parameter that the block can hold once per application of its
/// real layer instead of tied across them (see [`burn_stack::utils::untied`]).
/// The big maps, `in_proj` and `out_proj`, are always tied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Mamba1Untied {
    /// The depthwise convolution [`Mamba1::conv1d`], kernel and bias.
    Conv1d,
    /// The selection projection [`Mamba1::x_proj`] (`[Δ_raw | B | C]`).
    XProj,
    /// The Δ projection [`Mamba1::dt_proj`], weight and bias.
    DtProj,
    /// The decay [`Mamba1::a_log`].
    ALog,
    /// The skip [`Mamba1::d`].
    D,
}

/// Configuration / factory for [`Mamba1`].
#[derive(Config, Debug)]
pub struct Mamba1Config {
    /// Hidden dimension.
    pub d_model: usize,

    /// State rank — the size of the `r` axis of the state
    /// (`N` in Algorithm 2 from the Mamba paper).
    #[config(default = 16)]
    pub state_rank: usize,

    /// Causal convolution window length.
    #[config(default = 4)]
    pub conv_kernel: usize,

    /// Expansion factor for `d_inner = expand · d_model`.
    #[config(default = 2)]
    pub expand: usize,

    /// Minimum dt value.
    #[config(default = 1e-3)]
    pub dt_min: f64,

    /// Maximum dt value.
    #[config(default = 1e-1)]
    pub dt_max: f64,

    /// Scale for dt initialization.
    #[config(default = 1.)]
    pub dt_scale: f64,

    /// Floor for dt initialization.
    #[config(default = 1e-4)]
    pub dt_init_floor: f64,

    /// Whether the depthwise convolution should have a bias.
    #[config(default = true)]
    pub has_conv_bias: bool,

    /// Whether in_proj and out_proj should have a bias.
    #[config(default = false)]
    pub has_proj_bias: bool,

    /// Rank of Δ (See Section 3.6 "Parameterization of ∆" from the Mamba paper).
    /// Δ or delta: input-dependent step size.
    ///
    /// By default, set to `d_model.div_ceil(state_rank)`.
    pub dt_rank: Option<usize>,

    /// d_model * expand (`D` in Algorithm 2 from the Mamba paper).
    ///
    /// By default, set to expand * d_model.
    pub d_inner: Option<usize>,

    /// The parameters held once per application of the block's real layer
    /// instead of tied across them ([`Mamba1Untied`]). Only virtual layers
    /// apply a real layer more than once. See [`burn_stack::utils::untied`].
    #[config(default = "Vec::new()")]
    pub untied: Vec<Mamba1Untied>,

    /// Optional post-activation bias correction for the SiLU activations
    /// (post-conv `x` and the output gate `res`).
    #[config(default = "None")]
    pub activation_bias: Option<ActivationBias>,
}

impl Mamba1Config {
    /// The block spec of this config: the sizes and the settings of the block,
    /// apart from its parameters. It runs each check of [`Self::init`], in the
    /// same order.
    pub fn spec(&self) -> Mamba1Spec {
        let d_inner = self.d_inner();
        assert_ne!(self.state_rank, 0);
        assert!(self.d_model + self.state_rank > 0);
        if let Some(bias) = self.activation_bias {
            bias.validate();
        }
        let dt_rank = self.dt_rank();
        Mamba1Spec {
            d_inner,
            dt_rank,
            state_rank: self.state_rank,
            conv_kernel: self.conv_kernel,
            untied: self.untied.clone(),
            activation_bias: self.activation_bias,
        }
    }

    /// Returns the initialized model. The block holds one copy of each
    /// parameter. A layer built for several applications tiles each parameter
    /// of [`Mamba1::untied_params`] (see [`burn_stack::utils::untied`]).
    pub fn init(&self, device: &Device) -> Mamba1 {
        let spec = self.spec();
        let (d_inner, dt_rank) = (spec.d_inner, spec.dt_rank);

        // Helper function for PyTorch-style uniform initialization
        let uniform_init = |d_input: usize| {
            let bound = 1.0 / (d_input as f64).sqrt();
            Initializer::Uniform {
                min: -bound,
                max: bound,
            }
        };

        let dt_proj = {
            use burn::tensor::Distribution;
            let weight: Tensor<2> = {
                let dt_init_std = (dt_rank as f64).powf(-0.5) * self.dt_scale;
                Tensor::random(
                    [dt_rank, d_inner],
                    Distribution::Uniform(-dt_init_std, dt_init_std),
                    device,
                )
            };
            assert_eq!([dt_rank, d_inner], weight.dims());
            let bias: Tensor<1> = {
                // `exp(x) - 1` may lose precision for very small `x`, where a
                // Taylor series (x + x²/2! + x³/3! + ⋯) is more accurate. The
                // clamp at `dt_init_floor` keeps `x` large enough.
                let expm1 = |t: Tensor<1>| t.exp() - 1.;
                let dt = Tensor::random([d_inner], Distribution::Uniform(0.0, 1.0), device)
                    * (f64::ln(self.dt_max) - f64::ln(self.dt_min))
                    + f64::ln(self.dt_min);
                let dt = dt.exp().clamp_min(self.dt_init_floor);
                // Inverse of softplus
                dt.clone() + (-expm1(-dt)).log()
            };
            assert_eq!([d_inner], bias.dims());
            Linear {
                weight: Param::from_tensor(weight),
                bias: Some(Param::from_tensor(bias)),
            }
        };

        let a_log = {
            let a_row: Tensor<1> =
                Tensor::<1, Int>::arange(1..self.state_rank as i64 + 1, device).float();
            assert_eq!([self.state_rank], a_row.dims());
            let a_row = a_row.unsqueeze();
            assert_eq!([1, self.state_rank], a_row.dims());
            let a = a_row.repeat(&[d_inner, 1]);
            assert_eq!([d_inner, self.state_rank], a.dims());
            let a_log = a.log();
            Param::from_tensor(a_log)
        };

        let conv1d = Conv1dConfig::new(d_inner, d_inner, self.conv_kernel)
            // `forward` applies the causal left-padding by hand (from the conv
            // cache window), so the convolution itself uses no padding.
            .with_padding(PaddingConfig1d::Valid)
            .with_groups(d_inner)
            .with_bias(self.has_conv_bias)
            // follows PyTorch's default initializer
            // fan_in = in_channels / groups * kernel_size
            .with_initializer(uniform_init(self.conv_kernel))
            .init(device);
        let x_proj = LinearConfig::new(d_inner, dt_rank + 2 * self.state_rank)
            .with_bias(false)
            // follows PyTorch's default initializer
            .with_initializer(uniform_init(d_inner))
            .init(device);

        let block = Mamba1 {
            in_proj: LinearConfig::new(self.d_model, spec.d_in_proj())
                .with_bias(self.has_proj_bias)
                // follows PyTorch's default initializer
                .with_initializer(uniform_init(self.d_model))
                .init(device),
            conv1d,
            x_proj,
            dt_proj,
            a_log,
            d: Initializer::Ones.init::<1, _>([d_inner], device),
            out_proj: LinearConfig::new(d_inner, self.d_model)
                .with_bias(self.has_proj_bias)
                // follows PyTorch's default initializer
                .with_initializer(uniform_init(d_inner))
                .init(device),
            spec,
        };
        block.check_spec();
        block
    }
    /// Inner (expanded) channel width: the `d_inner` override if set, else
    /// `expand · d_model`.
    pub fn d_inner(&self) -> usize {
        self.d_inner.unwrap_or(self.expand * self.d_model)
    }
    /// Rank of the Δ projection: the `dt_rank` override if set, else
    /// `ceil(d_model / state_rank)`.
    pub fn dt_rank(&self) -> usize {
        self.dt_rank
            .unwrap_or(self.d_model.div_ceil(self.state_rank))
    }

    /// The block's 2-D weights Muon may own, and their sub-projections.
    ///
    /// `in_proj` is `[x | res]` and `x_proj` is `[dt_raw | B | C]`. The
    /// `dt_raw` sub-projection and all of `dt_proj` stay on the fallback
    /// optimizer. They carry the Δ path, and the initialisation of `dt_proj`
    /// sets a scale, not a feature map. The conv weight is 3-D, so the list
    /// never has it. See [`burn_stack::optim`].
    #[cfg(feature = "optim")]
    pub fn muon_projections(&self) -> Vec<burn_stack::optim::ProjSpec> {
        use burn_stack::optim::{ProjSpec, SubProjection as Sub};
        let spec = self.spec();
        let d_inner = spec.d_inner;
        vec![
            ProjSpec::block(
                "in_proj.weight",
                vec![Sub::muon("x", d_inner), Sub::muon("res", d_inner)],
            ),
            {
                let x_proj = ProjSpec::block(
                    "x_proj.weight",
                    vec![
                        Sub::adamw("dt", spec.dt_rank),
                        Sub::muon("b", spec.state_rank),
                        Sub::muon("c", spec.state_rank),
                    ],
                );
                // Untied, it holds one copy per application.
                match spec.untied.contains(&Mamba1Untied::XProj) {
                    true => x_proj.tiled(),
                    false => x_proj,
                }
            },
            ProjSpec::block_whole("out_proj.weight", self.d_model),
        ]
    }
}

impl Mamba1 {
    /// The parameters held once per application ([`Mamba1Spec::untied`]),
    /// each with the axis its copies lie along. See
    /// [`burn_stack::utils::untied`].
    pub fn untied_params(&self) -> Vec<UntiedParam> {
        fn weight_and_bias<const D: usize>(
            weight: &Param<Tensor<D>>,
            axis: usize,
            bias: Option<&Param<Tensor<1>>>,
        ) -> Vec<UntiedParam> {
            std::iter::once(UntiedParam::new(weight, axis))
                .chain(bias.map(|b| UntiedParam::new(b, 0)))
                .collect()
        }
        self.spec
            .untied
            .iter()
            .flat_map(|part| match part {
                Mamba1Untied::Conv1d => {
                    weight_and_bias(&self.conv1d.weight, 0, self.conv1d.bias.as_ref())
                }
                Mamba1Untied::XProj => weight_and_bias(&self.x_proj.weight, 1, None),
                Mamba1Untied::DtProj => {
                    weight_and_bias(&self.dt_proj.weight, 1, self.dt_proj.bias.as_ref())
                }
                Mamba1Untied::ALog => vec![UntiedParam::new(&self.a_log, 0)],
                Mamba1Untied::D => vec![UntiedParam::new(&self.d, 0)],
            })
            .collect()
    }

    /// Check the shape of `d`, `[d_inner]`, against the spec.
    fn check_d(&self) {
        check_shape("d", &self.d.dims(), &[(0, "d_inner", self.spec.d_inner)]);
    }

    /// Check the shape of `a_log`, `[d_inner, state_rank]`, against the spec.
    pub(crate) fn check_a_log(&self) {
        let spec = &self.spec;
        check_shape(
            "a_log",
            &self.a_log.dims(),
            &[(0, "d_inner", spec.d_inner), (1, "state_rank", spec.state_rank)],
        );
    }

    /// Check the shape of `conv1d.weight`, `[d_inner, 1, conv_kernel]`,
    /// against the spec.
    pub(crate) fn check_conv1d(&self) {
        let spec = &self.spec;
        check_shape(
            "conv1d.weight",
            &self.conv1d.weight.dims(),
            &[(0, "d_inner", spec.d_inner), (2, "conv_kernel", spec.conv_kernel)],
        );
    }

    /// Check the shape of `dt_proj.weight`, `[dt_rank, d_inner]`, against the
    /// spec.
    fn check_dt_proj(&self) {
        let spec = &self.spec;
        check_shape(
            "dt_proj.weight",
            &self.dt_proj.weight.dims(),
            &[(0, "dt_rank", spec.dt_rank), (1, "d_inner", spec.d_inner)],
        );
    }
}

impl Mamba1 {
    /// See also [`Self::step`].
    ///
    /// Mirrors [`crate::mamba2::mamba2::Mamba2::forward`]. An optional `cache`
    /// supplies the initial convolution window and state (zeros when
    /// `None`). The function returns the updated cache, so a caller can process
    /// a sequence in windows (prefill then decode, or a prefill over several
    /// windows).
    ///
    /// `pad_bs` (`true` at padding, `None` ⇒ no padding) is right padding. A
    /// padded position is absent: it has `Δ = 0`, and each row reads its conv
    /// window at its row end (see [`burn_stack::modules::Block::block_forward`]).
    ///
    /// # Shapes
    ///   - Input `[batch, sequence, d_model]`
    ///   - `pad_bs` `[batch, sequence]`
    ///   - Output `[batch, sequence, d_model]`
    pub fn forward(
        &self,
        x: Tensor<3>,
        cache: Option<Mamba1Cache>,
        pad_bs: Option<Tensor<2, Bool>>,
    ) -> (Tensor<3>, Mamba1Cache) {
        self.check_spec();
        let [batch, sequence, d_model] = x.dims();
        self.check_d();
        self.check_conv1d();
        let (d_inner, conv_kernel) = (self.spec.d_inner, self.spec.conv_kernel);
        let device = x.device();
        assert!(sequence > 0, "sequence length must be at least 1");

        let mut cache = cache.unwrap_or_else(|| self.fresh_cache(batch, &device));
        cache.sanity();

        // layer 1 (in_proj): projects the input d_model into 2 * d_inner.
        let [xs_bsi, res_bsi] = {
            let xs_and_res = self.in_proj.forward(x);
            assert_eq!([batch, sequence, 2 * d_inner], xs_and_res.dims());
            split_into(xs_and_res, [d_inner, d_inner], 2)
        };
        assert_eq!([batch, sequence, d_inner], xs_bsi.dims());
        assert_eq!([batch, sequence, d_inner], res_bsi.dims());

        // layer 2 (conv1d) — causal, with the cache window threaded as left context
        let xs_bsi = {
            assert!(conv_kernel > 0);
            let conv_in_bis = xs_bsi.transpose();
            assert_eq!([batch, d_inner, sequence], conv_in_bis.dims());

            // Update the conv window: the last conv_kernel columns of the
            // window followed by the input, before the row end of each row.
            let new_conv_bik = crate::row_end::RowEnd::new(pad_bs.as_ref(), None, 1).read(
                conv_in_bis.clone(),
                2,
                conv_kernel,
                cache.conv_bik.clone(),
                None,
            );
            assert_eq!([batch, d_inner, conv_kernel], new_conv_bik.dims());

            // Left-pad with the last (conv_kernel - 1) columns of the cached
            // window so the convolution is strictly causal and continues the
            // previous window.
            let conv_in_padded = if conv_kernel >= 2 {
                let tail = cache.conv_bik.clone().narrow(2, 1, conv_kernel - 1);
                assert_eq!([batch, d_inner, conv_kernel - 1], tail.dims());
                Tensor::cat(vec![tail, conv_in_bis], 2)
            } else {
                conv_in_bis
            };
            assert_eq!(
                [batch, d_inner, (conv_kernel - 1) + sequence],
                conv_in_padded.dims()
            );
            cache.conv_bik = new_conv_bik;

            let xs = self.conv1d.forward(conv_in_padded);
            assert_eq!([batch, d_inner, sequence], xs.dims());

            // restore original positioning as per before the layer 2
            let xs = xs.transpose();
            assert_eq!([batch, sequence, d_inner], xs.dims());

            // activation
            let xs = Silu::new().with_bias(self.spec.activation_bias).forward(xs);
            assert_eq!([batch, sequence, d_inner], xs.dims());

            xs
        };
        assert_eq!([batch, sequence, d_inner], xs_bsi.dims());

        let (scan_bsi, final_ssm) = self.ssm(xs_bsi, cache.ssm_bir.clone(), pad_bs.as_ref());
        assert_eq!([batch, sequence, d_inner], scan_bsi.dims());
        cache.ssm_bir = final_ssm;

        // activation
        let ys = scan_bsi * Silu::new().with_bias(self.spec.activation_bias).forward(res_bsi);
        assert_eq!([batch, sequence, d_inner], ys.dims());

        let y = self.out_proj.forward(ys);
        assert_eq!([batch, sequence, d_model], y.dims());
        san(&y);

        (y, cache)
    }

    /// Computes the selective-SSM parameters (Δ, A, B, C) from the conv output
    /// and runs the [`Self::selective_scan`] recurrence over the full sequence.
    /// A padded position (`pad_bs`) gets `Δ = 0`. Then `exp(ΔA) = 1` and
    /// `ΔBu = 0`, so the state goes through that position unchanged.
    ///
    /// # Shapes
    ///   - Input u `[batch, sequence, d_inner]`
    ///   - Input init_ssm `[batch, d_inner, state_rank]`
    ///   - Input pad_bs `[batch, sequence]`
    ///   - Output `[batch, sequence, d_inner]`
    ///   - Output (final state) `[batch, d_inner, state_rank]`
    pub fn ssm(
        &self,
        u: Tensor<3>,
        init_ssm: Tensor<3>,
        pad_bs: Option<&Tensor<2, Bool>>,
    ) -> (Tensor<3>, Tensor<3>) {
        let [batch, sequence, d_inner] = u.dims();
        self.check_a_log();
        self.check_dt_proj();
        let (state_rank, dt_rank) = (self.spec.state_rank, self.spec.dt_rank);

        // Compute ∆ A B C D, the state space parameters.

        // A is input-independent. Section 3.5.2 "Interpretation of A" of the
        // Mamba paper tells why A is not selective.
        let a = self.a_log.val().exp().neg();
        assert_eq!([d_inner, state_rank], a.dims());

        let x_dbl = self.x_proj.forward(u.clone());
        assert_eq!([batch, sequence, dt_rank + 2 * state_rank], x_dbl.dims());

        // ∆ (part 1/2), B and C are input-dependent.
        let [delta, b, c] = split_into(x_dbl, [dt_rank, state_rank, state_rank], 2);
        assert_eq!([batch, sequence, dt_rank], delta.dims()); // [batch, sequence, dt_rank]
        assert_eq!([batch, sequence, state_rank], b.dims());
        assert_eq!([batch, sequence, state_rank], c.dims());

        // ∆ (part 2/2)
        let delta = self.dt_proj.forward(delta);
        assert_eq!([batch, sequence, d_inner], delta.dims());

        let delta = burn::tensor::activation::softplus(delta, 1.);
        let delta = match pad_bs {
            Some(pad_bs) => crate::padding::fill_padded(delta, pad_bs, 0.0),
            None => delta,
        };

        let delta = delta.swap_dims(0, 1);
        assert_eq!([sequence, batch, d_inner], delta.dims());

        let c = c.swap_dims(0, 1);
        assert_eq!([sequence, batch, state_rank], c.dims());

        Self::selective_scan(delta, a, b, c, self.d.val(), u, init_ssm)
    }

    /// The sequential selective scan over the full sequence. See:
    /// - Section 2 "State Space Models" of the Mamba paper,
    /// - Algorithm 2 in Section 3.2 of the Mamba paper,
    /// - `run_SSM(A, B, C, u)` in The Annotated S4.
    ///
    /// # Shapes
    ///   - Input delta `[sequence, batch, d_inner]`
    ///   - Input a `[d_inner, state_rank]`
    ///   - Input b `[batch, sequence, state_rank]`
    ///   - Input c `[sequence, batch, state_rank]`
    ///   - Input d `[d_inner]`
    ///   - Input u `[batch, sequence, d_inner]`
    ///   - Input init_ssm `[batch, d_inner, state_rank]`
    ///   - Output `[batch, sequence, d_inner]`
    ///   - Output (final state) `[batch, d_inner, state_rank]`
    pub fn selective_scan(
        delta: Tensor<3>,
        a: Tensor<2>,
        b: Tensor<3>,
        c: Tensor<3>,
        d: Tensor<1>,
        u: Tensor<3>,
        init_ssm: Tensor<3>,
    ) -> (Tensor<3>, Tensor<3>) {
        let [sequence, batch, d_inner] = delta.dims();
        let [_d_inner, state_rank] = a.dims();
        let outer_shape = [sequence, batch, d_inner, state_rank];

        // Discretize the continuous parameters (A, B):
        //  - A uses zero-order hold (ZOH), Section 2 Equation 4 of the Mamba paper.
        //  - B uses a simplified Euler step instead of ZOH. The authors said: "A is
        //    the more important term and the performance doesn't change much with
        //    the simplification on B".
        let (delta_a, delta_bu) = {
            let delta = delta.unsqueeze_dim(3);
            assert_eq!([sequence, batch, d_inner, 1], delta.dims());
            let delta = delta.expand(outer_shape);
            assert_eq!(outer_shape, delta.dims());

            let a = a.unsqueeze_dims(&[0, 1]);
            assert_eq!([1, 1, d_inner, state_rank], a.dims());
            let a = a.expand(outer_shape);
            assert_eq!(outer_shape, a.dims());
            let delta_a = (delta.clone() * a).exp();
            assert_eq!(outer_shape, delta_a.dims());

            let b = b.swap_dims(0, 1);
            assert_eq!([sequence, batch, state_rank], b.dims());
            let b = b.unsqueeze_dim(2);
            assert_eq!([sequence, batch, 1, state_rank], b.dims());
            let b = b.expand(outer_shape);
            assert_eq!(outer_shape, b.dims());
            let delta_b = delta * b;
            assert_eq!(outer_shape, delta_b.dims());

            let u = u.clone().swap_dims(0, 1);
            assert_eq!([sequence, batch, d_inner], u.dims());
            let u = u.unsqueeze_dim(3);
            assert_eq!([sequence, batch, d_inner, 1], u.dims());
            let u = u.expand(outer_shape);
            assert_eq!(outer_shape, u.dims());
            let delta_bu = delta_b * u;
            assert_eq!(outer_shape, delta_bu.dims());

            (delta_a, delta_bu)
        };
        assert_eq!(outer_shape, delta_a.dims());
        assert_eq!(outer_shape, delta_bu.dims());

        // The selective scan (see `scan_SSM()` in The Annotated S4). This loop is
        // sequential. The official implementation uses a much faster parallel
        // scan that is also hardware-aware (like FlashAttention).

        // unstack the time axis

        let delta_a = delta_a.split(1, 0);
        assert_eq!(delta_a.len(), sequence);

        let delta_bu = delta_bu.split(1, 0);
        assert_eq!(delta_bu.len(), sequence);

        let c = c.unsqueeze_dim(3);
        assert_eq!([sequence, batch, state_rank, 1], c.dims());
        let c = c.split(1, 0);
        assert_eq!(c.len(), sequence);

        let inner_shape = [batch, d_inner, state_rank];
        assert_eq!(inner_shape, init_ssm.dims());
        let mut xs: Tensor<3> = init_ssm;
        let mut ys = Vec::with_capacity(sequence); // inner shape: [batch, d_inner]
        for ((delta_a, delta_bu), c) in delta_a.into_iter().zip(delta_bu).zip(c) {
            let delta_a = delta_a.squeeze_dim(0);
            assert_eq!(inner_shape, delta_a.dims());
            let delta_bu = delta_bu.squeeze_dim(0);
            assert_eq!(inner_shape, delta_bu.dims());
            let c = c.squeeze_dim(0);
            assert_eq!([batch, state_rank, 1], c.dims());

            xs = (xs.clone() * delta_a) + delta_bu;
            let y = xs.clone().matmul(c);
            assert_eq!([batch, d_inner, 1], y.dims());
            let y = y.squeeze_dim(2);
            assert_eq!([batch, d_inner], y.dims());
            ys.push(y);
        }

        let ys = Tensor::stack(ys, 1);
        assert_eq!([batch, sequence, d_inner], ys.dims());

        let d = d.unsqueeze_dims(&[0, 1]);
        assert_eq!([1, 1, d_inner], d.dims());
        let d = d.expand([batch, sequence, d_inner]);

        let ys = ys + (d * u);
        assert_eq!([batch, sequence, d_inner], ys.dims());

        (ys, xs)
    }
}

mod step {
    use super::*;

    impl Mamba1 {
        /// One recurrent step: advances `cache` by one token. A missing cache
        /// starts from zeros, as in [`Mamba1::forward`].
        ///
        /// # Shapes
        ///   - Input `[batch, d_model]`
        ///   - Output `[batch, d_model]`
        pub fn step(&self, x: Tensor<2>, cache: Option<Mamba1Cache>) -> (Tensor<2>, Mamba1Cache) {
            self.check_spec();
            let [batch, d_model] = x.dims();
            self.check_d();
            self.check_conv1d();
            let (d_inner, conv_kernel) = (self.spec.d_inner, self.spec.conv_kernel);
            let device = x.device();

            let mut cache = cache.unwrap_or_else(|| self.fresh_cache(batch, &device));
            cache.sanity();

            // layer 1 (in_proj): projects the input d_model into 2 * d_inner.
            let [xs_bi, res_bi] = {
                let xs_and_res = self.in_proj.forward(x);
                assert_eq!([batch, 2 * d_inner], xs_and_res.dims());
                split_into(xs_and_res, [d_inner, d_inner], 1)
            };
            assert_eq!([batch, d_inner], xs_bi.dims());
            assert_eq!([batch, d_inner], res_bi.dims());

            // layer 2 (conv1d): roll the window leftwards and insert the new
            // token's projection as the newest (rightmost) column.
            cache.conv_bik = {
                let t0 = cache.conv_bik.clone().narrow(2, 1, conv_kernel - 1);
                assert_eq!([batch, d_inner, conv_kernel - 1], t0.dims());

                let conv = Tensor::cat(vec![t0, xs_bi.unsqueeze_dim(2)], 2);
                assert_eq!([batch, d_inner, conv_kernel], conv.dims());

                conv
            };
            let xs_bi = {
                let conv1d = self.conv1d.weight.val();
                // [channels_out, channels_in / groups, kernel_size]
                assert_eq!([d_inner, 1, conv_kernel], conv1d.dims());
                let conv1d = conv1d.swap_dims(0, 1);
                assert_eq!([1, d_inner, conv_kernel], conv1d.dims());
                let conv1d = conv1d.expand([batch, d_inner, conv_kernel]);
                assert_eq!([batch, d_inner, conv_kernel], conv1d.dims());

                let xs = cache.conv_bik.clone() * conv1d;
                let xs = xs.sum_dim(2);
                assert_eq!([batch, d_inner, 1], xs.dims());
                let xs = xs.squeeze_dim(2);
                assert_eq!([batch, d_inner], xs.dims());

                // conv1d bias (absent when `has_conv_bias` is false)
                let xs = match &self.conv1d.bias {
                    Some(conv1d_bias) => {
                        let conv1d_bias = conv1d_bias.val();
                        // [channels_out]
                        assert_eq!([d_inner], conv1d_bias.dims());
                        let conv1d_bias = conv1d_bias.unsqueeze();
                        assert_eq!([1, d_inner], conv1d_bias.dims());
                        xs + conv1d_bias
                    }
                    None => xs,
                };

                // activation
                let xs = Silu::new().with_bias(self.spec.activation_bias).forward(xs);
                assert_eq!([batch, d_inner], xs.dims());

                xs
            };
            assert_eq!([batch, d_inner], xs_bi.dims());

            let (scan_bi, cache) = self.ssm_step(xs_bi, cache);
            assert_eq!([batch, d_inner], scan_bi.dims());

            // activation
            let ys = scan_bi * Silu::new().with_bias(self.spec.activation_bias).forward(res_bi);
            assert_eq!([batch, d_inner], ys.dims());

            let y = self.out_proj.forward(ys);
            assert_eq!([batch, d_model], y.dims());

            (y, cache)
        }

        /// Single-token counterpart of [`Mamba1::ssm`]: computes the
        /// selective-SSM parameters (Δ, A, B, C) for one token and advances the
        /// recurrence by one token via [`Self::selective_scan_step`].
        ///
        /// # Shapes
        ///   - Input u `[batch, d_inner]`
        ///   - Output `[batch, d_inner]`
        pub fn ssm_step(&self, u: Tensor<2>, cache: Mamba1Cache) -> (Tensor<2>, Mamba1Cache) {
            let [batch, d_inner, state_rank] = cache.ssm_bir.dims();
            self.check_dt_proj();
            let dt_rank = self.spec.dt_rank;

            // Compute ∆ A B C D, the state space parameters.

            // A is input-independent (see `Mamba1::ssm`).
            let a = self.a_log.val().exp().neg();
            assert_eq!([d_inner, state_rank], a.dims());

            let x_dbl = self.x_proj.forward(u.clone());
            assert_eq!([batch, dt_rank + 2 * state_rank], x_dbl.dims());

            // ∆ (part 1/2), B and C are input-dependent.
            let [delta, b, c] = split_into(x_dbl, [dt_rank, state_rank, state_rank], 1);
            assert_eq!([batch, dt_rank], delta.dims()); // [batch, dt_rank]
            assert_eq!([batch, state_rank], b.dims());
            assert_eq!([batch, state_rank], c.dims());

            // ∆ (part 2/2)
            let delta = self.dt_proj.forward(delta);
            assert_eq!([batch, d_inner], delta.dims());
            let delta = burn::tensor::activation::softplus(delta, 1.);

            Self::selective_scan_step(delta, a, b, c, self.d.val(), u, cache)
        }

        /// One token of [`Mamba1::selective_scan`]: advances `cache.ssm_bir` by
        /// one token and reads it out.
        ///
        /// # Shapes
        ///   - Input delta `[batch, d_inner]`
        ///   - Input a `[d_inner, state_rank]`
        ///   - Input b `[batch, state_rank]`
        ///   - Input c `[batch, state_rank]`
        ///   - Input d `[d_inner]`
        ///   - Input u `[batch, d_inner]`
        ///   - Output `[batch, d_inner]`
        pub fn selective_scan_step(
            delta: Tensor<2>,
            a: Tensor<2>,
            b: Tensor<2>,
            c: Tensor<2>,
            d: Tensor<1>,
            u: Tensor<2>,
            mut cache: Mamba1Cache,
        ) -> (Tensor<2>, Mamba1Cache) {
            let [batch, d_inner, state_rank] = cache.ssm_bir.dims();
            let outer_shape = [batch, d_inner, state_rank];

            // Discretize the continuous parameters (A, B) as in
            // `Mamba1::selective_scan`: ZOH for A, Euler for B.
            let (delta_a, delta_bu) = {
                let delta = delta.unsqueeze_dim(2);
                assert_eq!([batch, d_inner, 1], delta.dims());
                let delta = delta.expand(outer_shape);
                assert_eq!(outer_shape, delta.dims());

                let a = a.unsqueeze();
                assert_eq!([1, d_inner, state_rank], a.dims());
                let a = a.expand(outer_shape);
                assert_eq!(outer_shape, a.dims());
                let delta_a = (delta.clone() * a).exp();
                assert_eq!(outer_shape, delta_a.dims());

                let b = b.unsqueeze_dim(1);
                assert_eq!([batch, 1, state_rank], b.dims());
                let b = b.expand(outer_shape);
                assert_eq!(outer_shape, b.dims());
                let delta_b = delta * b;
                assert_eq!(outer_shape, delta_b.dims());

                let u = u.clone().unsqueeze_dim(2);
                assert_eq!([batch, d_inner, 1], u.dims());
                let u = u.expand(outer_shape);
                assert_eq!(outer_shape, u.dims());
                let delta_bu = delta_b * u;
                assert_eq!(outer_shape, delta_bu.dims());

                (delta_a, delta_bu)
            };
            assert_eq!(outer_shape, delta_a.dims());
            assert_eq!(outer_shape, delta_bu.dims());

            cache.ssm_bir = (cache.ssm_bir.clone() * delta_a) + delta_bu;

            let c = c.unsqueeze_dim(2);
            assert_eq!([batch, state_rank, 1], c.dims());

            let y = cache.ssm_bir.clone().matmul(c);
            assert_eq!([batch, d_inner, 1], y.dims());
            let y = y.squeeze_dim(2);
            assert_eq!([batch, d_inner], y.dims());

            let d = d.unsqueeze();
            assert_eq!([1, d_inner], d.dims());
            let d = d.expand([batch, d_inner]);
            assert_eq!([batch, d_inner], d.dims());

            let y = y + (d * u);
            assert_eq!([batch, d_inner], y.dims());

            (y, cache)
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(all(test, feature = "_dev-test"))]
mod tests;
