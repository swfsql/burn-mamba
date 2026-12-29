//! The model for the `mnist-ae` example: a symmetric, fully **bidirectional**
//! **patch** autoencoder over MNIST (a ViT/MAE-style design with the attention
//! blocks replaced by Mamba-3 blocks).
//!
//! The 28×28 image is cut into non-overlapping `patch×patch` tiles, not into a
//! 784-long sequence of single-pixel tokens. For example, 7×7 tiles give a
//! sequence of 16 tokens of 49 pixels, and 4×4 tiles give 49 tokens of 16
//! pixels. The SSD scan routes short, content-rich tokens much more easily. The
//! much shorter sequence also frees the VRAM that a single-pixel sequence
//! spends on length.
//!
//! This example is a work in progress. The sizes and hyperparameters in
//! [`model_config`] are placeholders until a parameter search.
//!
//! Both halves are [`MambaBidiLayers`] stacks: layer stacks of bidirectional
//! blocks over Mamba-3 blocks. Each layer runs a straight pass and a reversed
//! pass, and merges their outputs.
//!
//! - **Encoder**: `patchify → enc_in_proj → +patch_pos → bidi stack → mean-pool →
//!   enc_to_z`. `enc_to_z` projects the pooled summary to the small **latent**
//!   `z` (the configurable bottleneck). With a bidi encoder, every patch sees
//!   the whole image, so the mean is an order-agnostic summary. (A `Middle`
//!   [`ClassLatent`] readout is available as an optional alternative to
//!   mean-pooling.)
//! - **Decoder**: reconstructs every patch in **one parallel pass, reading only
//!   from `z`**. Each output position is a learned positional query
//!   ([`dec_pos`](AeModel::dec_pos)) **modulated by `z` via FiLM**
//!   (`(1+scale(z))·query + shift(z)`), so the only sample-specific signal is `z`
//!   (the bottleneck is real). The bidi decoder stack then refines, and
//!   `dec_out → unpatchify` lays the patches back onto the 28×28 canvas as pixel
//!   logits.
//!
//! ```text
//!   img[b,28,28,1] ─patchify→ [b,np,p²] ─enc_in_proj+pos→ [b,np,d] ─enc(bidi)→ mean → [b,d] ─enc_to_z→ z[b,n_latent]
//!   dec_in[b,np,d] = (1+scale(z))·pos + shift(z)   ─dec(bidi)→ [b,np,d] ─dec_out→ [b,np,p²] ─unpatchify→ logits[b,784]
//! ```

use crate::common::mnist::dataset::{HEIGHT, WIDTH};
use crate::common::model::ModelConfigExt;
use burn::module::Param;
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::einsum;
use burn_mamba::prelude::{
    BidiBlockConfig, BlockConfig, ClassLatent, Mamba3Config, Mamba3ScanOptions, Mamba3Untied,
    MambaBidiLayers, MambaBidiLayersConfig, MambaBlockConfig, MambaScanOptions, NetworkShape,
    OutputMergeConfig, RotationConfig, Schedule, SsdPath,
};

/// How the decoder conditions its per-position queries on the latent `z`.
///
/// A plain `Copy` enum (no `Module`/`Config` derive) usable both as a
/// `#[derive(Module)]` constant field and a `#[derive(Config)]` field. It
/// follows the recipe of `RotationKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DecoderCond {
    /// FiLM: `dec_in = (1 + scale(z)) · query + shift(z)`. `z` multiplicatively
    /// modulates and biases each positional query channel (recommended).
    Film,
    /// Additive broadcast: `dec_in = query + project(z)`. Each position gets the
    /// same `project(z)` (the original, weaker conditioning).
    Add,
}

/// Cut a `[batch, height, width, 1]` image into a `[batch, npatch, patch²]`
/// sequence of non-overlapping `patch×patch` tiles (row-major over patches).
pub fn patchify(img_bhw1: Tensor<4>, patch: usize) -> Tensor<3> {
    let [b, h, w, _c] = img_bhw1.dims();
    assert_eq!(h % patch, 0, "patch must divide height");
    assert_eq!(w % patch, 0, "patch must divide width");
    let (n_h, n_w) = (h / patch, w / patch);
    let tiles_bnpmq = img_bhw1
        .reshape([b, h, w]) // drop the trailing channel
        .reshape([b, n_h, patch, n_w, patch]); // split rows & cols into patches
    // `n` and `m` are the patch row and column. `p` and `q` are the pixel row
    // and column inside a patch.
    let tiles_bnmpq: Tensor<5> = einsum!("bnpmq->bnmpq", tiles_bnpmq);
    tiles_bnmpq.reshape([b, n_h * n_w, patch * patch]) // [b, npatch, patch²]
}

/// Inverse of [`patchify`]: lay a `[batch, npatch, patch²]` sequence back onto a
/// flat `[batch, height*width]` canvas.
pub fn unpatchify(x_bnp: Tensor<3>, patch: usize, height: usize, width: usize) -> Tensor<2> {
    let [b, _np, _pp] = x_bnp.dims();
    let (n_h, n_w) = (height / patch, width / patch);
    let tiles_bnmpq = x_bnp.reshape([b, n_h, n_w, patch, patch]);
    // `n`, `m`, `p` and `q` are the letters of `patchify`. In `x_bnp`, `n` and
    // `p` are the patch and the pixel of a patch.
    let tiles_bnpmq: Tensor<5> = einsum!("bnmpq->bnpmq", tiles_bnmpq);
    tiles_bnpmq.reshape([b, height * width]) // [b, height*width]
}

/// A symmetric bidirectional MNIST **patch** autoencoder (see the module docs).
#[derive(Module, Debug)]
pub struct AeModel {
    /// Encoder patch projection `patch² → d_model`.
    pub enc_in_proj: Linear,
    /// Learned per-patch positional embedding, `[npatch, d_model]`.
    pub enc_pos: Param<Tensor<2>>,
    /// Bidirectional Mamba-3 encoder stack.
    pub enc_layers: MambaBidiLayers,
    /// Maps the pooled encoder output `d_model → n_latent` (the bottleneck).
    pub enc_to_z: Linear,
    /// Learned per-patch decoder query embedding, `[npatch, d_model]`.
    pub dec_pos: Param<Tensor<2>>,
    /// FiLM scale projection `n_latent → d_model` (used when `cond = Film`).
    pub z_to_scale: Linear,
    /// FiLM shift projection `n_latent → d_model` (also the additive seed when
    /// `cond = Add`).
    pub z_to_shift: Linear,
    /// Bidirectional Mamba-3 decoder stack.
    pub dec_layers: MambaBidiLayers,
    /// Decoder output projection `d_model → patch²` (per-patch pixel logits).
    pub dec_out: Linear,
    /// How the decoder conditions on `z`.
    #[module(skip)]
    pub cond: DecoderCond,
    /// Patch side length (must divide `HEIGHT` and `WIDTH`).
    pub patch: usize,
    /// Number of patches per image (`(HEIGHT/patch)·(WIDTH/patch)`).
    pub npatch: usize,
}

impl AeModel {
    /// The memory-saving scan options of both stacks (saves ~⅓ vram vs `Minimal`).
    fn scan_options() -> MambaScanOptions {
        MambaScanOptions::Mamba3(Mamba3ScanOptions::new(SsdPath::SerialRecalculated))
    }

    /// Encode the image into the latent `z`.
    ///
    /// `img`: `[batch, HEIGHT, WIDTH, 1]` → `z`: `[batch, n_latent]`.
    pub fn encode(&self, img_bhw1: Tensor<4>) -> Tensor<2> {
        let [batch, _h, _w, _c] = img_bhw1.dims();
        let patches_bsp = patchify(img_bhw1, self.patch); // [batch, npatch, patch²]
        let h_bsd = self.enc_in_proj.forward(patches_bsp); // [batch, npatch, d_model]
        let h_bsd = h_bsd + self.enc_pos.val().unsqueeze_dim::<3>(0); // + patch position
        // The bidi stack may splice class latents (lengthening the sequence).
        let (enc_out, _caches) = self.enc_layers.forward(h_bsd, None, Self::scan_options(), None, None);
        // Read the summary from the class-latent position if the encoder stack
        // has one. With a bidi encoder, that token sees the whole image. Else
        // mean-pool over the patches. Both are order-agnostic image summaries.
        let pooled_bd = match self
            .enc_layers
            .class_latent_output_indices(self.npatch)
            .first()
        {
            Some(&i) => enc_out.narrow(1, i, 1).squeeze_dim::<2>(1), // [batch, d_model]
            None => enc_out.mean_dim(1).squeeze_dim::<2>(1),
        };
        let z_bl = self.enc_to_z.forward(pooled_bd);
        let [batch_z, _n_latent] = z_bl.dims();
        assert_eq!(batch, batch_z);
        z_bl
    }

    /// Decode the latent `z` into flat pixel logits, reading **only** from `z`.
    ///
    /// `z`: `[batch, n_latent]` → logits: `[batch, HEIGHT*WIDTH]`.
    pub fn decode(&self, z_bl: Tensor<2>) -> Tensor<2> {
        // Per-position learned queries: the same for every sample (they carry
        // *where*, not *what*).
        let pos_1sd = self.dec_pos.val().unsqueeze_dim::<3>(0); // [1, npatch, d_model]

        // The only sample-specific signal the decoder sees, injected from `z`.
        let dec_in = match self.cond {
            DecoderCond::Film => {
                // (1 + scale(z)) · query + shift(z): z modulates the canvas.
                let scale_b1d = self.z_to_scale.forward(z_bl.clone()).unsqueeze_dim::<3>(1);
                let shift_b1d = self.z_to_shift.forward(z_bl).unsqueeze_dim::<3>(1);
                pos_1sd.mul(scale_b1d.add_scalar(1.0)).add(shift_b1d) // → [batch, npatch, d_model]
            }
            DecoderCond::Add => {
                let seed_b1d = self.z_to_shift.forward(z_bl).unsqueeze_dim::<3>(1);
                pos_1sd.add(seed_b1d) // broadcast → [batch, npatch, d_model]
            }
        };

        let (d_bsd, _caches) = self
            .dec_layers
            .forward(dec_in, None, Self::scan_options(), None, None);
        let patches_bsp = self.dec_out.forward(d_bsd); // [batch, npatch, patch²]
        unpatchify(patches_bsp, self.patch, HEIGHT, WIDTH) // [batch, HEIGHT*WIDTH]
    }

    /// Full autoencoder pass: `img [b,H,W,1]` → flat reconstruction logits `[b,H*W]`.
    pub fn forward(&self, img_bhw1: Tensor<4>) -> Tensor<2> {
        let [batch, _h, _w, _c] = img_bhw1.dims();
        let z = self.encode(img_bhw1);
        let logits = self.decode(z);
        assert_eq!([batch, HEIGHT * WIDTH], logits.dims());
        logits
    }
}

/// Configuration / factory for [`AeModel`].
#[derive(Config, Debug)]
pub struct AeConfig {
    /// Patch side length (must divide `HEIGHT`=`WIDTH`=28: 2, 4, 7, or 14).
    /// `7` ⇒ 16 tokens of 49 px. `4` ⇒ 49 tokens of 16 px (finer detail).
    #[config(default = 7)]
    pub patch: usize,
    /// Model width shared by both stacks (must equal `mamba_block.d_model`).
    pub d_model: usize,
    /// The latent bottleneck width: the configurable "number of latents".
    pub n_latent: usize,
    /// Number of real (weight-bearing) encoder layers. Each layer holds one
    /// bidirectional block: two Mamba-3 blocks, one for each pass.
    pub n_enc_layers: usize,
    /// Number of real (weight-bearing) decoder layers. Each layer holds one
    /// bidirectional block: two Mamba-3 blocks, one for each pass.
    pub n_dec_layers: usize,
    /// Virtual layers per stack: the logical depth, run over the real layers
    /// with shared weights (`Stretched` layer schedule). Each virtual layer runs
    /// one bidirectional block. It adds depth and expressivity cheaply, without
    /// more parameters.
    #[config(default = 3)]
    pub n_virtual_layers: usize,
    /// Shared Mamba-3 block config for both stacks.
    pub mamba_block: Mamba3Config,
    /// Encoder class latents, spliced into the sequence (empty ⇒ mean-pool).
    #[config(default = "Vec::new()")]
    pub enc_class_latents: Vec<ClassLatent>,
    /// How the decoder conditions its per-position queries on `z`.
    #[config(default = "DecoderCond::Film")]
    pub cond: DecoderCond,
}

impl AeConfig {
    /// The block of each layer of both stacks: a bidirectional block over two
    /// `mamba_block` blocks, with the `CatLinear` merge.
    fn stack_block(&self) -> BidiBlockConfig<MambaBlockConfig> {
        BidiBlockConfig::new(MambaBlockConfig::Mamba3(self.mamba_block.clone()), OutputMergeConfig::CatLinear)
    }

    /// Allocate and initialise the autoencoder on `device`.
    pub fn init(&self, device: &Device) -> AeModel {
        assert_eq!(
            self.d_model, self.mamba_block.d_model,
            "AeConfig.d_model must match the Mamba-3 block d_model"
        );
        assert_eq!(HEIGHT % self.patch, 0, "patch must divide HEIGHT");
        assert_eq!(WIDTH % self.patch, 0, "patch must divide WIDTH");
        let d = self.d_model;
        let pdim = self.patch * self.patch;
        let npatch = (HEIGHT / self.patch) * (WIDTH / self.patch);

        // The encoder carries any class latents (its summary readout). The
        // decoder reconstructs at patch resolution, so it has none.
        let enc_layers = MambaBidiLayersConfig::new(
            NetworkShape::new(self.n_enc_layers)
                .with_n_virtual_layers(Some((self.n_virtual_layers, Schedule::Stretched)))
                // first input is non-bidi
                .with_ignore_first_residual(true)
                // last output comes only from the state
                .with_ignore_last_residual(true)
                .with_class_latents(self.enc_class_latents.clone()),
            self.stack_block(),
        )
        .init(device);
        let dec_layers = MambaBidiLayersConfig::new(
            NetworkShape::new(self.n_dec_layers)
                .with_n_virtual_layers(Some((self.n_virtual_layers, Schedule::Stretched)))
                // first input is bidi
                .with_ignore_first_residual(false)
                // last output comes only from the state
                .with_ignore_last_residual(true),
            self.stack_block(),
        )
        .init(device);

        let pos_init = Initializer::Normal {
            mean: 0.0,
            std: 0.02,
        };

        AeModel {
            enc_in_proj: LinearConfig::new(pdim, d).init(device),
            enc_pos: pos_init.init([npatch, d], device),
            enc_layers,
            enc_to_z: LinearConfig::new(d, self.n_latent).init(device),
            dec_pos: pos_init.init([npatch, d], device),
            z_to_scale: LinearConfig::new(self.n_latent, d).init(device),
            z_to_shift: LinearConfig::new(self.n_latent, d).init(device),
            dec_layers,
            dec_out: LinearConfig::new(d, pdim).init(device),
            cond: self.cond,
            patch: self.patch,
            npatch,
        }
    }
}

impl ModelConfigExt for AeConfig {
    type Model = AeModel;
    /// Both stacks share one block config. So one set of block specs covers
    /// the encoder and the decoder, matched under the `block.` of each layer.
    /// The set holds the specs of `mamba_block` and of the `CatLinear` merge.
    /// The patch/latent/FiLM projections at the model boundary stay on AdamW.
    fn muon_plan(&self) -> burn_stack::optim::MuonPlan {
        burn_stack::optim::MuonPlan::new(self.stack_block().muon_projections())
    }
    fn init(&self, device: &Device) -> Self::Model {
        // Inherent `init` wins over this trait method in call syntax, so this
        // delegates rather than recursing.
        self.init(device)
    }
}

/// The example model config: a **tiny** ViT/MAE-style patch AE with a
/// **16-wide latent** bottleneck, its Mamba-3 block the one `mnist-class` uses.
///
/// Each half is **1 real** layer applied as **2 virtual layers** (`Stretched`).
/// The layer holds one bidirectional block, so each virtual layer runs a
/// straight pass and a reversed pass. The in-projection's per-head tail and the
/// small per-head and norm tensors are untied per application, in each of the
/// two Mamba-3 blocks. `d_model = 6`,
/// `expand = 2` (`d_inner = 12`, `per_head_dim = 6` ⇒ `nheads = 2`, one group
/// each), `state_rank = 8` with half of it turned by a non-abelian
/// `Quaternion4D` rotation, `patch = 4` (length-49 sequence), FiLM decoder
/// conditioning.
///
/// `n_latent` is the caller-chosen bottleneck width (`-- --latents N`, default 16).
/// Knobs to trade size for quality: `n_virtual_layers`, `d_model`/`expand`,
/// `state_rank`, or `n_enc/dec_layers`.
pub fn model_config(n_latent: usize) -> AeConfig {
    let d_model = 6;
    let mamba_block = Mamba3Config::new(d_model)
        .with_state_rank(8)
        .with_expand(2)
        // d_inner = expand·d_model = 2·6 = 12
        // per_head_dim = 6
        // nheads = d_inner/per_head_dim = 12/6 = 2
        .with_per_head_dim(6)
        // with ngroups = nheads every head has its own B/C
        .with_ngroups(2)
        .with_mimo_rank(1)
        // One quaternion block per head turns, and the other half stays unrotated.
        .with_rotation(RotationConfig::blocks([0, 1, 0, -1]))
        .with_has_proj_bias(false)
        .with_has_outproj_norm(true)
        // Held once per virtual layer instead of shared by all of them.
        .with_untied(vec![
            Mamba3Untied::InProjTail,
            Mamba3Untied::DtBias,
            Mamba3Untied::D,
            Mamba3Untied::BNorm,
            Mamba3Untied::CNorm,
            Mamba3Untied::OutNorm,
        ]);

    AeConfig::new(d_model, n_latent, 1, 1, mamba_block)
        .with_patch(4)
        .with_n_virtual_layers(2)
}
