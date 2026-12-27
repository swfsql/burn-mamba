//! # Sequential-MNIST classifier example
//!
//! Classifies MNIST digits with a Mamba-3 model that reads each image as a
//! length-784 sequence of single-pixel tokens (a classification head on the
//! last timestep). It trains with a cosine-annealing LR. Inference samples a
//! few test digits and shows each digit next to its 10-bin class-probability
//! chart.
//!
//! The default optimizer is AdamW + [Muon](burn_stack::optim) on the hidden
//! weight matrices of the block (with `in_proj` split per sub-projection). The
//! shared flags select another optimizer:
//!
//! - `--adamw` trains every parameter with AdamW instead.
//! - `--sgd` trains every weight with plain SGD instead. It is the one
//!   optimizer whose training step can be a captured step (`--eager` runs
//!   it eagerly).
//!
//! The choice goes into the `training_config.json` of the artifacts, so a
//! resumed run keeps it. The example takes no flags of its own after `--`
//! ([`cli`]).
//!
//! ```bash
//! # default (AdamW + Muon on the hidden matrices)
//! cargo run --release --example mnist-class --features backend-flex -- --training
//! # AdamW everywhere
//! cargo run --release --example mnist-class --features backend-flex -- --training --adamw
//! # SGD, the training step replayed as a captured step
//! cargo run --release --example mnist-class --features backend-cuda -- --training --sgd
//! ```

#![allow(clippy::let_and_return)]
#![allow(clippy::module_inception)]

pub use common::{
    cli::AppArgs,
    mnist::dataset,
    training::{CosineAnnealingLr, Lr, OptimizerConfig, OptimizerKind, TrainingConfig},
};
use burn_stack::optim::FallbackConfig;

/// The example's own flags (none).
pub mod cli;
/// Inference: classify a few test digits and show their class distributions.
pub mod inference;
/// The example's `model_config()`.
pub mod model;
/// Training entry point for the classifier.
pub mod training;

/// Shared example infrastructure (included by path).
#[path = "../common/mod.rs"]
pub mod common;

/// Set up the device, the configs and the train/infer flow for the classifier.
pub fn launch(app_args: &AppArgs) {
    cli::Cli::parse(app_args);
    app_args.create_artifact_dir();

    // `Device::default()` resolves to the enabled `backend-*` feature (and it
    // honours the `BURN_DEVICE` env override). `configure_dtype` installs
    // fp16/i32 when `dev-f16` is on.
    let mut device = burn::prelude::Device::default();
    common::device::configure_dtype(&mut device);
    let autodiff_device = device.clone().autodiff();
    let dtype = burn::tensor::Tensor::<1>::zeros([1], &device).dtype();

    // setup training and model configs
    let batch_size = 16;
    // Two epochs (7,500 steps) reach ~91–92% validation accuracy with the
    // 966-parameter config and full cosine decay.
    let num_epochs = 2;
    let training_items = 60_000;
    let training_steps_per_epoch = training_items / batch_size;
    let mut training_config = app_args.load_training_config().unwrap_or_else(|| {
        println!("Initializing new training config");
        // Muon trains the hidden weight matrices of the block, and AdamW trains
        // the rest. `--adamw` selects plain AdamW. `MatchRmsAdamW` sizes Muon
        // updates to the RMS of AdamW, so both share the peak rate. The raw
        // gradient step of SGD needs a larger peak, at the same peak-to-floor
        // ratio.
        let optimizer_kind = app_args.optimizer_or(OptimizerKind::MuonAdamW);
        let mut optimizer = OptimizerConfig::of(optimizer_kind, dtype);
        // `beta_2 = 0.98` adapts second moments faster over a short 2-epoch run
        // than the default 0.999.
        if let FallbackConfig::AdamW(adamw) = &optimizer.fallback {
            optimizer.fallback = FallbackConfig::AdamW(adamw.clone().with_beta_2(0.98));
        }
        // `2e-2 → 5e-4` pairs with `beta_2 = 0.98` and the tied-tail width-8
        // model to converge within 2 epochs.
        let (max_lr, min_lr) = match optimizer_kind {
            OptimizerKind::AdamW | OptimizerKind::MuonAdamW => (2e-2, 5e-4),
            OptimizerKind::Sgd | OptimizerKind::MuonSgd => (5e-2, 1.25e-3),
        };
        TrainingConfig::new(optimizer)
            .with_num_epochs(num_epochs)
            .with_batch_size(batch_size)
            .with_num_workers(2)
            .with_lr(Lr::CosineAnnealing(
                CosineAnnealingLr::new(num_epochs * training_steps_per_epoch)
                    .with_max_lr(max_lr)
                    .with_min_lr(min_lr)
                    // 5% of an epoch
                    .with_warmup_training_steps(training_steps_per_epoch * 5 / 100),
            ))
    });
    app_args.override_training_config(&mut training_config, dtype);
    let model_config = app_args.load_model_config().unwrap_or_else(|| {
        println!("Initializing new model config");
        model::model_config()
    });
    // save configs
    app_args.save_training_config(&training_config);
    app_args.save_model_config(&model_config);

    if app_args.training {
        training::train(
            training_config,
            model_config.clone(),
            autodiff_device,
            app_args,
        );
    }

    if app_args.inference {
        inference::infer(model_config, device, app_args);
    }

    if !app_args.inference && !app_args.training {
        common::cli::print_nothing_to_run();
    }
}

fn main() {
    let app_args = AppArgs::parse(common::ARTIFACT_PREFIX).unwrap();
    launch(&app_args);
}
