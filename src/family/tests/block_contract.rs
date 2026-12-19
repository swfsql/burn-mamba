//! The block contracts of burn-stack on each block setting of this crate.
//!
//! burn-stack proves "block contracts ⇒ the containers work". This module
//! proves "the Mamba blocks ⇒ block contracts". The module header of
//! `burn_stack::block_contract` states each contract.
//!
//! The contracts are in two groups:
//!
//! - A contract on [`Block`] runs on each block setting and on each
//!   bidirectional setting.
//! - A contract on [`CausalBlock`] runs on each block setting. A
//!   bidirectional block is not a causal block.
//!
//! Each test runs one contract on each setting of its group. It collects each
//! failure with the name of its setting, and at the end it fails with all of
//! them. So one failure hides no other. The name of a test is the name of its
//! contract, and the panic of a contract also names the contract.
//!
//! ## The block settings
//!
//! Each block setting is a causal block:
//!
//! - Mamba-1.
//! - Mamba-2 on each SSD path, and on the default scan options.
//! - Mamba-3 on each SSD path, and on the default scan options.
//! - Mamba-3 on the base setting, and on settings that change the rotation,
//!   the tap pattern, `mimo_rank` or `micro_steps` of the base. The base has
//!   the `SerialRecalculated` path, the `Complex2D` rotation, the default tap
//!   pattern, `mimo_rank` 1 and `micro_steps` 1.
//! - A double-SSD twin of each Mamba-3 setting above. A twin has the config
//!   and the scan options of its setting, with [`Pathway::DoubleSsd`]. The
//!   untied settings and the [`MambaBlock`] settings below run the default
//!   pathway, single-SSD.
//! - [`MambaBlock`] over each enabled family, with the `SerialRecalculated`
//!   path for Mamba-2 and Mamba-3.
//! - One untied setting of each family, and of [`MambaBlock`] over
//!   Mamba-3:
//!   - Mamba-1 unties each tensor of [`Mamba1Untied`].
//!   - Mamba-2 unties each tensor of [`Mamba2Untied`].
//!   - Mamba-3 unties each tensor of [`Mamba3Untied`]. It has `mimo_rank` 2,
//!     the output norm, [`Gain::KalmanProjectedNoise`] and
//!     [`Tropical::MaxPlus`], so that each of these tensors exists. Its untied
//!     `in_proj` tail then also holds three more channel groups. One is the
//!     noise of the Kalman gain, and two are of the tropical register.
//!   - [`MambaBlock`] unties `DtBias` and `D` of Mamba-3.
//!
//! A window of a contract has 7 tokens. So each Mamba-2 and Mamba-3 setting
//! off the default scan options has a chunk length of [`CHUNK_TOKENS`] tokens,
//! and a window holds a chunk boundary. A scan error between two chunks then
//! shows. The default scan options are
//! `SerialRecalculated` with the optimal chunk length. Their settings keep that
//! length, so they cover the choice of the length.
//!
//! At `micro_steps` 1, the tap patterns `Vertical` and
//! `VerticalPlusHorizontalCarryOver` are the default pattern (see
//! [`TapPattern`]). So their settings also set `micro_steps` to 2.
//!
//! ## The bidirectional settings
//!
//! Each bidirectional setting is a [`BidiBlockConfig`] over a [`MambaBlock`]
//! setting above, with the scan options of that setting:
//!
//! - the setting of each enabled family, with the `CatLinear` merge,
//! - the untied Mamba-3 setting, with `shared_block` and the `Mean` merge.
//!
//! ## The limits
//!
//! - `cache_traversal_moves_every_field` and
//!   `cache_traversal_moves_every_field_in_the_step` read outputs, not fields.
//!   A field that one more forward or step does not change stays unseen.
//!   `capture.rs` compares each field of the Mamba-3 cache directly.

#[cfg(feature = "mamba1")]
use super::m1;
#[cfg(feature = "mamba2")]
use super::m2;
#[cfg(feature = "mamba3")]
use super::m3;
use crate::prelude::*;
use burn_stack::block_contract;
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// The chunk length of each Mamba-2 and Mamba-3 setting off the default scan
/// options, in tokens.
/// It is shorter than a window of a contract.
#[cfg(any(feature = "mamba2", feature = "mamba3"))]
const CHUNK_TOKENS: usize = 4;

/// The fp32 tolerance of Mamba-1. A contract passes it through `dtype_tol`.
#[cfg(feature = "mamba1")]
const MAMBA1_TOL: f32 = 1e-4;
/// The fp32 tolerance of Mamba-2. A contract passes it through `dtype_tol`.
#[cfg(feature = "mamba2")]
const MAMBA2_TOL: f32 = 1e-4;
/// The fp32 tolerance of Mamba-3. A contract passes it through `dtype_tol`.
#[cfg(feature = "mamba3")]
const MAMBA3_TOL: f32 = 1e-4;

/// The options of the block of the config `C`.
type Options<C> = <<C as BlockConfig>::Block as Block>::Options;

/// One block setting: its name, its config, its options, and the fp32
/// tolerance of its family.
struct Setting<C: BlockConfig> {
    name: String,
    config: C,
    options: Options<C>,
    f32_tol: f32,
}

/// One block contract of burn-stack on [`Block`], for each block config.
trait ContractOnBlock {
    fn run<C>(config: &C, options: Options<C>, f32_tol: f32)
    where
        C: BlockConfig + Clone,
        Options<C>: Clone;
}

/// One block contract of burn-stack on [`CausalBlock`], for each config of a
/// causal block.
trait ContractOnCausalBlock {
    fn run<C>(config: &C, options: Options<C>, f32_tol: f32)
    where
        C: BlockConfig + Clone,
        C::Block: CausalBlock,
        Options<C>: Clone;
}

/// One test for each contract of a group. The test has the name of the
/// contract. It runs the contract on each setting that `$on_settings` gives.
/// `$bounds` holds the bound of the group on the block config `C`.
macro_rules! contract_tests {
    (@one $group:ident, $on_settings:ident, [$($bound:tt)*], $(#[$attr:meta])* $contract:ident) => {
        $(#[$attr])*
        #[test]
        fn $contract() {
            struct ThisContract;
            impl $group for ThisContract {
                fn run<C>(config: &C, options: Options<C>, f32_tol: f32)
                where
                    C: BlockConfig + Clone,
                    Options<C>: Clone,
                    $($bound)*
                {
                    block_contract::$contract(config, options, f32_tol);
                }
            }
            $on_settings::<ThisContract>();
        }
    };
    ($group:ident, $on_settings:ident, $bounds:tt: $($(#[$attr:meta])* $contract:ident,)*) => {$(
        contract_tests!(@one $group, $on_settings, $bounds, $(#[$attr])* $contract);
    )*};
}

contract_tests! { ContractOnBlock, on_each_setting, []:
    padded_rows_equal_each_row_alone,
    record_round_trip_keeps_the_block,
    json_round_trip_keeps_the_config,
    cache_traversal_moves_every_field,
    untied_stack_equals_the_stack_of_its_application_views,
    cut_keeps_the_outputs_and_the_caches,
    #[cfg(feature = "optim")]
    muon_projections_name_existing_rank_2_weights,
    #[cfg(feature = "optim")]
    muon_projections_select_only_weights_of_the_block,
}

contract_tests! { ContractOnCausalBlock, on_each_causal_setting, [C::Block: CausalBlock]:
    forward_equals_step_unrolled,
    forward_splits_into_windows_through_the_cache,
    packed_segments_equal_each_segment_alone,
    record_round_trip_keeps_the_block_in_the_step,
    json_round_trip_keeps_the_config_in_the_step,
    cache_traversal_moves_every_field_in_the_step,
    untied_stack_equals_the_stack_of_its_application_views_in_the_step,
    cut_keeps_the_outputs_and_the_caches_in_the_step,
}

/// Run the contract `K` on each block setting and on each bidirectional
/// setting. Panic at the end with each failure, if there are failures.
fn on_each_setting<K: ContractOnBlock>() {
    let mut failures = Vec::new();
    #[cfg(feature = "mamba1")]
    run_on(mamba1_settings(), K::run, &mut failures);
    #[cfg(feature = "mamba2")]
    run_on(mamba2_settings(), K::run, &mut failures);
    #[cfg(feature = "mamba3")]
    run_on(mamba3_settings(), K::run, &mut failures);
    run_on(mamba_block_settings(), K::run, &mut failures);
    run_on(bidi_settings(), K::run, &mut failures);
    assert_no_failure(failures);
}

/// Run the contract `K` on each block setting. Panic at the end with each
/// failure, if there are failures.
fn on_each_causal_setting<K: ContractOnCausalBlock>() {
    let mut failures = Vec::new();
    #[cfg(feature = "mamba1")]
    run_on(mamba1_settings(), K::run, &mut failures);
    #[cfg(feature = "mamba2")]
    run_on(mamba2_settings(), K::run, &mut failures);
    #[cfg(feature = "mamba3")]
    run_on(mamba3_settings(), K::run, &mut failures);
    run_on(mamba_block_settings(), K::run, &mut failures);
    assert_no_failure(failures);
}

/// Panic with each failure, if there are failures.
fn assert_no_failure(failures: Vec<String>) {
    assert!(failures.is_empty(), "The contract fails on these settings:\n{}", failures.join("\n"));
}

/// Run a contract (`run`) on each setting of `settings`. Add each failure to
/// `failures`, with the name of its setting.
fn run_on<C: BlockConfig>(settings: Vec<Setting<C>>, run: fn(&C, Options<C>, f32), failures: &mut Vec<String>) {
    for setting in settings {
        let Setting { name, config, options, f32_tol } = setting;
        let result = catch_unwind(AssertUnwindSafe(|| run(&config, options, f32_tol)));
        if let Err(payload) = result {
            failures.push(format!("- {name}: {}", panic_message(payload)));
        }
    }
}

/// The text of a panic.
fn panic_message(payload: Box<dyn Any + Send>) -> String {
    match (payload.downcast_ref::<String>(), payload.downcast_ref::<&str>()) {
        (Some(message), _) => message.clone(),
        (None, Some(message)) => message.to_string(),
        (None, None) => "a panic with no text".to_string(),
    }
}

#[cfg(feature = "mamba1")]
fn mamba1_settings() -> Vec<Setting<Mamba1Config>> {
    use Mamba1Untied::*;
    let untied = m1().with_state_rank(4).with_untied(vec![Conv1d, XProj, DtProj, ALog, D]);
    vec![
        Setting { name: "Mamba-1".to_string(), config: m1(), options: (), f32_tol: MAMBA1_TOL },
        Setting { name: "Mamba-1, untied".to_string(), config: untied, options: (), f32_tol: MAMBA1_TOL },
    ]
}

/// The scan options of a Mamba-2 block on the SSD path `ssd_path`, with a chunk
/// length of [`CHUNK_TOKENS`] tokens.
#[cfg(feature = "mamba2")]
fn m2_scan_options(ssd_path: SsdPath) -> Mamba2ScanOptions {
    Mamba2ScanOptions::new(ssd_path).with_chunk_len(Some(CHUNK_TOKENS))
}

#[cfg(feature = "mamba2")]
fn mamba2_settings() -> Vec<Setting<Mamba2Config>> {
    use Mamba2Untied::*;
    let all_scan_options = [
        Mamba2ScanOptions::default(),
        m2_scan_options(SsdPath::Minimal),
        m2_scan_options(SsdPath::Serial),
        m2_scan_options(SsdPath::SerialRecalculated),
    ];
    let mut settings: Vec<_> = all_scan_options
        .into_iter()
        .map(|scan_options| Setting {
            name: format!("Mamba-2, {scan_options:?}"),
            config: m2(),
            options: scan_options,
            f32_tol: MAMBA2_TOL,
        })
        .collect();
    let scan_options = m2_scan_options(SsdPath::Minimal);
    settings.push(Setting {
        name: format!("Mamba-2, untied, {scan_options:?}"),
        config: m2().with_untied(vec![InProjTail, Conv1d, DtBias, ALog, D, Norm]),
        options: scan_options,
        f32_tol: MAMBA2_TOL,
    });
    settings
}

/// The scan options of a Mamba-3 block on the SSD path `ssd_path`, with a chunk
/// length of [`CHUNK_TOKENS`] tokens. A chunk length of Mamba-3 counts write
/// positions, and a token has `micro_steps` write positions.
#[cfg(feature = "mamba3")]
fn m3_scan_options(ssd_path: SsdPath, config: &Mamba3Config) -> Mamba3ScanOptions {
    Mamba3ScanOptions::new(ssd_path).with_chunk_len(Some(CHUNK_TOKENS * config.micro_steps))
}

#[cfg(feature = "mamba3")]
fn mamba3_settings() -> Vec<Setting<Mamba3Config>> {
    use Mamba3Untied::*;
    use SsdPath::{Minimal, Serial, SerialRecalculated};
    let u2 = || m3().with_micro_steps(2);
    let short_chunks: Vec<(Mamba3Config, SsdPath)> = vec![
        (m3(), Minimal),
        (m3(), Serial),
        (m3(), SerialRecalculated),
        (m3().with_rotation(RotationConfig::real()), SerialRecalculated),
        (m3().with_rotation(RotationConfig::quaternion()), SerialRecalculated),
        (m3().with_rotation(RotationConfig::blocks([1, 0, 1, -1])), SerialRecalculated),
        (m3().with_tap_pattern(TapPattern::None), SerialRecalculated),
        (u2().with_tap_pattern(TapPattern::Vertical), SerialRecalculated),
        (u2().with_tap_pattern(TapPattern::VerticalPlusHorizontalCarryOver), SerialRecalculated),
        (m3().with_mimo_rank(2), SerialRecalculated),
        (u2(), SerialRecalculated),
    ];
    let mut settings = vec![(m3(), Mamba3ScanOptions::default())];
    settings.extend(short_chunks.into_iter().map(|(config, ssd_path)| {
        let scan_options = m3_scan_options(ssd_path, &config);
        (config, scan_options)
    }));
    let double_ssd_twins: Vec<_> = settings
        .iter()
        .map(|(config, scan_options)| (config.clone(), scan_options.clone().with_pathway(Pathway::DoubleSsd)))
        .collect();
    settings.extend(double_ssd_twins);
    let mut settings: Vec<_> = settings
        .into_iter()
        .map(|(config, scan_options)| Setting {
            name: format!(
                "Mamba-3, {scan_options:?}, {:?}, {:?}, mimo_rank {}, micro_steps {}",
                config.rotation, config.tap_pattern, config.mimo_rank, config.micro_steps,
            ),
            config,
            options: scan_options,
            f32_tol: MAMBA3_TOL,
        })
        .collect();
    let untied = m3()
        .with_mimo_rank(2)
        .with_has_outproj_norm(true)
        .with_gain(Gain::KalmanProjectedNoise)
        .with_tropical(Tropical::MaxPlus)
        .with_untied(vec![
            InProjTail, DtBias, D, BNorm, CNorm, BBias, CBias, MimoX, MimoZ, MimoO, OutNorm, KalmanKappa,
            KalmanRead, TropicalReadout,
        ]);
    let scan_options = m3_scan_options(Minimal, &untied);
    settings.push(Setting {
        name: format!(
            "Mamba-3, untied, {scan_options:?}, mimo_rank 2, output norm, {:?}, {:?}",
            untied.gain, untied.tropical,
        ),
        config: untied,
        options: scan_options,
        f32_tol: MAMBA3_TOL,
    });
    settings
}

/// A [`MambaBlock`] setting. Its name is `label` and its scan options.
fn mamba_block_setting(
    label: &str,
    config: MambaBlockConfig,
    options: MambaScanOptions,
    f32_tol: f32,
) -> Setting<MambaBlockConfig> {
    Setting { name: format!("{label}, {options:?}"), config, options, f32_tol }
}

/// [`MambaBlock`] over each enabled family, with the `SerialRecalculated`
/// path for Mamba-2 and Mamba-3.
fn mamba_block_families() -> Vec<Setting<MambaBlockConfig>> {
    vec![
        #[cfg(feature = "mamba3")]
        mamba_block_setting(
            "MambaBlock",
            MambaBlockConfig::Mamba3(m3()),
            MambaScanOptions::Mamba3(m3_scan_options(SsdPath::SerialRecalculated, &m3())),
            MAMBA3_TOL,
        ),
        #[cfg(feature = "mamba2")]
        mamba_block_setting(
            "MambaBlock",
            MambaBlockConfig::Mamba2(m2()),
            MambaScanOptions::Mamba2(m2_scan_options(SsdPath::SerialRecalculated)),
            MAMBA2_TOL,
        ),
        #[cfg(feature = "mamba1")]
        mamba_block_setting("MambaBlock", MambaBlockConfig::Mamba1(m1()), MambaScanOptions::Mamba1, MAMBA1_TOL),
    ]
}

/// [`MambaBlock`] over a Mamba-3 block that unties `DtBias` and `D`, on the
/// default scan options.
#[cfg(feature = "mamba3")]
fn untied_mamba3_block() -> Setting<MambaBlockConfig> {
    mamba_block_setting(
        "MambaBlock, untied",
        MambaBlockConfig::Mamba3(m3().with_untied(vec![Mamba3Untied::DtBias, Mamba3Untied::D])),
        MambaScanOptions::mamba3_default(),
        MAMBA3_TOL,
    )
}

/// [`MambaBlock`] over each enabled family, and over an untied Mamba-3 block.
/// Each family has its own arm in each method of the enum, so each family has
/// a setting. The untied setting runs the untied contracts through the enum.
/// These contracts return early when the enum gives no untied parameter. So
/// `the_enum_gives_the_untied_params_of_its_block` (`untied.rs`) checks that
/// the enum gives the untied parameters of its block.
fn mamba_block_settings() -> Vec<Setting<MambaBlockConfig>> {
    let settings = mamba_block_families();
    #[cfg(feature = "mamba3")]
    let settings: Vec<_> = settings.into_iter().chain([untied_mamba3_block()]).collect();
    settings
}

/// The bidirectional settings: [`BidiBlockConfig`] over the [`MambaBlock`]
/// settings. Each family has a setting with the `CatLinear` merge. The untied
/// Mamba-3 block has a setting with `shared_block` and the `Mean` merge.
fn bidi_settings() -> Vec<Setting<BidiBlockConfig<MambaBlockConfig>>> {
    let cat_linear = |block: MambaBlockConfig| BidiBlockConfig::new(block, OutputMergeConfig::CatLinear);
    let settings: Vec<_> = mamba_block_families()
        .into_iter()
        .map(|setting| setting.in_bidi_block("CatLinear", cat_linear))
        .collect();
    #[cfg(feature = "mamba3")]
    let settings: Vec<_> = {
        let shared_mean = |block: MambaBlockConfig| {
            BidiBlockConfig::new(block, OutputMergeConfig::Mean).with_shared_block(true)
        };
        let shared = untied_mamba3_block().in_bidi_block("shared_block, Mean", shared_mean);
        settings.into_iter().chain([shared]).collect()
    };
    settings
}

impl Setting<MambaBlockConfig> {
    /// This setting with its block in the bidirectional block that `bidi`
    /// gives. The name is `label` and the name of this setting.
    fn in_bidi_block(
        self,
        label: &str,
        bidi: impl FnOnce(MambaBlockConfig) -> BidiBlockConfig<MambaBlockConfig>,
    ) -> Setting<BidiBlockConfig<MambaBlockConfig>> {
        let Setting { name, config, options, f32_tol } = self;
        Setting { name: format!("BidiBlock, {label}, over {name}"), config: bidi(config), options, f32_tol }
    }
}
