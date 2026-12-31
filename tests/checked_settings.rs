// Copyright (c) anneal developers
//! A cluster search returns an error value for a configuration, a start or a
//! potential that it cannot use, and the `try_` form of each potential, chart
//! helper and preset returns one where the plain form panics or aborts.

use anneal_core::InputError;
use anneal_core::accept::TsallisAccept;
use anneal_core::cool::{LogCool, ReciprocalCool, TsallisCool};
use anneal_core::hmc::{hop::HopConfig, metric::MetricKind};
use anneal_core::methods::cluster_hopping::{
    Config, ContinuousSymmetry, Ledger, MoveLibrary, PairRange, SearchError,
};
use anneal_core::methods::cluster_search::{
    search, search_from, search_from_with_checkpoint, search_from_with_history,
};
use anneal_core::methods::lattice_search::LatticeSearchConfig;
use anneal_core::methods::two_phase::{Cutoff, TwoPhase};
use anneal_core::movekernel::{Cauchy, Gaussian, TsallisVisit};
use anneal_core::potentials::*;
use eindir_core::Objective;
use ndarray::Array1;

const N: usize = 7;
const NAN: f64 = f64::NAN;
const INF: f64 = f64::INFINITY;
/// Points that need 4 TiB or more. macOS grants that much address space and
/// kills the process that fills it.
const MANY: usize = 1 << 40;
/// Twice this number is zero in a machine word.
const HALF: usize = 1 << 63;

type Build = Box<dyn Fn(usize) -> Result<(), InputError>>;
type Change = (&'static str, fn(&mut Config));

macro_rules! changes {
    ($($field:ident: $($value:expr),+;)+) => {
        &[$($((
            concat!(stringify!($field), " = ", stringify!($value)),
            |cfg: &mut Config| cfg.$field = $value,
        )),+),+]
    };
}

fn hop() -> HopConfig {
    HopConfig::new(N, MetricKind::Identity)
}

fn lattice() -> LatticeSearchConfig {
    LatticeSearchConfig::lennard_jones(N)
}

fn surface(cutoff: f64, beta: f64, mu: f64) -> TwoPhase {
    TwoPhase {
        cutoff: Cutoff::Relative(cutoff),
        beta,
        mu,
        anisotropic: false,
    }
}

/// Values that a search cannot use. Before the check most of them ended in a
/// panic, and the others ran without a result.
const UNUSABLE: &[Change] = changes! {
    length_scale: NAN, 0.0, -1.0, INF;
    merge_radius: NAN, 0.0, -1.0, INF;
    bias_height: NAN, -1.0, INF;
    bias_gamma: NAN, 1.0, 0.5;
    theta: NAN, 0.0, 2.0;
    bayes_threshold: NAN, 2.0;
    bayes_exploration: NAN, 2.0;
    calibrate_quantile: NAN, 2.0;
    contextual_floor: NAN, 2.0;
    diversity_floor: NAN, 0.0, 2.0;
    height_revisits: NAN, 0.0, -1.0;
    record_gradient: NAN, 0.0, -1.0;
    temperature: NAN;
    energy_scale: NAN;
    neighbour_cutoff: NAN;
    container: NAN;
    min_separation: NAN;
    screen_margin: NAN;
    keying_sigma: NAN;
    jump_step: NAN;
    target_energy: Some(NAN);
    call_floor: Some(NAN), Some(-1.0);
    call_floor_elements: Some(vec![18]);
    pair_range: Some(PairRange { reach: NAN, bond: 1.0 });
    species: Some(vec![18]), Some(vec![18; 9]);
    species_sigma: Some(vec![1.0]), Some(vec![NAN; N]);
    frozen: Some(vec![true]), Some(vec![false; 9]);
    active_region: Some((vec![99], 1));
    two_phase: Some(surface(0.7, NAN, 0.0));
    surfaces: vec![surface(NAN, 1.0, 0.0)];
    reoccupy: Some(LatticeSearchConfig::lennard_jones(9)),
        Some(LatticeSearchConfig { neighbour_cutoff: NAN, ..lattice() }),
        Some(LatticeSearchConfig { min_separation: NAN, ..lattice() }),
        Some(LatticeSearchConfig::morse(N, NAN));
    hmc: Some(HopConfig::new(9, MetricKind::Identity)),
        Some(HopConfig { target_reach: Some(-1.0), ..hop() }),
        Some(HopConfig { trajectory_temperature: Some(NAN), ..hop() }),
        Some(HopConfig { max_depth: 21, ..hop() }),
        Some(HopConfig { target_accept: NAN, ..hop() }),
        Some(HopConfig { target_accept: 0.0, ..hop() }),
        Some(HopConfig { target_accept: 1.0, ..hop() });
    continuous_symmetry: ContinuousSymmetry::Measure { interval: 0 };
};

/// Values outside the documented range that a search still runs with. Some
/// switch a part off, and callers use them for that.
const LEFT_TO_THE_CALLER: &[Change] = changes! {
    screen_margin: INF, -1.0;
    bias_gamma: INF;
    quench_confidence: INF, 0.0;
    temperature: 0.0, INF;
    record_gradient: INF;
    height_revisits: INF;
    calibrate_quantile: 0.0;
    energy_scale: 0.0;
    container: 0.0, INF;
    max_hops: Some(0);
    basin_stride: 0;
    flat_sweep: 0;
    relax_steps: 0;
    replicas: 0;
    swap_period: 0;
    ladder_top: 0.5;
    jump_step: INF, -1.0;
    hmc: Some(HopConfig { max_depth: 0, ..hop() }),
        Some(HopConfig { drift_period: 0, ..hop() });
};

fn changed(change: fn(&mut Config)) -> Config {
    let mut cfg = Config::recommended(N);
    change(&mut cfg);
    cfg
}

fn atoms(n: usize) -> Array1<f64> {
    Array1::from_shape_fn(3 * n, |i| ((i * 7919) % 13) as f64 * 0.31)
}

fn presets() -> Vec<(&'static str, Config)> {
    let groups = || vec![vec![0, 1, 2], vec![3, 4, 5]];
    let labels = || vec![8, 1, 1, 8, 1, 1];
    let mut presets = vec![
        ("for_tip4p", Config::for_tip4p(N)),
        ("communicating_tip4p", Config::communicating_tip4p(N)),
        ("recommended_tip4p", Config::recommended_tip4p(N)),
        (
            "for_molecular",
            Config::for_molecular(labels(), groups(), 0.01),
        ),
        (
            "recommended_molecular",
            Config::recommended_molecular(labels(), groups(), 0.01),
        ),
        (
            "with_species",
            Config::recommended(3).with_species(vec![18, 36, 18], Some(vec![1.0, 1.2, 1.0])),
        ),
        (
            "with_rigid_bodies",
            Config::recommended(N).with_rigid_bodies(gmin_water_geometry()),
        ),
        (
            "recommended_for_pair",
            Config::recommended_for_pair(N, PairKind::Morse { rho: 6.0 }),
        ),
    ];
    // The shelves and the surfaces of some presets depend on the size.
    for n in [2, N, 13, 38, 98, 150] {
        presets.extend([
            ("recommended", Config::recommended(n)),
            ("recommended_adaptive", Config::recommended_adaptive(n)),
            ("communicating", Config::communicating(n)),
            ("derived", Config::derived(n)),
            ("for_cluster", Config::for_cluster(n)),
            ("for_cluster_dual_core", Config::for_cluster_dual_core(n)),
            (
                "with_dual_orbit_core",
                Config::for_cluster(n).with_dual_orbit_core(),
            ),
            (
                "with_detected_symmetry",
                Config::for_cluster(n).with_detected_symmetry(),
            ),
            ("with_scales", Config::with_scales(n, 2.5, 0.01)),
        ]);
    }
    presets
}

#[test]
fn a_search_returns_an_error_value_for_a_setting_that_it_cannot_use() {
    let potential = PairPotential::lennard_jones(N);
    for (name, change) in UNUSABLE {
        let cfg = changed(*change);
        let mut ledger = Ledger::new(400);
        let refused = search(&potential, &cfg, &mut ledger, 1).map(|_| ());
        assert!(
            matches!(refused, Err(SearchError::InvalidConfig(_))),
            "{name}: {refused:?}"
        );
        let from = search_from(&potential, &cfg, &mut ledger, atoms(N).view(), 1).map(|_| ());
        assert_eq!(from, refused, "{name}");
        assert_eq!(ledger.spent(), 0, "{name} spent calls before the refusal");
        assert!(cfg.check_settings().is_err(), "{name}");
    }
}

#[test]
fn a_refusal_names_the_setting() {
    for (name, change) in UNUSABLE.iter().chain(LEFT_TO_THE_CALLER) {
        let refusal = changed(*change).check_settings().unwrap_err();
        let field = name.split(' ').next().unwrap();
        let part = if field == "surfaces" {
            "two_phase"
        } else {
            field
        };
        let morse = refusal.0.starts_with("morse rho");
        assert!(morse || refusal.0.starts_with(part), "{name}: {refusal}");
    }
}

#[test]
fn a_value_that_switches_a_part_off_still_runs() {
    for (name, change) in LEFT_TO_THE_CALLER {
        let cfg = changed(*change);
        assert!(cfg.validate().is_ok(), "{name}: {:?}", cfg.validate());
        assert!(cfg.check_settings().is_err(), "{name}");
    }
}

#[test]
fn a_jump_length_counts_only_when_the_jump_is_on() {
    let mut cfg = Config::recommended(N);
    cfg.jump_step = -1.0;
    assert!(cfg.validate().is_ok());
    cfg.jump_on_stall = true;
    assert!(cfg.validate().is_err());
}

#[test]
fn every_preset_lies_in_the_documented_ranges() {
    for (name, cfg) in presets() {
        assert_eq!(cfg.check_settings(), Ok(()), "{name}({})", cfg.n_points);
        assert_eq!(cfg.validate(), Ok(()), "{name}({})", cfg.n_points);
    }
}

#[test]
fn a_refused_update_leaves_the_configuration_as_it_was() {
    let mut cfg = Config::recommended(N);
    let before = format!("{cfg:?}");
    let refused = cfg.try_update(|cfg| {
        cfg.temperature = 0.3;
        cfg.length_scale = NAN;
    });
    assert_eq!(
        refused.unwrap_err().0,
        "length_scale must be finite and positive"
    );
    assert_eq!(format!("{cfg:?}"), before);
    cfg.try_update(|cfg| cfg.temperature = 0.3).unwrap();
    assert_eq!(cfg.temperature, 0.3);
}

#[test]
fn a_start_or_a_potential_of_another_size_is_an_error_value() {
    let cfg = Config::recommended(N);
    let potential = PairPotential::lennard_jones(N);
    let mut ledger = Ledger::new(400);
    for len in [0, 5, 3 * N - 1, 27, 6 * N] {
        let start = Array1::zeros(len);
        let message = format!("start length {len} must be 3*n = {}", 3 * N);
        let refused = |result: Result<(), SearchError>| {
            assert_eq!(result.unwrap_err().to_string(), message);
        };
        refused(search_from(&potential, &cfg, &mut ledger, start.view(), 1).map(|_| ()));
        refused(
            search_from_with_checkpoint(
                &potential,
                &cfg,
                &mut ledger,
                start.view(),
                1,
                5,
                &mut |_| unreachable!("no hop may run"),
            )
            .map(|_| ()),
        );
        refused(
            search_from_with_history(&potential, &cfg, &mut ledger, start.view(), 1, None)
                .map(|_| ()),
        );
    }
    let other = PairPotential::lennard_jones(9);
    for result in [
        search(&other, &cfg, &mut ledger, 1).map(|_| ()),
        search_from(&other, &cfg, &mut ledger, atoms(9).view(), 1).map(|_| ()),
    ] {
        assert!(matches!(
            result,
            Err(SearchError::InvalidInput(InputError::Argument(_)))
        ));
    }
    assert_eq!(ledger.spent(), 0);
}

#[test]
fn a_rigid_search_asks_for_six_numbers_a_body() {
    let cfg = Config::recommended(4).with_rigid_bodies(gmin_water_geometry());
    let mut ledger = Ledger::new(100);
    let refused = search_from(&GminTip4p::new(4), &cfg, &mut ledger, atoms(4).view(), 1);
    assert_eq!(
        refused.map(|_| ()).unwrap_err().to_string(),
        "start length 12 must be 6*n = 24"
    );
}

#[test]
fn a_cluster_of_fewer_than_two_points_is_an_error_value() {
    let potential = PairPotential::lennard_jones(2);
    for n in [0, 1] {
        let refused = search(&potential, &Config::recommended(n), &mut Ledger::new(9), 1);
        assert!(refused.is_err(), "{n}");
    }
}

#[test]
fn checked_presets_refuse_scales_and_lists_that_the_plain_ones_panic_on() {
    type Preset = fn(usize, f64, f64) -> Config;
    let presets: [Preset; 4] = [
        Config::with_scales,
        Config::for_cluster_with_scales,
        Config::recommended_with_scales,
        Config::recommended_adaptive_with_scales,
    ];
    for preset in presets {
        let checked = Config::try_for_scales(N, 2.5, 0.01, preset).unwrap();
        assert_eq!(
            format!("{checked:?}"),
            format!("{:?}", preset(N, 2.5, 0.01))
        );
        for scale in [NAN, 0.0, -1.0, INF] {
            for (length, energy, name) in [(scale, 1.0, "length"), (1.0, scale, "energy")] {
                let refused = Config::try_for_scales(N, length, energy, preset).unwrap_err();
                assert_eq!(
                    refused.to_string(),
                    format!("{name}_scale must be finite and positive")
                );
            }
        }
        // Settings made from these scales overflow or vanish.
        assert!(Config::try_for_scales(N, 1e308, 1.0, preset).is_err());
        assert!(Config::try_for_scales(N, 1.0, 5e-324, preset).is_err());
        assert!(Config::try_for_scales(1, 1.0, 1.0, preset).is_err());
    }
    for rho in [NAN, 0.0, -6.0, INF] {
        assert!(Config::try_recommended_for_pair(N, PairKind::Morse { rho }).is_err());
    }
    assert!(Config::try_recommended_for_pair(N, PairKind::Morse { rho: 6.0 }).is_ok());
    let labelled = |labels, sigma| Config::recommended(3).try_with_species(labels, sigma);
    assert!(labelled(vec![18, 36, 18], Some(vec![1.0, 1.2, 1.0])).is_ok());
    for (labels, sigma) in [
        (vec![18], None),
        (vec![18; 3], Some(vec![1.0])),
        (vec![18; 3], Some(vec![1.0, NAN, 1.0])),
        (vec![18; 3], Some(vec![1.0, 0.0, 1.0])),
    ] {
        assert!(labelled(labels, sigma).is_err());
    }
    let bodies = |n| Config::recommended(n).try_with_rigid_bodies(gmin_water_geometry());
    assert!(matches!(
        bodies(3).unwrap().move_library,
        MoveLibrary::RigidBody { .. }
    ));
    assert!(bodies(1).is_err());
}

#[test]
fn a_binary_cluster_whose_box_overflows_is_refused() {
    let binary = |atoms, first| BinaryLennardJones::try_new(atoms, first, 1., 1., 1., 1., 1., 1.);
    assert_eq!(binary(3, 4).unwrap().n_points(), 7);
    // The sum of these two counts is 2 in a machine word, so the plain
    // constructor built a cluster of two atoms.
    let refused = binary(HALF, HALF + 2).err().unwrap();
    assert!(matches!(refused, InputError::Argument(_)), "{refused}");
    assert_eq!(
        refused.to_string(),
        format!("{HALF} + {} points do not fit in a machine word", HALF + 2)
    );
    // Three coordinates an atom overflow as well when the sum does not.
    assert!(matches!(binary(HALF, 0), Err(InputError::Argument(_))));
    assert!(matches!(binary(MANY, 0), Err(InputError::Memory(_))));
    let panicked = std::panic::catch_unwind(|| {
        BinaryLennardJones::new(HALF, HALF + 2, 1., 1., 1., 1., 1., 1.)
    });
    assert!(panicked.is_err());
}

#[test]
fn a_potential_of_too_few_or_too_many_points_is_an_error_value() {
    let family = || SuttonChenFamily::parse("12-6").unwrap();
    let sizes: [(&str, Build); 11] = [
        (
            "lennard_jones",
            Box::new(|n| PairPotential::try_lennard_jones(n).map(drop)),
        ),
        (
            "morse",
            Box::new(|n| PairPotential::try_morse(n, 6.0).map(drop)),
        ),
        (
            "binary",
            Box::new(|n| BinaryLennardJones::try_new(n, 0, 1., 1., 1., 1., 1., 1.).map(drop)),
        ),
        (
            "sutton_chen",
            Box::new(move |n| SuttonChen::try_new(n, family()).map(drop)),
        ),
        ("zinc", Box::new(|n| Gupta::try_zinc(n).map(drop))),
        (
            "copper_gold",
            Box::new(|n| Gupta::try_copper_gold(n, 0).map(drop)),
        ),
        (
            "platinum_copper",
            Box::new(|n| Gupta::try_platinum_copper(0, n).map(drop)),
        ),
        ("platinum", Box::new(|n| Gupta::try_platinum(n).map(drop))),
        ("tip4p", Box::new(|n| Tip4pCluster::try_new(n).map(drop))),
        ("gmin_tip4p", Box::new(|n| GminTip4p::try_new(n).map(drop))),
        (
            "search",
            Box::new(|n| Config::try_for_points(n, Config::recommended).map(drop)),
        ),
    ];
    for (name, build) in &sizes {
        assert_eq!(build(4), Ok(()), "{name}");
        assert!(matches!(build(0), Err(InputError::Argument(_))), "{name}");
        let many = build(MANY);
        assert!(
            matches!(many, Err(InputError::Memory(_))),
            "{name}: {many:?}"
        );
        let half = build(HALF);
        assert!(
            matches!(half, Err(InputError::Argument(_))),
            "{name}: {half:?}"
        );
    }
    for species in [
        Gupta::try_copper_gold_species(MANY, 0),
        Gupta::try_platinum_copper_species(0, MANY),
    ] {
        assert!(matches!(species, Err(InputError::Memory(_))));
    }
    assert!(Gupta::try_copper_gold_species(HALF, HALF).is_err());
    assert_eq!(
        Gupta::try_copper_gold_species(1, 1),
        Ok(vec![COPPER_Z, GOLD_Z])
    );
    for labels in [&[][..], &[COPPER_Z], &[1, 2]] {
        assert!(Gupta::try_elements(labels).is_err());
    }
}

#[test]
fn a_potential_refuses_a_parameter_that_is_no_usable_number() {
    for bad in [NAN, 0.0, -1.0, INF] {
        assert!(PairPotential::try_morse(N, bad).is_err());
        assert!(PairPotential::try_new(N, PairKind::LennardJones, bad).is_err());
        assert!(PairPotential::try_new(N, PairKind::Morse { rho: bad }, 3.0).is_err());
        assert!(BinaryLennardJones::try_new(3, 4, bad, 1., 1., 1., 1., 1.).is_err());
        assert!(BinaryLennardJones::try_new(3, 4, 1., 1., 1., 1., 1., bad).is_err());
    }
}

#[test]
fn a_checked_energy_refuses_a_state_of_another_length() {
    macro_rules! holds {
        ($potential:expr) => {{
            let potential = $potential;
            let dim = Objective::dim(&potential);
            let state = Array1::from_shape_fn(dim, |i| ((i * 7919) % 13) as f64 * 0.7);
            let checked = potential.try_value_and_gradient(state.view()).unwrap();
            let plain = potential.value_and_gradient(state.view());
            assert_eq!(checked.0.to_bits(), plain.0.to_bits());
            assert_eq!(checked.1, plain.1);
            for len in [0, dim - 1, dim + 1] {
                let refused = potential.try_value_and_gradient(Array1::zeros(len).view());
                assert!(matches!(refused, Err(InputError::Argument(_))));
            }
        }};
    }
    holds!(PairPotential::lennard_jones(4));
    holds!(PairPotential::morse(4, 6.0));
    holds!(BinaryLennardJones::new(2, 2, 1., 1., 1., 1., 1., 1.));
    holds!(SuttonChen::new(4, SuttonChenFamily::parse("12-6").unwrap()));
    holds!(Tip4pCluster::new(4));
    holds!(GminTip4p::new(4));
}

#[test]
fn chart_helpers_refuse_a_length_that_is_not_whole_molecules() {
    let water = Tip4pCluster::new(2);
    let state = Array1::from_shape_fn(12, |i| 0.1 * i as f64);
    assert_eq!(
        water.try_molecule_sites(state.view(), 1).unwrap(),
        water.molecule_sites(state.view(), 1)
    );
    assert!(water.try_molecule_sites(state.view(), 2).is_err());
    assert!(
        water
            .try_molecule_sites(Array1::zeros(7).view(), 1)
            .is_err()
    );
    assert!(water.try_fold_rotations(&mut [9.0; 7]).is_err());
    assert!(water.try_fold_rotations(&mut [9.0; 12]).is_ok());
    assert!(try_rigid_from_ohh(&[0.1; 8]).is_err());
    assert!(try_energy_ohh(&[0.1; 8]).is_err());
    assert!(try_block_from_interleaved_gmin(&[0.1; 5]).is_err());
    assert!(try_interleaved_gmin_from_block(&[0.1; 5]).is_err());
    let interleaved = try_interleaved_gmin_from_block(&state.to_vec()).unwrap();
    assert_eq!(
        try_block_from_interleaved_gmin(&interleaved).unwrap(),
        state.to_vec()
    );
}

#[test]
fn checked_schedules_and_moves_refuse_infinity_and_nan() {
    for bad in [NAN, 0.0, -1.0, INF] {
        assert!(LogCool::try_new(bad, 2.0).is_err());
        assert!(ReciprocalCool::try_new(bad).is_err());
        assert!(TsallisCool::try_new(bad, 2.62).is_err());
        assert!(Gaussian::try_new(bad).is_err());
        assert!(Cauchy::try_new(bad).is_err());
    }
    for bad in [NAN, 1.0, 3.0, INF] {
        assert!(TsallisCool::try_new(1.0, bad).is_err());
        assert!(TsallisVisit::try_new(bad).is_err());
    }
    for bad in [NAN, 1.0, INF] {
        assert!(LogCool::try_new(1.0, bad).is_err());
    }
    for bad in [NAN, INF] {
        assert!(TsallisAccept::try_new(bad).is_err());
    }
    assert!(LogCool::try_new(5.0f32, 2.0).is_ok());
    assert!(TsallisCool::try_new(5.0f32, 2.62).is_ok());
    assert!(TsallisVisit::try_new(2.62).is_ok());
    assert!(TsallisAccept::try_new(-5.0).is_ok());
}
