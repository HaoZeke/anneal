// Copyright (c) anneal developers
//! `plateau_heat` is an acceptance temperature. Each test pins a walk
//! that moves when one heated site is reverted.
//!
//! The fingerprints belong to the quench of rgmin 1.6.2 and later; 2.1.0 gives
//! the same walks. A quench that takes other steps gives other walks, and a
//! walk can then miss the site its test names. Recording new values therefore
//! includes reverting each site once, to see that its test fails.

use anneal_core::methods::cluster_hopping::{
    Config, ContinuousSymmetry, Ledger, Outcome, random_cluster_in_radius, run_with_gradient,
};
use anneal_core::methods::warm_lbfgs::WarmLbfgs;
use anneal_core::potentials::PairPotential;
use rand::SeedableRng;
use rand::rngs::StdRng;

const ATOMS: usize = 26;

fn walk(cfg: &Config, budget: usize, seed: u64) -> Outcome {
    let potential = PairPotential::lennard_jones(ATOMS);
    let mut rng = StdRng::seed_from_u64(seed);
    let start = random_cluster_in_radius(ATOMS, cfg.start_radius(), cfg.min_separation, &mut rng);
    let mut ledger = Ledger::new(budget);
    let mut optimiser = WarmLbfgs::default();
    let mut relax = |led: &mut Ledger, x: ndarray::ArrayView1<f64>, iterations: usize| {
        optimiser.forget();
        let (value, relaxed, _) = optimiser.minimize(x, iterations, |point| {
            if !led.charge() {
                return None;
            }
            Some(potential.value_and_gradient(point))
        });
        (value, relaxed)
    };
    let mut grad = |led: &mut Ledger, point: ndarray::ArrayView1<f64>| {
        if !led.charge() {
            return None;
        }
        Some(potential.value_and_gradient(point).1)
    };
    let mut rng = StdRng::seed_from_u64(seed);
    run_with_gradient(
        cfg,
        start.view(),
        &mut ledger,
        &mut relax,
        Some(&mut grad),
        &mut rng,
    )
    .expect("finite start")
}

/// FNV-1a over the accepted edges. Stable for this toolchain, unlike
/// `std` hashing.
fn fingerprint(outcome: &Outcome) -> u64 {
    let mut state = 0xcbf29ce484222325u64;
    let mut mix = |bytes: &[u8]| {
        for byte in bytes {
            state ^= *byte as u64;
            state = state.wrapping_mul(0x100000001b3);
        }
    };
    for edge in &outcome.accepted_transitions {
        mix(&edge.hop.to_le_bytes());
        mix(edge.action.as_bytes());
        mix(&edge.from_energy.to_bits().to_le_bytes());
        mix(&edge.to_energy.to_bits().to_le_bytes());
    }
    mix(&outcome.best.to_bits().to_le_bytes());
    mix(&(outcome.hops as u64).to_le_bytes());
    mix(&(outcome.charged as u64).to_le_bytes());
    state
}

fn pair(cfg: &Config, budget: usize, seed: u64) -> (Outcome, Outcome) {
    let mut hot = cfg.clone();
    hot.plateau_heat = true;
    (walk(cfg, budget, seed), walk(&hot, budget, seed))
}

#[test]
fn a_chain_without_a_plateau_walks_the_preset_trajectory() {
    let budget = 30_000;
    let mut cfg = Config::recommended(ATOMS);
    cfg.restart_patience = budget * 10;
    let (cold, hot) = pair(&cfg, budget, 2000);
    assert_eq!(hot.best, cold.best);
    assert_eq!(hot.hops, cold.hops);
    assert_eq!(hot.charged, cold.charged);
    assert_eq!(hot.accepted_transitions, cold.accepted_transitions);
}

/// `energy_lattice` is off, which also gates the generic packing probe, so
/// the shelf is the only thing between these walks and those of release
/// 0.16.0. A plateau puts the geometry the chain stands on onto the shelf,
/// and a landing on it is refused. The preset walk refuses eleven landings
/// that way and the heated walk thirteen. With `tabu_on_stall` off nothing
/// is put on the shelf, and both walks are those of 0.16.0, to the last bit.
#[test]
fn metropolis_heat_follows_the_plateau() {
    let mut cfg = Config::recommended(ATOMS);
    cfg.restart_patience = 2_000;
    cfg.energy_lattice = false;
    let (cold, hot) = pair(&cfg, 30_000, 2000);
    let cold_fp = fingerprint(&cold);
    let hot_fp = fingerprint(&hot);
    assert_eq!(cold_fp, 0x0a3a1a424f5a0851, "preset walk");
    assert_ne!(hot_fp, cold_fp, "temperature *= heat");
    assert_eq!(hot_fp, 0x1220718af451c37c, "PLATEAU_HEAT_CAP");

    cfg.tabu_on_stall = false;
    let (cold, hot) = pair(&cfg, 30_000, 2000);
    assert_eq!(
        fingerprint(&cold),
        0x419a9210b90e8965,
        "without the shelf the preset walk is that of 0.16.0"
    );
    assert_eq!(
        fingerprint(&hot),
        0x8e2175d77a223cd6,
        "without the shelf the heated walk is that of 0.16.0"
    );
}

/// Two things move these walks from those of release 0.16.0: the shelf, as
/// in the test above, and the generic packing probe. The probe is offered at
/// hop 36 and its refusals are audited at hop 72, and both walks run past
/// that, so its calls come out of the budget the walk has left. With the
/// probe suppressed and the shelf off, both walks are those of 0.16.0, to
/// the last bit.
#[test]
fn lattice_exchange_follows_the_plateau() {
    let mut cfg = Config::recommended(ATOMS);
    cfg.restart_patience = 2_000;
    let (cold, hot) = pair(&cfg, 30_000, 2000);
    assert_eq!(fingerprint(&cold), 0x717c0fca78b9a164, "preset walk");
    assert_eq!(
        fingerprint(&hot),
        0x452eb09c03389282,
        "heat * cfg.temperature"
    );

    // Thirty-six hops earlier or later, the offer leaves this walk alone.
    cfg.packing_deferral = 0;
    let (cold, hot) = pair(&cfg, 30_000, 2000);
    assert_eq!(fingerprint(&cold), 0x717c0fca78b9a164, "probe at hop 0");
    assert_eq!(fingerprint(&hot), 0x452eb09c03389282, "probe at hop 0");

    cfg.suppress_generic_packings = true;
    cfg.tabu_on_stall = false;
    let (cold, hot) = pair(&cfg, 30_000, 2000);
    assert_eq!(
        fingerprint(&cold),
        0xab0188721d023661,
        "without probe and shelf the preset walk is that of 0.16.0"
    );
    assert_eq!(
        fingerprint(&hot),
        0x19bbb027527de403,
        "without probe and shelf the heated walk is that of 0.16.0"
    );
}

/// `energy_lattice` is off, so the generic packing probe is not offered, and
/// no landing of this 8_000-call walk is on the shelf. Both pins are the
/// walks of release 0.16.0.
#[test]
fn a_new_lowest_returns_the_walk_to_the_preset() {
    let mut cfg = Config::recommended(ATOMS);
    cfg.restart_patience = 80;
    cfg.relax_steps = 20;
    cfg.energy_lattice = false;
    let (cold, hot) = pair(&cfg, 8_000, 2000);
    assert_eq!(fingerprint(&cold), 0xa4ce8518cced3675, "preset walk");
    assert_eq!(fingerprint(&hot), 0xdca80a271f05a7a0, "heat = 1.0");
}

/// The record has to fall between the head of the loop and the hop that
/// follows. About one seed in eight does that, and seed 3 is the first.
/// Both walks make 32 hops and end before hop 36, where the generic packing
/// probe is offered, so they are also the walks without it. Offered at hop 0
/// it takes part of the budget, and both walks change.
#[test]
fn a_same_iteration_record_returns_to_the_preset() {
    let mut cfg = Config::recommended(ATOMS);
    cfg.restart_patience = 60;
    cfg.relax_steps = 40;
    cfg.general_collective = true;
    cfg.continuous_symmetry = ContinuousSymmetry::Measure { interval: 1 };
    let (cold, hot) = pair(&cfg, 6_000, 3);
    assert!(cold.hops < 36 && hot.hops < 36, "the probe is not offered");
    assert_eq!(fingerprint(&cold), 0xc68aa1f49fe488f5, "preset walk");
    assert_eq!(
        fingerprint(&hot),
        0x1c80675bed2445bf,
        "same-iteration heat = 1.0"
    );

    cfg.packing_deferral = 0;
    let (cold, hot) = pair(&cfg, 6_000, 3);
    assert_eq!(fingerprint(&cold), 0x3987a6d7a1e77da2, "probe at hop 0");
    assert_eq!(fingerprint(&hot), 0xb3925def6baedf4f, "probe at hop 0");

    cfg.suppress_generic_packings = true;
    let (cold, hot) = pair(&cfg, 6_000, 3);
    assert_eq!(fingerprint(&cold), 0xc68aa1f49fe488f5, "without the probe");
    assert_eq!(fingerprint(&hot), 0x1c80675bed2445bf, "without the probe");
}
