// Copyright (c) anneal developers
//! `plateau_heat` is an acceptance temperature. Each test pins a walk
//! that moves when one heated site is reverted.
//!
//! The fingerprints belong to the quench of rgmin 1.6.2. A quench that takes
//! other steps gives other walks, and a walk can then miss the site its test
//! names. Recording new values therefore includes reverting each site once,
//! to see that its test fails.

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

/// `energy_lattice` is off, which also gates the generic packing probe
/// in `run_full`, so these are the walks develop pins. They are not the
/// walks the branch pinned before it merged develop (cold
/// `0xa4cf0197d21e3961`, hot `0xca208bc0360518d7`). What moved them is
/// develop's observed-basis stall probe, which withholds its side calls
/// from the walk's budget: with that probe switched off in a scratch
/// build, this test returns the older pair.
#[test]
fn metropolis_heat_follows_the_plateau() {
    let mut cfg = Config::recommended(ATOMS);
    cfg.restart_patience = 2_000;
    cfg.energy_lattice = false;
    let (cold, hot) = pair(&cfg, 30_000, 2000);
    let cold_fp = fingerprint(&cold);
    let hot_fp = fingerprint(&hot);
    assert_eq!(cold_fp, 0x419a9210b90e8965, "preset walk");
    assert_ne!(hot_fp, cold_fp, "temperature *= heat");
    assert_eq!(hot_fp, 0x8e2175d77a223cd6, "PLATEAU_HEAT_CAP");
}

/// Two code paths meet in this walk, and each pin has a different cause.
///
/// Cold `0x4a128bbc8df193e5` is the branch's walk. The generic packing
/// probe changes it from develop's `0xfb5afaab4e40a443`; the observed-basis
/// stall probe fires three times here. With every packing candidate
/// relaxed in full the pin was `0x47c7cc96bba7b3ea`, and before the merge
/// of develop `58d68347` it was `0x100885ac118293e1`; the one edge that
/// differed there was the last, a stall climb accepted at hop 213 with an
/// infinite energy, which develop's check that a stall adoption is sane
/// refuses.
///
/// The catalogue's refusals are audited one deferral after it, and both
/// walks here run past that hop: the audit's calls move the cold and the
/// hot walk, at both deferrals, to the same pair. Without the audit, in a
/// scratch build that never schedules it, the test returns the pins of
/// the screen before any audit: cold `0xc99470c0ab8b04d8` at both
/// deferrals, hot `0x44038697bde16fb7` and at hop 0 `0x555f876ee3bdc4dc`.
/// Those are the values the audit moved.
///
/// Hot `0xefc29fb5a7f4f24e`. Before the audit it was `0x44038697bde16fb7`;
/// with every packing candidate relaxed in full
/// it was `0x1a623a8e37ad1d43`, the composition of the packing probe with
/// develop's observed-basis probe, whose side calls come out of the heated
/// walk's budget. Screening the candidates against the walk's best changes
/// what the packing probe charges, and both walks moved with it. With the
/// packing probe suppressed both are develop's values, asserted below.
#[test]
fn lattice_exchange_follows_the_plateau() {
    let mut cfg = Config::recommended(ATOMS);
    cfg.restart_patience = 2_000;
    let (cold, hot) = pair(&cfg, 30_000, 2000);
    assert_eq!(fingerprint(&cold), 0xab0188721d023661, "preset walk");
    assert_eq!(
        fingerprint(&hot),
        0x19bbb027527de403,
        "heat * cfg.temperature"
    );
}

/// `energy_lattice` is off and the observed-basis probe never fires in
/// this 8_000-call walk, so these pins are the same on develop, on the
/// branch before and after its merges, and on the merged tree.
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
#[test]
fn a_same_iteration_record_returns_to_the_preset() {
    let mut cfg = Config::recommended(ATOMS);
    cfg.restart_patience = 60;
    cfg.relax_steps = 40;
    cfg.general_collective = true;
    cfg.continuous_symmetry = ContinuousSymmetry::Measure { interval: 1 };
    let (cold, hot) = pair(&cfg, 6_000, 3);
    assert_eq!(fingerprint(&cold), 0xc68aa1f49fe488f5, "preset walk");
    assert_eq!(
        fingerprint(&hot),
        0x1c80675bed2445bf,
        "same-iteration heat = 1.0"
    );
}
