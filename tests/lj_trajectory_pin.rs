//! Short recommended-preset trajectory, pinned by hash.
//!
//! The accepted-transition sequence and the final energies are part of the
//! search result. A faster evaluation path has to leave them unchanged.
//! The recommended full quench is 1000 steps, so this pin is that
//! trajectory, not the earlier 200-step one.
//!
//! The hash is the scalar walk through one `libm`. Host `exp`, `sin`,
//! and `cos`, and the NEON dot product, are a different trajectory.
//! Proposals, the acceptance test, the SOAP cutoff, the fivefold turn,
//! the continuous-symmetry orientation, the energy-lattice softmax, the
//! depth-rewarded arm, and the pair force go through that `libm`, and
//! this test forces rgmin's scalar dots.
//!
//! The fivefold assignment is the built-in one on every build, so the
//! hash is the same with and without IRA. It was recorded with rgmin 1.6.2:
//! the steps of the quench are part of the trajectory.

use anneal_core::methods::cluster_hopping::{
    Config, Ledger, random_cluster_in_radius, run_with_gradient,
};
use anneal_core::methods::warm_lbfgs::WarmLbfgs;
use anneal_core::potentials::PairPotential;
use rand::SeedableRng;
use rand::rngs::StdRng;
use sha2::{Digest, Sha256};

const SEED: u64 = 2000;
const ATOMS: usize = 98;
const BUDGET: usize = 5_000;

fn trajectory_hash(packing_deferral: Option<usize>) -> String {
    // AVX2, AVX-512 and NEON dots are not the same quench. Scalar `mul_add`
    // is the path every target can run.
    let _ = rgmin::vecops::force_simd_path("scalar");
    let mut cfg = Config::recommended(ATOMS);
    assert!(!cfg.cap_twist, "the pinned base trajectory is flag-off");
    if let Some(deferral) = packing_deferral {
        cfg.packing_deferral = deferral;
    }
    let potential = PairPotential::lennard_jones(ATOMS);
    let mut rng = StdRng::seed_from_u64(SEED);
    let start = random_cluster_in_radius(ATOMS, cfg.start_radius(), cfg.min_separation, &mut rng);
    let mut ledger = Ledger::new(BUDGET);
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
    let mut rng = StdRng::seed_from_u64(SEED);
    let outcome = run_with_gradient(
        &cfg,
        start.view(),
        &mut ledger,
        &mut relax,
        Some(&mut grad),
        &mut rng,
    )
    .expect("finite start");

    let mut hasher = Sha256::new();
    hasher.update(outcome.best.to_le_bytes());
    hasher.update(outcome.final_energy.to_le_bytes());
    hasher.update((outcome.charged as u64).to_le_bytes());
    hasher.update((outcome.hops as u64).to_le_bytes());
    hasher.update((outcome.accepted_transitions.len() as u64).to_le_bytes());
    for edge in &outcome.accepted_transitions {
        hasher.update((edge.hop as u64).to_le_bytes());
        hasher.update(edge.action.as_bytes());
        hasher.update([0]);
        hasher.update(edge.from_energy.to_le_bytes());
        hasher.update(edge.to_energy.to_le_bytes());
        hasher.update([u8::from(edge.adopted), u8::from(edge.validated)]);
        for value in edge.to_state.iter() {
            hasher.update(value.to_le_bytes());
        }
    }
    format!("{:x}", hasher.finalize())
}

/// The generic packing probe is offered after 36 hops, and this 5_000-call
/// walk ends first. It is develop's flag-off walk, so the hash is the one
/// develop pins.
#[test]
fn recommended_lj98_seed_2000_keeps_its_short_trajectory() {
    anneal_core::install_rgpot_kernels!();
    let hash = trajectory_hash(None);
    // The flag-off trajectory from the base is deterministic on every build.
    let expected = "d975e9235782e198d947feb0026b817528f904289de999205048a9127f09440d";
    assert_eq!(hash, expected, "trajectory hash changed: {hash}");
}

/// Offered at the first pass of the hop loop, the probe's calls and the
/// packing it holds change the walk, so this is not the hash of the default.
/// The hash covers every accepted state, and the quench of rgmin 2 ends each
/// of them at other bits than the quench of rgmin 0.5.2, with which this walk
/// was first pinned as `c3a56765…`.
#[test]
fn recommended_lj98_seed_2000_with_the_probe_at_hop_zero_keeps_its_trajectory() {
    anneal_core::install_rgpot_kernels!();
    let hash = trajectory_hash(Some(0));
    let expected = "09395371a3d435aabebaaa103b1d60892c465703c61ef054b02c8f263850945c";
    assert_eq!(hash, expected, "trajectory hash changed: {hash}");
}
