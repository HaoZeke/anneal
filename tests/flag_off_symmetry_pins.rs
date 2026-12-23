// Copyright (c) anneal developers
//! Shell-core and dual-core orbit completion with `detected_symmetry` off.
//!
//! Short walks of the dual-core cluster preset with each core keep their
//! recorded digests. Detected symmetry is opt-in, so leaving it off must not
//! move the walks. The digests cover every bit of the quenched points and
//! were recorded with rgmin 1.6.2, so another release of the quench may move
//! them. The walks force rgmin's scalar dots, as `lj_trajectory_pin` does.
//!
//! The candidate completions carry a stored digest only on Linux. The
//! digest hashes every coordinate, and the macOS runner builds a
//! different point cloud with its own math library. The icosahedron and
//! the rings take their roots and angles from the soft math library
//! (`libm`), and the quenches force scalar dots. Each completion must
//! match an identical rerun on every platform. The dual completion must
//! open with the shell list, which is how [`OrbitCore::Both`] is built.
//! Every accepted pair must clear the configured separation, with a
//! small relative slack for a second root.

use anneal_core::methods::cluster_hopping::{
    Config, Ledger, OrbitCore, random_cluster_in_radius, run_with_gradient,
};
use anneal_core::methods::warm_lbfgs::WarmLbfgs;
use anneal_core::potentials::PairPotential;
use ndarray::{Array1, ArrayView1};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use sha2::{Digest, Sha256};

fn update(hasher: &mut Sha256, values: ArrayView1<f64>) {
    hasher.update((values.len() as u64).to_le_bytes());
    for value in values.iter() {
        hasher.update(value.to_le_bytes());
    }
}

fn quench(potential: &PairPotential, x: ArrayView1<f64>, iterations: usize) -> Array1<f64> {
    let mut optimiser = WarmLbfgs::default();
    let (_, relaxed, _) = optimiser.minimize(x, iterations, |point| {
        Some(potential.value_and_gradient(point))
    });
    relaxed
}

/// The 13-point icosahedron at the Lennard-Jones contact, each coordinate
/// moved by up to `noise`.
fn icosahedron(noise: f64, rng: &mut StdRng) -> Array1<f64> {
    let phi = (1.0 + libm::sqrt(5.0)) / 2.0;
    let edge = libm::pow(2.0, 1.0 / 6.0);
    let radius = edge * libm::sqrt(phi * phi + 1.0) / 2.0;
    let scale = radius / libm::sqrt(1.0 + phi * phi);
    let mut coords = vec![0.0, 0.0, 0.0];
    for s1 in [-1.0, 1.0] {
        for s2 in [-1.0, 1.0] {
            coords.extend([0.0, s1 * scale, s2 * phi * scale]);
            coords.extend([s1 * scale, s2 * phi * scale, 0.0]);
            coords.extend([s2 * phi * scale, 0.0, s1 * scale]);
        }
    }
    let mut x = Array1::from_vec(coords);
    x.mapv_inplace(|value| value + noise * (2.0 * rng.random::<f64>() - 1.0));
    x
}

/// A core of `rings` stacked `order`-fold rings, the centre atom when
/// `centred`, and `outer` points at random directions well outside it.
///
/// An order above six is outside the `[2, 3, 4, 5, 6]` scan of develop, so
/// these cores read a different group if that scan widens.
fn ring_core(
    order: usize,
    rings: usize,
    centred: bool,
    outer: usize,
    rng: &mut StdRng,
) -> Array1<f64> {
    let mut coords = Vec::new();
    if centred {
        coords.extend([0.0, 0.0, 0.0]);
    }
    for ring in 0..rings {
        let height = 0.9 * (ring as f64 - (rings as f64 - 1.0) / 2.0);
        let phase = std::f64::consts::PI * ring as f64 / order as f64;
        for step in 0..order {
            let angle = std::f64::consts::TAU * step as f64 / order as f64 + phase;
            coords.extend([1.12 * libm::cos(angle), 1.12 * libm::sin(angle), height]);
        }
    }
    for _ in 0..outer {
        let z = 2.0 * rng.random::<f64>() - 1.0;
        let azimuth = std::f64::consts::TAU * rng.random::<f64>();
        let radius = 2.6 + 0.3 * rng.random::<f64>();
        let ring = libm::sqrt(1.0 - z * z);
        coords.extend([
            radius * ring * libm::cos(azimuth),
            radius * ring * libm::sin(azimuth),
            radius * z,
        ]);
    }
    Array1::from_vec(coords)
}

/// Structures to complete: noisy icosahedra, cores whose order is above
/// six, and quenched random clusters.
fn structures() -> Vec<Array1<f64>> {
    let mut rng = StdRng::seed_from_u64(179);
    let mut out = Vec::new();
    for noise in [0.0, 0.02, 0.06] {
        out.push(icosahedron(noise, &mut rng));
    }
    for (order, rings, centred, outer) in [(7, 1, true, 8), (8, 1, true, 10), (7, 2, false, 9)] {
        out.push(ring_core(order, rings, centred, outer, &mut rng));
    }
    for (n, iterations) in [(13, 400), (19, 400), (26, 600), (38, 600), (38, 50)] {
        let cfg = Config::recommended(n);
        let potential = PairPotential::lennard_jones(n);
        let start = random_cluster_in_radius(n, cfg.start_radius(), cfg.min_separation, &mut rng);
        out.push(quench(&potential, start.view(), iterations));
    }
    out
}

/// Relative slack on the separation floor. The completer accepts a pair at
/// the floor with its own root. Measuring that pair again can land a few
/// units in the last place under the floor, which is not an overlap.
const SEPARATION_RELATIVE_SLACK: f64 = 1.0e-8;

fn completions(core: fn(f64) -> OrbitCore) -> Vec<Vec<Array1<f64>>> {
    let _ = rgmin::vecops::force_simd_path("scalar");
    let mut out = Vec::new();
    for x in structures() {
        let n = x.len() / 3;
        let cfg = Config::for_cluster_dual_core(n);
        assert!(!cfg.detected_symmetry);
        let candidates = anneal_core::packing::orbit_candidates(
            x.view(),
            n,
            core(cfg.length_scale),
            cfg.symmetry_tolerance,
            cfg.symmetry_merge_radius,
            cfg.symmetrise_core_fraction,
            cfg.min_separation,
        );
        for y in &candidates {
            assert_eq!(y.len(), x.len(), "completion changed the point count");
        }
        out.push(candidates);
    }
    out
}

fn closest_pair(y: &Array1<f64>) -> f64 {
    let n = y.len() / 3;
    let mut best = f64::INFINITY;
    for a in 0..n {
        for b in (a + 1)..n {
            let dx = y[3 * a] - y[3 * b];
            let dy = y[3 * a + 1] - y[3 * b + 1];
            let dz = y[3 * a + 2] - y[3 * b + 2];
            let distance = libm::sqrt(dx * dx + dy * dy + dz * dz);
            if distance < best {
                best = distance;
            }
        }
    }
    best
}

fn assert_separation(batches: &[Vec<Array1<f64>>]) {
    let mut produced = 0usize;
    for batch in batches {
        for y in batch {
            produced += 1;
            assert!(
                y.iter().copied().all(f64::is_finite),
                "completion is not finite"
            );
            let n = y.len() / 3;
            let floor =
                Config::for_cluster_dual_core(n).min_separation * (1.0 - SEPARATION_RELATIVE_SLACK);
            let closest = closest_pair(y);
            assert!(
                closest >= floor,
                "closest pair {closest} is under the separation floor {floor}"
            );
        }
    }
    assert!(produced > 0, "no completion to compare");
}

#[cfg(target_os = "linux")]
fn digest(batches: &[Vec<Array1<f64>>]) -> (String, usize) {
    let mut hasher = Sha256::new();
    let mut produced = 0usize;
    for batch in batches {
        hasher.update((batch.len() as u64).to_le_bytes());
        for y in batch {
            update(&mut hasher, y.view());
            produced += 1;
        }
    }
    (format!("{:x}", hasher.finalize()), produced)
}

fn shells(length: f64) -> OrbitCore {
    OrbitCore::Shells(anneal_core::symmetrise::ShellCore::scaled(length))
}

fn both(length: f64) -> OrbitCore {
    OrbitCore::Both(anneal_core::symmetrise::ShellCore::scaled(length))
}

fn walk_hash(
    atoms: usize,
    seed: u64,
    budget: usize,
    core: fn(f64) -> OrbitCore,
) -> (String, usize) {
    let _ = rgmin::vecops::force_simd_path("scalar");
    let mut cfg = Config::for_cluster_dual_core(atoms);
    cfg.orbit_core = core(cfg.length_scale);
    assert!(!cfg.detected_symmetry);
    let potential = PairPotential::lennard_jones(atoms);
    let mut rng = StdRng::seed_from_u64(seed);
    let start = random_cluster_in_radius(atoms, cfg.start_radius(), cfg.min_separation, &mut rng);
    let mut ledger = Ledger::new(budget);
    let mut optimiser = WarmLbfgs::default();
    let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, iterations: usize| {
        optimiser.forget();
        let (value, relaxed, _) = optimiser.minimize(x, iterations, |point| {
            if !led.charge() {
                return None;
            }
            Some(potential.value_and_gradient(point))
        });
        (value, relaxed)
    };
    let mut grad = |led: &mut Ledger, point: ArrayView1<f64>| {
        if !led.charge() {
            return None;
        }
        Some(potential.value_and_gradient(point).1)
    };
    let mut rng = StdRng::seed_from_u64(seed);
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
    hasher.update((outcome.orbits.0 as u64).to_le_bytes());
    hasher.update(outcome.orbits.1.to_le_bytes());
    for edge in &outcome.accepted_transitions {
        hasher.update((edge.hop as u64).to_le_bytes());
        hasher.update(edge.action.as_bytes());
        hasher.update([0]);
        hasher.update(edge.from_energy.to_le_bytes());
        hasher.update(edge.to_energy.to_le_bytes());
        update(&mut hasher, edge.to_state.view());
    }
    (format!("{:x}", hasher.finalize()), outcome.orbits.0)
}

#[test]
fn shell_core_candidates_match_develop() {
    anneal_core::install_rgpot_kernels!();
    let first = completions(shells);
    let second = completions(shells);
    assert_eq!(first, second, "shell completion is not repeatable");
    assert_separation(&first);
    #[cfg(target_os = "linux")]
    {
        let (hash, produced) = digest(&first);
        assert!(produced > 0, "no shell-core completion to compare");
        assert_eq!(
            hash, "246cf090c5d11aff054cf0ed3a3c59c6f163fdb185490ab4d4b5457dbc5857dc",
            "shell-core candidates moved: {hash}"
        );
    }
}

#[test]
fn dual_core_candidates_match_develop() {
    anneal_core::install_rgpot_kernels!();
    let shell_lists = completions(shells);
    let both_lists = completions(both);
    assert_eq!(shell_lists.len(), both_lists.len());
    for (shell_list, both_list) in shell_lists.iter().zip(&both_lists) {
        assert!(
            both_list.len() >= shell_list.len(),
            "dual core dropped a shell completion"
        );
        for (shell_candidate, both_candidate) in shell_list.iter().zip(both_list.iter()) {
            assert_eq!(
                shell_candidate, both_candidate,
                "dual core shell prefix moved"
            );
        }
    }
    let again = completions(both);
    assert_eq!(both_lists, again, "dual completion is not repeatable");
    assert_separation(&both_lists);
    #[cfg(target_os = "linux")]
    {
        let (hash, produced) = digest(&both_lists);
        assert!(produced > 0, "no dual-core completion to compare");
        assert_eq!(
            hash, "878a6ae6d019424f85313642d5728f82e9839a49a540f517527befdbd1c3278b",
            "dual-core candidates moved: {hash}"
        );
    }
}

#[test]
fn shell_core_walk_matches_develop() {
    anneal_core::install_rgpot_kernels!();
    let (hash, orbits) = walk_hash(38, 11, 6_000, shells);
    assert!(orbits > 0, "the walk completed no orbit");
    assert_eq!(
        hash, "5186efff2ddd93edacf99795a4d6afa13c2deacde8ec49577312402b3d089f80",
        "shell-core walk moved: {hash}"
    );
}

#[test]
fn dual_core_walk_matches_develop() {
    anneal_core::install_rgpot_kernels!();
    let (hash, orbits) = walk_hash(38, 11, 6_000, both);
    assert!(orbits > 0, "the walk completed no orbit");
    assert_eq!(
        hash, "efcb849bf2a865afe3ee4e04c9bdf34123f6da83c206ad974b36a297af230e80",
        "dual-core walk moved: {hash}"
    );
}
