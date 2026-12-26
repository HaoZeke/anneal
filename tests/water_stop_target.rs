//! A water search reads its stop target only to stop.
//!
//! A benchmark gives a global optimiser the reference energy so that the
//! search can end at the first hit. The energy must do nothing more, or the
//! known answer steers the trajectory. Two runs of one seed against two
//! references would then stop being the same search.

use anneal_core::bias::BasinBias;
use anneal_core::methods::cluster_hopping::{
    ChainCheckpoint, CheckpointAction, ClusterFingerprint, Config, Ledger, MoveLibrary,
    run_with_bias_at_checkpoints,
};
use anneal_core::methods::warm_lbfgs::WarmLbfgs;
use anneal_core::potentials::{Tip4pCluster, random_tip4p_cluster};
use ndarray::ArrayView1;
use rand::SeedableRng;
use rand::rngs::StdRng;

#[derive(Debug, PartialEq)]
struct Trace {
    /// Ledger count and quenched energy bits at the end of every minimisation.
    quenches: Vec<(usize, u64)>,
    charged: usize,
    hops: usize,
    best: u64,
}

/// `Config::for_tip4p` with the cycle reversal off, so the chain moves by
/// translation and rotation alone. With the reversal, seed 11030 at n=14
/// lowers its minimum too often to stall within 150000 calls.
fn translation_and_rotation(n: usize) -> Config {
    let mut cfg = Config::for_tip4p(n);
    let MoveLibrary::RigidBody { reverse_cycles, .. } = &mut cfg.move_library else {
        unreachable!("Config::for_tip4p moves rigid bodies");
    };
    *reverse_cycles = false;
    cfg
}

/// Returns the trace of one search under `cfg` with the seed and start of
/// the head-to-head runner. The search is stopped at `target` when one is
/// given, and otherwise after `budget` calls.
fn search(cfg: &Config, budget: usize, seed: u64, target: Option<f64>) -> Trace {
    let n = cfg.n_points;
    let pot = Tip4pCluster::new(n);
    let mut rng = StdRng::seed_from_u64(seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(3));
    let start = random_tip4p_cluster(n, &mut rng);
    let mut ledger = Ledger::new(budget);
    if let Some(limit) = target {
        ledger.stop_below(limit);
    }
    let mut opt = WarmLbfgs::default();
    let mut quenches = Vec::new();
    let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, iters: usize| {
        opt.forget();
        let (f, mut xr, _) = opt.minimize(x, iters, |v| {
            if !led.charge() {
                return None;
            }
            Some(pot.value_and_gradient(v))
        });
        if let Some(slice) = xr.as_slice_mut() {
            pot.fold_rotations(slice);
        }
        quenches.push((led.spent(), f.to_bits()));
        (f, xr)
    };
    let mut grad = |led: &mut Ledger, x: ArrayView1<f64>| -> Option<ndarray::Array1<f64>> {
        if !led.charge() {
            return None;
        }
        Some(pot.value_and_gradient(x).1)
    };
    let mut bias = BasinBias::new(
        ClusterFingerprint::of_config(cfg, &start),
        cfg.merge_radius,
        cfg.bias_height,
        cfg.bias_gamma,
    );
    let mut checkpoint = |_: ChainCheckpoint<'_>| CheckpointAction::Continue;
    let out = run_with_bias_at_checkpoints(
        cfg,
        start.view(),
        &mut ledger,
        &mut relax,
        Some(&mut grad),
        &mut bias,
        &mut rng,
        1_000,
        &mut checkpoint,
    )
    .expect("finite start");
    Trace {
        quenches,
        charged: ledger.charged(),
        hops: out.hops,
        best: out.best.to_bits(),
    }
}

/// Lowest energy of a chain at its first stall, which is a thousand quenches
/// in a row without a lower minimum. The walk counts a minimum as lower when
/// it is by at least 0.05 kJ/mol.
fn energy_at_the_first_stall(trace: &Trace) -> Option<f64> {
    let (mut held, mut since, mut lowest) = (f64::INFINITY, 0, f64::INFINITY);
    for (index, &(_, bits)) in trace.quenches.iter().enumerate() {
        let energy = f64::from_bits(bits);
        lowest = lowest.min(energy);
        if energy < held - 0.05 {
            (held, since) = (energy, index);
        } else if index - since > 1_000 {
            return Some(lowest);
        }
    }
    None
}

/// First chain of the head-to-head runner that stalls inside `budget` calls,
/// at a minimum less than one hopping temperature above a reference placed
/// 0.02 kJ/mol below its lowest one. Returns its seed, its trace and that
/// reference.
///
/// A trajectory depends on the last bits of the sine and cosine of the
/// platform, so no single seed stalls everywhere.
fn first_stalled_chain(cfg: &Config, budget: usize) -> (u64, Trace, f64) {
    (11030..11050)
        .find_map(|seed| {
            let trace = search(cfg, budget, seed, None);
            let near = f64::from_bits(trace.best) - 0.02;
            let stalled = energy_at_the_first_stall(&trace)?;
            (stalled - near < cfg.temperature).then_some((seed, trace, near))
        })
        .expect("one of twenty chains stalls near its lowest minimum")
}

/// The test runs one chain of four-point transferable intermolecular
/// potential (TIP4P) water at n=14 until the chain has stalled. A walk could
/// ask at a stall whether its target is near, for example within one hopping
/// temperature. The two references lie 0.02 and 1000 kJ/mol below the lowest
/// minimum of the run, so any such question has two answers, and the two
/// walks part. Neither reference is reached. Without a target, a run walks
/// the same path.
#[test]
fn two_unreached_references_give_one_water_trajectory() {
    let cfg = translation_and_rotation(14);
    let budget = 150_000;
    let (seed, free, near) = first_stalled_chain(&cfg, budget);
    for target in [near, near - 1_000.0] {
        let aimed = search(&cfg, budget, seed, Some(target));
        let diverged = free
            .quenches
            .iter()
            .zip(&aimed.quenches)
            .position(|(a, b)| a != b);
        assert_eq!(
            diverged, None,
            "target {target} parts at quench {diverged:?}"
        );
        assert_eq!(aimed, free);
    }
    assert_eq!(free.charged, budget);
}

/// The search must stop at its first hit on a reference it reaches, and
/// that reference must do nothing else. Up to that hit, the trajectory
/// matches the one an unreached reference gives.
#[test]
fn a_reached_reference_only_ends_the_water_trajectory() {
    let cfg = Config::for_tip4p(8);
    let reached = search(&cfg, 200_000, 11000, Some(-305.5098595 + 0.01));
    let unreached = search(&cfg, 200_000, 11000, Some(-305.5098595 - 1.0));
    assert!(reached.charged < 200_000, "the reference was not reached");
    assert!(anneal_core::energy_hits(
        f64::from_bits(reached.best),
        -305.5098595,
        0.01,
    ));
    assert_eq!(unreached.charged, 200_000);
    assert!(reached.quenches.len() <= unreached.quenches.len());
    assert_eq!(
        reached.quenches[..],
        unreached.quenches[..reached.quenches.len()]
    );
    assert_eq!(unreached, search(&cfg, 200_000, 11000, None));
}
