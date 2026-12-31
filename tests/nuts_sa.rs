//! Witness for Method B Phase 3a: NUTS-driven SA + Sampler<f64>
//! composability with the existing run_rs / MultiChainSampler /
//! ParallelTemperingSampler infrastructure.

use anneal_core::ParallelTemperingSampler;
use anneal_core::cool::LogCool;
use anneal_core::geometric_ladder;
use anneal_core::hmc::{HmcSaSampler, HmcTrajectory};
use anneal_core::run_rs;
use anneal_core::sampler::Sampler;
use eindir_core::FiniteDiffGradient;

use eindir_core::objectives::StybTang2D;

#[test]
fn nuts_sa_finds_negative_minimum_on_styb_tang() {
    let obj = StybTang2D::new();
    let grad = FiniteDiffGradient::new(StybTang2D::new());
    let cool = LogCool::new(5.0_f64, 2.0);
    let trajectory = HmcTrajectory::no_u_turn(0.1, 6, 5.0).unwrap();
    let sampler = HmcSaSampler::new(obj, grad, cool.clone(), trajectory).unwrap();
    let history = run_rs(sampler, &cool, 30, 30, 42);
    assert!(
        history.best.val < 0.0,
        "NUTS-SA should find a negative value on StybTang2D; got {}",
        history.best.val
    );
}

#[test]
fn nuts_sa_with_q_gaussian_momentum_runs() {
    let obj = StybTang2D::new();
    let grad = FiniteDiffGradient::new(StybTang2D::new());
    let cool = LogCool::new(5.0_f64, 2.0);
    let trajectory = HmcTrajectory::no_u_turn(0.1, 6, 5.0)
        .and_then(|tree| tree.with_q(1.5))
        .unwrap();
    let sampler = HmcSaSampler::new(obj, grad, cool.clone(), trajectory).unwrap();
    let history = run_rs(sampler, &cool, 20, 20, 7);
    // Just check finite + non-trivial run.
    assert!(history.best.val.is_finite());
    assert_eq!(history.epochs.len(), 20);
}

#[test]
fn nuts_sa_drops_into_parallel_tempering() {
    // The trait-composition story: HmcSaSampler impl Sampler<f64>
    // -> ParallelTemperingSampler<HmcSaSampler<...>> works without
    // any extra glue. This test confirms the typed algebra extends
    // cleanly to NUTS as another point.
    let obj = StybTang2D::new();
    let grad = FiniteDiffGradient::new(StybTang2D::new());
    let cool = LogCool::new(5.0_f64, 2.0);
    let trajectory = HmcTrajectory::no_u_turn(0.1, 4, 5.0).unwrap();
    let sampler = HmcSaSampler::new(obj, grad, cool.clone(), trajectory).unwrap();
    let temps = geometric_ladder(0.5, 10.0, 3);
    let pt = ParallelTemperingSampler::new(sampler, temps, 20, 5);
    let result = pt.run(&cool, 10, 99);
    assert_eq!(result.chain_histories.len(), 3);
    assert!(result.best_val.is_finite());
}

/// A tree can keep any of its leaves, so each one has to lie in the box.
#[test]
fn nuts_sa_stays_in_the_box() {
    use rand::SeedableRng;

    let obj = StybTang2D::new();
    let grad = FiniteDiffGradient::new(StybTang2D::new());
    // Hot enough that most of the unbounded density lies outside.
    let cool = LogCool::new(500.0_f64, 2.0);
    let trajectory = HmcTrajectory::no_u_turn(0.4, 6, 500.0).unwrap();
    let sampler = HmcSaSampler::new(obj, grad, cool, trajectory).unwrap();
    let mut rng = rand::rngs::StdRng::seed_from_u64(9);
    let mut state = sampler.initial_state(&mut rng);
    let mut moved = 0;
    for _ in 0..500 {
        moved += usize::from(sampler.try_step(&mut state, 0, &mut rng).unwrap());
        assert!(state.cur.pos.iter().all(|x| x.abs() <= 5.0));
    }
    assert!(moved > 100, "{moved} of 500 steps moved");
}
