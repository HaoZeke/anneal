//! Witness for HMC-driven SA inside the typed algebra. Same `run_rs`
//! driver, different sampler.

use anneal_core::accept::Metropolis;
use anneal_core::cool::LogCool;
use anneal_core::history::State;
use anneal_core::hmc::{HmcSaSampler, HmcTrajectory, try_hmc_sa};
use anneal_core::sampler::Sampler;
use anneal_core::{Cooling, InputError, run_rs, try_run_rs};
use eindir_core::{AnalyticGradient, Bounds, FPair, FiniteDiffGradient, Gradient, Objective};
use ndarray::{Array1, ArrayView1, array};
use rand::SeedableRng;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use eindir_core::objectives::StybTang2D;

/// `|x|^2 / 2` on a cube, with counters. The value and the gradient can be
/// made to fail from a given gradient call on.
#[derive(Clone)]
struct Bowl(Arc<Inner>);

struct Inner {
    bounds: Bounds<f64>,
    objective: AtomicUsize,
    gradient: AtomicUsize,
    fails_from: usize,
    failure: fn(usize) -> Array1<f64>,
}

impl Bowl {
    fn new(dim: usize, half: f64) -> Self {
        Self::failing(dim, half, usize::MAX, Array1::zeros)
    }

    fn failing(dim: usize, half: f64, from: usize, failure: fn(usize) -> Array1<f64>) -> Self {
        Self(Arc::new(Inner {
            bounds: Bounds::new(
                Array1::from_elem(dim, -half),
                Array1::from_elem(dim, half),
                0.0,
            ),
            objective: AtomicUsize::new(0),
            gradient: AtomicUsize::new(0),
            fails_from: from,
            failure,
        }))
    }

    /// Objective and gradient calls since the last reading.
    fn calls(&self) -> (usize, usize) {
        (
            self.0.objective.swap(0, Ordering::Relaxed),
            self.0.gradient.swap(0, Ordering::Relaxed),
        )
    }
}

impl Objective<f64> for Bowl {
    fn dim(&self) -> usize {
        self.0.bounds.dims
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.0.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        self.0.objective.fetch_add(1, Ordering::Relaxed);
        0.5 * x.dot(&x)
    }
}

impl Gradient<f64> for Bowl {
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        if self.0.gradient.fetch_add(1, Ordering::Relaxed) >= self.0.fails_from {
            return (self.0.failure)(x.len());
        }
        x.to_owned()
    }

    fn dim(&self) -> usize {
        self.0.bounds.dims
    }
}

#[derive(Clone, Copy)]
struct Constant(f64);

impl Cooling<f64> for Constant {
    fn temperature(&self, _: usize) -> f64 {
        self.0
    }
}

type BowlSampler = HmcSaSampler<Bowl, Bowl, Constant>;

fn at_temperature(bowl: &Bowl, temperature: f64, trajectory: HmcTrajectory) -> BowlSampler {
    HmcSaSampler::new(
        bowl.clone(),
        bowl.clone(),
        Constant(temperature),
        trajectory,
    )
    .unwrap()
}

/// A bowl whose gradient is not finite from call `from` on.
fn forceless_from(from: usize) -> Bowl {
    Bowl::failing(2, 5.0, from, |dim| Array1::from_elem(dim, f64::NAN))
}

fn state(pos: Array1<f64>) -> State {
    let val = 0.5 * pos.dot(&pos);
    let pair = FPair { pos, val };
    State {
        cur: pair.clone(),
        best: pair,
    }
}

type Map = fn(f64, usize, f64) -> Result<HmcTrajectory, InputError>;

/// Each fixed-length map and its gradients per step.
const MAPS: [(Map, usize); 2] = [(HmcTrajectory::leapfrog, 1), (HmcTrajectory::omelyan, 2)];

#[test]
fn finite_diff_gradient_matches_analytic_at_zero() {
    // Styblinski-Tang's analytic gradient at x = (0, 0) is
    // f'(x) = 4x^3 - 32x + 5 = 5 per coordinate; whole gradient = (5, 5).
    let g = FiniteDiffGradient::new(StybTang2D::new());
    let grad = g.grad(ndarray::ArrayView1::from(&[0.0, 0.0]));
    // Gradient of f / 2 (the StybTang2D normalisation) = 0.5*(5, 5) = (2.5, 2.5).
    // The crate's StybTang2D includes the /2 prefactor -- check the actual eval-difference.
    for &g_i in grad.iter() {
        let g: f64 = g_i;
        assert!(g.is_finite());
        assert!((g - 2.5).abs() < 1e-3, "FD gradient {g} far from 2.5");
    }
}

#[test]
fn hmc_sa_finds_negative_minimum() {
    let obj = StybTang2D::new();
    let grad = FiniteDiffGradient::new(StybTang2D::new());
    let cool = LogCool::new(5.0_f64, 2.0);
    let trajectory = HmcTrajectory::omelyan(0.05, 5, 5.0).unwrap();
    let sampler = HmcSaSampler::new(obj, grad, cool.clone(), trajectory).unwrap();
    let history = run_rs(sampler, &cool, 50, 50, 42);
    assert!(
        history.best.val < 0.0,
        "HMC-SA should find a negative value on StybTang2D; got {}",
        history.best.val
    );
}

#[test]
fn analytic_gradient_matches_finite_diff_on_styb_tang() {
    // Analytic d/dx (x^4 - 16x^2 + 5x)/2 = (4x^3 - 32x + 5)/2 per coord.
    let analytic = AnalyticGradient::new(2, |x: ndarray::ArrayView1<f64>| {
        Array1::from_iter(
            x.iter()
                .map(|&xi| (4.0 * xi.powi(3) - 32.0 * xi + 5.0) / 2.0),
        )
    });
    let fd = FiniteDiffGradient::new(eindir_core::objectives::StybTang2D::new());
    let test_pts: Vec<[f64; 2]> = vec![[0.0, 0.0], [-2.9, -2.9], [1.5, -3.0]];
    for pt in test_pts {
        let av = analytic.grad(ndarray::ArrayView1::from(&pt));
        let fv = fd.grad(ndarray::ArrayView1::from(&pt));
        for i in 0..2 {
            assert!(
                (av[i] - fv[i]).abs() < 1e-3,
                "analytic {} vs FD {} at {:?}",
                av[i],
                fv[i],
                pt
            );
        }
    }
}

#[test]
fn hmc_sa_acceptance_in_unit_interval() {
    let obj = StybTang2D::new();
    let grad = FiniteDiffGradient::new(StybTang2D::new());
    let cool = LogCool::new(5.0_f64, 2.0);
    let trajectory = HmcTrajectory::leapfrog(0.05, 5, 5.0).unwrap();
    let sampler = HmcSaSampler::new(obj, grad, cool, trajectory).unwrap();
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    let mut state: State = sampler.initial_state(&mut rng);

    let mut accepted = 0;
    let mut total = 0;
    for epoch in 0..10 {
        for _ in 0..50 {
            if sampler.step(&mut state, epoch, &mut rng) {
                accepted += 1;
            }
            total += 1;
        }
    }
    let rate = accepted as f64 / total as f64;
    assert!(
        rate > 0.0 && rate <= 1.0,
        "HMC-SA acceptance rate {rate} out of [0, 1]",
    );
    // Suppress unused-import warning when Metropolis is not directly named.
    let _ = std::any::type_name::<Metropolis>();
}

#[test]
fn hmc_sampler_can_start_from_supplied_position() {
    let obj = StybTang2D::new();
    let grad = FiniteDiffGradient::new(StybTang2D::new());
    let cool = LogCool::new(5.0_f64, 2.0);
    let trajectory = HmcTrajectory::omelyan(0.05, 5, 5.0).unwrap();
    let x0 = Array1::from_vec(vec![-2.903534, -2.903534]);
    let sampler = HmcSaSampler::new(obj, grad, cool, trajectory)
        .and_then(|sampler| sampler.with_initial_pos(x0.clone()))
        .unwrap();
    let mut rng = rand::rngs::StdRng::seed_from_u64(3);

    let state = sampler.initial_state(&mut rng);

    assert_eq!(state.cur.pos, x0);
    assert!(state.cur.val < -78.0);
}

#[test]
fn hmc_sampler_clips_an_out_of_bounds_initial_position() {
    let obj = StybTang2D::new();
    let grad = FiniteDiffGradient::new(StybTang2D::new());
    let cool = LogCool::new(5.0_f64, 2.0);
    let trajectory = HmcTrajectory::omelyan(0.05, 5, 5.0).unwrap();
    let sampler = HmcSaSampler::new(obj, grad, cool, trajectory)
        .and_then(|sampler| sampler.with_initial_pos(array![9.0, -9.0]))
        .unwrap();
    let mut rng = rand::rngs::StdRng::seed_from_u64(4);

    let state = sampler.initial_state(&mut rng);

    assert_eq!(state.cur.pos.to_vec(), vec![5.0, -5.0]);
}

/// A step costs one objective call at the end of its trajectory, whether it
/// is accepted or not, and an end outside the box costs none.
#[test]
fn a_fixed_trajectory_calls_the_objective_once() {
    let mut outside = 0;
    for (map, stages) in MAPS {
        for steps in [1, 2, 5, 17] {
            // Near the largest stable step, both outcomes are common.
            let trajectory = map(1.6, steps, 1.0).unwrap();
            let bowl = Bowl::new(12, 2.5);
            let sampler = at_temperature(&bowl, 1.0, trajectory);
            let mut rng = rand::rngs::StdRng::seed_from_u64(11);
            let mut now = state(Array1::from_elem(12, 0.5));
            let (mut accepted, mut rejected) = (0, 0);
            for _ in 0..1000 {
                let before = now.cur.clone();
                let moved = sampler.try_step(&mut now, 0, &mut rng).unwrap();
                match bowl.calls() {
                    (0, gradients) => {
                        assert!(!moved);
                        assert_eq!(gradients, stages * steps);
                        outside += 1;
                    }
                    (objective, gradients) => {
                        assert_eq!((objective, gradients), (1, stages * steps + 1));
                        *(if moved { &mut accepted } else { &mut rejected }) += 1;
                    }
                }
                assert_eq!(moved, now.cur.pos != before.pos);
                assert_eq!(now.cur.val, 0.5 * now.cur.pos.dot(&now.cur.pos));
                assert!(now.best.val <= now.cur.val);
            }
            assert!(
                accepted > 0 && rejected > 0,
                "{steps} steps: {accepted} accepted, {rejected} rejected"
            );
        }
    }
    assert!(outside > 0);
}

#[test]
fn a_run_calls_the_objective_once_a_step_and_once_at_the_start() {
    for steps in [1, 5, 12] {
        for q in [1.0, 1.5] {
            let bowl = Bowl::new(2, 50.0);
            let run = try_hmc_sa(
                bowl.clone(),
                bowl.clone(),
                1.0,
                0.1,
                steps,
                q,
                4,
                25,
                3,
                None,
            );
            let accepted: usize = run.unwrap().epochs.iter().map(|e| e.accepted).sum();
            assert!(accepted > 0);
            assert_eq!(bowl.calls(), (101, 100 * (2 * steps + 1)));
        }
        for (map, stages) in MAPS {
            let bowl = Bowl::new(2, 50.0);
            let sampler = at_temperature(&bowl, 1.0, map(0.1, steps, 1.0).unwrap());
            try_run_rs(sampler, &Constant(1.0), 4, 25, 3).unwrap();
            assert_eq!(bowl.calls(), (101, 100 * (stages * steps + 1)));
        }
    }
}

/// At a fixed temperature every trajectory and either momentum leaves the
/// Boltzmann density in place, so the mean energy is `dim T / 2`.
#[test]
fn every_trajectory_samples_the_boltzmann_density() {
    let (dim, temperature) = (3, 0.7);
    let maps = [
        // Three steps come close to half a period, which hardly moves the energy.
        HmcTrajectory::leapfrog(0.9, 2, 1.0),
        HmcTrajectory::omelyan(1.2, 2, 1.0),
        HmcTrajectory::no_u_turn(0.9, 5, 1.0),
    ];
    for (i, map) in maps.into_iter().enumerate() {
        for q in [1.0, 1.3] {
            let trajectory = map.clone().and_then(|map| map.with_q(q)).unwrap();
            let sampler = at_temperature(&Bowl::new(dim, 50.0), temperature, trajectory);
            let mut rng = rand::rngs::StdRng::seed_from_u64(17);
            let mut now = state(Array1::zeros(dim));
            let n = 40_000;
            let mut sum = 0.0;
            for _ in 0..n {
                sampler.try_step(&mut now, 0, &mut rng).unwrap();
                sum += now.cur.val;
            }
            let ratio = sum / n as f64 / (0.5 * dim as f64 * temperature);
            assert!(
                (ratio - 1.0).abs() < 0.04,
                "map {i} at q = {q}: energy ratio {ratio}"
            );
        }
    }
}

/// q-Gaussian momentum of index `q` moves at `v / (1 + (q - 1) |v|^2 / 2T)`,
/// which peaks at `sqrt(T / (2 (q - 1)))`. Without a force a chain covers that
/// speed times its duration at most. Gaussian momentum has no such limit.
#[test]
fn q_gaussian_momentum_has_its_top_speed() {
    let (dim, temperature, q, duration) = (5, 2.0, 1.3, 1e-3);
    let limit = duration * f64::sqrt(temperature / (2.0 * (q - 1.0)));
    let furthest = |trajectory: HmcTrajectory| {
        let bowl = Bowl::failing(dim, 5.0, 0, Array1::zeros);
        let sampler = at_temperature(&bowl, temperature, trajectory);
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let mut most = 0.0_f64;
        for _ in 0..200 {
            let mut now = state(Array1::zeros(dim));
            sampler.try_step(&mut now, 0, &mut rng).unwrap();
            most = most.max(now.cur.pos.dot(&now.cur.pos).sqrt());
        }
        most / limit
    };
    for (map, _) in MAPS {
        let gaussian = map(duration / 4.0, 4, 1.0).unwrap();
        let most = furthest(gaussian.clone().with_q(q).unwrap());
        assert!(most > 0.999 && most < 1.0 + 1e-9, "q-Gaussian {most}");
        let most = furthest(gaussian);
        assert!(most > 2.0, "Gaussian {most}");
    }
}

/// What no later step can repair is an error, and it is found before the
/// rejections that would hide it.
#[test]
fn a_step_that_no_later_step_can_repair_is_an_error() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(5);
    let maps = || {
        [
            HmcTrajectory::leapfrog(0.1, 3, 1.0).unwrap(),
            HmcTrajectory::omelyan(0.1, 3, 1.0).unwrap(),
            HmcTrajectory::no_u_turn(0.1, 3, 1.0).unwrap(),
        ]
    };
    for trajectory in maps() {
        for temperature in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let bowl = Bowl::new(2, 5.0);
            let sampler = at_temperature(&bowl, temperature, trajectory.clone());
            let mut now = state(array![1.0, 1.0]);
            now.cur.val = f64::NAN;
            assert!(sampler.try_step(&mut now, 0, &mut rng).is_err());
            assert_eq!(bowl.calls(), (0, 0));
        }
        let sampler = at_temperature(&Bowl::new(2, 5.0), 1.0, trajectory.clone());
        let mut long = state(array![1.0, 1.0, 1.0]);
        long.cur.val = f64::NAN;
        let err = sampler.try_step(&mut long, 0, &mut rng).unwrap_err();
        assert_eq!(err.to_string(), "expected length 2, found 3");
        // The gradient turns short at the start or inside the trajectory.
        for from in [0, 1, 2] {
            let bowl = Bowl::failing(2, 5.0, from, |dim| Array1::from_elem(dim - 1, f64::NAN));
            let sampler = at_temperature(&bowl, 1.0, trajectory.clone());
            let mut now = state(array![1.0, 1.0]);
            let err = sampler.try_step(&mut now, 0, &mut rng).unwrap_err();
            assert_eq!(err.to_string(), "expected length 2, found 1");
            assert_eq!(now.cur.pos, array![1.0, 1.0]);
        }
    }
    let short = Bowl::failing(2, 5.0, 7, |dim| Array1::zeros(dim - 1));
    let run = try_hmc_sa(short.clone(), short, 1.0, 0.1, 5, 1.0, 2, 5, 3, None);
    assert!(matches!(run, Err(InputError::Argument(_))));
}

#[test]
#[should_panic(expected = "the sampler stopped the run: expected length 2, found 1")]
fn an_unchecked_run_panics_with_the_error() {
    let short = Bowl::failing(2, 5.0, 7, |dim| Array1::zeros(dim - 1));
    let sampler = at_temperature(&short, 1.0, HmcTrajectory::leapfrog(0.1, 5, 1.0).unwrap());
    run_rs(sampler, &Constant(1.0), 2, 5, 3);
}

/// A start without a finite value or force is a rejection and the run goes
/// on. So is a fixed trajectory that meets a bad force on its way.
#[test]
fn a_point_without_a_finite_value_or_force_is_a_rejection() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(5);
    for trajectory in [
        HmcTrajectory::leapfrog(0.1, 4, 1.0).unwrap(),
        HmcTrajectory::omelyan(0.1, 4, 1.0).unwrap(),
        HmcTrajectory::no_u_turn(0.1, 4, 1.0).unwrap(),
    ] {
        let bowl = Bowl::new(2, 5.0);
        let sampler = at_temperature(&bowl, 1.0, trajectory.clone());
        let mut now = state(array![1.0, 1.0]);
        now.cur.val = f64::INFINITY;
        assert!(!sampler.try_step(&mut now, 0, &mut rng).unwrap());
        assert_eq!(bowl.calls(), (0, 0));

        let bowl = forceless_from(0);
        let sampler = at_temperature(&bowl, 1.0, trajectory);
        let mut now = state(array![1.0, 1.0]);
        assert!(!sampler.try_step(&mut now, 0, &mut rng).unwrap());
        assert_eq!(bowl.calls(), (0, 1));
        assert_eq!(now.cur.pos, array![1.0, 1.0]);
    }
    for (map, _) in MAPS {
        let bowl = forceless_from(2);
        let sampler = at_temperature(&bowl, 1.0, map(0.1, 4, 1.0).unwrap());
        let mut now = state(array![1.0, 1.0]);
        assert!(!sampler.try_step(&mut now, 0, &mut rng).unwrap());
        assert_eq!(bowl.calls(), (0, 3), "the first bad force ends it");
        assert_eq!(now.cur.pos, array![1.0, 1.0]);
    }
}

/// A bad force ends a no-U-turn tree, and the step keeps the point drawn from
/// the leaves before it. The first leaf is accepted nearly always here, so
/// half of the draws is a wide margin.
#[test]
fn a_tree_keeps_the_point_drawn_before_a_bad_force() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(5);
    let mut kept = 0;
    for _ in 0..100 {
        let bowl = forceless_from(2);
        let tree = HmcTrajectory::no_u_turn(0.1, 4, 1.0).unwrap();
        let sampler = at_temperature(&bowl, 1.0, tree);
        let mut now = state(array![1.0, 1.0]);
        let moved = sampler.try_step(&mut now, 0, &mut rng).unwrap();
        assert!(bowl.calls().1 <= 3, "the first bad force ends the tree");
        assert_eq!(moved, now.cur.pos != array![1.0, 1.0]);
        assert_eq!(now.cur.val, 0.5 * now.cur.pos.dot(&now.cur.pos));
        kept += usize::from(moved);
    }
    assert!(kept > 50, "{kept} of 100 trees kept a point");
}

#[test]
fn unusable_settings_fail_before_a_run() {
    let bad = [0.0, -0.1, f64::NAN, f64::INFINITY];
    for value in bad {
        for (map, _) in MAPS {
            assert!(map(value, 5, 1.0).is_err());
            assert!(map(0.1, 5, value).is_err());
        }
        assert!(HmcTrajectory::no_u_turn(value, 5, 1.0).is_err());
        assert!(HmcTrajectory::no_u_turn(0.1, 5, value).is_err());
    }
    for (map, _) in MAPS {
        assert!(map(0.1, 0, 1.0).is_err());
    }
    for depth in [0, 21] {
        let err = HmcTrajectory::no_u_turn(0.1, depth, 1.0).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!("max_depth must lie in 1..=20 (got {depth})")
        );
    }
    let trajectory = || HmcTrajectory::omelyan(0.1, 5, 1.0).unwrap();
    for q in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(trajectory().with_q(q).is_err());
    }
    let build = |dim, gradient_dim, trajectory| {
        let (obj, gradient) = (Bowl::new(dim, 1.0), Bowl::new(gradient_dim, 1.0));
        HmcSaSampler::new(obj, gradient, Constant(1.0), trajectory)
            .map(drop)
            .map_err(|err| err.to_string())
    };
    assert_eq!(build(2, 2, trajectory()), Ok(()));
    assert_eq!(
        build(2, 3, trajectory()),
        Err("the gradient has dimension 3 but the objective has 2".into())
    );
    for dim in [1, 2, 3, 7, 24] {
        let q_max = 1.0 + 2.0 / dim as f64;
        let err = build(dim, dim, trajectory().with_q(q_max).unwrap()).unwrap_err();
        assert!(err.contains("requires q < 1 + 2/dim"), "{err}");
        let below = trajectory().with_q(q_max - 1e-6).unwrap();
        assert_eq!(build(dim, dim, below), Ok(()));
        // An index at or below one is the Gaussian in every dimension.
        for q in [-3.0, 1.0, 1.0 + 1e-10] {
            assert_eq!(build(dim, dim, trajectory().with_q(q).unwrap()), Ok(()));
        }
    }
    let sampler = || at_temperature(&Bowl::new(2, 1.0), 1.0, trajectory());
    assert!(sampler().with_initial_pos(array![0.0]).is_err());
    assert!(sampler().with_initial_pos(array![0.0, f64::NAN]).is_err());
}
