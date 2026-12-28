// Copyright (c) anneal developers
//! The `try_` form of each driver returns an error value for a bad box, a bad
//! start, a number out of range and a count that no machine can hold. On good
//! input it does what the plain form does.

use anneal_core::bias::{BasinBias, Bias, SortedPairs};
use anneal_core::methods::box_hopping::{BoxCoverageConfig, BoxEscape, GleEscapeConfig};
use anneal_core::methods::cluster_hopping::{Config, Ledger};
use anneal_core::methods::ensemble::HistoryMode;
use anneal_core::methods::minima_hopping::HistoryMembership;
use anneal_core::methods::tric_opt::TricOpt;
use anneal_core::methods::warm_lbfgs::WarmLbfgs;
use anneal_core::methods::{PilotPrior, PortfolioEnsembleConfig, PortfolioPolicy};
use anneal_core::soap::SoapSpec;
use anneal_core::{BoxEnsembleConfig, History, InputError, OsaAccept};
use eindir_core::{Bounds, Gradient, Objective};
use ndarray::{Array1, ArrayView1, array};
use rand::SeedableRng;
use rand::rngs::StdRng;

const BUDGET: usize = 400;
const HUGE: usize = 1 << 63;
const NOT_FINITE: [f64; 3] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

#[derive(Clone)]
struct Bowl {
    bounds: Bounds<f64>,
}

impl Bowl {
    /// Build without `Bounds::new`, which panics on some of the boxes below.
    fn on(low: Vec<f64>, high: Vec<f64>) -> Self {
        let mut bounds = Bounds::new(array![0.0], array![1.0], 1e-9);
        bounds.dims = low.len();
        bounds.low = low.into();
        bounds.high = high.into();
        Self { bounds }
    }

    fn good() -> Self {
        Self::on(vec![-2.0, -1.0], vec![2.0, 3.0])
    }
}

impl Objective<f64> for Bowl {
    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        x.iter().map(|v| (v - 0.5) * (v - 0.5)).sum()
    }
    fn dim(&self) -> usize {
        self.bounds.dims
    }
    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }
}

impl Gradient<f64> for Bowl {
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        x.mapv(|v| 2.0 * (v - 0.5))
    }
    fn dim(&self) -> usize {
        self.bounds.dims
    }
}

type Outcome = Result<f64, InputError>;
type Start = Option<Array1<f64>>;

struct Driver {
    name: &'static str,
    /// An axis with `low == high` is allowed.
    fixed_axes: bool,
    /// Whether the driver takes a start.
    starts: bool,
    checked: fn(Bowl, Start) -> Outcome,
    plain: fn(Bowl, Start) -> f64,
}

fn view(x: &Start) -> Option<ArrayView1<'_, f64>> {
    x.as_ref().map(|x| x.view())
}

fn best(history: History) -> f64 {
    history.best.val
}

fn rng() -> StdRng {
    StdRng::seed_from_u64(3)
}

fn ensemble() -> BoxEnsembleConfig {
    BoxEnsembleConfig {
        replicas: 2,
        budget: BUDGET,
        ..BoxEnsembleConfig::default()
    }
}

fn portfolios() -> PortfolioEnsembleConfig {
    PortfolioEnsembleConfig {
        replicas: 2,
        budget: BUDGET,
        ..PortfolioEnsembleConfig::default()
    }
}

/// One row for each driver that searches the box of its objective.
fn drivers() -> Vec<Driver> {
    use anneal_core::methods as m;
    use anneal_core::variant as v;
    macro_rules! driver {
        ($name:literal, fixed: $fixed:literal, starts: $starts:literal,
         $checked:expr, $plain:expr $(,)?) => {
            Driver {
                name: $name,
                fixed_axes: $fixed,
                starts: $starts,
                checked: $checked,
                plain: $plain,
            }
        };
    }
    vec![
        driver!(
            "boltzmann_in_box",
            fixed: false,
            starts: true,
            |o, x| anneal_core::try_run_rs_variant_from(
                anneal_core::try_boltzmann_in_box(o, 1.0, 0.5)?, 4, 20, 1, x, None,
            ).map(best),
            |o, x| best(anneal_core::run_rs_variant_from(
                v::boltzmann_in_box(o, 1.0, 0.5).unwrap(), 4, 20, 1, x, None,
            )),
        ),
        driver!(
            "fast_in_box",
            fixed: false,
            starts: true,
            |o, x| anneal_core::try_run_rs_variant_from(
                anneal_core::try_fast_in_box(o, 1.0, 0.5)?, 4, 20, 1, x, None,
            ).map(best),
            |o, x| best(anneal_core::run_rs_variant_from(
                v::fast_in_box(o, 1.0, 0.5).unwrap(), 4, 20, 1, x, None,
            )),
        ),
        driver!(
            "gsa_in_box",
            fixed: true,
            starts: true,
            |o, x| anneal_core::try_run_rs_qmc_variant_from(
                anneal_core::try_gsa_in_box(o, 1.0, 2.6, 1.7)?, 2, 4, 20, 1, x, None,
            ).map(best),
            |o, x| best(anneal_core::run_rs_qmc_variant_from(
                v::gsa_in_box(o, 1.0, 2.6, 1.7).unwrap(), 2, 4, 20, 1, x, None,
            )),
        ),
        driver!(
            "projected_gradient_polish",
            fixed: true,
            starts: true,
            |o, x| anneal_core::try_projected_gradient_polish(
                &o, &o, x.unwrap_or_else(|| o.bounds.low.clone()), 50, 0.1, 1e-8,
            ).map(|r| r.best_val),
            |o, x| anneal_core::projected_gradient_polish(
                &o, &o, x.unwrap_or_else(|| o.bounds.low.clone()), 50, 0.1, 1e-8,
            ).best_val,
        ),
        driver!(
            "qmc_projected_gradient_polish",
            fixed: true,
            starts: false,
            |o, _| anneal_core::try_qmc_projected_gradient_polish(
                &o, &o, 4, 20, 1, 0.1, 1e-8, 2,
            ).map(|r| r.best_val),
            |o, _| anneal_core::qmc_projected_gradient_polish(
                &o, &o, 4, 20, 1, 0.1, 1e-8, 2,
            ).best_val,
        ),
        driver!(
            "shifted_qmc_projected_gradient_polish",
            fixed: true,
            starts: false,
            |o, _| anneal_core::try_shifted_qmc_projected_gradient_polish(
                &o, &o, 4, 20, 1, 2, 0.1, 1e-8, 2,
            ).map(|r| r.best_val),
            |o, _| anneal_core::shifted_qmc_projected_gradient_polish(
                &o, &o, 4, 20, 1, 2, 0.1, 1e-8, 2,
            ).best_val,
        ),
        driver!(
            "qmc_best1bin_scout",
            fixed: true,
            starts: false,
            |o, _| anneal_core::try_qmc_best1bin_scout(&o, BUDGET, 1, 8, 0.4, 0.5, 0.9)
                .map(|r| r.best_val),
            |o, _| anneal_core::qmc_best1bin_scout(&o, BUDGET, 1, 8, 0.4, 0.5, 0.9).best_val,
        ),
        driver!(
            "qmc_gsa_global_search",
            fixed: false,
            starts: false,
            |o, _| anneal_core::try_qmc_gsa_global_search(&o, BUDGET, 1, 3, 1.0, 2.6, 1.7)
                .map(|r| r.best_val),
            |o, _| anneal_core::qmc_gsa_global_search(&o, BUDGET, 1, 3, 1.0, 2.6, 1.7).best_val,
        ),
        driver!(
            "qmc_gsa_global_search_from",
            fixed: false,
            starts: true,
            |o, x| anneal_core::try_qmc_gsa_global_search_from(
                &o, BUDGET, 1, 3, 1.0, 2.6, 1.7, view(&x),
            ).map(|r| r.best_val),
            |o, x| anneal_core::qmc_gsa_global_search_from(
                &o, BUDGET, 1, 3, 1.0, 2.6, 1.7, view(&x),
            ).best_val,
        ),
        driver!(
            "qmc_trust_region_poll",
            fixed: true,
            starts: true,
            |o, x| anneal_core::try_qmc_trust_region_poll(
                &o, x.unwrap_or_else(|| o.bounds.low.clone()), 60, 1, 0.2, 2, 8,
            ).map(|r| r.best_val),
            |o, x| anneal_core::qmc_trust_region_poll(
                &o, x.unwrap_or_else(|| o.bounds.low.clone()), 60, 1, 0.2, 2, 8,
            ).best_val,
        ),
        driver!(
            "additive_independence_sa",
            fixed: true,
            starts: false,
            |o, _| anneal_core::try_additive_independence_sa(&o, 1, BUDGET, 4, 64, 0.2, 4, 128)
                .map(|r| r.best_val),
            |o, _| m::additive_independence_sa(&o, 1, BUDGET, 4, 64, 0.2, 4, 128).best_val,
        ),
        driver!(
            "gle_langevin_sa",
            fixed: true,
            starts: true,
            |o, x| anneal_core::try_gle_langevin_sa(&o, &o, 1, BUDGET, 1.0, 0.1, 4, x)
                .map(|r| r.best_val),
            |o, x| m::gle_langevin_sa(&o, &o, 1, BUDGET, 1.0, 0.1, 4, x).best_val,
        ),
        driver!(
            "gle_langevin_adaptive_sa",
            fixed: true,
            starts: true,
            |o, x| anneal_core::try_gle_langevin_adaptive_sa(&o, &o, 1, BUDGET, 0.1, 4, x)
                .map(|r| r.best_val),
            |o, x| m::gle_langevin_adaptive_sa(&o, &o, 1, BUDGET, 0.1, 4, x).best_val,
        ),
        driver!(
            "gle_langevin_preconditioned_sa",
            fixed: true,
            starts: true,
            |o, x| anneal_core::try_gle_langevin_preconditioned_sa(
                &o, &o, 1, BUDGET, 0.1, 4, x, Some(8),
            ).map(|r| r.best_val),
            |o, x| m::gle_langevin_preconditioned_sa(
                &o, &o, 1, BUDGET, 0.1, 4, x, Some(8),
            ).best_val,
        ),
        driver!(
            "estimate_gle_omega0",
            fixed: true,
            starts: false,
            |o, _| anneal_core::try_estimate_gle_omega0(&o, &o),
            |o, _| m::estimate_gle_omega0(&o, &o),
        ),
        driver!(
            "hmc_sa",
            fixed: false,
            starts: true,
            |o, x| anneal_core::try_hmc_sa(o.clone(), o, 1.0, 0.1, 5, 1.0, 4, 10, 1, x).map(best),
            |o, x| {
                use anneal_core::hmc::{GaussianMomentum, HmcSaSampler, OmelyanIntegrator};
                let cool = anneal_core::cool::LogCool::new(1.0, 2.0);
                let mut sampler = HmcSaSampler::with_momentum(
                    o.clone(), o, cool.clone(), GaussianMomentum,
                    OmelyanIntegrator::new(0.1, 5, 1.0),
                );
                if let Some(x) = x {
                    sampler = sampler.with_initial_pos(x);
                }
                best(anneal_core::run_rs(sampler, &cool, 4, 10, 1))
            },
        ),
        driver!(
            "run_dmc_population_seeded",
            fixed: false,
            starts: true,
            |o, x| anneal_core::try_run_dmc_population_seeded(
                &o, Some(&o), BUDGET, 1, 8, 5, 1.0, view(&x), &mut rng(),
            ).map(|r| r.best_val),
            |o, x| m::dmc_population::run_dmc_population_seeded(
                &o, Some(&o), BUDGET, 1, 8, 5, 1.0, view(&x), &mut rng(),
            ).best_val,
        ),
        driver!(
            "dmc_population_optimize",
            fixed: false,
            starts: false,
            |o, _| anneal_core::try_dmc_population_optimize(&o, Some(&o), BUDGET, 1)
                .map(|r| r.best_val),
            |o, _| m::dmc_population_optimize(&o, Some(&o), BUDGET, 1).best_val,
        ),
        driver!(
            "gpmd_optimize",
            fixed: false,
            starts: true,
            |o, x| anneal_core::try_gpmd_optimize(&o, Some(&o), BUDGET, 1, view(&x))
                .map(|r| r.best_val),
            |o, x| m::gpmd_optimize(&o, Some(&o), BUDGET, 1, view(&x)).best_val,
        ),
        driver!(
            "amsa_optimize",
            fixed: false,
            starts: true,
            |o, x| anneal_core::try_amsa_optimize(&o, Some(&o), BUDGET, 1, view(&x))
                .map(|r| r.best_val),
            |o, x| m::amsa_optimize(&o, Some(&o), BUDGET, 1, view(&x)).best_val,
        ),
        driver!(
            "bfwt_optimize",
            fixed: false,
            starts: true,
            |o, x| anneal_core::try_bfwt_optimize(&o, Some(&o), BUDGET, 1, 1.0, view(&x))
                .map(|r| r.best_val),
            |o, x| m::bfwt_optimize(&o, Some(&o), BUDGET, 1, 1.0, view(&x)).best_val,
        ),
        driver!(
            "box_ensemble_optimize",
            fixed: true,
            starts: true,
            |o, x| anneal_core::try_box_ensemble_optimize(&o, &o, 1, view(&x), &ensemble())
                .map(|r| r.best_val),
            |o, x| m::box_ensemble_optimize(&o, &o, 1, view(&x), &ensemble()).best_val,
        ),
        driver!(
            "box_ensemble_optimize_with_coverage",
            fixed: true,
            starts: true,
            |o, x| anneal_core::try_box_ensemble_optimize_with_coverage(
                &o, &o, 1, view(&x), &ensemble(), &BoxCoverageConfig::default(),
            ).map(|r| r.best_val),
            |o, x| m::box_ensemble_optimize_with_coverage(
                &o, &o, 1, view(&x), &ensemble(), &BoxCoverageConfig::default(),
            ).best_val,
        ),
        driver!(
            "ensemble_hop_optimize",
            fixed: true,
            starts: true,
            |o, x| anneal_core::try_ensemble_hop_optimize(
                &o, Some(&o), 1, view(&x), BUDGET, 2,
                HistoryMode::Shared, HistoryMembership::Accepted,
            ).map(|r| r.best_val),
            |o, x| m::ensemble_hop_optimize(
                &o, Some(&o), 1, view(&x), BUDGET, 2,
                HistoryMode::Shared, HistoryMembership::Accepted,
            ).best_val,
        ),
        driver!(
            "ensemble_hop_optimize_with_config",
            fixed: true,
            starts: true,
            |o, x| anneal_core::try_ensemble_hop_optimize_with_config(
                &o, Some(&o), 1, view(&x), &ensemble(), &BoxCoverageConfig::default(),
            ).map(|r| r.best_val),
            |o, x| m::ensemble_hop_optimize_with_config(
                &o, Some(&o), 1, view(&x), &ensemble(), &BoxCoverageConfig::default(),
            ).best_val,
        ),
        driver!(
            "portfolio_optimize_from",
            fixed: false,
            starts: true,
            |o, x| anneal_core::try_portfolio_optimize_from(
                &o, Some(&o), BUDGET, 1, None, PortfolioPolicy::Auto, view(&x),
            ).map(|r| r.best_val),
            |o, x| m::portfolio_optimize_from(
                &o, Some(&o), BUDGET, 1, None, PortfolioPolicy::Auto, view(&x),
            ).best_val,
        ),
        driver!(
            "portfolio_ensemble_optimize",
            fixed: false,
            starts: true,
            |o, x| anneal_core::try_portfolio_ensemble_optimize(
                &o, Some(&o), 1, view(&x), &portfolios(),
            ).map(|r| r.best_val),
            |o, x| m::portfolio_ensemble_optimize(
                &o, Some(&o), 1, view(&x), &portfolios(),
            ).best_val,
        ),
    ]
}

fn is_argument<T>(outcome: Result<T, InputError>) -> bool {
    matches!(outcome, Err(InputError::Argument(_)))
}

fn is_memory<T>(outcome: Result<T, InputError>) -> bool {
    matches!(outcome, Err(InputError::Memory(_)))
}

#[test]
fn a_good_call_gives_what_the_plain_form_gives() {
    for d in drivers() {
        let starts = if d.starts {
            vec![None, Some(array![1.0, 1.5])]
        } else {
            vec![None]
        };
        for start in starts {
            let checked = (d.checked)(Bowl::good(), start.clone());
            let checked = checked.unwrap_or_else(|e| panic!("{} refused: {e}", d.name));
            let plain = (d.plain)(Bowl::good(), start);
            assert_eq!(checked.to_bits(), plain.to_bits(), "{}", d.name);
        }
    }
}

#[test]
fn a_bad_box_is_an_error_value() {
    let bad = [
        (vec![2.0, -1.0], vec![-2.0, 3.0]),
        (vec![f64::NAN, -1.0], vec![2.0, 3.0]),
        (vec![-2.0, -1.0], vec![f64::INFINITY, 3.0]),
        (vec![f64::NEG_INFINITY, -1.0], vec![2.0, 3.0]),
        (vec![-1e308, -1.0], vec![1e308, 3.0]),
        (vec![], vec![]),
        (vec![-2.0], vec![2.0, 3.0]),
    ];
    for d in drivers() {
        for (low, high) in &bad {
            let outcome = (d.checked)(Bowl::on(low.clone(), high.clone()), None);
            assert!(
                matches!(outcome, Err(InputError::Bounds(_))),
                "{} on {low:?} {high:?}: {outcome:?}",
                d.name
            );
        }
        let flat = (d.checked)(Bowl::on(vec![-2.0, 1.0], vec![2.0, 1.0]), None);
        assert_eq!(flat.is_ok(), d.fixed_axes, "{}: {flat:?}", d.name);
    }
}

#[test]
fn a_bad_start_is_an_error_value() {
    for d in drivers().into_iter().filter(|d| d.starts) {
        for bad in NOT_FINITE {
            let outcome = (d.checked)(Bowl::good(), Some(array![0.0, bad]));
            assert!(is_argument(outcome), "{} from {bad}", d.name);
        }
        for start in [array![0.0], array![0.0, 0.0, 0.0]] {
            let outcome = (d.checked)(Bowl::good(), Some(start));
            assert!(is_argument(outcome), "{}", d.name);
        }
    }
}

#[test]
fn numbers_out_of_range_are_error_values() {
    let o = Bowl::good();
    for bad in [f64::NAN, f64::INFINITY, -1.0] {
        let refused = [
            anneal_core::try_boltzmann_in_box(o.clone(), bad, 0.5).is_err(),
            anneal_core::try_boltzmann_in_box(o.clone(), 1.0, bad).is_err(),
            anneal_core::try_fast_in_box(o.clone(), bad, 0.5).is_err(),
            anneal_core::try_fast_in_box(o.clone(), 1.0, bad).is_err(),
            anneal_core::try_gsa_in_box(o.clone(), bad, 2.6, 1.7).is_err(),
            anneal_core::try_gsa_in_box(o.clone(), 1.0, bad, 1.7).is_err(),
            anneal_core::try_projected_gradient_polish(&o, &o, array![0.0, 0.0], 9, bad, 0.0)
                .is_err(),
            anneal_core::try_projected_gradient_polish(&o, &o, array![0.0, 0.0], 9, 0.1, bad)
                .is_err(),
            anneal_core::try_qmc_projected_gradient_polish(&o, &o, 2, 9, 1, bad, 0.0, 1).is_err(),
            anneal_core::try_shifted_qmc_projected_gradient_polish(&o, &o, 2, 9, 1, 1, bad, 0.0, 1)
                .is_err(),
            anneal_core::try_qmc_best1bin_scout(&o, 40, 1, 8, bad, 0.5, 0.9).is_err(),
            anneal_core::try_qmc_best1bin_scout(&o, 40, 1, 8, 0.4, bad, 0.9).is_err(),
            anneal_core::try_qmc_best1bin_scout(&o, 40, 1, 8, 0.4, 0.5, bad).is_err(),
            anneal_core::try_qmc_gsa_global_search(&o, 40, 1, 2, bad, 2.6, 1.7).is_err(),
            anneal_core::try_qmc_gsa_global_search(&o, 40, 1, 2, 1.0, bad, 1.7).is_err(),
            anneal_core::try_qmc_trust_region_poll(&o, array![0.0, 0.0], 9, 1, bad, 1, 4).is_err(),
            anneal_core::try_additive_independence_sa(&o, 1, 99, 4, 64, bad, 2, 32).is_err(),
            anneal_core::try_gle_langevin_sa(&o, &o, 1, 40, bad, 0.1, 2, None).is_err(),
            anneal_core::try_gle_langevin_sa(&o, &o, 1, 40, 1.0, bad, 2, None).is_err(),
            anneal_core::try_gle_langevin_adaptive_sa(&o, &o, 1, 40, bad, 2, None).is_err(),
            anneal_core::try_gle_langevin_preconditioned_sa(&o, &o, 1, 40, bad, 2, None, None)
                .is_err(),
            anneal_core::try_hmc_sa(o.clone(), o.clone(), bad, 0.1, 5, 1.0, 2, 2, 1, None).is_err(),
            anneal_core::try_hmc_sa(o.clone(), o.clone(), 1.0, bad, 5, 1.0, 2, 2, 1, None).is_err(),
            anneal_core::try_run_dmc_population_seeded(
                &o,
                Some(&o),
                40,
                1,
                4,
                5,
                bad,
                None,
                &mut rng(),
            )
            .is_err(),
            anneal_core::try_portfolio_optimize_from(
                &o,
                Some(&o),
                40,
                1,
                Some(bad),
                PortfolioPolicy::Auto,
                None,
            )
            .is_err(),
        ];
        let accepted = refused.iter().position(|refused| !refused);
        assert_eq!(accepted, None, "a call in the list above took {bad}");
    }
    for q_a in NOT_FINITE {
        assert!(anneal_core::try_gsa_in_box(o.clone(), 1.0, 2.6, q_a).is_err());
        assert!(anneal_core::try_qmc_gsa_global_search(&o, 40, 1, 2, 1.0, 2.6, q_a).is_err());
        assert!(anneal_core::try_bfwt_optimize(&o, Some(&o), 40, 1, q_a, None).is_err());
    }
    // q-Gaussian momenta have no finite variance from `1 + 2 / dim` on.
    let tail = anneal_core::try_hmc_sa(o.clone(), o, 1.0, 0.1, 5, 2.0, 2, 2, 1, None);
    assert!(is_argument(tail));
}

#[test]
fn an_empty_budget_or_count_is_an_error_value() {
    let o = Bowl::good();
    let x = || array![0.0, 0.0];
    let variant = || anneal_core::try_boltzmann_in_box(o.clone(), 1.0, 0.5).unwrap();
    assert!(is_argument(anneal_core::try_run_rs_variant_from(
        variant(),
        2,
        2,
        1,
        None,
        Some(0)
    )));
    assert!(is_argument(anneal_core::try_run_rs_qmc_variant_from(
        variant(),
        0,
        2,
        2,
        1,
        None,
        None
    )));
    assert!(is_argument(anneal_core::try_projected_gradient_polish(
        &o,
        &o,
        x(),
        0,
        0.1,
        0.0
    )));
    assert!(is_argument(anneal_core::try_qmc_projected_gradient_polish(
        &o, &o, 0, 9, 1, 0.1, 0.0, 1
    )));
    assert!(is_argument(anneal_core::try_qmc_best1bin_scout(
        &o, 4, 1, 8, 0.4, 0.5, 0.9
    )));
    assert!(is_argument(anneal_core::try_qmc_gsa_global_search(
        &o, 40, 1, 0, 1.0, 2.6, 1.7
    )));
    assert!(is_argument(anneal_core::try_qmc_trust_region_poll(
        &o,
        x(),
        9,
        1,
        0.2,
        0,
        4
    )));
    assert!(is_argument(anneal_core::try_additive_independence_sa(
        &o, 1, 0, 4, 64, 0.2, 2, 32
    )));
    assert!(is_argument(anneal_core::try_gle_langevin_sa(
        &o, &o, 1, 0, 1.0, 0.1, 2, None
    )));
    assert!(is_argument(anneal_core::try_dmc_population_optimize(
        &o,
        Some(&o),
        0,
        1
    )));
    assert!(is_argument(anneal_core::try_gpmd_optimize(
        &o,
        Some(&o),
        0,
        1,
        None
    )));
    assert!(is_argument(anneal_core::try_amsa_optimize(
        &o,
        Some(&o),
        0,
        1,
        None
    )));
    assert!(is_argument(anneal_core::try_bfwt_optimize(
        &o,
        Some(&o),
        0,
        1,
        1.0,
        None
    )));
    for config in [
        BoxEnsembleConfig {
            budget: 0,
            ..ensemble()
        },
        BoxEnsembleConfig {
            replicas: 0,
            ..ensemble()
        },
        BoxEnsembleConfig {
            identity_tol: f64::NAN,
            ..ensemble()
        },
        BoxEnsembleConfig {
            escape: BoxEscape::Langevin(GleEscapeConfig {
                steps: 0,
                ..GleEscapeConfig::default()
            }),
            ..ensemble()
        },
    ] {
        assert!(is_argument(config.check()));
        assert!(is_argument(anneal_core::try_box_ensemble_optimize(
            &o, &o, 1, None, &config
        )));
    }
    let coverage = BoxCoverageConfig {
        radius: f64::NAN,
        ..BoxCoverageConfig::default()
    };
    assert!(is_argument(coverage.check()));
    assert!(is_argument(
        anneal_core::try_box_ensemble_optimize_with_coverage(
            &o,
            &o,
            1,
            None,
            &ensemble(),
            &coverage
        )
    ));
    for config in [
        PortfolioEnsembleConfig {
            budget: 0,
            ..portfolios()
        },
        PortfolioEnsembleConfig {
            replicas: 0,
            ..portfolios()
        },
        PortfolioEnsembleConfig {
            coverage,
            ..portfolios()
        },
    ] {
        assert!(is_argument(anneal_core::try_portfolio_ensemble_optimize(
            &o,
            Some(&o),
            1,
            None,
            &config
        )));
    }
}

/// The plain forms panic with a capacity overflow or abort the process here.
#[test]
fn a_count_no_machine_can_hold_is_an_error_value() {
    let o = Bowl::good();
    let bounds = o.bounds();
    for huge in [HUGE, usize::MAX, 1 << 60] {
        assert!(is_memory(anneal_core::try_low_discrepancy_points(
            bounds, huge, 1
        )));
        assert!(is_memory(anneal_core::try_pilot_draws_qmc(
            &PilotPrior::default(),
            huge,
            1
        )));
        assert!(is_memory(anneal_core::try_additive_independence_sa(
            &o, 1, huge, 4, 64, 0.2, 2, huge
        )));
        assert!(is_memory(anneal_core::try_additive_independence_sa(
            &o,
            1,
            usize::MAX,
            huge,
            64,
            0.2,
            2,
            32
        )));
        assert!(is_memory(anneal_core::try_additive_independence_sa(
            &o, 1, 99, 4, huge, 0.2, 2, 32
        )));
        assert!(is_memory(anneal_core::try_qmc_projected_gradient_polish(
            &o, &o, huge, 9, 1, 0.1, 0.0, 1
        )));
        assert!(is_memory(anneal_core::try_qmc_best1bin_scout(
            &o, huge, 1, huge, 0.4, 0.5, 0.9
        )));
    }
}

/// A budget is only a cap: no driver may reserve memory for all of it.
#[test]
fn a_huge_budget_with_a_short_schedule_runs() {
    let o = Bowl::good();
    let variant = anneal_core::try_boltzmann_in_box(o.clone(), 1.0, 0.5).unwrap();
    let run = anneal_core::try_run_rs_variant_from(variant, HUGE, 2, 1, None, Some(5));
    assert!(run.unwrap().best.val.is_finite());
    let polished =
        anneal_core::try_projected_gradient_polish(&o, &o, array![0.0, 0.0], HUGE, 0.1, 1e-6);
    assert!(polished.unwrap().best_val < 1e-6);
}

#[test]
fn a_stop_threshold_that_is_not_finite_keeps_the_old_one() {
    let mut ledger = Ledger::new(10);
    ledger.try_stop_below(-1.0).unwrap();
    for bad in NOT_FINITE {
        assert!(is_argument(ledger.try_stop_below(bad)));
        assert_eq!(ledger.target(), Some(-1.0));
    }
}

#[test]
fn molecule_groups_out_of_order_are_an_error_value() {
    let bad: [&[Vec<usize>]; 4] = [
        &[vec![0, 2, 1]],
        &[vec![0, 0, 1]],
        &[vec![]],
        &[vec![0, 1, 3]],
    ];
    for groups in bad {
        let species = vec![8, 1, 1];
        assert!(Config::try_for_molecular(species.clone(), groups.to_vec(), 1.0).is_err());
        assert!(Config::try_recommended_molecular(species, groups.to_vec(), 1.0).is_err());
    }
    let good = vec![vec![0, 1, 2]];
    assert!(Config::try_for_molecular(vec![8, 1, 1], good.clone(), 1.0).is_ok());
    for scale in [f64::NAN, f64::INFINITY, 0.0] {
        assert!(Config::try_for_molecular(vec![8, 1, 1], good.clone(), scale).is_err());
    }
    assert!(Config::try_for_molecular(vec![], vec![], 1.0).is_err());
}

#[test]
fn a_basin_bias_refuses_what_it_cannot_store() {
    assert!(is_argument(SortedPairs::try_new(1)));
    let spectrum = SortedPairs::try_new(2).unwrap();
    assert!(is_argument(
        spectrum.try_describe(Array1::<f64>::zeros(5).view())
    ));
    for bad in NOT_FINITE {
        assert!(BasinBias::try_new(spectrum, bad, 0.25, 5.0).is_err());
        assert!(BasinBias::try_new(spectrum, 0.1, bad, 5.0).is_err());
        assert!(BasinBias::try_new(spectrum, 0.1, 0.25, bad).is_err());
    }
    let mut bias = BasinBias::try_new(spectrum, 0.1, 0.25, 5.0).unwrap();
    let seen = spectrum
        .try_describe(array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0].view())
        .unwrap();
    assert!(is_argument(bias.try_deposit(seen.view(), f64::NAN)));
    assert!(is_argument(bias.try_set_height(f64::NAN)));
    assert!(is_argument(bias.try_set_merge_radius(0.0)));
    assert_eq!(bias.potential(seen.view()), 0.0);
    bias.try_deposit(seen.view(), 1.0).unwrap();
    assert!(bias.potential(seen.view()) > 0.0);
}

#[test]
fn a_quench_refuses_a_start_that_is_not_finite() {
    let bowl = |x: ArrayView1<f64>| Some((x.dot(&x), x.mapv(|v| 2.0 * v)));
    for bad in NOT_FINITE {
        let start = array![0.0, 0.0, bad];
        assert!(is_argument(WarmLbfgs::default().try_minimize(
            start.view(),
            9,
            bowl
        )));
        assert!(is_argument(TricOpt::new(vec![1]).try_minimize(
            start.view(),
            9,
            bowl
        )));
    }
    let short = array![0.0, 0.0, 0.0];
    assert!(is_argument(TricOpt::new(vec![1, 1]).try_minimize(
        short.view(),
        9,
        bowl
    )));
}

#[test]
fn an_acceptance_estimate_needs_numbers() {
    let rule = OsaAccept::default();
    for (delta, temp, sigma, trials) in [
        (f64::NAN, 1.0, 1.0, 9),
        (0.1, f64::NAN, 1.0, 9),
        (0.1, 0.0, 1.0, 9),
        (0.1, 1.0, f64::NAN, 9),
        (0.1, 1.0, 1.0, 0),
    ] {
        assert!(is_argument(rule.try_acceptance_rate(
            delta,
            temp,
            sigma,
            trials,
            &mut rng()
        )));
    }
    assert!(
        rule.try_acceptance_rate(0.1, 1.0, 1.0, 9, &mut rng())
            .is_ok()
    );
}

#[test]
fn a_descriptor_needs_a_radial_function() {
    let spec = SoapSpec::default();
    assert!(spec.check().is_ok());
    assert!(is_argument(SoapSpec { n_max: 0, ..spec }.check()));
    assert!(is_memory(
        SoapSpec {
            n_max: HUGE,
            ..spec
        }
        .check()
    ));
    assert!(is_memory(
        SoapSpec {
            l_max: HUGE,
            ..spec
        }
        .check()
    ));
    for rcut_nn in [f64::NAN, f64::INFINITY, 0.0] {
        assert!(is_argument(SoapSpec { rcut_nn, ..spec }.check()));
    }
}
