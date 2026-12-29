//! Box-constrained search, split on whether a gradient exists.
//!
//! * [`box_ensemble_optimize`] requires a gradient: propose, quench, and
//!   update descriptor-space coverage independently of minimum certificates.
//! * [`box_values_ensemble_optimize`] is the same replica/coverage path
//!   without a user gradient: kick, budgeted scalar quasi-Newton refinement,
//!   optional finite-difference certificate. [`crate::methods::minima_hopping::MinimumHistory`] only admits
//!   a point when that certificate is flat; coverage does not require one.
//! * The explicit `*_with_coverage` entry points separate coverage sharing
//!   from the optional [`crate::methods::minima_hopping::HistoryHook`] and certified-minimum ledger.
//!   [`ensemble_hop_optimize`] uses the values-only portfolio for one
//!   replica without a gradient.
//! * [`ensemble_hop_optimize_with_config`] selects either box engine from
//!   the gradient capability while retaining explicit escape and coverage.
//!
//! A box is not a point set. Cluster
//! [`crate::methods::cluster_hopping::Config::recommended`] does not apply.
//! Never a third history table.

use std::sync::Mutex;

use eindir_core::{Bounds, Gradient, Objective};
use ndarray::{Array1, ArrayView1};
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};

use crate::descriptor_space::DescriptorGeometry;
use crate::error::InputError;
use crate::input;
use crate::methods::ensemble::HistoryMode;
use crate::methods::gle_langevin::{GleNoise, LangevinStepper};
use crate::methods::local_polish::{
    LocalPolishResult, projected_gradient, projected_gradient_polish,
};
use crate::methods::minima_hopping::{
    EscapeFeedback, HistoryHook, HistoryMembership, HistoryReport, MinimumHistory,
    SharedDesignHistory, SharedVisitPolicy,
};
use crate::movekernel::reflect_into_box;
use crate::pes_exploration::{ExactStructureWitness, StructureContext};

pub(crate) mod coverage;
mod free_coordinates;
mod repulsion;
mod temperature;
use coverage::Coverage;
pub use coverage::{BoxCoverageConfig, CoverageDecisionStats, CoverageStats};
use temperature::{FirstEvaluation, Temperatures};

#[cfg(feature = "history-nng")]
use crate::history_nng::{HistoryNngClient, HistoryNngServer};

/// Relative max-norm that identifies two quenched points as one minimum.
pub const IDENTITY_TOL: f64 = 1e-3;
/// Starting Gaussian scale, matching the portfolio hop arm.
const STEP0: f64 = 0.25;
/// Floor on the per-hop quench so a hop is more than a single evaluation.
const MIN_QUENCH: usize = 8;

/// Gradient-driven escape segment within an existing box hop chain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GleEscapeConfig {
    /// Maximum integration steps per escape, shortened to reserve quench work.
    pub steps: usize,
    /// Lower frequency of the colored-noise fit; also sets the common timestep cap.
    pub omega0: f64,
    /// Requested integration timestep, not physical elapsed time.
    pub dt: f64,
    /// Colored extended-state noise or a scalar-white control.
    pub noise: GleNoise,
}

impl Default for GleEscapeConfig {
    fn default() -> Self {
        Self {
            steps: 16,
            omega0: 0.2,
            dt: 0.01,
            noise: GleNoise::Colored,
        }
    }
}

impl GleEscapeConfig {
    /// Refuse settings that no escape can run: no `steps`, or an `omega0`,
    /// `dt` or friction that is not finite and positive.
    pub fn check(self) -> Result<(), InputError> {
        input::at_least("Langevin escape steps", self.steps, 1)?;
        crate::methods::gle_langevin::check_omega0(self.omega0)?;
        input::positive("dt", self.dt)?;
        self.noise.check()
    }
}

/// Proposal mechanism; all choices retain the same quench and history path.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum BoxEscape {
    /// Reflected Gaussian kick, without force work in the proposal.
    #[default]
    Gaussian,
    /// Persistent Langevin noise with caller-owned positions and fresh launch forces.
    Langevin(GleEscapeConfig),
}

impl BoxEscape {
    fn feedback(self) -> EscapeFeedback {
        let mut feedback = EscapeFeedback::new(1.0, 0.1);
        if matches!(self, Self::Langevin(_)) {
            // Langevin's base temperature is calibrated from raw excursions.
            // Novelty relaxes a return boost without undercutting that scale.
            feedback.escape_floor = 1.0;
        }
        feedback
    }
}

/// Configuration for one communicating-chain box ensemble.
#[derive(Debug, Clone, PartialEq)]
pub struct BoxEnsembleConfig {
    /// Chains that divide the aggregate budget.
    pub replicas: usize,
    /// Combined objective and gradient work units.
    pub budget: usize,
    /// Whether replicas share one history, keep a private one, or none.
    pub history: HistoryMode,
    /// Which visits count as known under the hook.
    pub membership: HistoryMembership,
    /// Scaled max-norm that identifies two quenched points.
    pub identity_tol: f64,
    /// Foreign coverage visits paid into each receiving region per hop boundary.
    /// Zero disables incoming coverage deposits.
    pub shared_deposits: usize,
    /// Whether shared-history visit counts drive escape and acceptance.
    pub shared_visit_policy: crate::methods::minima_hopping::SharedVisitPolicy,
    /// Per-chain escape mechanism. Langevin segments require a gradient callback.
    pub escape: BoxEscape,
}

impl Default for BoxEnsembleConfig {
    fn default() -> Self {
        Self {
            replicas: 4,
            budget: 8_000,
            history: HistoryMode::Shared,
            membership: HistoryMembership::Accepted,
            identity_tol: IDENTITY_TOL,
            shared_deposits: 8,
            shared_visit_policy: crate::methods::minima_hopping::SharedVisitPolicy::Tabu,
            escape: BoxEscape::Gaussian,
        }
    }
}

fn apply_shared_visit(
    feedback: &mut EscapeFeedback,
    policy: SharedVisitPolicy,
    current: Option<usize>,
    reached: usize,
    new_basin: bool,
    basin_visits: u64,
) {
    match policy {
        SharedVisitPolicy::Tabu => {
            feedback.observe_shared(current, reached, new_basin, basin_visits);
        }
        SharedVisitPolicy::Recognition => {
            feedback.observe_driver_local(current, reached);
        }
    }
}

impl BoxEnsembleConfig {
    /// Refuse settings that no ensemble can run: no `replicas` or `budget`,
    /// an `identity_tol` that is not finite and positive, or an escape that
    /// [`GleEscapeConfig::check`] refuses.
    pub fn check(&self) -> Result<(), InputError> {
        input::at_least("replicas", self.replicas, 1)?;
        input::at_least("budget", self.budget, 1)?;
        input::positive("identity_tol", self.identity_tol)?;
        match self.escape {
            BoxEscape::Gaussian => Ok(()),
            BoxEscape::Langevin(escape) => escape.check(),
        }
    }

    /// Per-replica budgets, remainder to the low indices.
    pub fn budgets(&self) -> Vec<usize> {
        let n = self.replicas.max(1);
        (0..n)
            .map(|replica| self.budget / n + usize::from(replica < self.budget % n))
            .collect()
    }
}

/// Outcome of one box ensemble.
#[derive(Clone, Debug)]
pub struct BoxEnsembleResult {
    /// Best finite feasible point evaluated by any replica, including probes.
    pub best_pos: Array1<f64>,
    /// Objective at [`BoxEnsembleResult::best_pos`].
    pub best_val: f64,
    /// Direct objective evaluations charged by the hop (polish included).
    pub n_evals: usize,
    /// Gradient evaluations charged by the hop (polish included).
    pub n_grads: usize,
    /// Accepted plus rejected hops across replicas.
    pub hops: usize,
    /// Certified observations reported to a history.
    pub history_observations: usize,
    /// Distinct exact identities in the shared history, or the largest private table.
    pub history_minima: usize,
    /// History attempts, refusals and summed operation seconds across replicas.
    ///
    /// Includes validation and waiting, not connection setup or PES calls.
    pub history_cost: (usize, usize, f64),
    /// Bias deposits made on behalf of other chains' visits.
    pub shared_deposits: usize,
    /// Evaluated-region coverage, independent of the certified-minimum ledger.
    pub coverage: CoverageStats,
    /// Conditional direct influence of imported coverage heights on acceptance.
    pub coverage_decisions: CoverageDecisionStats,
}

/// Outcome of [`ensemble_hop_optimize`], retaining actual work and coverage.
#[derive(Clone, Debug)]
pub struct EnsembleHopResult {
    /// Best design-space point.
    pub best_pos: Array1<f64>,
    /// Objective at [`EnsembleHopResult::best_pos`].
    pub best_val: f64,
    /// Actual objective callbacks, including local improvement and probes.
    pub n_evals: usize,
    /// Actual gradient callbacks, including local improvement and probes.
    pub n_grads: usize,
    /// Charged hop-ledger calls (evals plus grads).
    pub charged: usize,
    /// Accepted plus rejected hops; zero for the one-replica values portfolio.
    pub hops: usize,
    /// Certified observations reported to the optional minimum history.
    pub history_observations: usize,
    /// Distinct exact identities in the shared or largest private history.
    ///
    /// Zero on the one-replica values-only portfolio, which has no hop
    /// history. Configured values-only chains admit to this table when a
    /// finite-difference certificate is flat.
    pub history_minima: usize,
    /// History attempts, refusals and summed operation seconds across replicas.
    /// Zero when the selected search does not use history.
    pub history_cost: (usize, usize, f64),
    /// Evaluated-region coverage; empty for the one-replica values-only portfolio.
    pub coverage: CoverageStats,
    /// Conditional direct influence of imported coverage heights on acceptance.
    pub coverage_decisions: CoverageDecisionStats,
}

/// Search on `obj`: hop and quench when `grad` is present.
///
/// Without a gradient, one replica is the values-only portfolio. Two or
/// more replicas are communicating values-only hop chains: they divide
/// the budget, kick, refine with scalar values, and share [`MinimumHistory`] when
/// a finite-difference certificate is flat. `replicas` is not ignored.
pub fn ensemble_hop_optimize<O, G>(
    obj: &O,
    grad: Option<&G>,
    seed: u64,
    x0: Option<ArrayView1<f64>>,
    budget: usize,
    replicas: usize,
    history: HistoryMode,
    membership: HistoryMembership,
) -> EnsembleHopResult
where
    O: Objective<f64>,
    G: Gradient<f64>,
{
    let budget = budget.max(1);
    if grad.is_none() && replicas <= 1 {
        let out = free_coordinates::values_portfolio::<_, G>(obj, budget, seed, x0);
        return EnsembleHopResult {
            best_pos: Array1::from(out.best_pos),
            best_val: out.best_val,
            n_evals: out.n_evals,
            n_grads: out.n_grads,
            charged: out.n_evals + out.n_grads,
            hops: 0,
            history_observations: 0,
            history_minima: 0,
            history_cost: (0, 0, 0.0),
            coverage: CoverageStats::default(),
            coverage_decisions: CoverageDecisionStats::default(),
        };
    }
    let config = BoxEnsembleConfig {
        replicas: replicas.max(1),
        budget,
        history,
        membership,
        ..BoxEnsembleConfig::default()
    };
    let coverage = BoxCoverageConfig::for_ensemble(&config);
    ensemble_hop_optimize_with_config(obj, grad, seed, x0, &config, &coverage)
}

/// Capability-driven box search with explicit escape and coverage settings.
///
/// A gradient selects the gradient box engine; its absence selects values-only
/// chains. Both paths preserve the given configuration and common work/result
/// contract. Coverage is independent of the optional certified-minimum history.
///
/// Explicit configuration selects hop chains even for one values-only replica.
/// Use [`ensemble_hop_optimize`] for the convenience policy that selects the
/// values-only portfolio for that case. Langevin escape without a gradient is
/// rejected before any objective callback, not replaced by another proposal.
pub fn ensemble_hop_optimize_with_config<O, G>(
    obj: &O,
    grad: Option<&G>,
    seed: u64,
    x0: Option<ArrayView1<f64>>,
    config: &BoxEnsembleConfig,
    coverage: &BoxCoverageConfig,
) -> EnsembleHopResult
where
    O: Objective<f64>,
    G: Gradient<f64>,
{
    let out = match grad {
        Some(grad) => box_ensemble_optimize_with_coverage(obj, grad, seed, x0, config, coverage),
        None => box_values_ensemble_optimize_with_coverage(obj, seed, x0, config, coverage),
    };
    EnsembleHopResult::from(out)
}

impl From<BoxEnsembleResult> for EnsembleHopResult {
    fn from(out: BoxEnsembleResult) -> Self {
        Self {
            best_pos: out.best_pos,
            best_val: out.best_val,
            n_evals: out.n_evals,
            n_grads: out.n_grads,
            charged: out.n_evals + out.n_grads,
            hops: out.hops,
            history_observations: out.history_observations,
            history_minima: out.history_minima,
            history_cost: out.history_cost,
            coverage: out.coverage,
            coverage_decisions: out.coverage_decisions,
        }
    }
}

/// Communicating values-only hop chains with evaluated-region coverage.
///
/// Coverage sharing follows `config.history == HistoryMode::Shared` and a
/// positive `config.shared_deposits`. The separate minimum ledger admits a
/// point only when a one-sided finite-difference certificate is flatter than
/// `1e-3`. Use [`box_values_ensemble_optimize_with_coverage`] to configure
/// coverage independently of that ledger.
pub fn box_values_ensemble_optimize<O>(
    obj: &O,
    seed: u64,
    x0: Option<ArrayView1<f64>>,
    config: &BoxEnsembleConfig,
) -> BoxEnsembleResult
where
    O: Objective<f64>,
{
    box_values_ensemble_optimize_with_coverage(
        obj,
        seed,
        x0,
        config,
        &BoxCoverageConfig::for_ensemble(config),
    )
}

/// Values-only box chains with coverage settings independent of minimum history.
///
/// Feasible search boundaries share repulsion even when no quench receives a
/// minimum certificate or `config.history` is [`HistoryMode::None`]. Coverage
/// uses an in-process exchange, not the optional minimum-ledger NNG transport.
pub fn box_values_ensemble_optimize_with_coverage<O>(
    obj: &O,
    seed: u64,
    x0: Option<ArrayView1<f64>>,
    config: &BoxEnsembleConfig,
    coverage_config: &BoxCoverageConfig,
) -> BoxEnsembleResult
where
    O: Objective<f64>,
{
    assert!(
        matches!(config.escape, BoxEscape::Gaussian),
        "Langevin escape requires a gradient"
    );
    let observed = ObservedObjective {
        inner: obj,
        incumbent: Mutex::new(None),
    };
    let obj = &observed;
    let bounds = obj.bounds().clone();
    let dim = bounds.dims.max(1);
    let widths = &bounds.high - &bounds.low;
    let mean_width = widths.iter().copied().sum::<f64>() / dim as f64;
    let replica_count = config.replicas.max(1);
    let budgets = config.budgets();
    let gradient_tolerance = 1e-3;
    let nng_url = shared_nng_url(config);
    #[cfg(feature = "history-nng")]
    let _nng_server = bind_shared_nng(config, nng_url.as_deref());
    let histories: Vec<Mutex<MinimumHistory>> = if nng_url.is_some() {
        Vec::new()
    } else {
        match config.history {
            HistoryMode::None => Vec::new(),
            HistoryMode::Private => (0..replica_count)
                .map(|_| {
                    Mutex::new(
                        MinimumHistory::new(gradient_tolerance)
                            .unwrap_or_else(|err| panic!("finite gradient tolerance: {err}")),
                    )
                })
                .collect(),
            HistoryMode::Shared => vec![Mutex::new(
                MinimumHistory::new(gradient_tolerance)
                    .unwrap_or_else(|err| panic!("finite gradient tolerance: {err}")),
            )],
        }
    };
    let witness = WidthWitness {
        widths: widths.clone(),
        identity_tol: config.identity_tol,
    };
    let context = StructureContext::new(
        None,
        DescriptorGeometry::finite(mean_width.max(1e-6)).ok(),
        Some("design-box".into()),
    );
    let mut coverage = Coverage::new(
        &bounds,
        replica_count,
        coverage_config,
        config.shared_deposits,
    );
    let mut hooks: Vec<ReplicaHook<'_>> = (0..replica_count)
        .map(|index| {
            replica_hook(
                config,
                nng_url.as_deref(),
                &histories,
                &witness,
                &context,
                &widths,
                index,
            )
        })
        .collect();

    let mut replicas: Vec<Replica> = (0..replica_count)
        .map(|index| {
            let mut rng = StdRng::seed_from_u64(seed ^ (index as u64).wrapping_mul(0x9E37_79B9));
            let start = if index == 0 {
                if let Some(x0) = x0 {
                    bounds.clip(x0)
                } else {
                    bounds.clip(((&bounds.low + &bounds.high) * 0.5).view())
                }
            } else {
                let mut draw = Array1::zeros(dim);
                for j in 0..dim {
                    draw[j] = bounds.low[j] + widths[j] * rng.random::<f64>();
                }
                bounds.clip(draw.view())
            };
            Replica {
                trial: start.clone(),
                cv: start.clone(),
                rng,
                x: start,
                f: f64::INFINITY,
                work: 0,
                budget: budgets[index],
                hops: 0,
                here: None,
                feedback: config.escape.feedback(),
                generation: 0,
            }
        })
        .collect();

    let mut n_evals = 0usize;
    let n_grads = 0usize;
    let mut history_observations = 0usize;
    let mut temperatures = Temperatures::new(replica_count);
    for (index, replica) in replicas.iter_mut().enumerate() {
        if replica.budget == 0 {
            continue;
        }
        let needs_certificate = hooks[index].enabled();
        let start_depth = values_search_depth(dim, replica.budget, needs_certificate);
        let launch = FirstEvaluation::new(obj);
        let polish = values_quench_polish(&launch, replica.x.clone(), start_depth.max(1));
        if let Some(energy) = launch.energy() {
            coverage.sample(index, replica.x.view(), energy);
        }
        replica.work += polish.n_evals;
        n_evals += polish.n_evals;
        if polish.best_val.is_finite() {
            replica.x = polish.best_pos;
            replica.f = polish.best_val;
        }
        if let Some(energy) = launch.energy() {
            temperatures.observe(index, replica.f, energy);
        }
        if let Some(descriptor) = coverage.describe(replica.x.view(), replica.f) {
            replica.cv = descriptor;
            coverage.observe(
                index,
                replica.cv.view(),
                temperatures.at(index, replica.generation),
            );
        }
        // An unfunded local quench can still spend its terminal allowance on
        // finite-difference probes. Their raw values enter the incumbent even
        // without a history consumer; funded search needs no such certificate.
        if needs_certificate || start_depth == 0 {
            let before = replica.work;
            let certified =
                values_certificate(obj, replica.x.view(), &mut replica.work, replica.budget);
            n_evals += replica.work - before;
            if let Some(gradient) = certified
                && let Some(report) =
                    hooks[index].observe(replica.f, replica.x.view(), gradient.view())
            {
                history_observations += 1;
                hooks[index].mark_accepted(report.minimum);
                replica.feedback.register_initial(report.minimum);
                replica.here = Some(report.minimum);
            }
        }
    }

    'values: loop {
        if crate::caller_stop::raised() {
            break;
        }
        let mut progressed = false;
        for (index, replica) in replicas.iter_mut().enumerate() {
            if crate::caller_stop::raised() {
                break 'values;
            }
            let remaining = replica.budget.saturating_sub(replica.work);
            let needs_certificate = hooks[index].enabled();
            if remaining == 0 {
                coverage.retire_reader(index);
                continue;
            }
            // One scalar proposal needs no full quench or certificate. Its
            // paid value can improve the incumbent and supply peer coverage.
            // A later unfunded tail is spent without further hops.
            let depth = values_search_depth(dim, remaining, needs_certificate);
            let opening = replica.hops == 0 && remaining > 0;
            if (remaining < 4 || depth == 0) && !opening {
                while replica.work < replica.budget {
                    if crate::caller_stop::raised() {
                        break 'values;
                    }
                    let _ = obj.eval(replica.x.view());
                    replica.work += 1;
                    n_evals += 1;
                }
                continue;
            }
            progressed = true;
            replica.generation += 1;
            replica.hops += 1;
            let temp = temperatures.at(index, replica.generation);
            coverage.hear(index, temp);
            let escape = replica.feedback.escape();
            replica.trial.assign(&replica.x);
            for j in 0..dim {
                let noise: f64 = StandardNormal.sample(&mut replica.rng);
                replica.trial[j] += STEP0 * escape * widths[j] * noise;
            }
            replica.trial = reflect_into_box(replica.trial.view(), &bounds);
            coverage.repel(
                index,
                replica.x.view(),
                &mut replica.trial,
                &mut replica.rng,
            );
            let launch = FirstEvaluation::new(obj);
            let polish = values_quench_polish(&launch, replica.trial.clone(), depth.max(1));
            if let Some(energy) = launch.energy() {
                coverage.sample(index, replica.trial.view(), energy);
            }
            replica.work += polish.n_evals;
            n_evals += polish.n_evals;
            let mut report = None;
            if needs_certificate && polish.best_val.is_finite() {
                let before = replica.work;
                let certified = values_certificate(
                    obj,
                    polish.best_pos.view(),
                    &mut replica.work,
                    replica.budget,
                );
                n_evals += replica.work - before;
                if let Some(gradient) = certified {
                    report = hooks[index].observe(
                        polish.best_val,
                        polish.best_pos.view(),
                        gradient.view(),
                    );
                }
            }
            let trial_x = polish.best_pos;
            let trial_f = polish.best_val;
            if let Some(report) = report {
                history_observations += 1;
                apply_shared_visit(
                    &mut replica.feedback,
                    config.shared_visit_policy,
                    replica.here,
                    report.minimum,
                    report.is_new,
                    report.visits.max(1),
                );
            }
            let Some(trial_cv) = coverage.describe(trial_x.view(), trial_f) else {
                if let Some(energy) = launch.energy() {
                    temperatures.observe(index, replica.f, energy);
                }
                continue;
            };
            if report.is_none()
                && let Some(launch_cv) = launch
                    .energy()
                    .and_then(|energy| coverage.describe(replica.trial.view(), energy))
            {
                coverage.feedback_from_arrival(
                    index,
                    replica.cv.view(),
                    launch_cv.view(),
                    trial_cv.view(),
                    &mut replica.feedback,
                );
            }
            let accept = coverage.accepts(
                index,
                replica.cv.view(),
                trial_cv.view(),
                replica.f,
                trial_f,
                temp,
                &mut replica.rng,
            );
            coverage.observe(index, trial_cv.view(), temp);
            if let Some(energy) = launch.energy() {
                temperatures.observe(index, replica.f, energy);
            }
            replica.adopt_trial(accept, trial_x, trial_f, trial_cv, report);
            if accept && let Some(report) = report {
                hooks[index].mark_accepted(report.minimum);
            }
        }
        if !progressed {
            break;
        }
    }

    let mut best_pos = replicas[0].x.clone();
    let mut best_val = replicas[0].f;
    let mut hops = 0usize;
    for replica in &replicas {
        hops += replica.hops;
        if replica.f.is_finite() && replica.f < best_val {
            best_val = replica.f;
            best_pos = replica.x.clone();
        }
    }
    if let Some((position, value)) = observed
        .incumbent
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
    {
        best_pos = position;
        best_val = value;
    }
    let history_minima = nng_minimum_count(hooks.first()).unwrap_or_else(|| {
        histories
            .iter()
            .map(|history| history.lock().map(|h| h.minimum_count()).unwrap_or(0))
            .max()
            .unwrap_or(0)
    });

    let (coverage, coverage_decisions) = coverage.finish();
    BoxEnsembleResult {
        best_pos,
        best_val,
        n_evals,
        n_grads,
        hops,
        history_observations,
        history_minima,
        history_cost: total_history_cost(&hooks),
        shared_deposits: coverage.applied_foreign_visits,
        coverage,
        coverage_decisions,
    }
}

struct ValuesPolish {
    best_pos: Array1<f64>,
    best_val: f64,
    n_evals: usize,
}

fn values_quench_polish<O: Objective<f64>>(
    obj: &O,
    x: Array1<f64>,
    max_evals: usize,
) -> ValuesPolish {
    let polish = super::portfolio::values_local_polish(obj, x, max_evals, 0.1, 1e-12);
    ValuesPolish {
        best_pos: polish.best_pos,
        best_val: polish.best_val,
        n_evals: polish.n_evals,
    }
}

fn values_search_depth(dim: usize, remaining: usize, needs_certificate: bool) -> usize {
    let certificate = if needs_certificate { dim + 1 } else { 0 };
    let room = remaining.saturating_sub(certificate + 2);
    if room < dim + 2 {
        return 0;
    }
    // Contiguous local work lets scalar stencils supply useful curvature.
    // Keep exploration work and the certificate reservation outside its cap.
    let minimum_quench = (4 * dim + 16).max(MIN_QUENCH);
    room.min(minimum_quench.max(remaining / 2))
}

fn values_certificate<O: Objective<f64>>(
    obj: &O,
    x: ArrayView1<f64>,
    work: &mut usize,
    budget: usize,
) -> Option<Array1<f64>> {
    let dim = x.len();
    if *work + dim + 1 > budget {
        return None;
    }
    let f0 = obj.eval(x);
    *work += 1;
    if !f0.is_finite() {
        return None;
    }
    let bounds = obj.bounds();
    let mut grad = Array1::zeros(dim);
    for i in 0..dim {
        if bounds.low[i] == bounds.high[i] && x[i] == bounds.low[i] {
            continue;
        }
        if *work >= budget {
            return None;
        }
        // A certificate needs a distinct feasible point, including when an
        // absolute step rounds away at the coordinate's floating-point scale.
        let step = 1e-6_f64.max(f64::EPSILON * x[i].abs());
        let forward = (x[i] + step).min(bounds.high[i]);
        let backward = (x[i] - step).max(bounds.low[i]);
        let probe = if forward.is_finite() && forward > x[i] {
            forward
        } else if backward.is_finite() && backward < x[i] {
            backward
        } else {
            return None;
        };
        let mut bumped = x.to_owned();
        bumped[i] = probe;
        let fi = obj.eval(bumped.view());
        *work += 1;
        if !fi.is_finite() {
            return None;
        }
        grad[i] = (fi - f0) / (probe - x[i]);
        if !grad[i].is_finite() {
            return None;
        }
    }
    Some(projected_gradient(
        &x.to_owned(),
        &grad,
        &bounds.low,
        &bounds.high,
    ))
}

fn certificate_gradient<O: Objective<f64>, G: Gradient<f64>>(
    paid: Option<Array1<f64>>,
    pos: ArrayView1<f64>,
    obj: &O,
    grad: &G,
    work: &mut usize,
    budget: usize,
    n_grads: &mut usize,
) -> Option<Array1<f64>> {
    let g = if let Some(g) = paid.filter(|g| g.len() == pos.len()) {
        g
    } else {
        if *work >= budget {
            return None;
        }
        *work += 1;
        *n_grads += 1;
        grad.grad(pos)
    };
    if g.len() != pos.len() || g.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let bounds = obj.bounds();
    Some(projected_gradient(
        &pos.to_owned(),
        &g,
        &bounds.low,
        &bounds.high,
    ))
}

/// Scaled max-norm witness on a box. Not IRA; not SOAP.
struct WidthWitness {
    widths: Array1<f64>,
    identity_tol: f64,
}

impl ExactStructureWitness for WidthWitness {
    fn equivalent(&self, left: ArrayView1<f64>, right: ArrayView1<f64>) -> bool {
        if left.len() != right.len() || left.len() != self.widths.len() {
            return false;
        }
        left.iter()
            .zip(right.iter())
            .zip(self.widths.iter())
            .all(|((&a, &b), &w)| (a - b).abs() <= self.identity_tol * w.max(1e-12))
    }
}

/// Run box hop chains that divide `config.budget` and share evaluated coverage.
///
/// Coverage sharing follows `config.history == HistoryMode::Shared` and a
/// positive `config.shared_deposits`. One optional [`HistoryHook`] per chain
/// records certified minima. Use [`box_ensemble_optimize_with_coverage`] to
/// configure coverage independently of that ledger.
pub fn box_ensemble_optimize<O, G>(
    obj: &O,
    grad: &G,
    seed: u64,
    x0: Option<ArrayView1<f64>>,
    config: &BoxEnsembleConfig,
) -> BoxEnsembleResult
where
    O: Objective<f64>,
    G: Gradient<f64>,
{
    box_ensemble_optimize_with_coverage(
        obj,
        grad,
        seed,
        x0,
        config,
        &BoxCoverageConfig::for_ensemble(config),
    )
}

/// Gradient box chains with coverage settings independent of minimum history.
///
/// Repulsion records finite feasible search boundaries, not just certified
/// stationary points. `config.history` controls only the minimum ledger;
/// `coverage_config.shared` controls the in-process coverage exchange.
pub fn box_ensemble_optimize_with_coverage<O, G>(
    obj: &O,
    grad: &G,
    seed: u64,
    x0: Option<ArrayView1<f64>>,
    config: &BoxEnsembleConfig,
    coverage_config: &BoxCoverageConfig,
) -> BoxEnsembleResult
where
    O: Objective<f64>,
    G: Gradient<f64>,
{
    if let BoxEscape::Langevin(escape) = config.escape {
        escape.check().unwrap_or_else(|err| panic!("{err}"));
    }
    let observed = ObservedObjective {
        inner: obj,
        incumbent: Mutex::new(None),
    };
    let obj = &observed;
    let bounds = obj.bounds().clone();
    let dim = bounds.dims.max(1);
    let widths = &bounds.high - &bounds.low;
    let mean_width = widths.iter().copied().sum::<f64>() / dim as f64;
    let replica_count = config.replicas.max(1);
    let budgets = config.budgets();
    let gradient_tolerance = 1e-3;
    let nng_url = shared_nng_url(config);
    #[cfg(feature = "history-nng")]
    let _nng_server = bind_shared_nng(config, nng_url.as_deref());
    // Mutex table or nng client, never both.
    let histories: Vec<Mutex<MinimumHistory>> = if nng_url.is_some() {
        Vec::new()
    } else {
        match config.history {
            HistoryMode::None => Vec::new(),
            HistoryMode::Private => (0..replica_count)
                .map(|_| {
                    Mutex::new(
                        MinimumHistory::new(gradient_tolerance)
                            .unwrap_or_else(|err| panic!("finite gradient tolerance: {err}")),
                    )
                })
                .collect(),
            HistoryMode::Shared => vec![Mutex::new(
                MinimumHistory::new(gradient_tolerance)
                    .unwrap_or_else(|err| panic!("finite gradient tolerance: {err}")),
            )],
        }
    };
    let witness = WidthWitness {
        widths: widths.clone(),
        identity_tol: config.identity_tol,
    };
    let context = StructureContext::new(
        None,
        DescriptorGeometry::finite(mean_width.max(1e-6)).ok(),
        Some("design-box".into()),
    );
    let mut coverage = Coverage::new(
        &bounds,
        replica_count,
        coverage_config,
        config.shared_deposits,
    );
    let mut hooks: Vec<ReplicaHook<'_>> = (0..replica_count)
        .map(|index| {
            replica_hook(
                config,
                nng_url.as_deref(),
                &histories,
                &witness,
                &context,
                &widths,
                index,
            )
        })
        .collect();

    let mut replicas: Vec<Replica> = (0..replica_count)
        .map(|index| {
            let mut rng = StdRng::seed_from_u64(seed ^ (index as u64).wrapping_mul(0x9E37_79B9));
            let start = if index == 0 {
                if let Some(x0) = x0 {
                    bounds.clip(x0)
                } else {
                    bounds.clip(((&bounds.low + &bounds.high) * 0.5).view())
                }
            } else {
                let mut draw = Array1::zeros(dim);
                for j in 0..dim {
                    draw[j] = bounds.low[j] + widths[j] * rng.random::<f64>();
                }
                bounds.clip(draw.view())
            };
            Replica {
                trial: start.clone(),
                cv: start.clone(),
                rng,
                x: start,
                f: f64::INFINITY,
                work: 0,
                budget: budgets[index],
                hops: 0,
                here: None,
                feedback: config.escape.feedback(),
                generation: 0,
            }
        })
        .collect();

    let mut n_evals = 0usize;
    let mut n_grads = 0usize;
    let mut history_observations = 0usize;
    let mut temperatures = Temperatures::new(replica_count);
    let mut quench_allowances = vec![(2 * dim + 8).max(MIN_QUENCH); replica_count];
    for (index, replica) in replicas.iter_mut().enumerate() {
        if replica.budget == 0 {
            continue;
        }
        let start_depth = quench_depth(quench_allowances[index], replica.budget);
        let mut start_grad = None;
        if start_depth > 0 {
            let launch = FirstEvaluation::new(obj);
            let quench =
                projected_gradient_polish(&launch, grad, replica.x.clone(), start_depth, 1.0, 1e-8);
            if let Some(energy) = launch.energy() {
                coverage.sample(index, replica.x.view(), energy);
            }
            learn_quench_allowance(
                &mut quench_allowances[index],
                start_depth,
                &quench,
                &bounds,
                gradient_tolerance,
            );
            replica.work += quench.n_evals + quench.n_grads;
            n_evals += quench.n_evals;
            n_grads += quench.n_grads;
            if quench.best_val.is_finite() {
                replica.x = quench.best_pos;
                replica.f = quench.best_val;
            }
            if let Some(energy) = launch.energy() {
                temperatures.observe(index, replica.f, energy);
            }
            start_grad = quench.best_grad;
        } else {
            replica.f = obj.eval(replica.x.view());
            replica.work += 1;
            n_evals += 1;
        }
        if let Some(descriptor) = coverage.describe(replica.x.view(), replica.f) {
            replica.cv = descriptor;
            coverage.observe(
                index,
                replica.cv.view(),
                temperatures.at(index, replica.generation),
            );
        }
        if let Some(gradient) = certificate_gradient(
            start_grad,
            replica.x.view(),
            obj,
            grad,
            &mut replica.work,
            replica.budget,
            &mut n_grads,
        ) && let Some(report) =
            hooks[index].observe(replica.f, replica.x.view(), gradient.view())
        {
            history_observations += 1;
            hooks[index].mark_accepted(report.minimum);
            replica.feedback.register_initial(report.minimum);
            replica.here = Some(report.minimum);
        }
    }

    let mut noise_states: Vec<Option<LangevinStepper>> = (0..replica_count).map(|_| None).collect();
    'gradient: loop {
        if crate::caller_stop::raised() {
            break;
        }
        let mut progressed = false;
        for (index, replica) in replicas.iter_mut().enumerate() {
            if crate::caller_stop::raised() {
                break 'gradient;
            }
            let remaining = replica.budget.saturating_sub(replica.work);
            let mut depth = quench_depth(quench_allowances[index], remaining);
            if remaining < 4 || depth == 0 {
                coverage.retire_reader(index);
                continue;
            }
            let escape_steps = match config.escape {
                BoxEscape::Gaussian => 0,
                BoxEscape::Langevin(escape) => {
                    // A terminal quench can evaluate its launch and gradient
                    // in two work units. The segment pays one launch gradient
                    // and two callbacks per step without consuming that reserve.
                    let steps = escape.steps.min(remaining.saturating_sub(3) / 2);
                    if steps == 0 {
                        coverage.retire_reader(index);
                        continue;
                    }
                    steps
                }
            };
            progressed = true;
            replica.generation += 1;
            replica.hops += 1;
            let temp = temperatures.at(index, replica.generation);
            coverage.hear(index, temp);
            let escape = replica.feedback.escape();
            replica.trial.assign(&replica.x);
            let mut excursion_peak: Option<f64> = None;
            match config.escape {
                BoxEscape::Gaussian => {
                    for j in 0..dim {
                        let noise: f64 = StandardNormal.sample(&mut replica.rng);
                        replica.trial[j] += STEP0 * escape * widths[j] * noise;
                    }
                    replica.trial = reflect_into_box(replica.trial.view(), &bounds);
                    coverage.repel(
                        index,
                        replica.x.view(),
                        &mut replica.trial,
                        &mut replica.rng,
                    );
                }
                BoxEscape::Langevin(settings) => {
                    let temperature = temp * escape * escape;
                    let stepper = noise_states[index].get_or_insert_with(|| {
                        LangevinStepper::new(
                            settings.noise,
                            settings.omega0,
                            settings.dt,
                            temperature,
                            Array1::ones(dim),
                            seed ^ (index as u64).wrapping_mul(0x9E37_79B9),
                        )
                    });
                    stepper.set_temperature(temperature);
                    // Quench and acceptance can change the anchor. A fresh raw
                    // force avoids confusing projected stationarity with dynamics.
                    let mut force = grad.grad(replica.trial.view());
                    replica.work += 1;
                    n_grads += 1;
                    for _ in 0..escape_steps {
                        if crate::caller_stop::raised() {
                            break 'gradient;
                        }
                        let energy = stepper.step_with_proposal(
                            obj,
                            grad,
                            &mut replica.trial,
                            &mut force,
                            |point| {
                                coverage.repel(index, replica.x.view(), point, &mut replica.rng);
                            },
                        );
                        if energy.is_finite() {
                            excursion_peak =
                                Some(excursion_peak.map_or(energy, |peak| peak.max(energy)));
                        }
                        replica.work += 2;
                        n_evals += 1;
                        n_grads += 1;
                    }
                    depth = quench_depth(
                        quench_allowances[index],
                        replica.budget.saturating_sub(replica.work),
                    )
                    .max(1);
                }
            }
            let launch = FirstEvaluation::new(obj);
            let polish =
                projected_gradient_polish(&launch, grad, replica.trial.clone(), depth, 1.0, 1e-8);
            if let Some(energy) = launch.energy() {
                coverage.sample(index, replica.trial.view(), energy);
                excursion_peak = Some(excursion_peak.map_or(energy, |peak| peak.max(energy)));
            }
            learn_quench_allowance(
                &mut quench_allowances[index],
                depth,
                &polish,
                &bounds,
                gradient_tolerance,
            );
            let used_evals = polish.n_evals;
            let mut used_grads = polish.n_grads;
            replica.work += used_evals + used_grads;
            let mut report = None;
            if polish.best_val.is_finite()
                && let Some(gradient) = certificate_gradient(
                    polish.best_grad,
                    polish.best_pos.view(),
                    obj,
                    grad,
                    &mut replica.work,
                    replica.budget,
                    &mut used_grads,
                )
            {
                report =
                    hooks[index].observe(polish.best_val, polish.best_pos.view(), gradient.view());
            }
            let trial_x = polish.best_pos;
            let trial_f = polish.best_val;
            n_evals += used_evals;
            n_grads += used_grads;
            if let Some(report) = report {
                history_observations += 1;
                apply_shared_visit(
                    &mut replica.feedback,
                    config.shared_visit_policy,
                    replica.here,
                    report.minimum,
                    report.is_new,
                    report.visits.max(1),
                );
            }
            let Some(trial_cv) = coverage.describe(trial_x.view(), trial_f) else {
                if let Some(energy) = excursion_peak {
                    temperatures.observe(index, replica.f, energy);
                }
                continue;
            };
            if report.is_none()
                && let Some(launch_cv) = launch
                    .energy()
                    .and_then(|energy| coverage.describe(replica.trial.view(), energy))
            {
                coverage.feedback_from_arrival(
                    index,
                    replica.cv.view(),
                    launch_cv.view(),
                    trial_cv.view(),
                    &mut replica.feedback,
                );
            }
            let accept = coverage.accepts(
                index,
                replica.cv.view(),
                trial_cv.view(),
                replica.f,
                trial_f,
                temp,
                &mut replica.rng,
            );
            coverage.observe(index, trial_cv.view(), temp);
            if let Some(energy) = excursion_peak {
                temperatures.observe(index, replica.f, energy);
            }
            replica.adopt_trial(accept, trial_x, trial_f, trial_cv, report);
            if accept && let Some(report) = report {
                hooks[index].mark_accepted(report.minimum);
            }
        }
        if !progressed {
            break;
        }
    }

    let mut best_pos = replicas[0].x.clone();
    let mut best_val = replicas[0].f;
    let mut hops = 0usize;
    for replica in &replicas {
        hops += replica.hops;
        if replica.f.is_finite() && replica.f < best_val {
            best_val = replica.f;
            best_pos = replica.x.clone();
        }
    }
    if let Some((position, value)) = observed
        .incumbent
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
    {
        best_pos = position;
        best_val = value;
    }
    let history_minima = nng_minimum_count(hooks.first()).unwrap_or_else(|| {
        histories
            .iter()
            .map(|history| history.lock().map(|h| h.minimum_count()).unwrap_or(0))
            .max()
            .unwrap_or(0)
    });

    let (coverage, coverage_decisions) = coverage.finish();
    BoxEnsembleResult {
        best_pos,
        best_val,
        n_evals,
        n_grads,
        hops,
        history_observations,
        history_minima,
        history_cost: total_history_cost(&hooks),
        shared_deposits: coverage.applied_foreign_visits,
        coverage,
        coverage_decisions,
    }
}

/// Passive best-point observation is independent of occupied-state acceptance,
/// history certification and work charging. Every callback reaches the wrapped
/// objective exactly once at its original coordinates.
struct ObservedObjective<'a, O> {
    inner: &'a O,
    incumbent: Mutex<Option<(Array1<f64>, f64)>>,
}

impl<O: Objective<f64>> Objective<f64> for ObservedObjective<'_, O> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn bounds(&self) -> &Bounds<f64> {
        self.inner.bounds()
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        let value = self.inner.eval(x);
        let bounds = self.bounds();
        if value.is_finite()
            && x.len() == bounds.dims
            && x.iter().zip(bounds.low.iter().zip(bounds.high.iter())).all(
                |(coordinate, (low, high))| {
                    coordinate.is_finite() && coordinate >= low && coordinate <= high
                },
            )
        {
            let mut incumbent = self
                .incumbent
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if incumbent.as_ref().is_none_or(|(_, best)| value < *best) {
                *incumbent = Some((x.to_owned(), value));
            }
        }
        value
    }
}

struct Replica {
    rng: StdRng,
    x: Array1<f64>,
    trial: Array1<f64>,
    cv: Array1<f64>,
    f: f64,
    work: usize,
    budget: usize,
    hops: usize,
    here: Option<usize>,
    feedback: EscapeFeedback,
    generation: usize,
}

impl Replica {
    fn adopt_trial(
        &mut self,
        accepted: bool,
        position: Array1<f64>,
        energy: f64,
        descriptor: Array1<f64>,
        report: Option<HistoryReport>,
    ) {
        if !accepted {
            return;
        }
        self.x = position;
        self.f = energy;
        self.cv = descriptor;
        self.here = report.map(|report| report.minimum);
    }
}

fn quench_depth(allowance: usize, remaining: usize) -> usize {
    // `projected_gradient_polish` charges one eval and about one grad per
    // outer step, then one trailing grad. Leave a unit for the history
    // certificate so the hop cannot spend past the replica budget.
    let fevals = remaining.saturating_sub(2) / 2;
    if fevals == 0 {
        return 0;
    }
    allowance.min(fevals)
}

/// A capped but uncertified quench provides evidence that dimension alone
/// underestimates relaxation work. Each chain learns its own allowance;
/// the residual combined-work budget remains the hard limit on every call.
fn learn_quench_allowance(
    allowance: &mut usize,
    requested: usize,
    result: &LocalPolishResult,
    bounds: &Bounds<f64>,
    certificate_tolerance: f64,
) {
    if result.n_evals < requested || !result.best_val.is_finite() {
        return;
    }
    let Some(gradient) = result.best_grad.as_ref().filter(|gradient| {
        gradient.len() == result.best_pos.len() && gradient.iter().all(|g| g.is_finite())
    }) else {
        return;
    };
    let projected = projected_gradient(&result.best_pos, gradient, &bounds.low, &bounds.high);
    if projected.iter().any(|g| g.abs() >= certificate_tolerance) {
        *allowance = allowance.saturating_mul(2);
    }
}

/// One hook value per replica. Mutex table or nng client, never both.
enum ReplicaHook<'a> {
    Off,
    Mutex(SharedDesignHistory<'a, WidthWitness>),
    #[cfg(feature = "history-nng")]
    Nng(HistoryNngClient),
}

impl ReplicaHook<'_> {
    fn enabled(&self) -> bool {
        !matches!(self, Self::Off)
    }
}

impl HistoryHook for ReplicaHook<'_> {
    fn observe(
        &mut self,
        energy: f64,
        state: ArrayView1<f64>,
        gradient: ArrayView1<f64>,
    ) -> Option<HistoryReport> {
        match self {
            Self::Off => None,
            Self::Mutex(hook) => hook.observe(energy, state, gradient),
            #[cfg(feature = "history-nng")]
            Self::Nng(hook) => hook.observe(energy, state, gradient),
        }
    }

    fn mark_accepted(&mut self, minimum: usize) {
        match self {
            Self::Off => {}
            Self::Mutex(hook) => hook.mark_accepted(minimum),
            #[cfg(feature = "history-nng")]
            Self::Nng(hook) => hook.mark_accepted(minimum),
        }
    }

    fn cost(&self) -> (usize, usize, f64) {
        match self {
            Self::Off => (0, 0, 0.0),
            Self::Mutex(hook) => hook.cost(),
            #[cfg(feature = "history-nng")]
            Self::Nng(hook) => hook.cost(),
        }
    }
}

fn total_history_cost(hooks: &[ReplicaHook<'_>]) -> (usize, usize, f64) {
    hooks.iter().fold((0, 0, 0.0), |total, hook| {
        let cost = hook.cost();
        (total.0 + cost.0, total.1 + cost.1, total.2 + cost.2)
    })
}

fn shared_nng_url(config: &BoxEnsembleConfig) -> Option<String> {
    if !matches!(config.history, HistoryMode::Shared) {
        return None;
    }
    let url = match std::env::var("HISTORY_NNG") {
        Ok(url) if !url.is_empty() => url,
        Ok(_) | Err(std::env::VarError::NotPresent) => return None,
        Err(error) => panic!("HISTORY_NNG configuration: {error}"),
    };
    #[cfg(feature = "history-nng")]
    {
        Some(url)
    }
    #[cfg(not(feature = "history-nng"))]
    panic!("HISTORY_NNG={url:?} requires the history-nng feature")
}

#[cfg(feature = "history-nng")]
fn bind_shared_nng(config: &BoxEnsembleConfig, url: Option<&str>) -> Option<HistoryNngServer> {
    let url = url?;
    std::env::var("HISTORY_NNG_SERVE")
        .is_ok_and(|value| value == "1")
        .then(|| {
            HistoryNngServer::bind(url, config.identity_tol, 1e-3)
                .unwrap_or_else(|error| panic!("HISTORY_NNG server setup: {error}"))
        })
}

fn replica_hook<'a>(
    config: &BoxEnsembleConfig,
    nng_url: Option<&str>,
    histories: &'a [Mutex<MinimumHistory>],
    witness: &'a WidthWitness,
    context: &StructureContext,
    widths: &Array1<f64>,
    replica: usize,
) -> ReplicaHook<'a> {
    if let Some(url) = nng_url {
        #[cfg(feature = "history-nng")]
        {
            return HistoryNngClient::dial(url, widths.clone(), config.membership)
                .map(ReplicaHook::Nng)
                .unwrap_or_else(|error| panic!("HISTORY_NNG client setup: {error}"));
        }
        #[cfg(not(feature = "history-nng"))]
        {
            let _ = (url, widths);
        }
    }
    let history = match config.history {
        HistoryMode::None => return ReplicaHook::Off,
        HistoryMode::Private => match histories.get(replica) {
            Some(history) => history,
            None => return ReplicaHook::Off,
        },
        HistoryMode::Shared => match histories.first() {
            Some(history) => history,
            None => return ReplicaHook::Off,
        },
    };
    ReplicaHook::Mutex(SharedDesignHistory::new(
        history,
        context.clone(),
        witness,
        config.membership,
    ))
}

fn nng_minimum_count(hook: Option<&ReplicaHook<'_>>) -> Option<usize> {
    #[cfg(feature = "history-nng")]
    if let Some(ReplicaHook::Nng(client)) = hook {
        return client.minimum_count();
    }
    let _ = hook;
    None
}

/// Refuse a run that would panic or abort, before any callback.
fn check_ensemble(
    bounds: &Bounds<f64>,
    x0: Option<ArrayView1<f64>>,
    config: &BoxEnsembleConfig,
    coverage: &BoxCoverageConfig,
) -> Result<(), InputError> {
    /// A chain keeps the latest sample of every other chain.
    const PER_PEER: usize = 4;
    /// Position, force, step memory and feedback of one chain.
    const PER_COORDINATE: usize = 16;
    const PER_CHAIN: usize = 256;
    input::search_box_with_fixed_axes(bounds)?;
    config.check()?;
    coverage.check()?;
    if let Some(x0) = x0 {
        input::start("x0", x0, bounds)?;
    }
    let replicas = config.replicas;
    let chain = replicas
        .checked_mul(PER_PEER)
        .and_then(|peers| peers.checked_add(bounds.dims.checked_mul(PER_COORDINATE)?))
        .and_then(|numbers| numbers.checked_add(PER_CHAIN));
    input::reserve(
        &format!("replicas = {replicas} chains"),
        chain.and_then(|chain| chain.checked_mul(replicas)),
    )
}

/// Checked form of [`box_ensemble_optimize`].
///
/// # Errors
///
/// As [`try_box_ensemble_optimize_with_coverage`].
pub fn try_box_ensemble_optimize<O, G>(
    obj: &O,
    grad: &G,
    seed: u64,
    x0: Option<ArrayView1<f64>>,
    config: &BoxEnsembleConfig,
) -> Result<BoxEnsembleResult, InputError>
where
    O: Objective<f64>,
    G: Gradient<f64>,
{
    let coverage = BoxCoverageConfig::for_ensemble(config);
    try_box_ensemble_optimize_with_coverage(obj, grad, seed, x0, config, &coverage)
}

/// Checked form of [`box_ensemble_optimize_with_coverage`]. An axis with
/// `low == high` keeps its value.
///
/// # Errors
///
/// [`InputError::Bounds`] for a box that is not finite or not ordered,
/// [`InputError::Argument`] for an `x0` of the wrong length or not finite and
/// for settings that [`BoxEnsembleConfig::check`] or
/// [`BoxCoverageConfig::check`] refuses, and [`InputError::Memory`] for more
/// `replicas` than the allocator can hold.
pub fn try_box_ensemble_optimize_with_coverage<O, G>(
    obj: &O,
    grad: &G,
    seed: u64,
    x0: Option<ArrayView1<f64>>,
    config: &BoxEnsembleConfig,
    coverage_config: &BoxCoverageConfig,
) -> Result<BoxEnsembleResult, InputError>
where
    O: Objective<f64>,
    G: Gradient<f64>,
{
    check_ensemble(obj.bounds(), x0, config, coverage_config)?;
    Ok(box_ensemble_optimize_with_coverage(
        obj,
        grad,
        seed,
        x0,
        config,
        coverage_config,
    ))
}

/// Checked form of [`ensemble_hop_optimize`].
///
/// # Errors
///
/// As [`try_box_ensemble_optimize_with_coverage`].
#[allow(clippy::too_many_arguments)]
pub fn try_ensemble_hop_optimize<O, G>(
    obj: &O,
    grad: Option<&G>,
    seed: u64,
    x0: Option<ArrayView1<f64>>,
    budget: usize,
    replicas: usize,
    history: HistoryMode,
    membership: HistoryMembership,
) -> Result<EnsembleHopResult, InputError>
where
    O: Objective<f64>,
    G: Gradient<f64>,
{
    let config = BoxEnsembleConfig {
        replicas,
        budget,
        history,
        membership,
        ..BoxEnsembleConfig::default()
    };
    check_ensemble(obj.bounds(), x0, &config, &BoxCoverageConfig::default())?;
    Ok(ensemble_hop_optimize(
        obj, grad, seed, x0, budget, replicas, history, membership,
    ))
}

/// Checked form of [`ensemble_hop_optimize_with_config`].
///
/// # Errors
///
/// As [`try_box_ensemble_optimize_with_coverage`], and
/// [`InputError::Argument`] for a Langevin escape without a gradient.
pub fn try_ensemble_hop_optimize_with_config<O, G>(
    obj: &O,
    grad: Option<&G>,
    seed: u64,
    x0: Option<ArrayView1<f64>>,
    config: &BoxEnsembleConfig,
    coverage: &BoxCoverageConfig,
) -> Result<EnsembleHopResult, InputError>
where
    O: Objective<f64>,
    G: Gradient<f64>,
{
    check_ensemble(obj.bounds(), x0, config, coverage)?;
    if grad.is_none() && config.escape != BoxEscape::Gaussian {
        return Err(input::argument("Langevin escape requires a gradient"));
    }
    Ok(ensemble_hop_optimize_with_config(
        obj, grad, seed, x0, config, coverage,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eindir_core::Bounds;
    use ndarray::{Array1, ArrayView1, array};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn occupied_replica() -> Replica {
        let occupied = array![2.0, 2.0];
        let mut feedback = EscapeFeedback::new(1.0, 0.1);
        feedback.register_initial(7);
        Replica {
            rng: StdRng::seed_from_u64(19),
            x: occupied.clone(),
            trial: occupied.clone(),
            cv: occupied,
            f: -1.0,
            work: 13,
            budget: 100,
            hops: 2,
            here: Some(7),
            feedback,
            generation: 2,
        }
    }

    #[test]
    fn accepted_uncertified_trial_clears_the_occupied_history_identity() {
        let mut replica = occupied_replica();
        let destination = array![-2.0, -2.0];
        replica.adopt_trial(true, destination.clone(), -1.5, destination.clone(), None);

        assert_eq!(replica.x, destination);
        assert_eq!(replica.cv, destination);
        assert_eq!(replica.f, -1.5);
        assert_eq!(replica.here, None);
        assert_eq!((replica.work, replica.hops, replica.generation), (13, 2, 2));
    }

    #[test]
    fn return_after_uncertified_adoption_uses_population_known_feedback() {
        let mut replica = occupied_replica();
        replica.adopt_trial(true, array![-2.0, -2.0], -1.5, array![-2.0, -2.0], None);
        let before = replica.feedback.escape();
        let visit = replica.feedback.observe_shared(replica.here, 7, false, 8);

        assert_eq!(visit, crate::methods::minima_hopping::Visit::Known);
        let expected = 1.05 * (1.0 + 0.1 * 7.0_f64.ln());
        assert!((replica.feedback.escape() / before - expected).abs() < 1e-12);
    }

    #[test]
    fn accepted_certified_trial_keeps_its_own_history_identity() {
        let mut replica = occupied_replica();
        let destination = array![-2.0, -2.0];
        let report = HistoryReport {
            minimum: 9,
            is_new: true,
            visits: 0,
            observed_visits: 1,
            first_observation: true,
        };
        replica.adopt_trial(
            true,
            destination.clone(),
            -1.5,
            destination.clone(),
            Some(report),
        );

        assert_eq!(replica.x, destination);
        assert_eq!(replica.cv, destination);
        assert_eq!(replica.f, -1.5);
        assert_eq!(replica.here, Some(9));
        assert_eq!(replica.feedback.escape(), 1.0);
        assert_eq!((replica.work, replica.hops, replica.generation), (13, 2, 2));
    }

    #[test]
    fn rejected_trials_preserve_the_occupied_state_and_history_identity() {
        let report = HistoryReport {
            minimum: 9,
            is_new: true,
            visits: 0,
            observed_visits: 1,
            first_observation: true,
        };
        for certification in [None, Some(report)] {
            let mut replica = occupied_replica();
            replica.adopt_trial(
                false,
                array![-2.0, -2.0],
                -1.5,
                array![-2.0, -2.0],
                certification,
            );

            assert_eq!(replica.x, array![2.0, 2.0]);
            assert_eq!(replica.cv, array![2.0, 2.0]);
            assert_eq!(replica.f, -1.0);
            assert_eq!(replica.here, Some(7));
            assert_eq!(replica.feedback.escape(), 1.0);
            assert_eq!((replica.work, replica.hops, replica.generation), (13, 2, 2));
        }
    }

    struct BoundaryLinear {
        bounds: Bounds<f64>,
        slope: f64,
        evals: AtomicUsize,
        grads: AtomicUsize,
    }

    impl BoundaryLinear {
        fn new(slope: f64) -> Self {
            Self {
                bounds: Bounds::new(array![0.0], array![1.0], 1e-9),
                slope,
                evals: AtomicUsize::new(0),
                grads: AtomicUsize::new(0),
            }
        }
    }

    impl Objective<f64> for BoundaryLinear {
        fn dim(&self) -> usize {
            1
        }

        fn bounds(&self) -> &Bounds<f64> {
            &self.bounds
        }

        fn eval(&self, x: ArrayView1<f64>) -> f64 {
            self.evals.fetch_add(1, Ordering::SeqCst);
            assert_eq!(x.len(), 1);
            assert!(self.bounds.contains(x));
            self.slope * x[0]
        }
    }

    impl Gradient<f64> for BoundaryLinear {
        fn dim(&self) -> usize {
            1
        }

        fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
            self.grads.fetch_add(1, Ordering::SeqCst);
            assert_eq!(x.len(), 1);
            assert!(self.bounds.contains(x));
            array![self.slope]
        }
    }

    #[test]
    fn values_certificate_distinguishes_an_upper_bound_minimum_from_inward_descent() {
        for (slope, expected_projected_gradient) in [(-1.0, 0.0), (1.0, 1.0)] {
            let objective = BoundaryLinear::new(slope);
            let position = array![1.0];
            let mut work = 0;
            let certificate = values_certificate(&objective, position.view(), &mut work, 2)
                .expect("two objective calls certify one box coordinate");

            assert_eq!(work, 2);
            assert_eq!(objective.evals.load(Ordering::SeqCst), work);
            assert_eq!(objective.grads.load(Ordering::SeqCst), 0);
            assert_eq!(certificate.len(), 1);
            assert!(
                (certificate[0] - expected_projected_gradient).abs() < 1e-8,
                "f(x)={slope}x at x=1 requires projected gradient \
                 {expected_projected_gradient}, received {}",
                certificate[0]
            );
        }
    }

    #[test]
    fn analytic_boundary_minimum_enters_history_when_projected_polish_is_stationary() {
        let position = array![1.0];
        let polish_objective = BoundaryLinear::new(-1.0);
        let polished = projected_gradient_polish(
            &polish_objective,
            &polish_objective,
            position.clone(),
            1,
            1.0,
            1e-8,
        );
        assert!(polished.projected_stationary);
        assert_eq!(polished.projected_grad_norm, 0.0);
        assert_eq!(polished.best_grad, Some(array![-1.0]));
        assert_eq!(polished.best_pos, position);
        assert_eq!(polished.best_val, -1.0);
        assert_eq!(polished.n_evals, 1);
        assert_eq!(polished.n_grads, 1);
        assert_eq!(polish_objective.evals.load(Ordering::SeqCst), 1);
        assert_eq!(polish_objective.grads.load(Ordering::SeqCst), 1);

        let objective = BoundaryLinear::new(-1.0);
        let config = BoxEnsembleConfig {
            replicas: 1,
            budget: 4,
            history: HistoryMode::Private,
            ..BoxEnsembleConfig::default()
        };
        let result =
            box_ensemble_optimize(&objective, &objective, 7, Some(position.view()), &config);
        assert_eq!(result.best_pos, position);
        assert_eq!(result.best_val, -1.0);
        assert_eq!(result.n_evals, 1);
        assert_eq!(result.n_grads, 1);
        assert_eq!(objective.evals.load(Ordering::SeqCst), result.n_evals);
        assert_eq!(objective.grads.load(Ordering::SeqCst), result.n_grads);
        assert_eq!(result.hops, 0);
        assert_eq!(
            result.history_observations, 1,
            "a box-KKT minimum must not be rejected for its outward raw gradient"
        );
        assert_eq!(result.history_minima, 1);
    }

    struct TwoWell {
        bounds: Bounds<f64>,
        evals: AtomicUsize,
        grads: AtomicUsize,
    }

    impl TwoWell {
        fn new() -> Self {
            Self {
                bounds: Bounds::new(array![-5.0, -5.0], array![5.0, 5.0], 1e-9),
                evals: AtomicUsize::new(0),
                grads: AtomicUsize::new(0),
            }
        }

        fn wells() -> (Array1<f64>, Array1<f64>) {
            (array![2.0, 2.0], array![-2.0, -2.0])
        }
    }

    impl Objective<f64> for TwoWell {
        fn dim(&self) -> usize {
            2
        }

        fn bounds(&self) -> &Bounds<f64> {
            &self.bounds
        }

        fn eval(&self, x: ArrayView1<f64>) -> f64 {
            self.evals.fetch_add(1, Ordering::Relaxed);
            let (a, b) = Self::wells();
            let da = &x - &a;
            let db = &x - &b;
            let ea = da.dot(&da);
            let eb = db.dot(&db) - 0.5;
            ea.min(eb)
        }
    }

    impl Gradient<f64> for TwoWell {
        fn dim(&self) -> usize {
            2
        }

        fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
            self.grads.fetch_add(1, Ordering::Relaxed);
            let (a, b) = Self::wells();
            let da = &x - &a;
            let db = &x - &b;
            let ea = da.dot(&da);
            let eb = db.dot(&db) - 0.5;
            if ea < eb { 2.0 * da } else { 2.0 * db }
        }
    }

    fn design_hooks(
        _history: &Mutex<MinimumHistory>,
        widths: Array1<f64>,
    ) -> (WidthWitness, StructureContext) {
        let witness = WidthWitness {
            widths,
            identity_tol: IDENTITY_TOL,
        };
        let context = StructureContext::new(None, None, Some("design-box".into()));
        (witness, context)
    }

    #[test]
    fn two_hooks_over_one_minimum_history_see_each_other() {
        let history = Mutex::new(MinimumHistory::new(1e-3).unwrap());
        let (witness, context) = design_hooks(&history, array![10.0, 10.0]);
        let mut first = SharedDesignHistory::new(
            &history,
            context.clone(),
            &witness,
            HistoryMembership::Accepted,
        );
        let mut second =
            SharedDesignHistory::new(&history, context, &witness, HistoryMembership::Accepted);
        let zero = array![0.0, 0.0];
        let a = first
            .observe(-1.0, array![2.0, 2.0].view(), zero.view())
            .unwrap();
        first.mark_accepted(a.minimum);
        let b = second
            .observe(-0.5, array![2.001, 2.0].view(), zero.view())
            .unwrap();
        assert_eq!(a.minimum, b.minimum);
        assert!(!b.is_new);
        assert_eq!(b.observed_visits, 2);
    }

    #[test]
    fn private_histories_do_not_share_identities() {
        let left = Mutex::new(MinimumHistory::new(1e-3).unwrap());
        let right = Mutex::new(MinimumHistory::new(1e-3).unwrap());
        let (witness, context) = design_hooks(&left, array![10.0, 10.0]);
        let mut first = SharedDesignHistory::new(
            &left,
            context.clone(),
            &witness,
            HistoryMembership::Accepted,
        );
        let mut second =
            SharedDesignHistory::new(&right, context, &witness, HistoryMembership::Accepted);
        let zero = array![0.0, 0.0];
        first
            .observe(-1.0, array![2.0, 2.0].view(), zero.view())
            .unwrap();
        let b = second
            .observe(-1.0, array![2.0, 2.0].view(), zero.view())
            .unwrap();
        assert!(b.first_observation);
        assert_eq!(b.observed_visits, 1);
    }

    #[test]
    fn ensemble_respects_the_budget_and_the_box() {
        let obj = TwoWell::new();
        let config = BoxEnsembleConfig {
            replicas: 4,
            budget: 200,
            history: HistoryMode::Shared,
            membership: HistoryMembership::Accepted,
            identity_tol: IDENTITY_TOL,
            shared_deposits: 8,
            shared_visit_policy: SharedVisitPolicy::Tabu,
            escape: BoxEscape::Gaussian,
        };
        let out = box_ensemble_optimize(&obj, &obj, 7, None, &config);
        assert!(out.n_evals + out.n_grads <= 200);
        assert!(obj.evals.load(Ordering::Relaxed) + obj.grads.load(Ordering::Relaxed) <= 200);
        assert!(out.best_val.is_finite());
        for (value, (&lo, &hi)) in out
            .best_pos
            .iter()
            .zip(obj.bounds().low.iter().zip(obj.bounds().high.iter()))
        {
            assert!(*value >= lo - 1e-8 && *value <= hi + 1e-8);
        }
        assert!(out.hops > 0);
        assert!(out.history_minima >= 1);
    }

    #[test]
    fn shared_history_records_both_wells() {
        let obj = TwoWell::new();
        let start = array![2.0, 2.0];
        let config = BoxEnsembleConfig {
            replicas: 4,
            budget: 400,
            history: HistoryMode::Shared,
            membership: HistoryMembership::Accepted,
            identity_tol: IDENTITY_TOL,
            shared_deposits: 8,
            shared_visit_policy: SharedVisitPolicy::Tabu,
            escape: BoxEscape::Gaussian,
        };
        let out = box_ensemble_optimize(&obj, &obj, 11, Some(start.view()), &config);
        assert!(out.best_val.is_finite());
        assert!(
            out.history_minima >= 1,
            "shared history stayed empty: minima={}",
            out.history_minima
        );
        assert!(out.history_observations >= out.history_minima);
    }

    struct Sphere {
        bounds: Bounds<f64>,
    }

    impl Sphere {
        fn new() -> Self {
            Self {
                bounds: Bounds::new(array![-2.0, -2.0, -2.0], array![2.0, 2.0, 2.0], 1e-9),
            }
        }
    }

    impl Objective<f64> for Sphere {
        fn dim(&self) -> usize {
            3
        }
        fn bounds(&self) -> &Bounds<f64> {
            &self.bounds
        }
        fn eval(&self, x: ArrayView1<f64>) -> f64 {
            x.dot(&x)
        }
    }

    impl Gradient<f64> for Sphere {
        fn dim(&self) -> usize {
            3
        }
        fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
            2.0 * &x
        }
    }

    #[test]
    fn production_ensemble_runs_on_a_three_coordinate_box() {
        let obj = Sphere::new();
        let start = array![1.0, 1.0, 1.0];
        let out = ensemble_hop_optimize(
            &obj,
            Some(&obj),
            3,
            Some(start.view()),
            400,
            2,
            HistoryMode::Shared,
            HistoryMembership::Accepted,
        );
        assert!(out.best_val.is_finite());
        assert!(out.best_val <= 3.0);
        assert!(out.charged > 0);
        assert!(out.best_pos.iter().all(|v| v.abs() <= 2.0 + 1e-8));
    }

    struct FiveSphere {
        bounds: Bounds<f64>,
    }

    impl FiveSphere {
        fn new() -> Self {
            Self {
                bounds: Bounds::new(Array1::from_elem(5, -2.0), Array1::from_elem(5, 2.0), 1e-9),
            }
        }
    }

    impl Objective<f64> for FiveSphere {
        fn dim(&self) -> usize {
            5
        }
        fn bounds(&self) -> &Bounds<f64> {
            &self.bounds
        }
        fn eval(&self, x: ArrayView1<f64>) -> f64 {
            x.dot(&x)
        }
    }

    impl Gradient<f64> for FiveSphere {
        fn dim(&self) -> usize {
            5
        }
        fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
            2.0 * &x
        }
    }

    #[test]
    fn a_five_coordinate_box_stays_five_coordinates() {
        let obj = FiveSphere::new();
        let start = Array1::from_elem(5, 1.0);
        let out = ensemble_hop_optimize(
            &obj,
            Some(&obj),
            3,
            Some(start.view()),
            64,
            2,
            HistoryMode::Shared,
            HistoryMembership::Accepted,
        );
        assert_eq!(out.best_pos.len(), 5);
        assert!(out.best_pos.iter().all(|v| v.abs() <= 2.0 + 1e-8));
    }

    #[test]
    fn values_only_one_replica_uses_the_portfolio() {
        let obj = Sphere::new();
        let start = array![1.0, 1.0, 1.0];
        let out = ensemble_hop_optimize::<_, Sphere>(
            &obj,
            None,
            3,
            Some(start.view()),
            64,
            1,
            HistoryMode::Shared,
            HistoryMembership::Accepted,
        );
        assert!(out.best_val.is_finite());
        assert!(out.charged > 0);
        assert!(out.charged <= 64);
        assert_eq!(out.history_minima, 0);
        assert_eq!(out.best_pos.len(), 3);
    }

    #[test]
    fn values_only_replicas_share_a_history() {
        let obj = Sphere::new();
        let start = array![1.0, 1.0, 1.0];
        let out = ensemble_hop_optimize::<_, Sphere>(
            &obj,
            None,
            3,
            Some(start.view()),
            400,
            2,
            HistoryMode::Shared,
            HistoryMembership::Accepted,
        );
        assert!(out.best_val.is_finite());
        assert!(out.charged > 0);
        assert!(out.charged <= 400);
        assert_eq!(out.best_pos.len(), 3);
        assert!(
            out.history_minima >= 1,
            "values-only replicas left history empty: minima={} best={}",
            out.history_minima,
            out.best_val
        );
        assert!(
            out.best_val < 3.0,
            "values-only replicas did not descend: best={}",
            out.best_val
        );
    }

    struct CountingSphere {
        bounds: Bounds<f64>,
        calls: AtomicUsize,
    }

    impl CountingSphere {
        fn new() -> Self {
            Self {
                bounds: Bounds::new(Array1::from_elem(6, -2.0), Array1::from_elem(6, 2.0), 1e-9),
                calls: AtomicUsize::new(0),
            }
        }
    }

    impl Objective<f64> for CountingSphere {
        fn dim(&self) -> usize {
            6
        }
        fn bounds(&self) -> &Bounds<f64> {
            &self.bounds
        }
        fn eval(&self, x: ArrayView1<f64>) -> f64 {
            self.calls.fetch_add(1, Ordering::SeqCst);
            x.dot(&x)
        }
    }

    impl Gradient<f64> for CountingSphere {
        fn dim(&self) -> usize {
            6
        }
        fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            2.0 * &x
        }
    }

    #[test]
    fn every_box_callback_charges_the_ledger() {
        let obj = CountingSphere::new();
        let start = Array1::from_elem(6, 1.0);
        let out = ensemble_hop_optimize(
            &obj,
            Some(&obj),
            3,
            Some(start.view()),
            32,
            2,
            HistoryMode::Shared,
            HistoryMembership::Accepted,
        );
        let n = obj.calls.load(Ordering::SeqCst);
        assert!(n > 0);
        assert!(out.charged > 0);
        assert!(out.charged <= 32);
        assert!(
            n <= out.charged,
            "uncharged callback: n={n} charged={}",
            out.charged
        );
    }

    #[test]
    fn caller_stop_ends_the_box_ensemble() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};

        const AFTER: usize = 30;
        struct Halt {
            bounds: Bounds<f64>,
            calls: AtomicUsize,
            stop: Arc<AtomicBool>,
        }
        impl Objective<f64> for Halt {
            fn dim(&self) -> usize {
                2
            }
            fn bounds(&self) -> &Bounds<f64> {
                &self.bounds
            }
            fn eval(&self, x: ArrayView1<f64>) -> f64 {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                if n + 1 >= AFTER {
                    self.stop.store(true, Ordering::SeqCst);
                }
                assert!(n < AFTER + 16, "box kept evaluating after the stop ({n})");
                x.dot(&x)
            }
        }
        impl Gradient<f64> for Halt {
            fn dim(&self) -> usize {
                2
            }
            fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                if n + 1 >= AFTER {
                    self.stop.store(true, Ordering::SeqCst);
                }
                assert!(
                    n < AFTER + 16,
                    "box kept differentiating after the stop ({n})"
                );
                2.0 * &x
            }
        }
        let stop = Arc::new(AtomicBool::new(false));
        let _bound = crate::caller_stop::Bind::new(Arc::clone(&stop));
        let obj = Halt {
            bounds: Bounds::new(Array1::from_elem(2, -2.0), Array1::from_elem(2, 2.0), 1e-9),
            calls: AtomicUsize::new(0),
            stop,
        };
        let config = BoxEnsembleConfig {
            budget: 20_000,
            replicas: 2,
            ..BoxEnsembleConfig::default()
        };
        let start = Array1::from_elem(2, 1.0);
        let started = Instant::now();
        let out = box_ensemble_optimize(&obj, &obj, 5, Some(start.view()), &config);
        let calls = obj.calls.load(Ordering::SeqCst);
        assert!(calls <= AFTER + 16, "box made {calls} calls");
        assert!(started.elapsed() < Duration::from_secs(2));
        assert!(out.best_val.is_finite());
        assert_eq!(out.best_pos.len(), 2);
    }

    #[test]
    fn an_idle_stop_does_not_change_box_calls() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        fn once(bound: bool) -> (usize, usize, f64) {
            let obj = CountingSphere::new();
            let stop = Arc::new(AtomicBool::new(false));
            let _guard = bound.then(|| crate::caller_stop::Bind::new(stop));
            let config = BoxEnsembleConfig {
                budget: 48,
                replicas: 2,
                ..BoxEnsembleConfig::default()
            };
            let start = Array1::from_elem(6, 1.0);
            let out = box_ensemble_optimize(&obj, &obj, 4, Some(start.view()), &config);
            (obj.calls.load(Ordering::SeqCst), out.n_evals, out.best_val)
        }
        assert_eq!(once(false), once(true));
    }
}
