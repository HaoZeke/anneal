//! A Hamiltonian proposal for the hopping chain, adapted rather than tuned.
//!
//! Basin hopping and the genetic algorithms it competes with propose by
//! displacing every coordinate uniformly and independently. That proposal is
//! isotropic, so it ignores every direction the landscape has, and its
//! amplitude is a constant a human swept until the acceptance ratio looked
//! right. This crate's library uses 0.38 on a Lennard-Jones cluster for exactly
//! that reason. Neither property survives contact with a different potential or
//! a different size.
//!
//! Sampling theory replaced both a decade ago. The direction comes from the
//! gradient through Hamiltonian dynamics, the trajectory length comes from the
//! no-U-turn criterion, and the step size comes from dual averaging against a
//! target acceptance. What is left for a human to set is which mass matrix to
//! use, which this module measures, and in practice the depth cap.
//!
//! # What this is, and what it is not
//!
//! The chain walks the quenched surface `Ẽ(x) = E(Q(x))`, which is piecewise
//! constant on basins and therefore has no gradient anywhere useful. HMC cannot
//! run on it. So the Hamiltonian dynamics runs on the *underlying* potential
//! `E`, and its endpoint is quenched before the acceptance test, which stays on
//! quenched energies exactly as basin hopping requires. The trajectory replaces
//! the random kick and nothing else.
//!
//! This is a proposal, not a sampler of the quenched measure. Three separate
//! facts, stated plainly because each is a place a reader could be misled:
//!
//! 1. The trajectory is a valid HMC proposal for `exp(-E/T_traj)` on the raw
//!    surface. The integrator and the no-U-turn tree are those of
//!    [`eindir_sample`], which tests the integrator's reversibility.
//! 2. The quench `Q` in front of the acceptance test is many-to-one: a whole
//!    basin of trial points maps to one minimum. So the induced proposal kernel
//!    on minima is not symmetric, and the chain is not a Metropolis chain for
//!    `exp(-Ẽ/T)` however the trial point was generated. That is a property of
//!    basin hopping as a method family, shared with every implementation of it
//!    including the uniform-displacement control, and not something introduced
//!    here.
//! 3. The model-Hessian metric depends on position, so it varies from proposal
//!    to proposal and adds a second asymmetry on top of the quench's. That one
//!    *is* introduced here, so it is measured:
//!    [`HopDiagnostics::metric_drift`] reports how much the kinetic form
//!    changes across a trajectory.
//!
//! The stationary distribution of the resulting chain is the one the acceptance
//! rule defines. The reason to run it is that the gradient chooses the
//! direction of a hop at a reach matched to the kick's, not that it samples a
//! named measure.
//!
//! # What a proposal costs
//!
//! Each leapfrog leaf is one evaluation of the potential and its gradient,
//! charged. On a pairwise potential the two share the pair loop, so a leaf is
//! one charge rather than two. A trajectory of `2^d - 1` leaves therefore costs
//! that many charges against zero for a random kick, and both are followed by a
//! quench. In the LJ38 runs below the quench takes 76 charges per hop after a
//! kick and 64 after a trajectory with `M = I`, 27 and 28 of them in the
//! screen. The comparison the campaign makes is at equal *total* charge, so the
//! HMC arm takes fewer hops and each has to be worth more.
//!
//! [`HopConfig::max_depth`] defaults to 5, capping a trajectory at 31 leaves,
//! which puts a hop within a factor of two of the control's cost. The gradient
//! at the start costs one more charge, and each step search a few. The cap is a
//! budget decision and it silently truncates the no-U-turn criterion whenever
//! it binds, so [`HopDiagnostics::depth_capped`] counts how often, and a rate
//! near one means the arm is running fixed-length HMC with the label of NUTS.
//!
//! # The momentum scale is adapted against reach, not against energy
//!
//! `T_traj` sets the energy the momentum draw injects: with `dim` degrees of
//! freedom the draw carries `dim T_traj / 2` in energy units, so the trajectory
//! runs on an energy shell that far above the minimum it started in. Something
//! has to set it, and the two obvious candidates are both wrong.
//!
//! The chain's Metropolis temperature has nothing to do with it. The 0.8 that
//! Wales and Doye use is a threshold on differences between *minima*, and it
//! does not say how far a trajectory moves a structure. On LJ38 the scale that
//! does so settles at 3.2 with `M = I` and 2.6 with the model Hessian, and it
//! changes with the depth cap.
//!
//! Matching the energy the control's kick injects is also wrong, and this one
//! is worth stating because it looks right. A uniform kick of half-width 0.38
//! moves each coordinate of a Lennard-Jones cluster by up to a third of the
//! equilibrium separation `2^(1/6)` and often drives some pair onto the
//! `r^-12` wall. One pair there costs 417 at 0.6 of that separation and 3968
//! at half of it, in units where the pair well is 1. That is no small
//! perturbation, and the closest pairs dominate the energy injected. Basin
//! hopping tolerates that because the trial configuration is never evaluated
//! for acceptance, only its quench is, so the wall energy is absorbed by the
//! relaxation and never appears in the chain. An HMC trajectory carrying that
//! energy as kinetic energy would have nothing to absorb it.
//!
//! What the two proposals genuinely have in common is how far they move the
//! structure, which is also what the campaign is about: the mechanisms that
//! paid in this crate changed what a hop can reach. So `T_traj` is adapted
//! until the trajectory's rigid-free displacement matches the control kick's,
//! which for a uniform draw of half-width `h` is `h sqrt(dim / 3)` exactly.
//! Displacement scales as `sqrt(T_traj)`, so the update is a damped Newton step
//! in `log T_traj`, run during warmup alongside dual averaging and frozen with
//! it. It costs no charged evaluations at all, carries no constant that is
//! specific to Lennard-Jones or to a cluster size, and leaves the two arms
//! matched on reach and differing only in direction, which is the comparison
//! worth making.
//!
//! # What it measured
//!
//! LJ38 at 4e5 charged evaluations, seeds 0 to 23 in each arm, with Wilson 95
//! per cent intervals. The row without an `ARM` leaves that argument out:
//!
//! ```text
//! cargo run --release --example cluster_bench -- lj 38 400000 24 ARM
//! ```
//!
//! | `ARM` | proposal | solved | 95% CI | charged/hop |
//! |-------|----------|--------|--------|-------------|
//! | `kick` | the uniform displacement alone | 20/24 | [0.64, 0.93] | 76 |
//! | `hmc-hess` | trajectory, model Hessian | 17/24 | [0.51, 0.85] | 96 |
//! | none | the default five-kernel library | 14/24 | [0.39, 0.76] | 62 |
//! | `hmc` | trajectory, `M = I` | 9/24 | [0.21, 0.57] | 96 |
//! | `hmc-diag` | trajectory, Stan's estimated diagonal | 1/24 | [0.01, 0.20] | 91 |
//!
//! Charges per hop, here and above and below, are all such charges of the 24
//! runs over all their hops, rounded down as the example prints them.
//!
//! The p values here are from two-sided Fisher exact tests, uncorrected for
//! the ten pairs of arms.
//!
//! The trajectory does not beat the kick it was written to replace. It solves
//! fewer runs with `M = I` (p = 0.003) and with the estimated diagonal
//! (p < 1e-6), and both gaps survive a Bonferroni correction for ten pairs.
//! With the model Hessian 17 against 20 is within chance (p = 0.49), at a
//! quarter more charge per hop. The reach is matched, so such a hop covers
//! less distance per charge than a kick.
//!
//! The default library draws from the kick, a single-point step, surface
//! relocation, shell rotation and symmetrisation. Only `hmc-diag` differs from
//! it (p = 9e-5). The other arms do not: p = 0.55 for `hmc-hess`, 0.25 for
//! `hmc` and 0.11 for `kick`. The model Hessian solves more runs than `M = I`
//! at p = 0.04, which that correction would not leave standing.
//!
//! So 24 seeds show large gaps only. Against 20/24 an arm has to fall to 12/24
//! before p drops below 0.05. These runs do not rank the kick, the model
//! Hessian and the library, and they say nothing about another size or
//! potential.
//!
//! # Which parts fired, and which did not
//!
//! A solve count cannot tell a mechanism that works poorly from one that does
//! not run, so each part carries its own instrument. The values are means over
//! the same 24 seeds, apart from charges per hop.
//!
//! Dual averaging works. The acceptance statistic is 0.813 with `M = I` and
//! 0.807 with the model Hessian against a target of 0.8, at step sizes the
//! chains found themselves: 2.1e-2 to 2.4e-2 and 4.9e-2 to 5.8e-2.
//!
//! The metric matters. The model Hessian carries a condition bound of 1.2e2
//! ([`HopDiagnostics::metric_span`]) and buys a step 2.4 times larger at the
//! same acceptance, which is what a preconditioner is for.
//!
//! The no-U-turn criterion rarely fires. The depth cap of 5 bound on 99.2 per
//! cent of identity proposals and 95.2 per cent of model-Hessian ones. Runs of
//! both arms with `HMC_MAX_DEPTH` at 4, 7 and 10 still hit it on 79 to 99.9 per
//! cent, at up to 1010 charges per hop, and none of them solved more than its
//! arm does at 5. The reach adaptation can account for this: with `M = I` it
//! lowers `T_traj` from 17 at a cap of 4 to 0.61 at a cap of 10, and a
//! trajectory told to cover a fixed short distance seldom turns around. So the
//! cap sets the trajectory length, which remains a parameter.
//!
//! Stan's estimated metric does harm. Its condition number
//! ([`HopDiagnostics::metric_condition`]) averages 1.5e3 and reaches 5.2e3,
//! which is not curvature: the target is invariant under
//! permuting indistinguishable points and under rotating all of them, so its
//! population covariance is isotropic and that anisotropy is a finite-sample
//! artefact. The acceptance statistic is 0.911, the trajectory reaches
//! 1.57 against a target of 2.34, and 13 of the 24 runs end above -173.134317,
//! which no run of another arm in the table does.
//!
//! Divergences are rare: 5e-4 of proposals under the two working metrics and
//! 1.5e-3 under the diagonal. At a divergence the closest pair sits at 0.62
//! (`M = I`) and 0.70 (model Hessian) of the mean spacing, on the `r^-12` wall.

use ndarray::{Array1, ArrayView1, ArrayViewMut1};
use rand::Rng;

use eindir_sample::{
    Chain, Draw, DualAverage, Error, Evaluation, NutsConfig, Setup, Tangent, Target,
    WarmupSchedule, kinetic, sample_into,
};

use crate::error::InputError;
use crate::hmc::metric::{Frozen, MetricAdaptation, MetricKind};
use crate::hmc::{energy_cap, refused};
use crate::input::argument;
use crate::methods::cluster_hopping::Ledger;

/// Window of the step search.
const STEP_WINDOW: (f64, f64) = (1e-12, 1e6);

/// Settings for the Hamiltonian proposal. Shared and immutable across chains.
#[derive(Debug, Clone)]
pub struct HopConfig {
    /// Points in a structure.
    pub n_points: usize,
    /// Which mass matrix to run.
    pub metric: MetricKind,
    /// Warmup hops, during which the step size and metric adapt.
    pub warmup_hops: usize,
    /// Largest doubling depth, at most 20. A trajectory holds at most
    /// `2^d - 1` leaves, and a depth of 0 proposes the start itself.
    pub max_depth: u32,
    /// Target acceptance statistic for dual averaging, in `(0, 1)`.
    pub target_accept: f64,
    /// Half-width of the control displacement the reach is matched to.
    ///
    /// The comparison is against this crate's own
    /// [`crate::methods::cluster_hopping::ClusterMove::AllPoints`], whose
    /// library value is 0.38.
    pub control_step: f64,
    /// Rigid-free distance a proposal should cover, when the caller wants to
    /// set it rather than take the control's.
    ///
    /// The default is `control_step * sqrt(dim / 3)`, which is the exact root
    /// mean square displacement of a uniform draw of that half-width over `dim`
    /// coordinates.
    pub target_reach: Option<f64>,
    /// Proposals between metric-drift measurements.
    ///
    /// The measurement rebuilds the metric at the endpoint, which is a dense
    /// factorisation, so it runs on a schedule rather than every hop. It
    /// charges nothing.
    pub drift_period: usize,
    /// Trajectory temperature, when the caller wants to set it rather than have
    /// it calibrated.
    pub trajectory_temperature: Option<f64>,
}

impl HopConfig {
    /// Defaults for a cluster of `n_points` under `metric`.
    pub fn new(n_points: usize, metric: MetricKind) -> Self {
        Self {
            n_points,
            metric,
            warmup_hops: 150,
            max_depth: 5,
            target_accept: 0.8,
            control_step: 0.38,
            target_reach: None,
            drift_period: 64,
            trajectory_temperature: None,
        }
    }

    /// Rigid-free distance a proposal should cover.
    ///
    /// A uniform draw of half-width `h` on each of `dim` coordinates has
    /// `E|d|^2 = dim h^2 / 3`, so the root mean square displacement is
    /// `h sqrt(dim / 3)` with no approximation.
    pub fn reach(&self) -> f64 {
        match self.target_reach {
            Some(d) => d,
            None => self.control_step * (self.n_points as f64).sqrt(),
        }
    }
}

/// One proposal and everything measured while making it.
#[derive(Debug, Clone)]
pub(crate) struct HopProposal {
    /// The trajectory endpoint, to be quenched by the caller.
    pub(crate) x: Array1<f64>,
    /// Mean Metropolis acceptance probability over the trajectory's leaves.
    ///
    /// This is the statistic dual averaging consumes, and it is *not* the
    /// chain's acceptance rate: the chain accepts on quenched energies.
    pub(crate) accept_stat: f64,
    /// Doubling depth reached.
    pub(crate) depth: u32,
    /// Leapfrog leaves evaluated, which is what the ledger was charged.
    pub(crate) leaves: usize,
    /// Whether the doubling stopped because it hit [`HopConfig::max_depth`].
    pub(crate) capped: bool,
    /// Whether any leaf passed the energy cap or lost a finite energy.
    pub(crate) diverged: bool,
    /// Smallest pair separation reached, in units of the mean spacing.
    ///
    /// The structural coordinate of a divergence: values below about 0.7 are on
    /// the repulsive wall, which is where an explicit integrator fails on this
    /// potential.
    pub(crate) min_separation: f64,
}

/// Per-arm counters, which are the result rather than an error path.
///
/// Every field here answers "did the mechanism fire", which a solve count
/// cannot. Eleven mechanisms in this campaign executed without acting and each
/// was invisible until an instrument aimed at the mechanism existed.
#[derive(Debug, Clone, Default)]
pub struct HopDiagnostics {
    /// Proposals made.
    pub proposals: u64,
    /// Proposals with a divergent leaf.
    pub divergences: u64,
    /// Proposals stopped by the depth cap rather than by a U-turn.
    pub depth_capped: u64,
    /// Sum of depths, for the mean.
    pub depth_sum: u64,
    /// Count of proposals at each depth, indexed by depth.
    pub depth_histogram: Vec<u64>,
    /// Sum of acceptance statistics, for the mean against the target.
    pub accept_sum: f64,
    /// Leapfrog leaves evaluated in total, which is the charge the arm spent on
    /// trajectories.
    pub leaves: u64,
    /// Sum of the minimum pair separations at divergent proposals.
    pub divergent_separation_sum: f64,
    /// Relative change in the kinetic form across a trajectory, summed.
    pub metric_drift_sum: f64,
    /// Metric-drift measurements taken.
    pub metric_drift_count: u64,
    /// Step size the chain froze at.
    pub epsilon_final: f64,
    /// Trajectory temperature the calibration produced.
    pub trajectory_temperature: f64,
    /// Condition number of the adapted diagonal metric, one when it carries no
    /// anisotropy.
    pub metric_condition: f64,
    /// Sum of the metric's own condition bound, for the mean.
    ///
    /// One says the metric is the identity under another name. Reported for
    /// every arm, so a metric that runs and carries nothing is identified as
    /// such rather than read as a weak effect.
    pub metric_span_sum: f64,
    /// Sum of rigid-free distances covered, for the mean.
    pub reach_sum: f64,
    /// Distance the reach adaptation is aiming at.
    pub reach_target: f64,
}

impl HopDiagnostics {
    /// Mean doubling depth.
    pub fn mean_depth(&self) -> f64 {
        if self.proposals == 0 {
            0.0
        } else {
            self.depth_sum as f64 / self.proposals as f64
        }
    }

    /// Fraction of proposals that diverged.
    pub fn divergence_rate(&self) -> f64 {
        if self.proposals == 0 {
            0.0
        } else {
            self.divergences as f64 / self.proposals as f64
        }
    }

    /// Fraction of proposals the depth cap truncated.
    pub fn cap_rate(&self) -> f64 {
        if self.proposals == 0 {
            0.0
        } else {
            self.depth_capped as f64 / self.proposals as f64
        }
    }

    /// Mean acceptance statistic, which dual averaging should have driven to
    /// the target.
    pub fn mean_accept(&self) -> f64 {
        if self.proposals == 0 {
            0.0
        } else {
            self.accept_sum / self.proposals as f64
        }
    }

    /// Mean minimum pair separation among divergent proposals, in units of the
    /// mean spacing.
    pub fn divergent_separation(&self) -> f64 {
        if self.divergences == 0 {
            0.0
        } else {
            self.divergent_separation_sum / self.divergences as f64
        }
    }

    /// Mean relative change in the kinetic form across a trajectory.
    pub fn metric_drift(&self) -> f64 {
        if self.metric_drift_count == 0 {
            0.0
        } else {
            self.metric_drift_sum / self.metric_drift_count as f64
        }
    }

    /// Mean condition bound of the metric the chain integrated with.
    pub fn metric_span(&self) -> f64 {
        if self.proposals == 0 {
            1.0
        } else {
            self.metric_span_sum / self.proposals as f64
        }
    }

    /// Mean rigid-free distance a proposal covered.
    pub fn mean_reach(&self) -> f64 {
        if self.proposals == 0 {
            0.0
        } else {
            self.reach_sum / self.proposals as f64
        }
    }

    /// One line, for a campaign log.
    ///
    /// Every field is an instrument aimed at whether the mechanism fired.
    /// `cap` near one says NUTS is truncated to fixed-length HMC; `cond` near
    /// one says the estimated metric carries no anisotropy; `reach` far from
    /// its target says the momentum adaptation never converged.
    pub fn report(&self, name: &str) -> String {
        format!(
            "hmc {name}  proposals {}  leaves {}  depth {:.2} (cap {:.3})  \
             accept {:.3}  diverge {:.4} at sep {:.3}  eps {:.4e}  \
             T_traj {:.4e}  reach {:.3}/{:.3}  cond {:.3}  span {:.4e}  \
             drift {:.4}",
            self.proposals,
            self.leaves,
            self.mean_depth(),
            self.cap_rate(),
            self.mean_accept(),
            self.divergence_rate(),
            self.divergent_separation(),
            self.epsilon_final,
            self.trajectory_temperature,
            self.mean_reach(),
            self.reach_target,
            self.metric_condition,
            self.metric_span(),
            self.metric_drift(),
        )
    }

    /// The depth distribution, as counts per depth.
    ///
    /// A mean depth and a cap rate do not say whether the trajectory length is
    /// varying at all. This does: a histogram piled on the cap is fixed-length
    /// HMC, and a spread one is the no-U-turn criterion choosing.
    pub fn depth_report(&self) -> String {
        let mut s = String::from("depths");
        for (d, c) in self.depth_histogram.iter().enumerate() {
            s.push_str(&format!(" {d}:{c}"));
        }
        s
    }
}

/// Value and gradient of the underlying potential, charged to the ledger.
///
/// One closure returns both because on a pairwise potential they share the pair
/// loop, and splitting them doubles the charge for arithmetic already done.
/// `None` means the ledger is spent.
pub(crate) type Energy<'a> =
    &'a mut dyn FnMut(&mut Ledger, ArrayView1<f64>) -> Option<(f64, Array1<f64>)>;

/// The charged potential as the core's target.
struct Charged<'a, 'b> {
    ledger: &'a mut Ledger,
    eval: &'a mut Energy<'b>,
    dim: usize,
}

impl Target for Charged<'_, '_> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        let Some((energy, slope)) = (self.eval)(self.ledger, ArrayView1::from(q)) else {
            return Ok(Evaluation::Exhausted);
        };
        if slope.len() != gradient.len() {
            return Err(Error::Dimension {
                expected: gradient.len(),
                got: slope.len(),
            });
        }
        ArrayViewMut1::from(gradient).assign(&slope);
        Ok(Evaluation::Energy(energy))
    }
}

/// One chain's adaptation state.
///
/// Owned per chain and never shared. A replica ladder needs one of these per
/// rung: a hot rung and a cold rung converge to different step sizes because
/// they traverse differently conditioned regions, and a swap moves
/// configurations between rungs while this stays with the temperature.
pub(crate) struct HopChain {
    /// Step-size adaptation, `None` when the next proposal has to search.
    step: Option<DualAverage>,
    /// Metric estimation and the metric choice.
    metric: MetricAdaptation,
    /// Where the chain sits in Stan's warmup schedule.
    schedule: WarmupSchedule,
    /// The core's phase-space state.
    chain: Chain,
    tangent: Tangent,
    /// Counters.
    pub(crate) diag: HopDiagnostics,
    /// Energy the momentum draw injects, per degree of freedom.
    traj_temp: f64,
    /// Whether the caller pinned the trajectory temperature.
    traj_temp_fixed: bool,
    /// Reach observations folded into the momentum scale.
    reach_updates: u64,
    /// Proposals since the last metric-drift measurement.
    since_drift: usize,
}

impl HopChain {
    /// A fresh chain under `cfg`.
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] for a structure without points or a trajectory
    /// temperature that is not finite and positive.
    pub(crate) fn new(cfg: &HopConfig) -> Result<Self, InputError> {
        let dim = 3 * cfg.n_points;
        // A shell one energy unit above the minimum, which for a pairwise
        // potential is a fraction of one well depth spread over every degree of
        // freedom. Cold enough that a first trajectory cannot diverge before
        // the adaptation has seen anything, and the adaptation is multiplicative
        // so it climbs from here geometrically.
        let traj_temp = cfg
            .trajectory_temperature
            .unwrap_or(2.0 / dim.max(1) as f64);
        Ok(Self {
            step: None,
            metric: MetricAdaptation::new(cfg.metric, cfg.n_points),
            schedule: WarmupSchedule::new(cfg.warmup_hops),
            chain: Chain::from_energy(&vec![0.0; dim], 0.0, traj_temp).map_err(refused)?,
            tangent: Tangent::free(dim).map_err(refused)?,
            diag: HopDiagnostics {
                metric_condition: 1.0,
                reach_target: cfg.reach(),
                ..Default::default()
            },
            traj_temp,
            traj_temp_fixed: cfg.trajectory_temperature.is_some(),
            reach_updates: 0,
            since_drift: 0,
        })
    }

    /// Folds one observed reach into the momentum scale.
    ///
    /// Displacement scales as the square root of the trajectory temperature at
    /// fixed step and leaf count, so `d log D / d log T = 1/2` and the Newton
    /// step is `log T += 2 log(D_target / D)`. The gain decays as `1 / (m + 8)`
    /// so the recursion converges, and each update is capped at a factor of two
    /// so one anomalous trajectory cannot move the scale by orders of
    /// magnitude. Charges nothing.
    ///
    /// Two timescales: the step size adapts on every hop and the momentum scale
    /// on a decaying gain beneath it, so dual averaging tracks the shell rather
    /// than fighting it.
    fn learn_reach(&mut self, cfg: &HopConfig, reach: f64) {
        if self.traj_temp_fixed || !self.schedule.warming() {
            return;
        }
        if !(reach > 0.0) || !reach.is_finite() {
            return;
        }
        let target = cfg.reach();
        self.reach_updates += 1;
        let gain = 1.0 / (self.reach_updates as f64 + 8.0);
        let step = (2.0 * rgsafemath_core::ln_certified(target / reach) * gain).clamp(
            -rgsafemath_core::ln_certified(2.0f64),
            rgsafemath_core::ln_certified(2.0f64),
        );
        self.traj_temp =
            rgsafemath_core::exp_certified(rgsafemath_core::ln_certified(self.traj_temp) + step)
                .clamp(1e-12, 1e6);
        self.diag.trajectory_temperature = self.traj_temp;
    }

    /// Draws one Hamiltonian proposal from `x`.
    ///
    /// `energy` is the potential at `x`, already paid for by the caller's
    /// quench. Returns `Ok(None)` when the ledger runs out, which leaves the
    /// chain where it was. A divergence is an ordinary proposal with
    /// [`HopProposal::diverged`] set.
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] for a start or a gradient of the wrong length,
    /// for a start energy that is not finite, and for a metric or a setting
    /// that the core refuses.
    pub(crate) fn propose<R: Rng + ?Sized>(
        &mut self,
        cfg: &HopConfig,
        ledger: &mut Ledger,
        x: ArrayView1<f64>,
        energy: f64,
        eval: &mut Energy<'_>,
        rng: &mut R,
    ) -> Result<Option<HopProposal>, InputError> {
        let dim = 3 * cfg.n_points;
        if x.len() != dim {
            return Err(argument(format!(
                "a proposal needs {dim} coordinates, not {}",
                x.len()
            )));
        }
        if !energy.is_finite() {
            return Err(argument(format!("the start energy is {energy}")));
        }
        let Some((_, slope)) = eval(ledger, x) else {
            return Ok(None);
        };
        if slope.len() != dim {
            return Err(argument(format!(
                "the gradient has {} components for {dim} coordinates",
                slope.len()
            )));
        }

        // The metric is built once here and held for the whole trajectory, so
        // the Hamiltonian stays separable and leapfrog stays symplectic.
        self.metric.observe(x);
        let metric = self.metric.freeze(x).map_err(refused)?;
        // How much anisotropy the metric this arm runs actually carries, which
        // is the quantity the three-arm comparison turns on. Averaged over
        // proposals rather than taken once, since it is a property of the
        // structures the chain visits.
        self.diag.metric_span_sum += metric.span;

        let out = if slope.iter().all(|g| g.is_finite()) {
            let mut target = Charged { ledger, eval, dim };
            self.chain
                .set_temperature(self.traj_temp)
                .map_err(refused)?;
            self.chain
                .reload(
                    &mut target,
                    &x.to_vec(),
                    None,
                    Some((energy, &slope.to_vec())),
                )
                .map_err(refused)?;
            match self.trajectory(cfg, &mut target, &metric, rng) {
                Ok(Some(out)) => out,
                Ok(None) | Err(Error::Exhausted) => return Ok(None),
                Err(err) => return Err(refused(err)),
            }
        } else {
            // No trajectory can leave a point without a force. The proposal
            // is the start itself, counted as divergent.
            HopProposal {
                x: x.to_owned(),
                accept_stat: 0.0,
                depth: 0,
                leaves: 0,
                capped: false,
                diverged: true,
                min_separation: min_separation(x, cfg.n_points),
            }
        };

        // How far the proposal actually moved the structure, with rigid motion
        // removed because the basin descriptor is invariant to it and a
        // trajectory that only translated the cluster has reached nothing.
        let mut d = (&out.x - &x).to_vec();
        metric.rigid.project_out(&mut d);
        let reach = d.iter().map(|c| c * c).sum::<f64>().sqrt();
        self.diag.reach_sum += reach;
        // A divergent trajectory's endpoint is on the repulsive wall and its
        // displacement says nothing about what the momentum scale buys, so it
        // is not fed to the reach adaptation.
        if !out.diverged {
            self.learn_reach(cfg, reach);
        }

        // Adaptation, then the schedule. A start without a force teaches
        // nothing to a chain that has yet to search for its step.
        let warming = self.schedule.warming();
        let closed = warming && self.schedule.advance();
        let ended = warming && !self.schedule.warming();
        if closed || ended {
            self.metric.close_window();
            self.diag.metric_condition = self.metric.condition();
        }
        if let Some(step) = &mut self.step {
            if warming {
                step.learn(out.accept_stat);
            }
            if ended {
                step.freeze();
            }
            self.diag.epsilon_final = step.epsilon();
        }
        // The step that hits the target under one metric is not the one that
        // hits it under another, so a closed window asks for a new search. So
        // does every proposal of a chain without warmup.
        if closed || !warming {
            self.step = self.step.take().filter(DualAverage::is_frozen);
        }

        self.diag.proposals += 1;
        self.diag.leaves += out.leaves as u64;
        self.diag.depth_sum += out.depth as u64;
        if self.diag.depth_histogram.len() <= out.depth as usize {
            self.diag.depth_histogram.resize(out.depth as usize + 1, 0);
        }
        self.diag.depth_histogram[out.depth as usize] += 1;
        self.diag.accept_sum += out.accept_stat;
        if out.capped {
            self.diag.depth_capped += 1;
        }
        if out.diverged {
            self.diag.divergences += 1;
            self.diag.divergent_separation_sum += out.min_separation;
        }

        // How much the metric moved over the trajectory. Charges nothing, and
        // it is the instrument for the one asymmetry this module introduces
        // beyond the quench's.
        self.since_drift += 1;
        if self.since_drift >= cfg.drift_period.max(1) {
            self.since_drift = 0;
            let drift = self
                .metric
                .freeze(out.x.view())
                .and_then(|end| metric_drift(&metric, &end, dim, rng));
            if let Ok(drift) = drift {
                self.diag.metric_drift_sum += drift;
                self.diag.metric_drift_count += 1;
            }
        }

        Ok(Some(out))
    }

    /// The step search when one is due, then one no-U-turn trajectory. The
    /// result is `None` when the budget ran out.
    ///
    /// The core moves in coordinates whitened by the temperature, so this
    /// module's step is the core's times `sqrt(T_traj)`.
    fn trajectory<R: Rng + ?Sized>(
        &mut self,
        cfg: &HopConfig,
        target: &mut Charged<'_, '_>,
        metric: &Frozen,
        rng: &mut R,
    ) -> Result<Option<HopProposal>, Error> {
        let setup = Setup {
            metric: &metric.core,
            constraint: None,
            tangent: &self.tangent,
        };
        let unit = self.traj_temp.sqrt();
        let step = match &self.step {
            Some(step) => step.epsilon(),
            // Hoffman and Gelman's reasonable-epsilon search, so no step size
            // is carried in as a constant.
            None => {
                let (lo, hi) = (STEP_WINDOW.0 / unit, STEP_WINDOW.1 / unit);
                let (found, _) =
                    self.chain
                        .initial_step_from(target, &setup, rng, unit.recip(), lo, hi)?;
                let step = DualAverage::new(found * unit)?.with_target(cfg.target_accept)?;
                self.step.insert(step).epsilon()
            }
        };
        // A target that accepts nothing drives the average below the smallest
        // number, which the core refuses as a step.
        let step = (step / unit).clamp(f64::MIN_POSITIVE, f64::MAX);
        let config = NutsConfig::new(step, cfg.max_depth)?.with_energy_cap(energy_cap()?);
        let drawing = self
            .chain
            .nuts(target, &setup, &config, config.step(), rng)?;
        if drawing.exhausted {
            return Ok(None);
        }
        Ok(Some(HopProposal {
            x: Array1::from(self.chain.position().to_vec()),
            accept_stat: drawing.accept_stat,
            depth: drawing.depth,
            leaves: drawing.leaves as usize,
            capped: drawing.capped,
            diverged: drawing.divergence,
            min_separation: if drawing.divergence {
                min_separation(ArrayView1::from(&drawing.divergent_point), cfg.n_points)
            } else {
                0.0
            },
        }))
    }
}

/// Relative change of the kinetic form between the metrics at the two ends of
/// a trajectory, for one momentum drawn at its start.
fn metric_drift<R: Rng + ?Sized>(
    start: &Frozen,
    end: &Frozen,
    dim: usize,
    rng: &mut R,
) -> Result<f64, Error> {
    let (mut v, mut p) = (vec![0.0; dim], vec![0.0; dim]);
    sample_into(Draw::Gaussian, 1.0, &mut v, rng)?;
    let before = kinetic(Draw::Gaussian, &v, 1.0)?;
    start.core.apply_inverse_transpose(&v, &mut p)?;
    end.core.apply_transpose(&p, &mut v)?;
    Ok(((kinetic(Draw::Gaussian, &v, 1.0)? - before) / before).abs())
}

/// Smallest pair separation in units of the mean nearest-neighbour spacing.
fn min_separation(x: ArrayView1<f64>, n: usize) -> f64 {
    if n < 2 {
        return f64::INFINITY;
    }
    let mut lo = f64::INFINITY;
    for i in 0..n {
        for j in (i + 1)..n {
            let mut r2 = 0.0;
            for k in 0..3 {
                let d = x[3 * i + k] - x[3 * j + k];
                r2 += d * d;
            }
            lo = lo.min(r2);
        }
    }
    let scale = crate::model_hessian::spacing(x, n);
    if scale > 0.0 {
        lo.sqrt() / scale
    } else {
        lo.sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hmc::metric::RigidModes;
    use eindir_sample::{EnergyCap, EnergySide, FnTarget, HmcConfig};
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn lj(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let n = x.len() / 3;
        let mut e = 0.0;
        let mut g = Array1::zeros(x.len());
        for i in 0..n {
            for j in (i + 1)..n {
                let d = [
                    x[3 * i] - x[3 * j],
                    x[3 * i + 1] - x[3 * j + 1],
                    x[3 * i + 2] - x[3 * j + 2],
                ];
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                let inv2 = 1.0 / r2;
                let inv6 = inv2 * inv2 * inv2;
                let inv12 = inv6 * inv6;
                e += 4.0 * (inv12 - inv6);
                let coef = 24.0 * inv2 * (2.0 * inv12 - inv6);
                for k in 0..3 {
                    g[3 * i + k] -= coef * d[k];
                    g[3 * j + k] += coef * d[k];
                }
            }
        }
        (e, g)
    }

    fn blob(n: usize) -> Array1<f64> {
        let mut x = Array1::zeros(3 * n);
        for i in 0..n {
            x[3 * i] = (i % 3) as f64 * 1.12;
            x[3 * i + 1] = ((i / 3) % 3) as f64 * 1.12;
            x[3 * i + 2] = (i / 9) as f64 * 1.12;
        }
        x
    }

    /// Core step that takes `eps` in the units of the metric at `kT = 1`.
    fn fixed(eps: f64, steps: usize) -> HmcConfig {
        HmcConfig::new(eps, steps)
            .unwrap()
            .with_energy_cap(EnergyCap::new(f64::INFINITY, EnergySide::Absolute).unwrap())
    }

    /// Steepest descent with a backtracking step, so a test can start from a
    /// relaxed structure without a minimiser or a ledger.
    fn descend(mut x: Array1<f64>, iters: usize) -> Array1<f64> {
        let mut step = 1e-3;
        let (mut e, mut g) = lj(x.view());
        for _ in 0..iters {
            let mut trial = x.clone();
            trial.scaled_add(-step, &g);
            let (e1, g1) = lj(trial.view());
            if e1 < e {
                x = trial;
                e = e1;
                g = g1;
                step *= 1.2;
            } else {
                step *= 0.5;
                if step < 1e-12 {
                    break;
                }
            }
        }
        x
    }

    /// Mean rigid-free distance and mean Hamiltonian drift over `draws`
    /// trajectories of `steps` leaves at step `eps`.
    fn distance_and_drift(
        x0: &Array1<f64>,
        metric: &Frozen,
        eps: f64,
        steps: usize,
        draws: usize,
        seed: u64,
    ) -> (f64, f64) {
        let dim = x0.len();
        let mut target = FnTarget::new(dim, |q: &[f64], gradient: &mut [f64]| {
            let (energy, slope) = lj(ArrayView1::from(q));
            gradient.copy_from_slice(slope.as_slice().unwrap());
            Ok(Evaluation::Energy(energy))
        })
        .unwrap();
        let tangent = Tangent::free(dim).unwrap();
        let setup = Setup {
            metric: &metric.core,
            constraint: None,
            tangent: &tangent,
        };
        let mut rng = StdRng::seed_from_u64(seed);
        let (e0, g0) = lj(x0.view());
        let start = x0.as_slice().unwrap();
        let mut chain = Chain::from_energy(start, e0, 1.0).unwrap();
        let mut dist_sum = 0.0;
        let mut drift_sum = 0.0;
        for _ in 0..draws {
            let known = Some((e0, g0.as_slice().unwrap()));
            chain.reload(&mut target, start, None, known).unwrap();
            let drawing = chain
                .hmc(&mut target, &setup, &fixed(eps, steps), eps, &mut rng)
                .unwrap();
            if drawing.divergence {
                drift_sum += 1e9;
                continue;
            }
            drift_sum += drawing.energy_error.abs();
            // Rigid motion is not distance covered: the basin descriptor is
            // invariant to it, so it must not be counted as reach. A rejected
            // endpoint counts as no distance.
            let mut d: Vec<f64> = chain
                .position()
                .iter()
                .zip(start)
                .map(|(a, b)| a - b)
                .collect();
            metric.rigid.project_out(&mut d);
            dist_sum += d.iter().map(|c| c * c).sum::<f64>().sqrt();
        }
        (dist_sum / draws as f64, drift_sum / draws as f64)
    }

    /// The step that puts the mean Hamiltonian drift at `target`, found by
    /// geometric scan. Each metric gets its own, which is the whole reason dual
    /// averaging exists: the step that hits a given acceptance under one metric
    /// is not the one that hits it under another.
    fn eps_for_drift(x0: &Array1<f64>, metric: &Frozen, steps: usize, target: f64) -> f64 {
        let mut lo = 1e-6f64;
        let mut hi = 1.0f64;
        for _ in 0..40 {
            let mid = (lo * hi).sqrt();
            let (_, drift) = distance_and_drift(x0, metric, mid, steps, 12, 101);
            if drift > target {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        (lo * hi).sqrt()
    }

    /// The claim the model Hessian is in the campaign to test: at equal
    /// Hamiltonian drift and equal gradient count, its metric moves the
    /// structure further than the unit metric does.
    ///
    /// The comparison has to be made at matched drift, not at matched step. A
    /// metric that happens to produce smaller velocities covers less distance
    /// and less drift at the same `eps`, and the ratio of the two is then
    /// dominated by the effective step size rather than by the conditioning:
    /// distance grows linearly in `eps` and drift quadratically, so
    /// distance-per-drift is proportional to `1/eps` and rewards whichever arm
    /// is taking the smaller step. Fixing the drift and comparing distance is
    /// the scale-free question, and it is also the question dual averaging
    /// answers in the running sampler, since it gives each metric the step size
    /// that hits one common acceptance target.
    ///
    /// The anisotropic problem is Lennard-Jones itself, at a relaxed structure.
    /// That is the anisotropy the method has to exploit: contacts are stiff,
    /// transverse motion is soft, and distant pairs are soft, which is what the
    /// stretch operator with an exponential falloff encodes.
    #[test]
    fn the_model_hessian_metric_buys_distance_per_unit_drift() {
        let n = 13;
        let x0 = descend(blob(n), 4000);
        let steps = 24;
        let target = 0.05;
        let mut reach = Vec::new();
        for kind in [MetricKind::Identity, MetricKind::ModelHessian] {
            let metric = MetricAdaptation::new(kind, n).freeze(x0.view()).unwrap();
            let eps = eps_for_drift(&x0, &metric, steps, target);
            let (dist, drift) = distance_and_drift(&x0, &metric, eps, steps, 64, 777);
            reach.push((kind, eps, dist, drift));
        }
        for (kind, eps, dist, drift) in &reach {
            assert!(
                (drift / target).abs() < 4.0,
                "{}: the scan left the drift at {drift} against a target of \
                 {target} (eps {eps}, distance {dist})",
                kind.name()
            );
        }
        assert!(
            reach[1].2 > reach[0].2,
            "at a matched drift of {target} over {steps} gradients, the \
             model-Hessian metric reached {:.4} at eps {:.3e} against {:.4} at \
             eps {:.3e} for the unit metric, so the preconditioning is not \
             paying",
            reach[1].2,
            reach[1].1,
            reach[0].2,
            reach[0].1,
        );
    }

    /// A trajectory driven into the repulsive wall has to be reported as
    /// divergent rather than returned as an ordinary proposal, and the
    /// structural coordinate has to come back with it.
    #[test]
    fn a_trajectory_into_the_wall_is_reported_divergent() {
        let n = 8;
        let x0 = blob(n);
        let cfg = HopConfig::new(n, MetricKind::Identity);
        let mut chain = HopChain::new(&cfg).unwrap();
        // A step far past any stability limit for this potential.
        chain.step = Some(DualAverage::new(5.0).unwrap());
        let mut led = Ledger::new(100_000);
        let mut ev = charged_lj;
        let mut e: Energy<'_> = &mut ev;
        let mut rng = StdRng::seed_from_u64(31);
        let energy = lj(x0.view()).0;
        let out = chain
            .propose(&cfg, &mut led, x0.view(), energy, &mut e, &mut rng)
            .unwrap()
            .unwrap();
        assert!(out.diverged, "a step of 5 did not diverge on LJ");
        assert!(
            out.min_separation < 1.0,
            "a divergence reported a minimum separation of {} spacings, \
             which is not on the wall",
            out.min_separation
        );
        assert_eq!(chain.diag.divergences, 1);
    }

    fn charged_lj(l: &mut Ledger, v: ArrayView1<f64>) -> Option<(f64, Array1<f64>)> {
        l.charge().then(|| lj(v))
    }

    /// One proposal from `blob(8)` with `eval` on a budget of `budget`.
    fn one_proposal(
        chain: &mut HopChain,
        cfg: &HopConfig,
        budget: usize,
        mut eval: impl FnMut(&mut Ledger, ArrayView1<f64>) -> Option<(f64, Array1<f64>)>,
    ) -> (Result<Option<HopProposal>, InputError>, usize) {
        let x0 = blob(8);
        let mut led = Ledger::new(budget);
        let mut e: Energy<'_> = &mut eval;
        let mut rng = StdRng::seed_from_u64(3);
        let energy = lj(x0.view()).0;
        let out = chain.propose(cfg, &mut led, x0.view(), energy, &mut e, &mut rng);
        (out, led.spent())
    }

    /// The budget can run out at the start gradient, inside the step search
    /// and inside the tree. Each is a normal stop and not an error.
    #[test]
    fn a_budget_that_runs_out_is_a_normal_stop_everywhere() {
        let cfg = HopConfig::new(8, MetricKind::Identity);
        let fresh = || HopChain::new(&cfg).unwrap();
        let mut chain = fresh();
        let (out, whole) = one_proposal(&mut chain, &cfg, 10_000, charged_lj);
        let leaves = out.unwrap().unwrap().leaves;
        // One charge is the start gradient and `leaves` are the tree.
        let search = whole - 1 - leaves;
        assert!(search > 1 && leaves > 1, "search {search}, leaves {leaves}");
        for budget in [0, 1, search, search + 1, whole - 1] {
            let mut chain = fresh();
            let (out, spent) = one_proposal(&mut chain, &cfg, budget, charged_lj);
            assert!(out.unwrap().is_none(), "budget {budget}");
            assert_eq!(spent, budget);
            assert_eq!(chain.diag.proposals, 0);
            assert_eq!(chain.step.is_some(), budget > search);
        }
        assert!(
            one_proposal(&mut fresh(), &cfg, whole, charged_lj)
                .0
                .unwrap()
                .is_some()
        );
    }

    /// A start or a gradient that no proposal can use is an error, and it is
    /// not read as a spent budget.
    #[test]
    fn an_unusable_start_or_gradient_is_an_error() {
        let cfg = HopConfig::new(8, MetricKind::Identity);
        let fresh = || HopChain::new(&cfg).unwrap();
        let short = |l: &mut Ledger, _: ArrayView1<f64>| {
            l.charge();
            Some((0.0, Array1::zeros(23)))
        };
        let (out, _) = one_proposal(&mut fresh(), &cfg, 100, short);
        assert_eq!(
            out.unwrap_err().to_string(),
            "the gradient has 23 components for 24 coordinates"
        );
        let mut calls = 0;
        let later = |l: &mut Ledger, v: ArrayView1<f64>| {
            calls += 1;
            let (energy, slope) = charged_lj(l, v)?;
            Some((energy, if calls > 3 { Array1::zeros(25) } else { slope }))
        };
        let (out, _) = one_proposal(&mut fresh(), &cfg, 100, later);
        assert_eq!(out.unwrap_err().to_string(), "expected length 24, found 25");

        let mut led = Ledger::new(10);
        let mut ev = charged_lj;
        let mut e: Energy<'_> = &mut ev;
        let mut rng = StdRng::seed_from_u64(3);
        for (n, energy) in [(7, 0.0), (8, f64::NAN), (8, f64::INFINITY)] {
            let x = blob(n);
            let out = fresh().propose(&cfg, &mut led, x.view(), energy, &mut e, &mut rng);
            assert!(out.is_err(), "{n} points at {energy}");
        }
        assert_eq!(led.spent(), 0);
        assert!(HopChain::new(&HopConfig::new(0, MetricKind::Identity)).is_err());
    }

    /// A start without a finite force is a divergence the counters see. It
    /// leaves the chain where it was and does not end the run.
    #[test]
    fn a_start_without_a_force_is_a_counted_divergence() {
        let mut cfg = HopConfig::new(8, MetricKind::Identity);
        cfg.warmup_hops = 20;
        let mut chain = HopChain::new(&cfg).unwrap();
        let forceless =
            |l: &mut Ledger, v: ArrayView1<f64>| Some((0.0, l.charge().then(|| &v * f64::NAN)?));
        for hop in 1..=2 {
            let (out, spent) = one_proposal(&mut chain, &cfg, 100, forceless);
            let out = out.unwrap().unwrap();
            assert!(out.diverged && out.min_separation > 0.0);
            assert_eq!(out.x, blob(8));
            assert_eq!((out.leaves, out.depth, spent), (0, 0, 1));
            assert_eq!((chain.diag.proposals, chain.diag.divergences), (hop, hop));
            assert!(chain.step.is_none(), "nothing was searched");
        }
        let (out, _) = one_proposal(&mut chain, &cfg, 1000, charged_lj);
        assert!(out.unwrap().unwrap().leaves > 0);
        let step = chain.step.as_ref().unwrap();
        assert_eq!(step.count(), 1, "the search ran on the first usable start");
        let held = step.epsilon();
        let (out, _) = one_proposal(&mut chain, &cfg, 100, forceless);
        assert!(out.unwrap().unwrap().diverged);
        assert!(chain.step.as_ref().unwrap().epsilon() < held);
    }

    /// A window that closes changes the metric, so the next proposal searches
    /// again. The step is fixed once warmup is over.
    #[test]
    fn the_step_is_searched_again_after_a_window_and_then_kept() {
        let mut cfg = HopConfig::new(8, MetricKind::Diagonal);
        cfg.warmup_hops = 10;
        cfg.max_depth = 2;
        let mut chain = HopChain::new(&cfg).unwrap();
        let mut searched = Vec::new();
        for hop in 0..14 {
            if chain.step.is_none() {
                searched.push(hop);
            }
            let (out, _) = one_proposal(&mut chain, &cfg, 10_000, charged_lj);
            out.unwrap().unwrap();
        }
        assert_eq!(searched.first(), Some(&0));
        assert_eq!(searched.len(), 2, "searched before proposals {searched:?}");
        assert!(chain.step.as_ref().unwrap().is_frozen());
    }

    /// Dual averaging has to drive the acceptance statistic to the target on a
    /// real potential, without the step size being set by hand anywhere.
    #[test]
    fn adaptation_reaches_the_target_acceptance_on_lj() {
        let n = 8;
        let x0 = blob(n);
        let mut cfg = HopConfig::new(n, MetricKind::Identity);
        cfg.warmup_hops = 120;
        cfg.max_depth = 3;
        let mut chain = HopChain::new(&cfg).unwrap();
        let mut led = Ledger::new(400_000);
        let mut rng = StdRng::seed_from_u64(2);
        let mut x = x0.clone();
        let mut ev = charged_lj;
        let mut e: Energy<'_> = &mut ev;
        let mut late = Vec::new();
        for hop in 0..300 {
            let (energy, _) = lj(x.view());
            let Some(out) = chain
                .propose(&cfg, &mut led, x.view(), energy, &mut e, &mut rng)
                .unwrap()
            else {
                break;
            };
            if !out.diverged {
                x = out.x.clone();
            }
            if hop >= 150 {
                late.push(out.accept_stat);
            }
        }
        let step = chain.step.as_ref().unwrap();
        assert!(step.is_frozen(), "warmup never ended");
        assert!(!late.is_empty(), "no post-warmup proposals were made");
        let mean = late.iter().sum::<f64>() / late.len() as f64;
        assert!(
            (mean - cfg.target_accept).abs() < 0.2,
            "post-warmup acceptance settled at {mean} against a target of {}",
            cfg.target_accept
        );
        assert!(
            step.epsilon() > 0.0 && step.epsilon().is_finite(),
            "the adapted step is {}",
            step.epsilon()
        );
    }

    /// The reason the momentum scale is not matched on energy, kept as a test
    /// because it is the measurement that decided the design.
    ///
    /// A uniform kick at the library's own half-width does not perturb a
    /// relaxed Lennard-Jones structure gently. It drives pairs onto the `r^-12`
    /// wall, so its energy rise is enormous and heavy tailed, and basin hopping
    /// only survives it because the quench absorbs the wall energy before
    /// anything looks at it. A trajectory carrying that as kinetic energy has
    /// nothing to absorb it.
    #[test]
    fn the_controls_energy_rise_is_dominated_by_the_repulsive_wall() {
        let n = 13;
        let x0 = descend(blob(n), 4000);
        let (e0, _) = lj(x0.view());
        let mut rng = StdRng::seed_from_u64(8);
        let mut rises: Vec<f64> = Vec::new();
        for _ in 0..4000 {
            let mut y = x0.clone();
            for v in y.iter_mut() {
                *v += rng.random_range(-0.38..0.38);
            }
            rises.push(lj(y.view()).0 - e0);
        }
        rises.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = rises[rises.len() / 2];
        let mean = rises.iter().sum::<f64>() / rises.len() as f64;
        assert!(
            median > 100.0,
            "the median rise came to {median} well depths, so the kick is a \
             small perturbation after all and matching energy would have worked"
        );
        assert!(
            mean > 3.0 * median,
            "the rise is no longer heavy tailed: mean {mean}, median {median}"
        );
    }

    /// The momentum scale has to converge to one that covers the control's
    /// distance, since that is what the two arms are matched on.
    #[test]
    fn the_momentum_scale_adapts_to_the_controls_reach() {
        let n = 13;
        let x0 = descend(blob(n), 4000);
        let mut cfg = HopConfig::new(n, MetricKind::Identity);
        cfg.warmup_hops = 400;
        cfg.max_depth = 4;
        let mut chain = HopChain::new(&cfg).unwrap();
        let mut led = Ledger::new(2_000_000);
        let mut rng = StdRng::seed_from_u64(19);
        let mut ev = charged_lj;
        let mut e: Energy<'_> = &mut ev;
        // Held at one structure, so what is measured is the adaptation and not
        // the chain wandering to a different part of the landscape.
        let mut late = Vec::new();
        for hop in 0..600 {
            let (energy, _) = lj(x0.view());
            let Some(out) = chain
                .propose(&cfg, &mut led, x0.view(), energy, &mut e, &mut rng)
                .unwrap()
            else {
                break;
            };
            if hop >= 400 && !out.diverged {
                let mut d = (&out.x - &x0).to_vec();
                RigidModes::at(x0.view(), n).project_out(&mut d);
                late.push(d.iter().map(|c| c * c).sum::<f64>().sqrt());
            }
        }
        assert!(!late.is_empty(), "no post-warmup proposals were made");
        let mean = late.iter().sum::<f64>() / late.len() as f64;
        let target = cfg.reach();
        assert!(
            (mean / target).abs() > 0.4 && (mean / target) < 2.5,
            "the adapted reach settled at {mean:.4} against a control reach of \
             {target:.4} (T_traj {:.3e})",
            chain.traj_temp
        );
    }

    /// The depth cap has to be reported when it binds, since a capped
    /// trajectory is a silently truncated proposal and an arm that caps every
    /// hop is running fixed-length HMC under the name of NUTS.
    #[test]
    fn the_depth_cap_is_counted_when_it_binds() {
        let n = 8;
        let x0 = blob(n);
        let mut cfg = HopConfig::new(n, MetricKind::Identity);
        cfg.max_depth = 1;
        cfg.warmup_hops = 20;
        let mut chain = HopChain::new(&cfg).unwrap();
        let mut led = Ledger::new(60_000);
        let mut rng = StdRng::seed_from_u64(12);
        let mut ev = charged_lj;
        let mut e: Energy<'_> = &mut ev;
        let mut x = x0.clone();
        let mut capped = 0;
        for _ in 0..60 {
            let (energy, _) = lj(x.view());
            let Some(out) = chain
                .propose(&cfg, &mut led, x.view(), energy, &mut e, &mut rng)
                .unwrap()
            else {
                break;
            };
            capped += u64::from(out.capped);
            if !out.diverged {
                x = out.x;
            }
        }
        assert_eq!(chain.diag.depth_capped, capped);
        assert!(
            chain.diag.cap_rate() > 0.5,
            "a depth cap of 1 bound on only {:.2} of proposals",
            chain.diag.cap_rate()
        );
    }
}
