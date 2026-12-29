// Copyright (c) anneal developers
//! Basin hopping over quenched minima with a bias keyed on basin identity.
//!
//! Cluster global optimisation happens on the quenched landscape,
//! `E_q(x) = E(local_min(x))`, not on the raw surface: the funnel structure is
//! only visible after relaxation, and a search on the raw surface finds
//! nothing on a 38-atom Lennard-Jones cluster.
//!
//! Three things then decide whether a funnel can be left.
//!
//! The relaxation is where the budget goes. A full one costs a few hundred
//! charged evaluations and most trials land nowhere near the incumbent, so
//! trials are screened by a short relaxation first and only promoted when they
//! land within [`crate::methods::cluster_hopping::Config::screen_margin`] of the incumbent. Measured on LJ38,
//! screening took basin discovery from 27 to 327 at a fixed charge.
//!
//! The bias is keyed on basin identity rather than on a collective variable.
//! A variable has to be chosen correctly or it cannot see the competition: on
//! LJ75 the Marks decahedron and the structures a search settles into differ by
//! 0.023 in the fourth Steinhardt parameter, narrower than any usable
//! deposition width, so biasing on it fills both competitors at once.
//!
//! The moves have to change the packing rather than perturb it, which is what
//! [`crate::movekernel::SurfaceRelocate`], [`crate::movekernel::ShellRotate`]
//! and [`crate::movekernel::Symmetrise`] do, and which of them pays at a given
//! stage is decided online rather than fixed.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use ndarray::{Array1, ArrayView1};
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

/// Host `sin`/`exp` are glibc on one runner and libSystem on another, and
/// they are not the same function. A seeded walk that calls them starts
/// from a different geometry and accepts a different trial. The `libm`
/// crate is one implementation on every target, so a seed names one
/// trajectory.
#[inline]
pub(crate) fn portable_exp(x: f64) -> f64 {
    libm::exp(x)
}

#[inline]
pub(crate) fn portable_ln(x: f64) -> f64 {
    libm::log(x)
}

#[inline]
pub(crate) fn portable_sin(x: f64) -> f64 {
    libm::sin(x)
}

#[inline]
pub(crate) fn portable_cos(x: f64) -> f64 {
    libm::cos(x)
}

#[inline]
pub(crate) fn portable_sqrt(x: f64) -> f64 {
    libm::sqrt(x)
}

#[inline]
pub(crate) fn portable_cbrt(x: f64) -> f64 {
    libm::cbrt(x)
}

/// Reduced number density of a fresh liquid-like cluster sphere.
///
/// This is the packing density inside the draw, not the pair-separation
/// floor. [`Config::liquid_start_radius`] and dynamic lattice search both
/// use it, so the two starts agree before any separation rescaling.
pub(crate) const LIQUID_START_DENSITY: f64 = 0.7;

/// Radius of a sphere that holds `n` points at [`LIQUID_START_DENSITY`].
///
/// The cube root is `libm::cbrt`. A seeded draw that used the platform
/// cube root would not be the same geometry on every host.
pub(crate) fn liquid_sphere_radius(n: usize) -> f64 {
    portable_cbrt(3.0 * n as f64 / (4.0 * std::f64::consts::PI * LIQUID_START_DENSITY))
}

/// Pair-separation floor of the Lennard-Jones preset, in reduced units.
///
/// Liquid density and this floor are different numbers. A draw that
/// divides a wider `min_separation` by the density treats 0.7 as a length.
pub(crate) fn preset_min_separation() -> f64 {
    preset::LennardJonesPreset::MIN_SEPARATION
}

use crate::allocate::{BudgetWindowTemperature, FlooredThompson};
use crate::bias::{
    AdaptiveHeight, BasinBias, BasinIndex, Bias, Fingerprint, SiteEnergies, SortedPairs,
};
use crate::calibrate::StepCalibrator;
use crate::contextual::ContextualAllocator;
use crate::diversity::DiversityAnnealer;
use crate::exchange::MetropolisExchange;
use crate::methods::activation::{Activation, activate};
use crate::methods::minima_hopping::{EscapeFeedback, HistoryHook, HistoryReport, Visit};
use crate::movekernel::{
    HollowFill, HollowRelocate, MoveKernel, ShellRotate, SurfaceRelocate, Symmetrise,
};
use crate::path::{StallDetector, interpolate_path};
use crate::screen::Screen;

mod binary_geometry;
mod config;
mod cycles;
mod exchange;
pub mod fingerprint;
mod general;
mod moves;
mod preset;
pub(crate) mod settings;
mod stall_bridge;
mod torsion;
pub(crate) use torsion::HeldHands;

pub use crate::methods::minima_hopping::SharedVisitPolicy;
pub use config::{
    ArmSelection, Config, ContinuousSymmetry, InvalidConfig, Keying, Knockouts, LadderMode,
    OrbitCore, PairRange, PriorSwitches, REMOVED_PRIOR_KEYS, RemovedConfigKeyError,
    SoapProposalMode, check_molecular_groups,
};
pub use moves::*;

#[cfg(test)]
use preset::LennardJonesPreset;

/// Outcome of one recorded relaxation boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuenchStatus {
    /// The relaxation ended at a freshly checked minimum.
    Validated,
    /// The relaxation was screened, capped, or failed its fresh gradient check.
    Rejected,
}

/// One relaxation boundary and the exact potential work it consumed.
#[derive(Debug, Clone)]
pub struct QuenchBoundary {
    status: QuenchStatus,
    charged_calls: usize,
    energy: f64,
    state: Array1<f64>,
    gradient: Option<Array1<f64>>,
}

/// One perturb--quench outcome from the live chain or a diagnostic probe.
///
/// The record is deliberately separate from the best-minimum ledger. Funnel
/// entry commonly requires accepted uphill motion, so a history containing
/// only record improvements cannot reconstruct the region the chain occupies
/// or the boundary crossings it has demonstrated.
#[derive(Debug, Clone, PartialEq)]
pub struct AcceptedTransition {
    /// Completed hop index within this run.
    pub hop: usize,
    /// Target-blind proposal mechanism that generated the trial.
    pub action: String,
    /// Quenched energy at the source occupied by the chain.
    pub from_energy: f64,
    /// Trial energy; non-finite when a diagnostic quench fails.
    pub to_energy: f64,
    /// Quenched source coordinates.
    pub from_state: Array1<f64>,
    /// Fresh source gradient retained when validation requires one.
    pub from_gradient: Option<Array1<f64>>,
    /// Quenched destination coordinates.
    pub to_state: Array1<f64>,
    /// Fresh destination gradient retained when validation requires one.
    pub to_gradient: Option<Array1<f64>>,
    /// Whether the destination met the run's fresh quench-validity contract.
    pub validated: bool,
    /// Whether the destination became the state occupied by the live chain.
    pub adopted: bool,
}

/// Coordinates and their paid evidence travel together through adoption and
/// ladder scheduling. A shared identity belongs only to this exact occupancy.
struct OccupiedMinimum {
    energy: f64,
    coordinates: Array1<f64>,
    gradient: Option<Array1<f64>>,
    history_minimum: Option<usize>,
    local_minimum: Option<usize>,
    generation: u64,
    pending_initial: bool,
}

impl OccupiedMinimum {
    fn into_live(
        self,
    ) -> (
        f64,
        Array1<f64>,
        Option<Array1<f64>>,
        Option<usize>,
        u64,
        Option<usize>,
    ) {
        (
            self.energy,
            self.coordinates,
            self.gradient,
            self.history_minimum,
            self.generation,
            self.local_minimum,
        )
    }
}

enum AdoptionHistory {
    Fresh,
    Observed(Option<HistoryReport>),
}

/// Read-only scientific state exposed at a charged-work checkpoint.
///
/// A checkpoint observes the live chain in place. It does not end the run,
/// rebuild an adaptive controller, or consume the chain's random stream.
pub struct ChainCheckpoint<'a> {
    current_state: ArrayView1<'a, f64>,
    current_energy: f64,
    current_gradient: Option<ArrayView1<'a, f64>>,
    best_state: Option<ArrayView1<'a, f64>>,
    best_energy: f64,
    quench_boundaries: &'a [QuenchBoundary],
    accepted_transitions: &'a [AcceptedTransition],
    charged: usize,
    remaining: usize,
    hops: usize,
    bias: Option<&'a BasinBias<ClusterFingerprint>>,
}

impl<'a> ChainCheckpoint<'a> {
    /// The live chain's per-basin bias, for a caller that shares deposits.
    ///
    /// Read-only: centres and visit counts are what a multiple-walker
    /// scheme exports. Foreign deposits come back through
    /// [`CheckpointAction::DepositDescriptors`], never by writing here.
    pub fn bias(&self) -> Option<&'a BasinBias<ClusterFingerprint>> {
        self.bias
    }

    /// Quenched state occupied by the live chain.
    pub fn current_state(&self) -> ArrayView1<'a, f64> {
        self.current_state
    }

    /// Quenched energy of the state occupied by the live chain.
    pub fn current_energy(&self) -> f64 {
        self.current_energy
    }

    /// Fresh validation gradient retained for the occupied state, when any.
    pub fn current_gradient(&self) -> Option<ArrayView1<'a, f64>> {
        self.current_gradient
    }

    /// Lowest state found under this ledger, when one is recordable.
    pub fn best_state(&self) -> Option<ArrayView1<'a, f64>> {
        self.best_state
    }

    /// Lowest recordable energy found under this ledger.
    pub fn best_energy(&self) -> f64 {
        self.best_energy
    }

    /// Relaxation boundaries completed since the preceding checkpoint.
    pub fn quench_boundaries(&self) -> &'a [QuenchBoundary] {
        self.quench_boundaries
    }

    /// Accepted transitions completed since the preceding checkpoint.
    pub fn accepted_transitions(&self) -> &'a [AcceptedTransition] {
        self.accepted_transitions
    }

    /// Charged objective work completed by this checkpoint.
    pub fn charged(&self) -> usize {
        self.charged
    }

    /// Charged objective work still available after this checkpoint.
    pub fn remaining(&self) -> usize {
        self.remaining
    }

    /// Perturb--quench hops completed by this checkpoint.
    pub fn hops(&self) -> usize {
        self.hops
    }
}

/// A bias-only communication update, independent of the chain's state action.
#[derive(Debug, Clone, PartialEq)]
pub enum BiasUpdate {
    /// Import other walkers' descriptor visits without publishing them as local.
    DepositDescriptors {
        /// Descriptor centres and their foreign visit counts.
        deposits: Vec<(Array1<f64>, u64)>,
        /// Height relative to one local deposit.
        weight: f64,
    },
    /// Average local wells toward a peer's table.
    MergeWells {
        /// Peer descriptor centres and well depths.
        wells: Vec<(Array1<f64>, f64)>,
        /// Step toward the peer's depth, in `(0, 1]`.
        weight: f64,
        /// Whether omitted wells have zero depth in a complete peer table.
        complete: bool,
    },
}

impl BiasUpdate {
    fn apply(
        self,
        bias: &mut BasinBias<ClusterFingerprint>,
        temperature: f64,
        shared_deposits: &mut usize,
        gossip_rounds: &mut usize,
    ) {
        match self {
            Self::DepositDescriptors { deposits, weight } => {
                for (centre, count) in &deposits {
                    bias.deposit_scaled_n(centre.view(), temperature, weight, *count);
                    *shared_deposits += usize::try_from(*count).unwrap_or(usize::MAX);
                }
            }
            Self::MergeWells {
                wells,
                weight,
                complete,
            } => {
                bias.merge_wells(&wells, weight, complete);
                *gossip_rounds += 1;
            }
        }
    }
}

/// Action returned after observing a live-chain checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub enum CheckpointAction {
    /// Leave the live chain and every adaptive controller unchanged.
    Continue,
    /// Apply communication in order, then process one state action.
    ///
    /// Bias updates cost no objective calls and do not require a gradient or
    /// a minimum certificate. Wrappers compose from outside inward, so a
    /// caller can add communication without replacing a proposal or retirement.
    WithBiasUpdates {
        /// Ordered updates to the receiving chain's own bias.
        updates: Vec<BiasUpdate>,
        /// The action to process after every update in this wrapper.
        action: Box<CheckpointAction>,
    },
    /// Quench and adopt a target-blind boundary perturbation.
    BoundaryProposal {
        /// Cartesian proposal produced from shared region-boundary evidence.
        state: Array1<f64>,
        /// General proposal-family label retained on the trajectory edge.
        action: String,
    },
    /// Quench a fixed diagnostic perturbation without moving the live chain.
    ProbeProposal {
        /// Cartesian proposal generated by the declared probe operator.
        state: Array1<f64>,
        /// Probe action label retained separately from adaptive moves.
        action: String,
    },
    /// Settle potential evaluations consumed by an external search that did
    /// not produce a proposal.
    ///
    /// A failed saddle search, disconnected ride, or rejected certificate
    /// still expends objective work. Charging it without a Cartesian state
    /// keeps the matched-work ledger exact without inventing a quench or a
    /// trajectory edge.
    ExternalWork {
        /// Potential calls the external search consumed.
        external_calls: usize,
    },
    /// Quench an externally produced perturbation whose construction
    /// burned potential evaluations outside the chain's oracle.
    ///
    /// An external engine (a molecular-dynamics burst, a foreign
    /// sampler) does real force work the ledger never saw; the calls
    /// settle here before the proposal is quenched, so an engine-driven
    /// move can never be cheaper than the work it did.
    ExternalProposal {
        /// Cartesian proposal produced by the external engine.
        state: Array1<f64>,
        /// Engine action label retained on the trajectory edge.
        action: String,
        /// Potential calls the external engine consumed.
        external_calls: usize,
    },
    /// Charge external potential work, quench the proposal, and move the
    /// live chain onto it.
    ///
    /// A checkpoint that constructs and pre-relaxes a candidate outside the
    /// chain's oracle, and has already applied its own acceptance test to it,
    /// settles that work here and hands the accepted state over; the
    /// candidate is then adopted the way a [`CheckpointAction::BoundaryProposal`]
    /// is. Recombination between chains is the case: the child of two live
    /// structures is quenched and judged at the checkpoint, and only a child
    /// that passed is worth the chain's relocation.
    ExternalAdopt {
        /// Cartesian candidate the checkpoint already relaxed and accepted.
        state: Array1<f64>,
        /// Action label retained on the trajectory edge.
        action: String,
        /// Potential calls the checkpoint consumed constructing the candidate.
        external_calls: usize,
    },
    /// Deposit bias at remote minima so the chain's own acceptance feels
    /// what the ensemble has already visited.
    ///
    /// Collective knowledge that only arrives as an occasional steering
    /// decision leaves the walk between checkpoints blind to it; a deposit
    /// reshapes the biased landscape every subsequent move and every
    /// Metropolis test walks on, which is continuous repulsion from
    /// visited territory rather than an occasional redirect. The states
    /// are deposited exactly as the chain's own visits are, so the
    /// well-tempered accounting and the merge radius apply unchanged.
    DepositRemote {
        /// Cartesian minima received from the ensemble.
        states: Vec<Array1<f64>>,
    },
    /// Deposit other walkers' visits, by descriptor centre and count.
    ///
    /// Multiple-walker sharing of one bias (Raiteri et al. 2006), with the
    /// synchronisation lag of the checkpoint interval: every walker
    /// deposits its own hops as it makes them and the others' at the next
    /// checkpoint, under the same well-tempered weight and merge radius.
    DepositDescriptors {
        /// Descriptor centres with the number of visits to deposit at each.
        deposits: Vec<(Array1<f64>, u64)>,
        /// Height of each foreign deposit relative to the chain's own; 1/N
        /// holds the total deposition rate of N walkers at one walker's.
        weight: f64,
    },
    /// One gossip step: move this chain's wells toward another walker's.
    ///
    /// DeGroot averaging over whatever graph the caller draws peers from;
    /// see [`BasinBias::merge_wells`]. Conserves the population's bias
    /// mass where [`CheckpointAction::DepositDescriptors`] multiplies it.
    MergeBias {
        /// The peer's wells as `(centre, depth)`.
        wells: Vec<(Array1<f64>, f64)>,
        /// Step toward the peer, one half for a pairwise average.
        weight: f64,
        /// Whether `wells` is the peer's whole table; see
        /// [`BasinBias::merge_wells`].
        complete: bool,
    },
    /// Occupancy certificate: stop this replica.
    ///
    /// Occupancy MixingCertified conjuncts. CatalogSaturated is
    /// not this action. A published energy is not this action.
    Retire {
        /// `mixing` or `saturated`.
        reason: String,
    },
}

fn continue_without_checkpoint(_: ChainCheckpoint<'_>) -> CheckpointAction {
    CheckpointAction::Continue
}

impl QuenchBoundary {
    /// Scientific status assigned by the caller's fresh convergence check.
    pub fn status(&self) -> QuenchStatus {
        self.status
    }

    /// Potential calls consumed from entry through the fresh check.
    pub fn charged_calls(&self) -> usize {
        self.charged_calls
    }

    /// Fresh energy when validated, or the relaxation's terminal energy.
    pub fn energy(&self) -> f64 {
        self.energy
    }

    /// Terminal Cartesian state.
    pub fn state(&self) -> ArrayView1<'_, f64> {
        self.state.view()
    }

    /// Fresh gradient evidence, present only for a validated minimum.
    pub fn gradient(&self) -> Option<ArrayView1<'_, f64>> {
        self.gradient.as_ref().map(|gradient| gradient.view())
    }

    /// A validated boundary assembled from fresh evidence the caller holds.
    ///
    /// For a history that receives energy, state and validation gradient
    /// directly from the live chain rather than reading the ledger. The same
    /// finiteness and dimension rules as [`Ledger::record_quench_boundary`]
    /// apply; anything failing them is not a certificate and returns `None`.
    /// No charged work is attributed to it.
    pub fn validated(energy: f64, state: Array1<f64>, gradient: Array1<f64>) -> Option<Self> {
        let certified = energy.is_finite()
            && !state.is_empty()
            && state.iter().all(|v| v.is_finite())
            && gradient.len() == state.len()
            && gradient.iter().all(|v| v.is_finite());
        certified.then_some(Self {
            status: QuenchStatus::Validated,
            charged_calls: 0,
            energy,
            state,
            gradient: Some(gradient),
        })
    }
}

/// Encounter records kept on a ledger and on [`Outcome::improvements`].
///
/// A run that improves past this is still descending. The tail is not the
/// first-encounter statistic the list exists to report.
const IMPROVEMENT_CAP: usize = 512;

/// A search stopped because no initial quench was finite, because the ledger
/// already held an unnamed charge, or because it refused its input.
///
/// A later release may add a reason, so a `match` outside this crate needs
/// a wildcard arm.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SearchError {
    /// The initial evaluation was non-finite on every attempt.
    #[error("no finite start after {attempts} attempts")]
    NoFiniteStart {
        /// Quenches tried before the search stopped.
        attempts: usize,
    },
    /// The ledger held charges with no name.
    ///
    /// A release build used to abort. The search returns this instead.
    #[error("{count} unnamed charges on the ledger")]
    UnnamedCharge {
        /// Unnamed units present when the search refused them.
        count: usize,
    },
    /// The configuration cannot be searched as given.
    #[error("{0}")]
    InvalidConfig(String),
    /// The start or the potential does not have the length of a state of the
    /// configuration.
    #[error(transparent)]
    InvalidInput(#[from] crate::InputError),
}

/// Why a search returned an [`Outcome`].
///
/// A ledger that is closed for more than one reason reports the target
/// first, then the caller stop, then the budget.
///
/// A later release may add a reason, so a `match` outside this crate needs
/// a wildcard arm. [`HopStop::code`] names every reason.
///
/// ```text
/// match stop {
///     HopStop::Budget => "out of budget",
///     HopStop::Target => "reached the target",
///     _ => stop.code(),
/// }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum HopStop {
    /// The charged budget was spent.
    Budget,
    /// The incumbent reached the [`Ledger::stop_below`] threshold.
    Target,
    /// The caller raised the ledger's stop flag.
    CallerStop,
    /// A checkpoint returned [`CheckpointAction::Retire`].
    Retired {
        /// The reason the checkpoint gave.
        reason: String,
    },
    /// The hop needs the NVE escape and the `rgsaddle` feature is off.
    NveUnavailable,
    /// The run took [`Config::max_hops`] hops.
    MaxHops,
    /// The Hamiltonian proposal returned no trajectory while budget was left.
    NoTrajectory,
}

impl HopStop {
    /// Stable lower-case name for logs and run records.
    pub fn code(&self) -> &'static str {
        match self {
            Self::Budget => "budget",
            Self::Target => "target",
            Self::CallerStop => "caller_stop",
            Self::Retired { .. } => "retired",
            Self::NveUnavailable => "nve_unavailable",
            Self::MaxHops => "max_hops",
            Self::NoTrajectory => "no_trajectory",
        }
    }

    fn of_closed(ledger: &Ledger) -> Self {
        if ledger.target_reached() {
            Self::Target
        } else if ledger.stopped() {
            Self::CallerStop
        } else {
            Self::Budget
        }
    }
}

/// Budget shared by a ledger and the [`TailHold`] guards taken from it.
///
/// A search keeps using the ledger while the hold is alive, so the guard
/// cannot borrow it. The account is the part both can reach. Drop returns
/// calls through it, and the ledger reads the same budget.
///
/// Guards are `Send` and drop on any thread, so the two counters change
/// together under one lock. Each of hide, restore and grant reads the
/// counters, does arithmetic and writes them back. Run as separate atomic
/// loads and stores, concurrent drops overwrite one another and leave calls
/// hidden for good. The critical sections are a few integer operations that
/// cannot panic, so a poisoned lock still leaves the counters consistent.
#[derive(Debug)]
struct TailAccount {
    counts: Mutex<TailCounts>,
}

#[derive(Debug, Clone, Copy)]
struct TailCounts {
    budget: usize,
    held: usize,
}

impl TailAccount {
    fn new(budget: usize) -> Self {
        Self {
            counts: Mutex::new(TailCounts { budget, held: 0 }),
        }
    }

    fn counts(&self) -> MutexGuard<'_, TailCounts> {
        self.counts.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn budget(&self) -> usize {
        self.counts().budget
    }

    #[cfg(test)]
    fn held(&self) -> usize {
        self.counts().held
    }

    fn grant(&self, extra: usize) {
        let mut counts = self.counts();
        counts.budget = counts.budget.saturating_add(extra);
    }

    /// Hide up to `reserve` calls within the room left after `spent`.
    /// Returns the count hidden. A reserve larger than the room is cut to
    /// it.
    fn hide(&self, reserve: usize, spent: usize) -> usize {
        let mut counts = self.counts();
        let room = counts.budget.saturating_sub(spent);
        let hidden = reserve.min(room);
        counts.budget -= hidden;
        counts.held = counts.held.saturating_add(hidden);
        hidden
    }

    /// Put `calls` back, and no more than the account still records as held.
    fn restore(&self, calls: usize) -> usize {
        if calls == 0 {
            return 0;
        }
        let mut counts = self.counts();
        let credit = calls.min(counts.held);
        counts.held -= credit;
        counts.budget = counts.budget.saturating_add(credit);
        credit
    }
}

/// Calls hidden from a hop by [`Ledger::hold_tail`], owned by the caller
/// that held them.
///
/// The hold is a guard. While it is alive those calls stay out of the hop.
/// Drop puts back whatever it still keeps, even on an early return or an
/// error. [`Ledger::release_tail`] returns them early and empties the
/// guard. Releasing twice restores nothing, and the later drop does not
/// credit those calls again. Only a ledger builds one, and it can be
/// neither copied nor cloned. Releasing it on another ledger restores
/// nothing and leaves the guard intact, so its own drop still returns the
/// calls to the ledger that hid them.
#[derive(Debug)]
#[must_use = "dropping the hold returns its calls; keep it bound while they should stay hidden"]
pub struct TailHold {
    account: Arc<TailAccount>,
    calls: usize,
}

impl TailHold {
    /// Calls this hold still keeps hidden.
    pub fn calls(&self) -> usize {
        self.calls
    }

    /// Return the calls this hold still keeps. A second call returns zero.
    fn restore(&mut self) -> usize {
        let calls = std::mem::take(&mut self.calls);
        self.account.restore(calls)
    }
}

impl Drop for TailHold {
    fn drop(&mut self) {
        self.restore();
    }
}

/// Which named counter a charge belongs to.
///
/// One charge is one oracle evaluation. An energy and its gradient
/// returned together are one charge. [`ChargeName::Unnamed`] is only a
/// gap: a finished search has none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChargeName {
    #[default]
    /// A charge that has not been given a name.
    Unnamed,
    /// Screening relaxation.
    Screen,
    /// Full relaxation, including a continuation of one.
    Full,
    /// A gradient-only confirmation, or a bank sample checked the same way.
    Check,
    /// An energy-and-gradient evaluation outside the relaxation counters.
    Closure,
    /// Engine work settled as a lump, or a lattice quench of pair rows.
    Quench,
    /// The staged settle of moved atoms.
    Settle,
    /// Lattice pair sums charged through `crate::methods::lattice_search::charge_oracle`.
    Lattice,
    /// Occupation moves inside a reoccupy.
    Reoccupy,
    /// The gradient-orientation probe taken before a Python search.
    Probe,
}

/// Named charges on one ledger.
///
/// `spent` equals [`ChargeSplit::total`] after every charge. A finished
/// search also has [`ChargeSplit::unnamed`] at zero, so `spent` equals
/// [`ChargeSplit::named`]. The total check is an `assert`. An unnamed
/// remainder is [`SearchError::UnnamedCharge`], so a release build
/// returns it instead of aborting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChargeSplit {
    /// Screening-relaxation charges.
    pub screen: usize,
    /// Full-relaxation charges.
    pub full: usize,
    /// Confirmation charges.
    pub check: usize,
    /// Energy-and-gradient charges outside a relaxation counter.
    pub closure: usize,
    /// Quench and external-work charges.
    pub quench: usize,
    /// Staged-settle charges.
    pub settle: usize,
    /// Lattice pair-sum charges.
    pub lattice: usize,
    /// Reoccupy charges.
    pub reoccupy: usize,
    /// Gradient-orientation probe charges.
    pub probe: usize,
    /// Charges with no name. A finished search has zero.
    pub unnamed: usize,
}

impl ChargeSplit {
    /// Charges that carry a name. Unnamed units are excluded.
    pub fn named(self) -> usize {
        self.screen
            .saturating_add(self.full)
            .saturating_add(self.check)
            .saturating_add(self.closure)
            .saturating_add(self.quench)
            .saturating_add(self.settle)
            .saturating_add(self.lattice)
            .saturating_add(self.reoccupy)
            .saturating_add(self.probe)
    }

    /// Named charges plus unnamed ones.
    pub fn total(self) -> usize {
        self.named().saturating_add(self.unnamed)
    }

    /// Lattice, reoccupy, quench and settle: charges that do not enter
    /// the Python objective.
    pub fn internal(self) -> usize {
        self.lattice
            .saturating_add(self.reoccupy)
            .saturating_add(self.quench)
            .saturating_add(self.settle)
    }

    fn add(&mut self, name: ChargeName, n: usize) {
        if n == 0 {
            return;
        }
        let slot = match name {
            ChargeName::Unnamed => &mut self.unnamed,
            ChargeName::Screen => &mut self.screen,
            ChargeName::Full => &mut self.full,
            ChargeName::Check => &mut self.check,
            ChargeName::Closure => &mut self.closure,
            ChargeName::Quench => &mut self.quench,
            ChargeName::Settle => &mut self.settle,
            ChargeName::Lattice => &mut self.lattice,
            ChargeName::Reoccupy => &mut self.reoccupy,
            ChargeName::Probe => &mut self.probe,
        };
        *slot = slot.saturating_add(n);
    }

    /// Merges `side` for exactly `paid` units.
    ///
    /// A side that recorded more than was paid is clipped, unnamed units
    /// first, then probe, reoccupy, lattice, settle, quench, closure,
    /// check, full and screen. A side that recorded less leaves the gap
    /// in unnamed so the release check can see it.
    pub fn absorb_paid(&mut self, mut side: Self, paid: usize) {
        let mut extra = side.total().saturating_sub(paid);
        for slot in [
            &mut side.unnamed,
            &mut side.probe,
            &mut side.reoccupy,
            &mut side.lattice,
            &mut side.settle,
            &mut side.quench,
            &mut side.closure,
            &mut side.check,
            &mut side.full,
            &mut side.screen,
        ] {
            if extra == 0 {
                break;
            }
            let cut = extra.min(*slot);
            *slot -= cut;
            extra -= cut;
        }
        self.screen = self.screen.saturating_add(side.screen);
        self.full = self.full.saturating_add(side.full);
        self.check = self.check.saturating_add(side.check);
        self.closure = self.closure.saturating_add(side.closure);
        self.quench = self.quench.saturating_add(side.quench);
        self.settle = self.settle.saturating_add(side.settle);
        self.lattice = self.lattice.saturating_add(side.lattice);
        self.reoccupy = self.reoccupy.saturating_add(side.reoccupy);
        self.probe = self.probe.saturating_add(side.probe);
        self.unnamed = self.unnamed.saturating_add(side.unnamed);
        let short = paid.saturating_sub(side.total());
        self.unnamed = self.unnamed.saturating_add(short);
    }
}

/// Charged objective-work ledger with optional per-relaxation evidence.
///
/// One charge is one oracle evaluation. An energy and its gradient returned
/// together are one charge. [`Ledger::spent`] equals the counter total after
/// every charge, and [`Ledger::charge`] asserts that identity. A finished
/// search reports an error when any charge is unnamed, so `spent` then equals
/// the named counters. [`Ledger::absorb_charges`] keeps the child's named
/// split when the parent pays the whole child total. A shorter payment clips
/// the extra, unnamed first, then probe, reoccupy, lattice, settle, quench,
/// closure, check, full and screen.
///
/// A relaxation inside a move spends the same budget as a proposal does, which
/// is the accounting that makes methods with different internal structure
/// comparable. Published cluster success rates are quoted per hopping step,
/// with the relaxation inside each step uncounted.
pub struct Ledger {
    /// Visible budget, and the calls [`TailHold`] guards hide.
    account: Arc<TailAccount>,
    spent: usize,
    /// Calls to [`Ledger::charge`] made after this ledger closed.
    ///
    /// A relaxation can use this to distinguish reaching the cap on its
    /// final evaluation from asking for another evaluation and being cut
    /// off there.
    closed_charge_attempts: usize,
    /// Fractional debt accumulated by partial-system evaluations, settled
    /// into whole charged units as it crosses one.
    fract: f64,
    /// Whole units that settled through [`Ledger::charge_frac`]. They price
    /// work that made no call into the objective.
    priced: usize,
    /// Settled evaluations that did not fit under the budget. They are real
    /// calls, kept here so that [`Ledger::spent`] stays within the budget.
    settled_beyond_cap: usize,
    /// Lowest objective value seen.
    pub best: f64,
    /// State attaining [`Ledger::best`].
    pub best_state: Option<Array1<f64>>,
    /// Lowest value the main chain recorded.
    ///
    /// An auxiliary walk may publish a lower minimum. The stall clock and
    /// the escape target stay on this one, which is the minimum the chain
    /// itself quenched.
    walker_best: f64,
    walker_state: Option<Array1<f64>>,
    /// Whether [`Ledger::record`] keeps that chain copy.
    ///
    /// A rigid search leaves this on. An atomic search turns it off once,
    /// before the first record, because it has no auxiliary walk and the
    /// copy would be a second allocation of every new incumbent.
    chain_is_separate: bool,
    /// When set, a gradient check may reuse a value the relaxation already
    /// paid for and must not charge another evaluation.
    gradient_reuse_only: bool,
    /// Whether the current relaxation is the screening prefix of a hop.
    ///
    /// The iteration cap cannot identify this phase when a caller chooses
    /// `relax_steps <= screen_steps`.
    screening_relax: bool,
    /// Counter the next charge is recorded under.
    charge_name: ChargeName,
    /// Split of [`Ledger::spent`].
    charges: ChargeSplit,
    quench_boundaries: Vec<QuenchBoundary>,
    diagnostic_quench: bool,
    /// Energy at or below which the hop may stop.
    target: Option<f64>,
    stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// How many initial quenches to try before [`SearchError::NoFiniteStart`].
    start_attempts: usize,
    /// Geometries drawn after a non-finite initial quench, in order.
    start_redraws: Vec<Array1<f64>>,
    /// Minima file named by `ANNEAL_MIN_DUMP`, opened on the first finite record.
    dump_file: Option<std::fs::File>,
    /// The environment variable was unset, so later records skip the lookup.
    dump_disabled: bool,
    /// Byte offset of the acceptance mark on the line just written.
    dump_accept_at: Option<u64>,
    /// Distinct recorded minima kept for a final tight polish. Zero leaves
    /// [`Ledger::record`] on the path it had before the archive existed.
    answer_limit: usize,
    answers: crate::methods::stall_archive::StallArchive,
    /// Calls the final polish charged after the hop returned.
    answer_polish_calls: usize,
    /// Charged count and energy each time [`Ledger::record`] lowered the incumbent.
    ///
    /// The count is [`Ledger::spent`] at that call, before any later relaxation.
    /// Capped at [`IMPROVEMENT_CAP`] records, the same cap as [`Outcome::improvements`].
    encounters: Vec<(usize, f64)>,
}

/// Guard that marks this ledger's quenches as diagnostic until it drops.
pub(crate) struct DiagnosticQuench<'a> {
    ledger: &'a mut Ledger,
    previous: bool,
}

impl std::ops::Deref for DiagnosticQuench<'_> {
    type Target = Ledger;

    fn deref(&self) -> &Self::Target {
        self.ledger
    }
}

impl std::ops::DerefMut for DiagnosticQuench<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.ledger
    }
}

impl Drop for DiagnosticQuench<'_> {
    fn drop(&mut self) {
        self.ledger.diagnostic_quench = self.previous;
    }
}

impl Ledger {
    /// Creates a ledger with `budget` charged evaluations.
    pub fn new(budget: usize) -> Self {
        Self {
            account: Arc::new(TailAccount::new(budget)),
            spent: 0,
            closed_charge_attempts: 0,
            fract: 0.0,
            priced: 0,
            settled_beyond_cap: 0,
            best: f64::INFINITY,
            best_state: None,
            walker_best: f64::INFINITY,
            walker_state: None,
            chain_is_separate: true,
            gradient_reuse_only: false,
            screening_relax: false,
            charge_name: ChargeName::Unnamed,
            charges: ChargeSplit::default(),
            quench_boundaries: Vec::new(),
            diagnostic_quench: false,
            target: None,
            stop: None,
            start_attempts: Self::DEFAULT_START_ATTEMPTS,
            start_redraws: Vec::new(),
            dump_file: None,
            dump_disabled: false,
            dump_accept_at: None,
            answer_limit: 0,
            answers: crate::methods::stall_archive::StallArchive::default(),
            answer_polish_calls: 0,
            encounters: Vec::new(),
        }
    }

    /// Keep up to `seats` distinct recorded minima for a later tight polish.
    ///
    /// The hop still ranks on the loose quench. The seats are the geometries
    /// that polish is allowed to reorder. Zero seats leaves recording unchanged.
    pub fn keep_answer_seats(&mut self, seats: usize) {
        self.answer_limit = seats;
        if seats > 0 {
            self.answers = crate::methods::stall_archive::StallArchive::new(
                seats,
                crate::methods::stall_archive::MEMORY,
            );
        }
    }

    /// Lowest distinct recorded minima, lowest loose energy first.
    pub fn answer_seats(&self) -> Vec<(f64, Array1<f64>)> {
        self.answers.stored()
    }

    /// Hide `reserve` calls from the hop so a final polish can spend them.
    ///
    /// A reserve larger than the room left is cut to that room. The returned
    /// [`TailHold`] keeps exactly those calls hidden until it is dropped or
    /// passed to [`Ledger::release_tail`]. Both put the same calls back.
    /// Release leaves the hold empty, so the later drop does not put them
    /// back a second time.
    pub fn hold_tail(&mut self, reserve: usize) -> TailHold {
        let hidden = self.account.hide(reserve, self.spent);
        TailHold {
            account: Arc::clone(&self.account),
            calls: hidden,
        }
    }

    /// Restore the calls `hold` keeps hidden and return how many came back.
    ///
    /// Other holds are untouched. A hold already released, or one taken from
    /// another ledger, restores nothing. A real release empties the hold, so
    /// dropping it afterwards does not credit the ledger again. A foreign
    /// ledger leaves the hold intact; dropping it still returns the calls to
    /// the ledger that hid them.
    pub fn release_tail(&mut self, hold: &mut TailHold) -> usize {
        if !Arc::ptr_eq(&self.account, &hold.account) {
            return 0;
        }
        hold.restore()
    }

    /// Calls hidden from the hop by live [`TailHold`] guards.
    #[cfg(test)]
    fn held_tail(&self) -> usize {
        self.account.held()
    }

    /// Charged calls spent tightening recorded answers after the hop.
    pub fn answer_polish_calls(&self) -> usize {
        self.answer_polish_calls
    }

    pub(crate) fn set_answer_polish_calls(&mut self, calls: usize) {
        self.answer_polish_calls = calls;
    }

    /// Initial quenches tried when the first evaluation is non-finite.
    pub const DEFAULT_START_ATTEMPTS: usize = 8;

    /// Caps the initial-quench redraws. Values below 1 are raised to 1.
    pub fn set_start_attempts(&mut self, attempts: usize) {
        self.start_attempts = attempts.max(1);
    }

    /// Starts drawn after a refused initial evaluation, oldest first.
    pub fn start_redraws(&self) -> &[Array1<f64>] {
        &self.start_redraws
    }

    fn note_start_redraw(&mut self, state: ArrayView1<f64>) {
        self.start_redraws.push(state.to_owned());
    }

    /// Stop once a recorded energy is at or below `energy`.
    ///
    /// The value lives on the ledger rather than on [`Config`], so a stock
    /// preset's resolved JSON is unchanged. A non-finite threshold is ignored.
    pub fn stop_below(&mut self, energy: f64) {
        if energy.is_finite() {
            self.target = Some(energy);
        }
    }

    /// Checked form of [`Ledger::stop_below`], which ignores such a value.
    ///
    /// # Errors
    ///
    /// [`crate::InputError::Argument`] unless `energy` is finite. The
    /// threshold installed before stays.
    pub fn try_stop_below(&mut self, energy: f64) -> Result<(), crate::InputError> {
        crate::input::finite("energy", energy)?;
        self.stop_below(energy);
        Ok(())
    }

    /// Threshold installed by [`Ledger::stop_below`], if any.
    pub fn target(&self) -> Option<f64> {
        self.target
    }

    /// Whether `energy` has reached the installed threshold.
    pub fn below_target(&self, energy: f64) -> bool {
        self.target
            .is_some_and(|target| crate::energy_hits(energy, target, 0.0))
    }

    /// Whether the incumbent has reached the installed threshold.
    pub fn target_reached(&self) -> bool {
        self.below_target(self.best)
    }

    /// A ledger that also closes when `stop` is raised.
    ///
    /// The caller owns the flag. Once it is set, [`Ledger::charge`] refuses
    /// and [`Ledger::remaining`] reads zero, so a search returns at once
    /// with the best state found instead of spending what is left. A harness
    /// that stops a run on a target, or a callback that raised, sets it.
    /// [`Ledger::slice`] keeps the same flag on a child budget.
    pub fn with_stop(budget: usize, stop: std::sync::Arc<std::sync::atomic::AtomicBool>) -> Self {
        let mut ledger = Self::new(budget);
        ledger.stop = Some(stop);
        ledger
    }

    /// A child budget that closes on the same caller stop as this ledger.
    ///
    /// The child has its own spend. Handing it to an inner search keeps that
    /// search's budget arithmetic on the slice, and a stop raised on either
    /// ledger ends both.
    pub fn slice(&self, budget: usize) -> Self {
        let mut child = Self::new(budget);
        child.stop = self.stop.clone();
        child
    }

    fn side_probe(&self, room: usize) -> (Self, usize) {
        let mut child = Self::new(self.budget());
        child.stop = self.stop.clone();
        child.target = self.target;
        let offset = self.budget().saturating_sub(room.min(self.remaining()));
        child.spent = offset;
        // The offset is opening spend, not a new evaluation. It has to sit
        // in the counters or the next charge fails the split check. Settle
        // removes this unnamed seed before the real charges move.
        if offset > 0 {
            child.charges.add(ChargeName::Unnamed, offset);
        }
        (child, offset)
    }

    /// Binds this ledger's stop on the running thread, if it has one.
    ///
    /// Worker threads do not see the binding. Give them [`Ledger::slice`]
    /// or [`Ledger::with_stop`] so the flag itself travels.
    pub fn bind_stop(&self) -> Option<crate::caller_stop::Bind> {
        self.stop.clone().map(crate::caller_stop::Bind::new)
    }

    /// Whether the caller has asked this ledger to close.
    ///
    /// True when this ledger's flag is raised or a stop is bound on this
    /// thread. A down flag is a relaxed load and does not change a charge.
    pub fn stopped(&self) -> bool {
        self.stop
            .as_ref()
            .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Relaxed))
            || crate::caller_stop::raised()
    }

    /// Whether the relaxation serves a non-adopting diagnostic probe.
    ///
    /// Diagnostic callbacks must use the declared, fixed relaxation kernel:
    /// no adaptive surface, search bias, noise, or portfolio reward credit.
    /// Objective work and discovered values still belong to this ledger.
    pub fn is_diagnostic_quench(&self) -> bool {
        self.diagnostic_quench
    }

    /// Marks quenches through the returned guard as diagnostic.
    ///
    /// Dropping the guard restores the flag the ledger had. A diagnostic
    /// quench descends on the plain surface and leaves the portfolio alone.
    pub(crate) fn diagnostic_scope(&mut self) -> DiagnosticQuench<'_> {
        let previous = std::mem::replace(&mut self.diagnostic_quench, true);
        DiagnosticQuench {
            ledger: self,
            previous,
        }
    }

    /// Charges one unit, returning `false` when the budget is gone.
    ///
    /// The unit is recorded under the current [`ChargeName`]. `spent`
    /// stays equal to the counter total, including in a release build.
    pub fn charge(&mut self) -> bool {
        if self.spent >= self.budget() || self.stopped() {
            self.closed_charge_attempts = self.closed_charge_attempts.saturating_add(1);
            return false;
        }
        self.spent += 1;
        self.charges.add(self.charge_name, 1);
        self.assert_split();
        true
    }

    /// Evaluation requests refused because this ledger was closed.
    fn closed_charge_attempts(&self) -> usize {
        self.closed_charge_attempts
    }

    /// Runs `body` with charges recorded under `name`, then restores the
    /// previous name. A nested call restores the outer name first.
    pub fn with_charge_name<R>(
        &mut self,
        name: ChargeName,
        body: impl FnOnce(&mut Self) -> R,
    ) -> R {
        struct Restore<'a> {
            ledger: &'a mut Ledger,
            previous: ChargeName,
        }
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.ledger.charge_name = self.previous;
            }
        }
        let previous = self.charge_name;
        self.charge_name = name;
        let restore = Restore {
            ledger: self,
            previous,
        };
        body(restore.ledger)
    }

    /// The split of [`Ledger::spent`].
    pub fn charges(&self) -> ChargeSplit {
        self.charges
    }

    fn assert_split(&self) {
        assert_eq!(
            self.spent,
            self.charges.total(),
            "spent diverged from the charge counters"
        );
    }

    /// `spent` equals the sum of the named counters, and nothing is unnamed.
    ///
    /// An unnamed charge is [`SearchError::UnnamedCharge`], including in a
    /// release build. The counter identity stays an `assert`.
    pub fn assert_named_charges(&self) -> Result<(), SearchError> {
        self.assert_split();
        if self.charges.unnamed != 0 {
            return Err(SearchError::UnnamedCharge {
                count: self.charges.unnamed,
            });
        }
        assert_eq!(
            self.spent,
            self.charges.named(),
            "spent is not the sum of the named counters: {:?}",
            self.charges
        );
        Ok(())
    }

    /// Charges a fraction of one evaluation, for work that touches a subset
    /// of the system.
    ///
    /// A k-atom partial evaluation computes k of the n(n-1)/2 pair rows, so
    /// its honest price is a fraction of a full evaluation. The fractions
    /// accumulate and are charged as a whole unit each time their sum crosses
    /// one, which keeps the count deterministic and auditable. A residue
    /// under one unit is never charged, so [`Ledger::spent`] can fall up to
    /// one evaluation short of the work done, mid-run and when the run ends.
    /// Charging stops at the budget and the rest of a charge that reaches it
    /// goes unpaid, so work charged after it is done can fall more than one
    /// unit short when the ledger runs dry inside one charge.
    pub fn charge_frac(&mut self, frac: f64) -> bool {
        if self.stopped() {
            return false;
        }
        if !(frac > 0.0) || !frac.is_finite() {
            return self.spent < self.budget();
        }
        self.fract += frac;
        while self.fract >= 1.0 {
            self.fract -= 1.0;
            if !self.charge() {
                return false;
            }
            self.priced += 1;
        }
        !self.stopped() && self.spent < self.budget()
    }

    /// Whole units charged through [`Ledger::charge_frac`].
    ///
    /// That is work priced as a fraction of one evaluation, such as the
    /// energy-lattice arm's pair sums over vacant sites. It made no call into
    /// the objective. Every other unit on [`Ledger::spent`] is one call the
    /// caller's relaxation or gradient made, so a caller that counts those
    /// calls finds `calls + priced == spent` at the end of a run.
    pub fn priced(&self) -> usize {
        self.priced
    }

    /// Completed evaluations settled past the budget by
    /// [`Ledger::charge_many`].
    ///
    /// [`Ledger::spent`] holds at most the budget. A caller that ran work on
    /// a sub-ledger and settles more than the budget has left reads the rest
    /// here, so `spent() + settled_beyond_cap()` counts every settled call.
    pub fn settled_beyond_cap(&self) -> usize {
        self.settled_beyond_cap
    }

    /// Every evaluation the run settled: [`Ledger::spent`] plus
    /// [`Ledger::settled_beyond_cap`].
    ///
    /// This is the count a benchmark reads as the run's charge. It equals
    /// `spent()` unless settled work passed the budget.
    pub fn charged(&self) -> usize {
        self.spent.saturating_add(self.settled_beyond_cap)
    }

    /// Settles a child ledger onto this one, returning `false` when the work
    /// does not fit or a stop is already raised.
    ///
    /// `offset` is the spend the child started with, as returned by
    /// `Ledger::side_probe`, and zero for a [`Ledger::slice`]. The child's
    /// own overrun is settled with its spend, so a call that passed a
    /// sub-ledger's cap is still counted here and reaches [`Ledger::charged`]
    /// at the top of the run.
    ///
    /// The units the child priced through [`Ledger::charge_frac`] are part of
    /// its spend, and are settled onto [`Ledger::priced`] with it, so that a
    /// caller who counts calls still finds `calls + priced == spent` for a
    /// run that settled children. A side probe starts with none priced, so
    /// its offset never holds any.
    ///
    /// The child's named split moves with the units that fit. The opening
    /// spend of a side probe is an unnamed seed and does not move. Units
    /// past the child's own cap have no name yet; the part that fits here
    /// is filed as a quench so the overrun is still a named charge.
    pub fn settle_child(&mut self, child: &Ledger, offset: usize) -> bool {
        let calls = child
            .spent
            .saturating_sub(offset)
            .saturating_add(child.settled_beyond_cap);
        self.priced = self.priced.saturating_add(child.priced);
        let open_room = self.remaining();
        let owed_room = self.budget().saturating_sub(self.spent);
        let paid = calls.min(owed_room);
        self.spent += paid;
        self.settled_beyond_cap = self.settled_beyond_cap.saturating_add(calls - paid);
        let mut real = child.charges;
        let seed = offset.min(real.unnamed);
        real.unnamed = real.unnamed.saturating_sub(seed);
        let named = paid.min(real.total());
        self.charges.absorb_paid(real, named);
        let gap = paid.saturating_sub(named);
        if gap > 0 {
            self.charges.add(ChargeName::Quench, gap);
        }
        self.assert_split();
        calls <= open_room
    }

    /// Charges `n` completed evaluations, returning `false` when they do not
    /// fit or a stop is already raised.
    ///
    /// For a caller that ran work against a sub-ledger and is settling up. The
    /// alternative, handing the real ledger to the inner run, makes any budget
    /// arithmetic inside it see the whole campaign's budget rather than the
    /// slice it was given.
    ///
    /// The calls were made before this settles, so a caller stop raised while
    /// they ran does not void them. [`Ledger::spent`] never passes the budget
    /// (invariant I1), so the debt is paid up to the budget. Any evaluation
    /// past it is recorded in [`Ledger::settled_beyond_cap`], and every
    /// settled call is on one of the two. Only the return value reports the
    /// closed ledger.
    pub fn charge_many(&mut self, n: usize) -> bool {
        let open_room = self.remaining();
        let owed_room = self.budget().saturating_sub(self.spent);
        let paid = n.min(owed_room);
        self.spent += paid;
        self.settled_beyond_cap = self.settled_beyond_cap.saturating_add(n - paid);
        self.charges.add(self.charge_name, paid);
        self.assert_split();
        n <= open_room
    }

    /// Settles a child ledger onto this one, keeping the child's split.
    ///
    /// The spend follows [`Ledger::charge_many`]: the debt is paid up to
    /// the budget even after a caller stop. The child's counters move
    /// with the units that were paid, instead of being filed again under
    /// this ledger's current name.
    pub fn absorb_charges(&mut self, side: &Ledger) -> bool {
        let n = side.spent;
        let open_room = self.remaining();
        let owed_room = self.budget().saturating_sub(self.spent);
        let paid = n.min(owed_room);
        self.spent += paid;
        self.charges.absorb_paid(side.charges, paid);
        self.assert_split();
        n <= open_room
    }

    /// Records a value and its state when it improves the incumbent.
    ///
    /// A non-finite value is not an improvement. −∞ compares below every
    /// finite incumbent, and adopting it leaves the run with no geometry.
    /// Every finite value passed here is also appended to the minima file
    /// when `ANNEAL_MIN_DUMP` names one. The acceptance column starts at 0.
    /// A new incumbent is also an encounter. Auxiliary quenches, orbit
    /// completion among them, call this and do not otherwise name the
    /// improvement. The charged count has to be the one at this call: a
    /// later push would time the minimum after work that did not find it.
    pub fn record(&mut self, value: f64, state: ArrayView1<f64>) {
        if self.chain_is_separate && value.is_finite() && value < self.walker_best {
            self.walker_best = value;
            self.walker_state = Some(state.to_owned());
        }
        self.record_published(value, state);
    }

    /// Sets whether the main chain keeps an incumbent apart from the
    /// published one. An atomic search has one incumbent and keeps no second
    /// copy; a rigid search keeps both. Each search states which it is, so a
    /// ledger that an earlier atomic search cleared is restored here.
    fn set_chain_is_separate(&mut self, separate: bool) {
        self.chain_is_separate = separate;
    }

    /// Records an auxiliary quench into the published incumbent only.
    ///
    /// The main chain's stall clock and escape target stay where the chain
    /// itself quenched. A lower auxiliary minimum can still be the answer
    /// and can still meet the stop target.
    pub(crate) fn record_auxiliary(&mut self, value: f64, state: ArrayView1<f64>) {
        self.record_published(value, state);
    }

    /// Lowest energy the main chain recorded, ignoring auxiliary walks.
    pub(crate) fn walker_best(&self) -> f64 {
        self.walker_best
    }

    /// Geometry of [`Ledger::walker_best`].
    pub(crate) fn walker_state(&self) -> Option<&Array1<f64>> {
        self.walker_state.as_ref()
    }

    pub(crate) fn set_gradient_reuse_only(&mut self, on: bool) {
        self.gradient_reuse_only = on;
    }

    pub(crate) fn gradient_reuse_only(&self) -> bool {
        self.gradient_reuse_only
    }

    pub(crate) fn set_screening_relax(&mut self, screening: bool) {
        self.screening_relax = screening;
    }

    pub(crate) fn is_screening_relax(&self) -> bool {
        self.screening_relax
    }

    fn record_published(&mut self, value: f64, state: ArrayView1<f64>) {
        if value.is_finite() && value < self.best {
            self.best = value;
            self.best_state = Some(state.to_owned());
            if self.encounters.len() < IMPROVEMENT_CAP {
                self.encounters.push((self.charged(), value));
            }
        }
        if self.answer_limit > 0 {
            self.answers.offer(value, state);
        }
        self.note_recorded_minimum(value, state);
    }

    /// Appends one recorded minimum. The acceptance column is 0 until
    /// [`Ledger::mark_last_recorded`] sets it.
    fn note_recorded_minimum(&mut self, value: f64, state: ArrayView1<f64>) {
        self.dump_accept_at = None;
        if !value.is_finite() {
            return;
        }
        let Some(file) = self.dump_out() else {
            return;
        };
        use std::io::{Seek, SeekFrom, Write};
        let Some(end) = file.seek(SeekFrom::End(0)).ok() else {
            return;
        };
        let mut line = format!("{value:.8} 0");
        for coordinate in state.iter() {
            line.push(' ');
            line.push_str(&format!("{coordinate:.6}"));
        }
        line.push('\n');
        if file.write_all(line.as_bytes()).is_err() || file.flush().is_err() {
            return;
        }
        let marker = format!("{value:.8} ").len() as u64;
        self.dump_accept_at = Some(end + marker);
    }

    fn dump_out(&mut self) -> Option<&mut std::fs::File> {
        if self.dump_file.is_some() {
            return self.dump_file.as_mut();
        }
        if self.dump_disabled {
            return None;
        }
        let Ok(path) = std::env::var("ANNEAL_MIN_DUMP") else {
            self.dump_disabled = true;
            return None;
        };
        match std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)
        {
            Ok(file) => {
                self.dump_file = Some(file);
                self.dump_file.as_mut()
            }
            Err(_) => {
                self.dump_disabled = true;
                None
            }
        }
    }

    /// Sets the acceptance column on the minimum [`Ledger::record`] just wrote.
    fn mark_last_recorded(&mut self, accepted: bool) {
        let Some(offset) = self.dump_accept_at.take() else {
            return;
        };
        if !accepted {
            return;
        }
        let Some(file) = self.dump_file.as_mut() else {
            return;
        };
        use std::io::{Seek, SeekFrom, Write};
        let _ = file
            .seek(SeekFrom::Start(offset))
            .and_then(|_| file.write_all(b"1"))
            .and_then(|_| file.flush());
    }

    /// Charged count and energy at each incumbent [`Ledger::record`] stored.
    pub fn encounters(&self) -> &[(usize, f64)] {
        &self.encounters
    }

    fn stamp_encounter(&mut self, value: f64, at: usize) {
        if let Some((spent, _)) = self
            .encounters
            .iter_mut()
            .rev()
            .find(|(_, energy)| *energy == value)
        {
            *spent = at;
        }
    }

    /// Replace the incumbent with a reoptimized geometry and its energy.
    ///
    /// [`Ledger::record`] keeps a looser value when the tightened geometry
    /// comes back slightly higher. The reported answer is this pair, so
    /// both fields move together. Nothing in the default hop calls this.
    pub fn replace_best(&mut self, value: f64, state: ArrayView1<f64>) {
        if value.is_finite() && state.iter().all(|component| component.is_finite()) {
            self.best = value;
            self.best_state = Some(state.to_owned());
        }
    }

    /// Add `extra` charged evaluations after the search ceiling is spent.
    ///
    /// The reported-minimum reoptimization runs after the campaign budget.
    /// Those calls are still counted in [`Ledger::spent`]. A default search
    /// does not grant anything.
    pub fn grant(&mut self, extra: usize) {
        self.account.grant(extra);
    }

    /// Charged evaluations the ledger was created with.
    pub fn budget(&self) -> usize {
        self.account.budget()
    }

    /// Charged evaluations remaining.
    pub fn remaining(&self) -> usize {
        if self.stopped() {
            return 0;
        }
        self.budget().saturating_sub(self.spent)
    }

    /// Charged evaluations spent.
    pub fn spent(&self) -> usize {
        self.spent
    }

    /// Record one charged relaxation after its caller-owned convergence check.
    ///
    /// `gradient` is fresh validated evidence. Its absence classifies the
    /// boundary as rejected. Nonfinite energy, coordinates, or gradient and a
    /// mismatched gradient dimension also produce a rejected boundary while
    /// retaining its charged work. An invocation that consumed no potential
    /// calls is not a quench boundary and returns `false`.
    pub fn record_quench_boundary(
        &mut self,
        charged_before: usize,
        energy: f64,
        state: Array1<f64>,
        gradient: Option<Array1<f64>>,
    ) -> bool {
        let Some(charged_calls) = self.spent.checked_sub(charged_before) else {
            return false;
        };
        if charged_calls == 0 {
            return false;
        }
        let gradient = gradient.filter(|values| {
            energy.is_finite()
                && !state.is_empty()
                && state.iter().all(|v| v.is_finite())
                && values.len() == state.len()
                && values.iter().all(|v| v.is_finite())
        });
        let status = if gradient.is_some() {
            QuenchStatus::Validated
        } else {
            QuenchStatus::Rejected
        };
        self.quench_boundaries.push(QuenchBoundary {
            status,
            charged_calls,
            energy,
            state,
            gradient,
        });
        true
    }

    /// Relaxation boundaries recorded against this ledger in execution order.
    pub fn quench_boundaries(&self) -> &[QuenchBoundary] {
        &self.quench_boundaries
    }
}

/// How often one move type was drawn, accepted, and below the incumbent.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ArmCount {
    /// Short name of the proposal kernel.
    pub move_type: String,
    /// Proposals drawn, including identities refused before a quench.
    pub proposed: usize,
    /// Proposals the acceptance test kept, after a tabu veto.
    pub accepted: usize,
    /// Proposals whose quenched energy was below the incumbent.
    pub improved: usize,
}

/// What a run produced.
#[derive(Debug, Clone, Default)]
pub struct Outcome {
    /// Lowest quenched value found.
    pub best: f64,
    /// State attaining it.
    pub best_state: Option<Array1<f64>>,
    /// Live chain at the end of the run, which a later hop can continue.
    pub final_state: Option<Array1<f64>>,
    /// Energy belonging to [`Outcome::final_state`].
    pub final_energy: f64,
    /// Accepted live-chain edges in execution order.
    pub accepted_transitions: Vec<AcceptedTransition>,
    /// Hops taken.
    pub hops: usize,
    /// Trials rejected by screening before a full relaxation.
    pub screened_out: usize,
    /// Distinct basins registered.
    pub basins: usize,
    /// Charged evaluations: every settled call, that is
    /// [`Ledger::spent`] plus [`Outcome::settled_beyond_cap`].
    pub charged: usize,
    /// Settled calls that passed the budget. They are part of
    /// [`Outcome::charged`], and [`Ledger::spent`] never counts them.
    pub settled_beyond_cap: usize,
    /// Proposals closer than [`OVERLAP_SEPARATION`] before any energy call.
    ///
    /// Each one was separated, or dropped when separation failed. Neither the
    /// raw geometry nor a dropped geometry is charged to [`Outcome::charged`].
    pub overlap_rejected: usize,
    /// Trials abandoned because their partial relaxation was going home.
    pub returned: usize,
    /// Fresh-start branches actually run by [`Config::branch_on_stall`].
    pub branch_draws: u64,
    /// Charged evaluations spent inside fresh-start branches.
    pub branch_spent: usize,
    /// Escape scale at the end of the run, when the controller is used.
    pub escape_scale: f64,
    /// Acceptance threshold at the end of the run.
    pub escape_threshold: f64,
    /// Quenches classified as a return, a known basin and a new one.
    pub visit_counts: (usize, usize, usize),
    /// Soft-subspace perturbations proposed.
    pub soft_perturbs: usize,
    /// Soft-subspace recomputations paid for.
    pub soft_subspaces: usize,
    /// Proposals made along the softest mode.
    pub soft_escapes: usize,
    /// Of those, the ones whose climb reached a saddle.
    pub soft_crossed: usize,
    /// Hop, charged evaluations spent, basin count and value at each new
    /// global best.
    ///
    /// Every [`Ledger::record`] that lowers the incumbent is a row, including
    /// an auxiliary quench the search loop does not push. The charged count is
    /// [`Ledger::spent`] at that record. Hop and basin count come from the
    /// loop's own push when it named the same energy, and are zero otherwise.
    ///
    /// This is what a first-encounter time is computed from, and it is the
    /// statistic worth reporting. A success rate at a fixed budget is the same
    /// quantity through an arbitrary threshold: above the budget it saturates
    /// and says nothing about the margin, below it censors and says nothing
    /// about how near the failures came. The work to first reach a target is a
    /// property of the method rather than of a budget someone chose, which is
    /// why the literature quotes mean first encounter times.
    ///
    /// The charged count is the part that makes it comparable. Hops are not:
    /// two arms with different screening spend different amounts per hop, and
    /// this campaign has arms ranging from 26 to 637 charged evaluations per
    /// hop.
    ///
    /// Capped on the number of *records* rather than on the hops: a run that
    /// improves ten thousand times is descending, and the tail of that is not
    /// what anyone is asking about.
    pub improvements: Vec<(usize, usize, usize, f64)>,
    /// Charged count, basin count, energy and convergence flag at every hop
    /// that ran a full relaxation.
    ///
    /// Empty unless [`Config::trace_quenched`] is set. Ordered by hop, so a
    /// prefix of it is what the run had seen at a given point in its budget,
    /// which is what makes a call read off it a prediction rather than a
    /// summary.
    ///
    /// Hops the screen or the return test stopped are absent, because their
    /// energy comes off a 25-step partial descent and is not a draw from the
    /// distribution of minima at all; no threshold keeps such a value out of
    /// the exceedances, since it lands wherever the descent stopped. That
    /// exclusion is itself a selection on energy, since the screen refuses
    /// exactly the trials whose partial energy sits above `best +
    /// screen_margin`, and the note on [`Config::trace_quenched`] says what
    /// that costs.
    ///
    /// The flag is the gradient guard the ledger records under. False means
    /// the relaxation stopped at its iteration cap, which leaves the energy a
    /// little above the minimum it was heading for rather than somewhere else
    /// entirely.
    pub quenched: Vec<(usize, usize, f64, bool)>,
    /// The superbasin hierarchy the transitions imply, and what the escape
    /// did with it; present whenever the graph was recorded.
    pub superbasin: Option<crate::superbasin::SuperbasinReport>,
    /// The recorded transition counts, when the quotient analysis is asked
    /// for.
    pub superbasin_counts: Option<crate::superbasin::HopCounts>,
    /// The archived structures, as `(basin, energy, state)`.
    pub superbasin_archive: Option<Vec<(usize, f64, Array1<f64>)>>,
    /// Every fully quenched energy the run produced, in the order produced.
    pub energy_trace: Option<Vec<f64>>,
    /// Merge radius at the end of the run, calibrated or as configured.
    pub merge_radius: f64,
    /// Mean accepted-hop step length, which the radius is a quantile of.
    pub mean_step: f64,
    /// Angular moves attempted, and the ratio they settled at.
    pub angular: (usize, usize, f64),
    /// Picks per move under the contextual allocator, and choices it forced.
    pub contextual: (Vec<usize>, usize),
    /// Screen decisions: made, relaxed, forced by the exploration floor, and
    /// observations the model was fitted on.
    pub screen: (usize, usize, usize, usize),
    /// Funnels and shelves quarantined, and proposals refused by them.
    pub tabu: (usize, usize),
    /// The funnel partition at the end of the run: parts, and how separated.
    ///
    /// A connectivity near zero means the search's transitions split into two
    /// nearly disconnected sets, which is what a funnel boundary looks like
    /// from the inside.
    pub funnel: Option<(usize, usize, f64)>,
    /// Symmetrisations attempted, and the energy they gained.
    pub symmetrised: (usize, f64),
    /// Orbit completions attempted, and the energy they gained.
    pub orbits: (usize, f64),
    /// Orbit candidates skipped unquenched because an earlier candidate of
    /// the same completion was the identical structure.
    pub orbit_duplicates: usize,
    /// Surface hops quenched, how many of their sweeps went below the
    /// structure they started from, and the energy those sweeps gained.
    pub surface_hops: (usize, usize, f64),
    /// Continuous-symmetry quenches attempted, and downhill energy gained.
    pub continuous_symmetry: (usize, f64),
    /// Restarts triggered by a stall.
    pub restarts: usize,
    /// Heard structures refused by the exchange acceptance.
    pub exchanges_refused: usize,
    /// Occasional jumps taken on stagnation.
    pub jumps: usize,
    /// Certified quenches reported to the minimum history, and how many of
    /// them the history called new under its membership policy.
    pub history_visits: (usize, usize),
    /// Bias deposits made on behalf of other chains' visits.
    pub shared_deposits: usize,
    /// Gossip averaging steps applied to the bias.
    pub gossip_rounds: usize,
    /// MD escapes attempted, integration steps taken, and attempts that
    /// found no second potential minimum or ran out of budget.
    ///
    /// An attempt that never started because the `rgsaddle` feature is off
    /// is not counted here. That refusal is [`Outcome::nve_unavailable`].
    pub md_escape: (usize, usize, usize),
    /// The hop asked for a constant-energy (NVE) escape and the `rgsaddle`
    /// feature is off, so the run stopped instead of substituting a kick.
    pub nve_unavailable: bool,
    /// Why the run returned. A search always sets it; only an outcome
    /// built by hand leaves it `None`.
    pub stop: Option<HopStop>,
    /// Seconds the chain spent inside the history, lock waits included.
    pub history_seconds: f64,
    /// Climbs triggered by a stall.
    pub stall_escapes: usize,
    /// Stall exits taken through the recorded basin entry.
    pub trail_escapes: usize,
    /// Stall exits taken by turning a cap, see [`Config::cap_twist`].
    pub cap_escapes: usize,
    /// Energy gained by those that landed lower than where they left.
    pub stall_escape_gain: f64,
    /// Stall responses attempted that stayed on the current shelf.
    pub stall_non_leaves: usize,
    /// Mean softest eigenvalue over those proposals.
    pub soft_lambda: f64,
    /// Per-rung temperature, basin count and the energy the rung ends on.
    ///
    /// The temperature is `temperature` times the rung's ratio. Under
    /// [`Config::budget_window`] or [`Config::statistical_temperature`] a rung
    /// hops at that ratio times the adaptive temperature instead, and this is
    /// the ladder's nominal value.
    ///
    /// What says whether a ladder is doing its job rather than merely swapping:
    /// a hot rung should register many basins and a poor energy, a cold rung
    /// few basins and a deep one. A ladder where every rung looks alike is a
    /// ladder whose spread is too narrow to be worth its cost.
    pub rungs: Vec<(f64, usize, f64)>,
    /// Swap attempts, each from the active rung to the next one up, the
    /// hottest offering to the coldest.
    pub swaps_tried: usize,
    /// What the ladder transported: round trips, sweeps, and the communication
    /// barrier at the end of the run. `None` for a single chain.
    ///
    /// A round trip is one tagged configuration reaching the hottest rung from
    /// the coldest and returning, counted across every tag. Swap counts do not
    /// say this: a ladder can accept swaps at any rate and still shuffle the
    /// same two rungs forever, which is a different failure from a ladder that
    /// never swaps and looks the same in the solve count.
    pub transport: Option<(usize, usize, f64)>,
    /// Hops the acceptance rule took, before any veto.
    pub accepted: usize,
    /// Structures barred from the ledger for not being minima.
    pub unconverged_records: usize,
    /// Per-arm draws, accepts and best quenched value, in library order.
    pub arms: Vec<(String, usize, usize, f64)>,
    /// Every drawn proposal, by move type, in first-seen order.
    pub proposal_counts: Vec<ArmCount>,
    /// Delayed acceptance: first stages run, first-stage rejections (each a
    /// quench not paid), second stages run, and second-stage rejections (the
    /// surrogate's mistakes).
    pub delayed: Option<(usize, usize, usize, usize)>,
    /// Swaps accepted.
    pub swaps_accepted: usize,
    /// Paths attempted after a stall.
    pub paths: usize,
    /// Paths that produced a structure outside the starting basin.
    ///
    /// Nearly always all of them, and so not worth much on its own: an image
    /// interpolated towards a different structure differs from the start by
    /// construction. The useful count is `path_improvements`.
    pub path_escapes: usize,
    /// Paths that produced a structure lower than the chain was standing on.
    pub path_improvements: usize,
    /// Total depth gained from paths, in energy units.
    pub path_gain: f64,
    /// Sampler diagnostics per rung, when the Hamiltonian proposal is used.
    ///
    /// One entry per replica, because each rung adapts its own step size and
    /// its own metric. The counters are the result rather than an error path:
    /// a divergence rate says which configurations the sampler cannot traverse,
    /// a cap rate near one says the no-U-turn criterion is being truncated, and
    /// a metric condition near one says an adapted metric is carrying no
    /// anisotropy at all.
    pub hmc: Vec<crate::hmc::hop::HopDiagnostics>,

    /// The energy bias as the run left it, under [`Config::energy_bias`] once
    /// its first sample has filled.
    pub energy_bias: Option<crate::dos::EnergyBias>,
    /// Rigid side-walk counts for this search; `None` for an atomic library.
    pub rigid_path: Option<RigidPathDiag>,
}

/// Relaxes `x`, charging every evaluation, and stopping when the budget ends.
///
/// The relaxation is supplied by the caller because the objective, its
/// gradient and the minimiser are the caller's: this module owns the search,
/// not the numerics under it.
pub type Relax<'a> =
    &'a mut (dyn FnMut(&mut Ledger, ArrayView1<f64>, usize) -> (f64, Array1<f64>) + Send);

/// Partial relaxation of the listed atoms in the frozen environment.
///
/// Arguments: ledger, structure, moved atom indices, descent steps. Returns
/// the settled structure. The callee owns the objective and therefore the
/// honest fractional price; it charges through [`Ledger::charge_frac`].
pub type Settle<'a> =
    &'a mut dyn FnMut(&mut Ledger, ArrayView1<f64>, &[usize], usize) -> Array1<f64>;

fn reborrow_settle<'a>(settle: &'a mut Option<Settle<'_>>) -> Option<Settle<'a>> {
    settle
        .as_mut()
        .map(|callback| &mut **callback as Settle<'a>)
}

fn reborrow_history<'a>(
    history: &'a mut Option<&mut dyn HistoryHook>,
) -> Option<&'a mut dyn HistoryHook> {
    history
        .as_mut()
        .map(|callback| &mut **callback as &'a mut dyn HistoryHook)
}

/// Gradient of the objective, charged to the ledger by the caller.
///
/// A supplied callback certifies candidate answers and supports soft-mode
/// escape. Gradient-free callers own their relaxation convergence contract.
pub type GradFn<'g> = dyn FnMut(&mut Ledger, ArrayView1<f64>) -> Option<Array1<f64>> + Send + 'g;

/// Value and gradient together, charged to the ledger by the caller.
///
/// Separate from [`GradFn`] because the Hamiltonian proposal needs both at
/// every leapfrog leaf and, on a pairwise potential, both come out of one pass
/// over the pairs. Charging twice for one pass would make the arm look half as
/// efficient as it is, which is exactly the kind of miscalibrated comparison
/// this campaign has already made once.
pub type EnergyGradFn<'g> =
    dyn FnMut(&mut Ledger, ArrayView1<f64>) -> Option<(f64, Array1<f64>)> + Send + 'g;

/// Polishes the incumbent after a hop improves it.
///
/// The closure charges every evaluation on the ledger it is given. `None`
/// means the ledger closed before a finite point. The hop records the point
/// only when it is lower than the incumbent.
pub(crate) type ImprovePolish<'a> =
    dyn FnMut(&mut Ledger, ArrayView1<f64>) -> Option<(f64, Array1<f64>)> + 'a;

/// A borrow of one, for a caller that has a gradient to lend.
///
/// The two lifetimes are separate on purpose. Tying the trait object's lifetime
/// to the borrow makes the pair invariant, so a caller that holds a gradient and
/// wants to lend it to a sequence of inner runs cannot reborrow it: it has one
/// gradient and can hand it over once.
pub type Grad<'a> = &'a mut GradFn<'a>;

/// Moves the centre of mass to the origin.
pub(crate) fn recentre(x: &mut Array1<f64>, n: usize) {
    let mut c = [0.0; 3];
    for i in 0..n {
        for k in 0..3 {
            c[k] += x[3 * i + k];
        }
    }
    for v in c.iter_mut() {
        *v /= n as f64;
    }
    for i in 0..n {
        for k in 0..3 {
            x[3 * i + k] -= c[k];
        }
    }
}

/// Pulls points outside the container back onto its surface.
///
/// Applied when a move is generated and never inside a relaxation: a cluster
/// relaxes in free space, and constraining the minimiser makes it stop at its
/// own starting point.
pub(crate) fn contain(x: &mut Array1<f64>, n: usize, radius: f64) {
    for i in 0..n {
        let r = (0..3)
            .map(|k| x[3 * i + k] * x[3 * i + k])
            .sum::<f64>()
            .sqrt();
        if r > radius && r > 0.0 {
            let s = radius / r;
            for k in 0..3 {
                x[3 * i + k] *= s;
            }
        }
    }
}

/// Pulls each covalent fragment whose centroid has left the container back
/// until the centroid sits on its surface. Bond lengths are unchanged.
///
/// [`contain`] scales every far atom onto the sphere, which shortens the bonds
/// of anything that spans more than the sphere. A flexible molecule can, so
/// under the molecular move library with species known the wall acts on
/// whole fragments instead: a molecule
/// centred on the origin is left alone, and a fragment that drifted off is
/// translated back rigidly.
pub(crate) fn contain_fragments(x: &mut Array1<f64>, species: &[u32], tolerance: f64, radius: f64) {
    for fragment in connectivity_groups_z(x.view(), species, tolerance) {
        let c = moves::group_centroid(x.view(), &fragment);
        let r = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
        if r > radius && r > 0.0 {
            let shift = 1.0 - radius / r;
            for &a in &fragment {
                for k in 0..3 {
                    x[3 * a + k] -= c[k] * shift;
                }
            }
        }
    }
}

/// Moves every connected part of `x` out of `reach` of the largest part
/// back to `bond` from it.
///
/// Parts are connected at `reach`. Each other part is translated along the
/// line from its atom nearest the largest part to that atom's partner there,
/// until the two are `bond` apart, and the parts are formed again. The
/// largest part does not move; of equal parts, the one holding the lowest
/// index stays.
pub(crate) fn gather_into_reach(x: &mut Array1<f64>, n: usize, reach: f64, bond: f64) {
    if !(reach.is_finite() && bond.is_finite() && bond > 0.0 && bond < reach) {
        return;
    }
    for _ in 0..n {
        let groups = connectivity_groups(x.view(), n, reach);
        if groups.len() < 2 {
            return;
        }
        let anchor = (0..groups.len())
            .max_by(|&a, &b| groups[a].len().cmp(&groups[b].len()).then(b.cmp(&a)))
            .unwrap_or(0);
        let mut nearest: Option<(f64, usize, usize, usize)> = None;
        for (g, group) in groups.iter().enumerate() {
            if g == anchor {
                continue;
            }
            for &i in group {
                for &j in &groups[anchor] {
                    let d2: f64 = (0..3).map(|k| (x[3 * i + k] - x[3 * j + k]).powi(2)).sum();
                    if nearest.is_none_or(|(best, ..)| d2 < best) {
                        nearest = Some((d2, g, i, j));
                    }
                }
            }
        }
        let Some((d2, g, i, j)) = nearest else {
            return;
        };
        let d = d2.sqrt();
        if d <= 0.0 {
            return;
        }
        let shift: [f64; 3] =
            std::array::from_fn(|k| (x[3 * j + k] - x[3 * i + k]) * (d - bond) / d);
        for &a in &groups[g] {
            for (k, step) in shift.iter().enumerate() {
                x[3 * a + k] += step;
            }
        }
    }
}

/// Keeps a trial where the potential can still hold it together.
///
/// The pair's measured reach when there is one, so a ranged potential sets
/// its own bound, and the container sphere otherwise.
fn contain_trial(cfg: &Config, x: &mut Array1<f64>, n: usize) {
    let molecular = matches!(cfg.move_library, MoveLibrary::Molecular { .. });
    if let Some(z) = cfg.species.as_deref().filter(|z| molecular && z.len() == n) {
        contain_fragments(x, z, cfg.bond_tolerance, cfg.container);
        return;
    }
    match cfg.pair_range {
        Some(range) => {
            gather_into_reach(x, n, range.reach, range.bond);
            recentre(x, n);
        }
        None => contain(x, n, cfg.container),
    }
}

/// Pushes overlapping points apart to `min_sep`.
///
/// A configuration with two points on top of each other has an enormous value
/// under any repulsive potential, and a quasi-Newton relaxation started there
/// fails on its first line search and returns the configuration unchanged.
#[cfg(test)]
fn repair(x: &mut Array1<f64>, n: usize, min_sep: f64) {
    for _ in 0..40 {
        let mut moved = false;
        for a in 0..n {
            for b in (a + 1)..n {
                let mut d = [0.0; 3];
                let mut r2 = 0.0;
                for k in 0..3 {
                    d[k] = x[3 * a + k] - x[3 * b + k];
                    r2 += d[k] * d[k];
                }
                let r = r2.sqrt();
                if r < min_sep && r > 1e-9 {
                    let push = 0.5 * (min_sep - r) / r;
                    for k in 0..3 {
                        x[3 * a + k] += push * d[k];
                        x[3 * b + k] -= push * d[k];
                    }
                    moved = true;
                }
            }
        }
        if !moved {
            break;
        }
    }
}

/// Shortest pair distance in a 3N Cartesian state.
pub fn min_pair_distance(x: ArrayView1<f64>) -> f64 {
    let n = x.len() / 3;
    if n < 2 {
        return f64::INFINITY;
    }
    let mut best = f64::INFINITY;
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = x[3 * i] - x[3 * j];
            let dy = x[3 * i + 1] - x[3 * j + 1];
            let dz = x[3 * i + 2] - x[3 * j + 2];
            best = best.min((dx * dx + dy * dy + dz * dz).sqrt());
        }
    }
    best
}

/// Whether a Cartesian state contains only finite, separated atoms.
pub fn structure_is_sane(x: ArrayView1<f64>, min_sep: f64) -> bool {
    x.iter().all(|value| value.is_finite()) && min_pair_distance(x) >= min_sep
}

/// Whether every pair clears the shortest bond its atomic numbers permit.
///
/// The bound is [`element_call_floor`], the one [`CallFloor`] applies, so a
/// pair the search opens to its floor is never refused here. It is
/// [`COVALENT_CALL_FRACTION`] of the summed covalent radii, below every
/// bond order and below a physical O–H and H–H. An element with no radius
/// falls back to `absolute`.
pub fn clears_species_sanity(x: ArrayView1<f64>, elements: &[u32], absolute: f64) -> bool {
    let n = x.len() / 3;
    x.len() == 3 * elements.len()
        && x.iter().all(|value| value.is_finite())
        && (0..n).all(|a| {
            ((a + 1)..n).all(|b| {
                let floor = element_call_floor(elements[a], elements[b], absolute);
                pair_distance(x, a, b) > floor
            })
        })
}

/// Whether one covalent cluster remains connected under its atomic radii.
///
/// Molecular move libraries may intentionally contain several declared
/// fragments, so their per-fragment bond checks remain separate. Atomic
/// covalent searches, however, must not rank a finite energy for a cluster
/// that has split into disconnected components.
fn covalent_cluster_is_connected(cfg: &Config, x: ArrayView1<f64>, elements: &[u32]) -> bool {
    matches!(cfg.move_library, MoveLibrary::Molecular { .. })
        || (x.len() == 3 * elements.len()
            && connectivity_groups_z(x, elements, cfg.bond_tolerance).len() == 1)
}

/// Whether every coordinate is finite and every pair lies past `floor`.
pub fn clears_call_floor(x: ArrayView1<f64>, floor: f64) -> bool {
    x.iter().all(|value| value.is_finite()) && min_pair_distance(x) > floor
}

/// Distance at or below which a pair of elements `za` and `zb` is not
/// handed to an objective.
///
/// [`COVALENT_CALL_FRACTION`] of the summed covalent radii: Si–Si 1.55 Å,
/// C–C 1.06 Å, H–H 0.434 Å. The radii set that floor. Raising it to a
/// blanket 0.90 Å refuses a physical H–H bond at 0.741 Å. An element with
/// no radius keeps `absolute`.
pub fn element_call_floor(za: u32, zb: u32, absolute: f64) -> f64 {
    let radius_a = moves::covalent_radius(za);
    let radius_b = moves::covalent_radius(zb);
    if radius_a > 0.0 && radius_b > 0.0 {
        COVALENT_CALL_FRACTION * (radius_a + radius_b)
    } else {
        absolute
    }
}

/// The pair distances at or below which the objective is not called.
///
/// [`Config::call_floor`] for every pair, and [`element_call_floor`] where
/// [`Config::call_floor_elements`] names the atoms. Without elements it is
/// the single floor, and every test and opening is the one
/// [`clears_call_floor`] and [`open_call_floor`] make.
#[derive(Debug, Clone, Copy)]
pub struct CallFloor<'a> {
    /// The floor every pair keeps, [`Config::call_floor`].
    pub absolute: f64,
    /// Atomic number of each point, [`Config::call_floor_elements`].
    pub elements: Option<&'a [u32]>,
}

impl<'a> CallFloor<'a> {
    /// The floor `cfg` declares, if any.
    pub fn of(cfg: &'a Config) -> Option<Self> {
        cfg.call_floor.map(|absolute| Self {
            absolute,
            elements: cfg.call_floor_elements.as_deref(),
        })
    }

    /// The species-free floor of [`OVERLAP_CALL_LIMIT`].
    pub fn overlap() -> Self {
        Self {
            absolute: OVERLAP_CALL_LIMIT,
            elements: None,
        }
    }

    /// Distance at or below which the pair `(i, j)` is refused.
    pub fn pair(&self, i: usize, j: usize) -> f64 {
        match self.elements {
            Some(z) if z.len() > i.max(j) => element_call_floor(z[i], z[j], self.absolute),
            _ => self.absolute,
        }
    }

    /// Whether every coordinate is finite and every pair lies past its floor.
    pub fn clears(&self, x: ArrayView1<f64>) -> bool {
        if self.elements.is_none() {
            return clears_call_floor(x, self.absolute);
        }
        let n = x.len() / 3;
        x.iter().all(|value| value.is_finite())
            && (0..n).all(|a| ((a + 1)..n).all(|b| pair_distance(x, a, b) > self.pair(a, b)))
    }

    /// Opens every pair at or inside its floor to `CALL_FLOOR_OPENING`
    /// times that floor, as [`open_call_floor`] does for a single one.
    pub fn open(&self, x: &mut Array1<f64>, frozen: Option<&[bool]>) -> bool {
        if self.elements.is_none() {
            return open_call_floor(x, self.absolute, CALL_FLOOR_OPENING * self.absolute, frozen);
        }
        if !(self.absolute.is_finite() && self.absolute > 0.0)
            || x.iter().any(|value| !value.is_finite())
        {
            return false;
        }
        let n = x.len() / 3;
        for _ in 0..CALL_FLOOR_SWEEPS {
            let mut moved = false;
            for a in 0..n {
                for b in (a + 1)..n {
                    let floor = self.pair(a, b);
                    moved |= open_pair(x, a, b, floor, CALL_FLOOR_OPENING * floor, frozen);
                }
            }
            if !moved {
                break;
            }
        }
        self.clears(x.view())
    }
}

fn pair_distance(x: ArrayView1<f64>, a: usize, b: usize) -> f64 {
    let mut square = 0.0;
    for axis in 0..3 {
        let delta = x[3 * b + axis] - x[3 * a + axis];
        square += delta * delta;
    }
    square.sqrt()
}

/// Opens the pair `(a, b)` to `target` along its own axis when it is at or
/// inside `floor`. Returns whether it moved.
fn open_pair(
    x: &mut Array1<f64>,
    a: usize,
    b: usize,
    floor: f64,
    target: f64,
    frozen: Option<&[bool]>,
) -> bool {
    let held = |atom: usize| frozen.and_then(|f| f.get(atom).copied()).unwrap_or(false);
    let mut delta = [0.0; 3];
    let mut square = 0.0;
    for axis in 0..3 {
        delta[axis] = x[3 * b + axis] - x[3 * a + axis];
        square += delta[axis] * delta[axis];
    }
    let distance = square.sqrt();
    if distance > floor || (held(a) && held(b)) {
        return false;
    }
    let unit = if distance > 1.0e-12 {
        [
            delta[0] / distance,
            delta[1] / distance,
            delta[2] / distance,
        ]
    } else {
        [1.0, 0.0, 0.0]
    };
    let gap = target - distance;
    let (step_a, step_b) = match (held(a), held(b)) {
        (true, _) => (0.0, gap),
        (_, true) => (gap, 0.0),
        _ => (0.5 * gap, 0.5 * gap),
    };
    for axis in 0..3 {
        x[3 * a + axis] -= step_a * unit[axis];
        x[3 * b + axis] += step_b * unit[axis];
    }
    true
}

/// Sweeps [`open_call_floor`] makes before it gives a trial up.
const CALL_FLOOR_SWEEPS: usize = 32;

/// An opened pair stands this far past the floor, as a multiple of it.
///
/// The least opening that leaves the pair off the floor keeps the trial the
/// move drew. Opening to [`Config::min_separation`], 1.7 Å on GFN2 silicon,
/// turned a refusal that cost two calls into a full quench of a rewritten
/// trial and slowed Si10.
const CALL_FLOOR_OPENING: f64 = 1.05;

/// Opens every pair at or inside `floor` to `target` along its own axis.
///
/// Pairs past the floor are not touched, so a bond keeps its length while
/// the two atoms stacked beside it are pulled apart. A frozen atom stays
/// put and its partner takes the whole step. Geometry only: no potential
/// is called. Returns whether the result clears the floor.
pub fn open_call_floor(
    x: &mut Array1<f64>,
    floor: f64,
    target: f64,
    frozen: Option<&[bool]>,
) -> bool {
    if !(floor.is_finite() && floor > 0.0) || x.iter().any(|value| !value.is_finite()) {
        return false;
    }
    let target = if target.is_finite() && target > floor {
        target
    } else {
        floor * (1.0 + 1.0e-6)
    };
    let held = |atom: usize| frozen.and_then(|f| f.get(atom).copied()).unwrap_or(false);
    let n = x.len() / 3;
    for _ in 0..CALL_FLOOR_SWEEPS {
        let mut moved = false;
        for a in 0..n {
            for b in (a + 1)..n {
                let mut delta = [0.0; 3];
                let mut square = 0.0;
                for axis in 0..3 {
                    delta[axis] = x[3 * b + axis] - x[3 * a + axis];
                    square += delta[axis] * delta[axis];
                }
                let distance = square.sqrt();
                if distance > floor || (held(a) && held(b)) {
                    continue;
                }
                // Two coincident atoms have no axis of their own; any fixed
                // one separates them, and a later sweep settles the rest.
                let unit = if distance > 1.0e-12 {
                    [
                        delta[0] / distance,
                        delta[1] / distance,
                        delta[2] / distance,
                    ]
                } else {
                    [1.0, 0.0, 0.0]
                };
                let gap = target - distance;
                let (step_a, step_b) = match (held(a), held(b)) {
                    (true, _) => (0.0, gap),
                    (_, true) => (gap, 0.0),
                    _ => (0.5 * gap, 0.5 * gap),
                };
                for axis in 0..3 {
                    x[3 * a + axis] -= step_a * unit[axis];
                    x[3 * b + axis] += step_b * unit[axis];
                }
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
    clears_call_floor(x.view(), floor)
}

/// Opens a trial for an objective that refuses pairs at or inside `floor`.
///
/// Declared species keep the group-aware [`separate_contacts`], and a pair
/// it leaves inside its element floor is opened after it. A point set
/// without them opens only the offending pairs, to [`CALL_FLOOR_OPENING`]
/// times the floor, because every pair of an atomic cluster may be a bond
/// and the group repair would stretch it.
fn open_for_call(
    cfg: &Config,
    x: &mut Array1<f64>,
    floor: CallFloor<'_>,
    frozen: Option<&[bool]>,
) -> bool {
    if cfg.species.is_some() {
        let separated = separate_contacts(
            x,
            cfg.move_library.declared_groups(),
            floor.absolute,
            OVERLAP_CLASH_CLEARANCE,
            frozen,
            cfg.species.as_deref(),
            cfg.bond_tolerance,
        );
        if floor.elements.is_none() || !separated || floor.clears(x.view()) {
            separated
        } else {
            floor.open(x, frozen)
        }
    } else {
        floor.open(x, frozen)
    }
}

/// `relax` for an objective that declares [`Config::call_floor`].
///
/// Every relaxation, not only the hop's own proposal, starts from a
/// geometry the objective will answer. A start it cannot open is a refusal
/// the ledger never sees. A read of zero steps asks for the energy at `x`
/// itself, and its caller pairs that energy with `x`, so one inside the
/// floor is refused, not answered at an opened geometry. Without a floor
/// this is `relax`.
fn relax_off_call_floor(
    cfg: &Config,
    relax: Relax<'_>,
    led: &mut Ledger,
    x: ArrayView1<f64>,
    steps: usize,
) -> (f64, Array1<f64>) {
    match CallFloor::of(cfg) {
        Some(floor) if !floor.clears(x) => {
            let mut opened = x.to_owned();
            if steps > 0 && open_for_call(cfg, &mut opened, floor, cfg.frozen.as_deref()) {
                relax(led, opened.view(), steps)
            } else {
                (f64::NAN, x.to_owned())
            }
        }
        _ => relax(led, x, steps),
    }
}

/// Pair distance below which an external molecular potential is observing an
/// overlap artifact rather than a physical bond.
pub const OVERLAP_SEPARATION: f64 = 0.35;

/// Distances this close still abort xtb's SCC, and the line search walks the
/// gate one probe at a time. Each probe runs a full SCC that fails. 0.90 Å
/// is below a covalent O–H and above that failing shell, so the first probe
/// the potential sees is a bond, not a contact xtb cannot converge.
pub const OVERLAP_CALL_LIMIT: f64 = 0.90;

/// Fraction of the summed Cordero radii inside which a declared bond is not
/// handed to the potential. One fraction for every element. The radii, not
/// the species name, set the length. A contact that is not a declared bond
/// is refused inside the full covalent sum: that sum is a single-bond length.
///
/// The radii are single-bond radii, and a multiple bond is shorter: an
/// aromatic C–C is 0.91 of the sum, C=O 0.86, C≡C and C≡N 0.79. A bonded
/// floor above those refuses every aromatic molecule as it stands, and the
/// refusal step pulls its bonds out to single-bond length. 0.70 is below a
/// triple bond; hydrogen pairs keep [`OVERLAP_CALL_LIMIT`] either way.
pub const COVALENT_CALL_FRACTION: f64 = 0.70;

/// Fraction of the summed Cordero radii at which a triple bond sits: N≡N
/// is 0.77 of the sum, C≡C, C≡N and C≡O 0.79 to 0.80. No bond order is
/// shorter.
pub const TRIPLE_BOND_FRACTION: f64 = 0.77;

/// Shortest length a covalent bond between `za` and `zb` takes at any
/// bond order.
///
/// The Cordero radii are single-bond radii, so a double, aromatic or
/// amide bond is shorter than their sum, and a triple bond shortest, at
/// [`TRIPLE_BOND_FRACTION`] of it. Hydrogen bonds singly, so a pair with
/// hydrogen keeps the whole sum. A declared bond shorter than this is
/// compressed; one at or past it is a bond of some order and is left to
/// the potential.
pub fn shortest_bond_length(za: u32, zb: u32) -> f64 {
    let sum = moves::covalent_radius(za) + moves::covalent_radius(zb);
    if za == 1 || zb == 1 {
        sum
    } else {
        TRIPLE_BOND_FRACTION * sum
    }
}

/// Distance at or below which a molecular potential is not called.
///
/// Species-free searches keep [`OVERLAP_CALL_LIMIT`]. With species, a
/// declared bond uses [`COVALENT_CALL_FRACTION`] of the covalent sum, below
/// the pair's [`shortest_bond_length`], and any
/// other pair uses the sum itself. The absolute limit remains a floor so a
/// hydrogen pair is not treated more loosely than before.
pub fn molecular_call_floor(za: u32, zb: u32, bonded: bool) -> f64 {
    let sum = moves::covalent_radius(za) + moves::covalent_radius(zb);
    if sum <= 0.0 {
        return OVERLAP_CALL_LIMIT;
    }
    let scaled = if bonded {
        COVALENT_CALL_FRACTION * sum
    } else {
        sum
    };
    scaled.max(OVERLAP_CALL_LIMIT)
}

/// Whether any pair is inside [`molecular_call_floor`].
///
/// `groups` marks declared bonds. Atoms that share a group are bonded; every
/// other pair is a contact. This is geometry only. It does not call a potential.
pub fn inside_molecular_call_wall(
    x: ArrayView1<f64>,
    species: &[u32],
    groups: Option<&[Vec<usize>]>,
) -> bool {
    let n = x.len() / 3;
    if n < 2 || species.len() < n {
        return min_pair_distance(x) <= OVERLAP_CALL_LIMIT;
    }
    let mut owner = vec![usize::MAX; n];
    if let Some(groups) = groups {
        for (group, atoms) in groups.iter().enumerate() {
            for &atom in atoms {
                if atom < n {
                    owner[atom] = group;
                }
            }
        }
    }
    for a in 0..n {
        for b in (a + 1)..n {
            let mut square = 0.0;
            for axis in 0..3 {
                let delta = x[3 * a + axis] - x[3 * b + axis];
                square += delta * delta;
            }
            let distance = square.sqrt();
            let bonded = owner[a] != usize::MAX && owner[a] == owner[b];
            if distance <= molecular_call_floor(species[a], species[b], bonded) {
                return true;
            }
        }
    }
    false
}

/// A declared group whose atoms no longer share a bond.
///
/// The bond tolerance is the molecular preset's: a pair inside one group
/// counts when it is within that multiple of the summed covalent radii.
/// A bare atom, or a fragment that has left its partners, has no such
/// pair. The potential is not asked to converge a charge on it. Atoms
/// in different groups are not compared, so an intermolecular contact
/// is left to the call.
pub fn declared_group_lost_a_bond(
    x: ArrayView1<f64>,
    species: &[u32],
    groups: Option<&[Vec<usize>]>,
    bond_tolerance: f64,
) -> bool {
    let Some(groups) = groups else {
        return false;
    };
    let n = x.len() / 3;
    if n < 2 || species.len() < n || !(bond_tolerance > 0.0) {
        return false;
    }
    for atoms in groups {
        if atoms.len() < 2 {
            continue;
        }
        for &a in atoms {
            if a >= n {
                continue;
            }
            let mut bonded = false;
            for &b in atoms {
                if a == b || b >= n {
                    continue;
                }
                let sum = moves::covalent_radius(species[a]) + moves::covalent_radius(species[b]);
                if sum <= 0.0 {
                    continue;
                }
                let mut square = 0.0;
                for axis in 0..3 {
                    let delta = x[3 * a + axis] - x[3 * b + axis];
                    square += delta * delta;
                }
                if square.sqrt() <= bond_tolerance * sum {
                    bonded = true;
                    break;
                }
            }
            if !bonded {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod call_wall_tests {
    use super::{declared_group_lost_a_bond, inside_molecular_call_wall, molecular_call_floor};
    use ndarray::Array1;

    #[test]
    fn a_nonbonded_contact_inside_the_covalent_sum_is_refused() {
        let mut coordinates = Array1::zeros(6);
        coordinates[3] = 0.90;
        let species = [7u32, 1];
        assert!(inside_molecular_call_wall(
            coordinates.view(),
            &species,
            None
        ));
        coordinates[3] = 1.05;
        assert!(!inside_molecular_call_wall(
            coordinates.view(),
            &species,
            None
        ));
    }

    #[test]
    fn a_bare_atom_in_its_group_is_not_sent_to_the_potential() {
        let mut coordinates = Array1::zeros(12);
        // N at the origin, three H at a bound distance, then one H pulled away.
        coordinates[3] = 1.01;
        coordinates[6] = -0.50;
        coordinates[7] = 0.87;
        coordinates[9] = -0.50;
        coordinates[10] = -0.87;
        let species = [7u32, 1, 1, 1];
        let groups = vec![vec![0usize, 1, 2, 3]];
        assert!(!declared_group_lost_a_bond(
            coordinates.view(),
            &species,
            Some(&groups),
            1.25
        ));
        coordinates[9] = 4.0;
        coordinates[10] = 0.0;
        assert!(declared_group_lost_a_bond(
            coordinates.view(),
            &species,
            Some(&groups),
            1.25
        ));
    }

    #[test]
    fn a_declared_bond_near_its_covalent_length_is_allowed() {
        let mut coordinates = Array1::zeros(6);
        coordinates[3] = 1.012;
        let species = [7u32, 1];
        let groups = vec![vec![0usize, 1]];
        assert!(!inside_molecular_call_wall(
            coordinates.view(),
            &species,
            Some(&groups)
        ));
        coordinates[3] = 0.80;
        assert!(inside_molecular_call_wall(
            coordinates.view(),
            &species,
            Some(&groups)
        ));
    }

    #[test]
    fn hydrogen_pairs_keep_the_absolute_floor() {
        assert!((molecular_call_floor(1, 1, false) - 0.90).abs() < 1.0e-12);
        let oh = molecular_call_floor(8, 1, true);
        let expected = (super::COVALENT_CALL_FRACTION * (0.66 + 0.31)).max(0.90);
        assert!((oh - expected).abs() < 1.0e-12);
        assert!((molecular_call_floor(7, 1, false) - 1.02).abs() < 1.0e-12);
    }

    #[test]
    fn a_bonded_floor_sits_below_the_shortest_bond_order() {
        for za in 1..=96u32 {
            for zb in za..=96u32 {
                let shortest = super::shortest_bond_length(za, zb);
                if shortest > super::OVERLAP_CALL_LIMIT {
                    assert!(molecular_call_floor(za, zb, true) < shortest, "{za}-{zb}");
                }
            }
        }
    }

    #[test]
    fn aromatic_carbonyl_and_nitrile_bonds_are_not_refused() {
        for (za, zb, length) in [(6u32, 6u32, 1.39), (6, 8, 1.21), (6, 7, 1.16), (6, 6, 1.20)] {
            let mut coordinates = Array1::zeros(6);
            coordinates[3] = length;
            let groups = vec![vec![0usize, 1]];
            assert!(
                !inside_molecular_call_wall(coordinates.view(), &[za, zb], Some(&groups)),
                "{za}-{zb} at {length}"
            );
        }
    }
}

/// How far past [`OVERLAP_CALL_LIMIT`] a non-bonded spike is opened.
///
/// Only pairs closer than `OVERLAP_SPIKE` move. 1.30 Å past the call limit
/// puts such a pair at 2.20 Å, where the force is a contact the line search
/// can follow. A hydrogen bond already longer than the spike is not moved.
pub const OVERLAP_CLASH_CLEARANCE: f64 = 1.30;

/// A non-bonded pair closer than this is a repulsive spike. Pairs already
/// past it, including a hydrogen bond, are left where they stand.
const OVERLAP_SPIKE: f64 = 1.40;

/// Whether `a` and `b` are a covalent bond inside one declared group.
///
/// Judged on the geometry before any repair. A missing species treats the
/// whole group as bonded, which is the rigid-body repair.
fn pair_is_covalent_bond(
    a: usize,
    b: usize,
    distance: f64,
    left: usize,
    right: usize,
    species: Option<&[u32]>,
    bond_tolerance: f64,
) -> bool {
    if left == usize::MAX || left != right {
        return false;
    }
    // No species: a declared group is treated as bonded, which is what the
    // rigid-body repair has always done.
    let Some(species) = species else {
        return true;
    };
    let za = species.get(a).copied().unwrap_or(0);
    let zb = species.get(b).copied().unwrap_or(0);
    let reach = bond_tolerance
        * (crate::methods::cluster_hopping::moves::covalent_radius(za)
            + crate::methods::cluster_hopping::moves::covalent_radius(zb));
    reach > 0.0 && distance <= reach
}

fn open_target(
    a: usize,
    b: usize,
    distance: f64,
    left: usize,
    right: usize,
    bonded: bool,
    species: Option<&[u32]>,
    bond_target: f64,
    clash_target: f64,
) -> f64 {
    if bonded {
        // Classified once, at the geometry we were handed. A later stretch
        // must not turn the bond into a clash or the repair dissociates it.
        // A bond at a length some bond order takes is left alone, so a
        // healthy molecule is not rewritten on the way past an unrelated
        // spike, and a double bond is not pulled out to a single one.
        let Some(species) = species else {
            return if distance >= bond_target {
                distance
            } else {
                bond_target
            };
        };
        let shortest = shortest_bond_length(
            species.get(a).copied().unwrap_or(0),
            species.get(b).copied().unwrap_or(0),
        );
        let restore = bond_target.max(shortest);
        return if distance + 0.02 >= restore {
            distance
        } else {
            restore
        };
    }
    // A same-group pair that is not a bond is an angle, not a contact
    // between molecules. Open it off the gate and no further.
    if left != usize::MAX && left == right {
        let angle = bond_target + 0.30;
        return if distance >= angle { distance } else { angle };
    }
    if distance >= OVERLAP_SPIKE {
        distance
    } else {
        clash_target
    }
}

fn contacts_are_open(
    x: ArrayView1<f64>,
    owner: Option<&[usize]>,
    species: Option<&[u32]>,
    bonded: &[bool],
    bond_target: f64,
    clash_target: f64,
) -> bool {
    let n = x.len() / 3;
    for a in 0..n {
        for b in (a + 1)..n {
            let mut square = 0.0;
            for axis in 0..3 {
                let delta = x[3 * a + axis] - x[3 * b + axis];
                square += delta * delta;
            }
            let distance = square.sqrt();
            let left = owner.map(|owner| owner[a]).unwrap_or(usize::MAX);
            let right = owner.map(|owner| owner[b]).unwrap_or(usize::MAX);
            let target = open_target(
                a,
                b,
                distance,
                left,
                right,
                bonded[a * n + b],
                species,
                bond_target,
                clash_target,
            );
            if distance < target {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
pub(crate) fn separate_to_overlap_rule(
    x: &mut Array1<f64>,
    groups: Option<&[Vec<usize>]>,
    min_sep: f64,
    frozen: Option<&[bool]>,
) -> bool {
    separate_contacts(x, groups, min_sep, 1.0e-8, frozen, None, 1.25)
}

/// Push clashing pairs apart.
///
/// A pair inside one declared group is a bond and is opened only to
/// `min_sep`. Every other pair is opened to `min_sep + clash_clearance`,
/// so a quench is not handed a contact sitting on the call limit. The
/// clearance is `1e-8` for a repair that only has to clear the gate.
pub(crate) fn separate_contacts(
    x: &mut Array1<f64>,
    groups: Option<&[Vec<usize>]>,
    min_sep: f64,
    clash_clearance: f64,
    frozen: Option<&[bool]>,
    species: Option<&[u32]>,
    bond_tolerance: f64,
) -> bool {
    if !(min_sep.is_finite() && min_sep > 0.0) || x.iter().any(|value| !value.is_finite()) {
        return false;
    }
    let n = x.len() / 3;
    if n < 2 {
        return true;
    }
    let owner = groups.map(|groups| {
        let mut owner = vec![usize::MAX; n];
        for (group, atoms) in groups.iter().enumerate() {
            for &atom in atoms {
                if atom < n {
                    owner[atom] = group;
                }
            }
        }
        owner
    });
    let n_groups = groups.map(|groups| groups.len()).unwrap_or(0);
    let held = |atom: usize| frozen.is_some_and(|mask| mask.get(atom).copied().unwrap_or(false));
    // A group that is entirely frozen is the frame. The repair pushes the
    // other side by the whole gap and leaves the frame where it stands.
    let group_held: Vec<bool> = groups
        .map(|groups| {
            groups
                .iter()
                .map(|atoms| !atoms.is_empty() && atoms.iter().copied().all(held))
                .collect()
        })
        .unwrap_or_default();
    let side_held = |atom: usize, group: usize| {
        if group != usize::MAX {
            group_held.get(group).copied().unwrap_or(false)
        } else {
            held(atom)
        }
    };
    // A fraction of an angstrom past the rule, so a later strict comparison
    // does not reject the same pair on a rounding residue. Bonds stay at
    // the call limit. A clash between groups is opened by the clearance,
    // which is the room a unit line-search step needs.
    let bond_target = min_sep + 1.0e-8;
    let clash_target = min_sep + clash_clearance.max(1.0e-8);
    // Bond identity is fixed on the geometry we were handed. Reclassifying
    // after a push turns a stretched O–H into a clash and dissociates it.
    let mut bonded = vec![false; n * n];
    for a in 0..n {
        for b in (a + 1)..n {
            let mut square = 0.0;
            for axis in 0..3 {
                let delta = x[3 * a + axis] - x[3 * b + axis];
                square += delta * delta;
            }
            let left = owner.as_ref().map(|owner| owner[a]).unwrap_or(usize::MAX);
            let right = owner.as_ref().map(|owner| owner[b]).unwrap_or(usize::MAX);
            bonded[a * n + b] =
                pair_is_covalent_bond(a, b, square.sqrt(), left, right, species, bond_tolerance);
        }
    }
    for _ in 0..64 {
        if contacts_are_open(
            x.view(),
            owner.as_deref(),
            species,
            &bonded,
            bond_target,
            clash_target,
        ) {
            return x.iter().all(|value| value.is_finite())
                && min_pair_distance(x.view()) >= min_sep;
        }
        let mut group_shift = vec![[0.0_f64; 3]; n_groups];
        let mut atom_shift = vec![[0.0_f64; 3]; n];
        let mut moved = false;
        for a in 0..n {
            for b in (a + 1)..n {
                let mut delta = [0.0_f64; 3];
                let mut distance_squared = 0.0;
                for axis in 0..3 {
                    delta[axis] = x[3 * a + axis] - x[3 * b + axis];
                    distance_squared += delta[axis] * delta[axis];
                }
                let distance = distance_squared.sqrt();
                let left = owner.as_ref().map(|owner| owner[a]).unwrap_or(usize::MAX);
                let right = owner.as_ref().map(|owner| owner[b]).unwrap_or(usize::MAX);
                let target = open_target(
                    a,
                    b,
                    distance,
                    left,
                    right,
                    bonded[a * n + b],
                    species,
                    bond_target,
                    clash_target,
                );
                if distance >= target {
                    continue;
                }
                let (direction, scale) = if distance < 1.0e-12 {
                    ([1.0, 0.0, 0.0], 0.5 * target)
                } else {
                    let push = 0.5 * (target - distance) / distance;
                    (delta, push)
                };
                let left = owner.as_ref().map(|owner| owner[a]).unwrap_or(usize::MAX);
                let right = owner.as_ref().map(|owner| owner[b]).unwrap_or(usize::MAX);
                let left_held = side_held(a, left);
                let right_held = side_held(b, right);
                if left_held && right_held {
                    continue;
                }
                // `scale` is half the gap. A frozen side stays put, so the
                // free side takes the whole gap.
                let left_weight = if right_held {
                    2.0
                } else if left_held {
                    0.0
                } else {
                    1.0
                };
                let right_weight = if left_held {
                    2.0
                } else if right_held {
                    0.0
                } else {
                    1.0
                };
                if left != usize::MAX && right != usize::MAX && left != right {
                    for axis in 0..3 {
                        group_shift[left][axis] += left_weight * scale * direction[axis];
                        group_shift[right][axis] -= right_weight * scale * direction[axis];
                    }
                } else {
                    for axis in 0..3 {
                        atom_shift[a][axis] += left_weight * scale * direction[axis];
                        atom_shift[b][axis] -= right_weight * scale * direction[axis];
                    }
                }
                moved = true;
            }
        }
        if !moved {
            break;
        }
        if let Some(owner) = owner.as_ref() {
            for atom in 0..n {
                if held(atom) {
                    continue;
                }
                let group = owner[atom];
                if group != usize::MAX {
                    for axis in 0..3 {
                        x[3 * atom + axis] += group_shift[group][axis];
                    }
                }
            }
        }
        for atom in 0..n {
            if held(atom) {
                continue;
            }
            for axis in 0..3 {
                x[3 * atom + axis] += atom_shift[atom][axis];
            }
        }
    }
    x.iter().all(|value| value.is_finite()) && min_pair_distance(x.view()) >= min_sep
}

pub(crate) fn quench_is_sane(cfg: &Config, energy: f64, x: ArrayView1<f64>) -> bool {
    if let Some(elements) = cfg.call_floor_elements.as_deref()
        && (!clears_species_sanity(x, elements, cfg.call_floor.unwrap_or(OVERLAP_CALL_LIMIT))
            || !covalent_cluster_is_connected(cfg, x, elements))
    {
        return false;
    }
    let minimum = if cfg.species.is_some() {
        OVERLAP_SEPARATION
    } else {
        0.0
    };
    energy.is_finite() && structure_is_sane(x, minimum)
}

/// Whether a quenched point cluster has shed an atom past the potential's range.
///
/// The range is the neighbour cutoff. An atom with no neighbour inside it
/// has left that range. It is shed when the potential has stopped acting on
/// it and is still acting on the rest: its force is exactly zero while some
/// other atom still feels one. A stationary point has no force anywhere, and
/// that is not an atom past the range. With no gradient the geometry is the
/// whole test, so a chain that already holds a free atom is not frozen.
/// On Tersoff carbon half the accepted hops of a ten-atom walk held such an
/// atom. A tail that never reaches zero, as in Lennard-Jones and Morse,
/// leaves some force on every atom and never meets the test. Rigid bodies
/// and labeled species keep their own notion of contact and are not judged
/// here.
fn sheds_free_atom(cfg: &Config, x: ArrayView1<f64>, gradient: Option<ArrayView1<f64>>) -> bool {
    let n = cfg.n_points;
    if cfg.move_library.is_rigid_body()
        || cfg.species.is_some()
        || n < 2
        || x.len() != 3 * n
        || cfg.neighbour_cutoff <= 0.0
    {
        return false;
    }
    let force = |g: ArrayView1<f64>, atom: usize| (0..3).any(|axis| g[3 * atom + axis] != 0.0);
    let free = |atom: usize| match gradient {
        None => true,
        Some(g) if g.len() == 3 * n => {
            !force(g, atom) && (0..n).any(|other| other != atom && force(g, other))
        }
        Some(_) => false,
    };
    connectivity_groups(x, n, cfg.neighbour_cutoff)
        .iter()
        .any(|group| group.len() == 1 && free(group[0]))
}

fn gradient_is_converged(gradient: ArrayView1<f64>, dimensions: usize, tolerance: f64) -> bool {
    dimensions > 0
        && gradient.len() == dimensions
        && gradient
            .iter()
            .all(|v| v.is_finite() && v.abs() < tolerance)
}

/// Whether a quenched gradient may be recorded.
///
/// A rigid record accepts the root-mean-square force at the ranked
/// tolerance. The root-mean-square is at most the largest entry, so a
/// quench that met the preset infinity norm is accepted, and so is a
/// spread-out gradient whose largest entry is still above that norm.
fn answer_gradient_ok(cfg: &Config, gradient: ArrayView1<f64>, dimensions: usize) -> bool {
    if cfg.move_library.is_rigid_body() {
        crate::methods::rigid_quench::rms_is_converged(
            gradient,
            dimensions,
            crate::methods::rigid_quench::SLOPPY_RMS,
        )
    } else {
        gradient_is_converged(gradient, dimensions, cfg.record_gradient)
    }
}

/// Whether a quench that returned `energy` ends the run.
///
/// A target reached or a caller stop raised inside a quench cuts it short.
/// The point it returns is the lowest the potential answered, paid for, and
/// the run's answer, whether or not it is a minimum: nothing is left to
/// descend it further or to charge a certifying gradient. The same rule
/// takes the walk's own target hits in [`run_full`].
fn closes_run(ledger: &Ledger, energy: f64) -> bool {
    ledger.below_target(energy) || ledger.stopped()
}

/// Whether a quench may be stored as the run's answer.
///
/// A closed run keeps the point whether or not a certifying gradient was
/// charged, including a partial descent: nothing is left to finish it.
/// An open run keeps a full quench only, and only when no gradient is
/// required or the one that was charged has converged. Auxiliary quenches
/// and the main hop both use this, so a caller stop cannot record in one
/// path and drop the same point in the other.
fn answer_is_recordable(
    cfg: &Config,
    ledger: &Ledger,
    energy: f64,
    state: ArrayView1<f64>,
    unquenched: bool,
    gradient_required: bool,
    gradient_ok: bool,
) -> bool {
    !state.is_empty()
        && quench_is_sane(cfg, energy, state)
        && (closes_run(ledger, energy) || (!unquenched && (!gradient_required || gradient_ok)))
}

/// Records an auxiliary quench without restricting exploratory adoption.
fn record_quenched_answer(
    cfg: &Config,
    ledger: &mut Ledger,
    grad: &mut Option<&mut GradFn<'_>>,
    energy: f64,
    state: ArrayView1<f64>,
    unresolved: &mut usize,
) -> Option<Array1<f64>> {
    let sane = !state.is_empty() && quench_is_sane(cfg, energy, state);
    let required = grad.is_some();
    let gradient = if sane {
        grad.as_deref_mut().and_then(|evaluate| {
            evaluate(ledger, state)
                .filter(|values| answer_gradient_ok(cfg, values.view(), state.len()))
        })
    } else {
        None
    };
    if answer_is_recordable(
        cfg,
        ledger,
        energy,
        state,
        false,
        required,
        gradient.is_some(),
    ) {
        ledger.record(energy, state);
    } else {
        *unresolved += 1;
    }
    gradient
}

fn arm_row<'a>(arms: &'a mut Vec<ArmCount>, name: &str) -> &'a mut ArmCount {
    if let Some(index) = arms.iter().position(|arm| arm.move_type == name) {
        return &mut arms[index];
    }
    let idx = arms.len();
    arms.push(ArmCount {
        move_type: name.to_owned(),
        ..ArmCount::default()
    });
    &mut arms[idx]
}

fn begin_arm(arms: &mut Vec<ArmCount>, name: &str) {
    arm_row(arms, name).proposed += 1;
}

fn finish_arm(arms: &mut Vec<ArmCount>, name: &str, accepted: bool, improved: bool) {
    let row = arm_row(arms, name);
    if accepted {
        row.accepted += 1;
    }
    if improved {
        row.improved += 1;
    }
}

/// The arm a hop plays.
///
/// A contextual decision, when one was built, stays in front of this choice:
/// the paper preset does not build one. [`ArmSelection::Uniform`] replaces
/// the depth posterior and the floored Thompson draw with one uniform index
/// and consumes nothing else from the generator.
fn choose_arm<R, F>(
    cfg: &Config,
    context: Option<ArrayView1<f64>>,
    contextual: &mut ContextualAllocator,
    depth_allocator: &crate::allocate::DepthAllocator,
    allocator: &mut FlooredThompson,
    n_arms: usize,
    rng: &mut R,
    open: F,
) -> usize
where
    R: Rng + ?Sized,
    F: Fn(usize) -> bool,
{
    let unrestricted = (0..n_arms).all(&open);
    if let Some(features) = context {
        return if unrestricted {
            contextual.select(features, rng)
        } else {
            contextual.select_where(features, rng, &open)
        };
    }
    if cfg.arm_selection == ArmSelection::Uniform {
        if unrestricted {
            return rng.random_range(0..n_arms);
        }
        let arms: Vec<_> = (0..n_arms).filter(|&arm| open(arm)).collect();
        assert!(!arms.is_empty(), "at least one move arm must be open");
        return arms[rng.random_range(0..arms.len())];
    }
    if cfg.allocate_moves && cfg.depth_reward {
        return if unrestricted {
            depth_allocator.select(rng)
        } else {
            depth_allocator.select_where(rng, &open)
        };
    }
    if cfg.allocate_moves {
        return if unrestricted {
            allocator.select(rng)
        } else {
            allocator.select_where(rng, &open)
        };
    }
    if unrestricted {
        return rng.random_range(0..n_arms);
    }
    let arms: Vec<_> = (0..n_arms).filter(|&arm| open(arm)).collect();
    assert!(!arms.is_empty(), "at least one move arm must be open");
    arms[rng.random_range(0..arms.len())]
}

/// Kernels the chain actually draws, including the energy-lattice arm.
fn search_kernels(cfg: &Config) -> Vec<ClusterMove> {
    let mut kernels = cfg.move_library.kernels(cfg);
    if cfg.displacement_only {
        kernels = vec![ClusterMove::AllPoints { step: 0.38 }];
    } else if cfg.energy_lattice && cfg.packing_cna_applies() {
        kernels.push(ClusterMove::EnergyLattice);
    }
    if !cfg.prior_soap {
        kernels.retain(|kernel| !matches!(kernel, ClusterMove::Soap { .. }));
    }
    if cfg.general_collective {
        kernels.push(ClusterMove::Plane {
            n_points: cfg.n_points,
        });
    }
    kernels
}

/// Largest multiple of the preset temperature [`Config::plateau_heat`]
/// reaches, after two plateaus without a new lowest minimum.
const PLATEAU_HEAT_CAP: f64 = 4.0;

/// One charged dynamic-lattice exchange, or a single-point step when the
/// lattice has nothing to offer.
fn energy_lattice_proposal<R: Rng + ?Sized>(
    cfg: &Config,
    ledger: &mut Ledger,
    x: ArrayView1<f64>,
    rng: &mut R,
    heat: f64,
) -> Array1<f64> {
    let reduced = heat * cfg.temperature / cfg.energy_scale.max(1e-12);
    let lattice = crate::methods::lattice_search::Lattice::default();
    let coords = x.to_vec();
    if let Some(y) = lattice.propose_energy_exchange(&coords, ledger, reduced, rng) {
        return Array1::from(y);
    }
    ClusterMove::SinglePoint {
        n_points: cfg.n_points.max(1),
        step: preset::LennardJonesPreset::SINGLE_POINT_STEP * cfg.length_scale,
    }
    .propose(x, cfg.temperature, rng)
}

/// A start far from the structures already held, drawn on `rng`.
///
/// The first draw is the ordinary cluster. Later draws are kept only when
/// their descriptor sits further from every anchor than the best so far.
/// An empty anchor list returns the first draw, so a lone chain is unchanged.
fn diverse_cluster_start<R: Rng + ?Sized>(
    cfg: &Config,
    bias: &BasinBias<ClusterFingerprint>,
    anchors: &[Array1<f64>],
    rng: &mut R,
) -> Array1<f64> {
    let n = cfg.n_points;
    let first = random_cluster_in_radius(n, cfg.start_radius(), cfg.min_separation, rng);
    if anchors.is_empty() {
        return first;
    }
    let min_dist = |cv: &Array1<f64>| -> f64 {
        anchors
            .iter()
            .map(|anchor| {
                anchor
                    .iter()
                    .zip(cv.iter())
                    .map(|(p, q)| (p - q) * (p - q))
                    .sum::<f64>()
                    .sqrt()
            })
            .fold(f64::INFINITY, f64::min)
    };
    let mut best = first;
    let mut best_dist = min_dist(&bias.cv(best.view()));
    for _ in 1..8 {
        let cand = random_cluster_in_radius(n, cfg.start_radius(), cfg.min_separation, rng);
        if cand.len() != 3 * n {
            continue;
        }
        let dist = min_dist(&bias.cv(cand.view()));
        if dist > best_dist {
            best = cand;
            best_dist = dist;
        }
    }
    best
}

/// Runs the driver until the ledger is spent.
///
/// `start` is a starting configuration and `relax` performs a relaxation of the
/// requested number of steps, charging the ledger.
pub fn run<R: Rng + Clone>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    rng: &mut R,
) -> Result<Outcome, SearchError> {
    run_with_gradient(cfg, start, ledger, relax, None, rng)
}

/// As [`run`], polishing the incumbent when [`Config::polish_on_improve`] is set.
#[cfg(test)]
pub(crate) fn run_polished<'p, R: Rng + Clone>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    improve: Option<&mut ImprovePolish<'p>>,
    rng: &mut R,
) -> Result<Outcome, SearchError> {
    let mut checkpoint = continue_without_checkpoint;
    run_full(
        cfg,
        start,
        ledger,
        relax,
        None,
        None,
        None,
        None,
        None,
        None,
        &mut checkpoint,
        rng,
        improve,
    )
}

/// As [`run`], with a gradient for the soft-mode escape.
///
/// Without one, [`Config::minima_hopping`] falls back to scaling the ordinary
/// displacement, which carries the same feedback law and is what Goedecker
/// reports as strictly weaker.
pub fn run_with_gradient_settle<'g, R: Rng + Clone>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    grad: Option<&mut GradFn<'g>>,
    settle: Option<Settle<'_>>,
    rng: &mut R,
) -> Result<Outcome, SearchError> {
    let mut checkpoint = continue_without_checkpoint;
    run_full(
        cfg,
        start,
        ledger,
        relax,
        grad,
        None,
        None,
        settle,
        None,
        None,
        &mut checkpoint,
        rng,
        None,
    )
}

/// Runs from `start` with an optional charged gradient.
pub fn run_with_gradient<'g, R: Rng + Clone>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    grad: Option<&mut GradFn<'g>>,
    rng: &mut R,
) -> Result<Outcome, SearchError> {
    let mut checkpoint = continue_without_checkpoint;
    run_full(
        cfg,
        start,
        ledger,
        relax,
        grad,
        None,
        None,
        None,
        None,
        None,
        &mut checkpoint,
        rng,
        None,
    )
}

/// As [`run_with_gradient`], with value and gradient together, which is
/// what [`Config::hmc`] needs: one charge per leapfrog leaf.
pub fn run_with_energy_gradient<'g, R: Rng + Clone>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    grad: Option<&mut GradFn<'g>>,
    energy_grad: Option<&mut EnergyGradFn<'g>>,
    rng: &mut R,
) -> Result<Outcome, SearchError> {
    let mut checkpoint = continue_without_checkpoint;
    run_full(
        cfg,
        start,
        ledger,
        relax,
        grad,
        energy_grad,
        None,
        None,
        None,
        None,
        &mut checkpoint,
        rng,
        None,
    )
}

/// As [`run_with_energy_gradient`], with a polish of each new incumbent.
pub(crate) fn run_with_energy_gradient_polished<'g, 'p, R: Rng + Clone>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    grad: Option<&mut GradFn<'g>>,
    energy_grad: Option<&mut EnergyGradFn<'g>>,
    improve: Option<&mut ImprovePolish<'p>>,
    rng: &mut R,
) -> Result<Outcome, SearchError> {
    let mut checkpoint = continue_without_checkpoint;
    run_full(
        cfg,
        start,
        ledger,
        relax,
        grad,
        energy_grad,
        None,
        None,
        None,
        None,
        &mut checkpoint,
        rng,
        improve,
    )
}

/// As [`run_with_energy_gradient`], with periodic observations.
///
/// [`CheckpointAction::Retire`] ends the run with the best state found.
/// The interval counts charged evaluations. It must be positive.
pub fn run_with_energy_gradient_at_checkpoints<'g, R, H>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    grad: Option<&mut GradFn<'g>>,
    energy_grad: Option<&mut EnergyGradFn<'g>>,
    rng: &mut R,
    checkpoint_interval: usize,
    checkpoint: &mut H,
) -> Result<Outcome, SearchError>
where
    R: Rng + Clone,
    H: for<'a> FnMut(ChainCheckpoint<'a>) -> CheckpointAction,
{
    assert!(
        checkpoint_interval > 0,
        "checkpoint interval must be positive"
    );
    run_full(
        cfg,
        start,
        ledger,
        relax,
        grad,
        energy_grad,
        None,
        None,
        None,
        Some(checkpoint_interval),
        checkpoint,
        rng,
        None,
    )
}

/// As [`run_with_energy_gradient_at_checkpoints`], polishing each new incumbent.
pub(crate) fn run_with_energy_gradient_at_checkpoints_polished<'g, 'p, R, H>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    grad: Option<&mut GradFn<'g>>,
    energy_grad: Option<&mut EnergyGradFn<'g>>,
    improve: Option<&mut ImprovePolish<'p>>,
    rng: &mut R,
    checkpoint_interval: usize,
    checkpoint: &mut H,
) -> Result<Outcome, SearchError>
where
    R: Rng + Clone,
    H: for<'a> FnMut(ChainCheckpoint<'a>) -> CheckpointAction,
{
    assert!(
        checkpoint_interval > 0,
        "checkpoint interval must be positive"
    );
    run_full(
        cfg,
        start,
        ledger,
        relax,
        grad,
        energy_grad,
        None,
        None,
        None,
        Some(checkpoint_interval),
        checkpoint,
        rng,
        improve,
    )
}

/// As [`run_with_gradient`], with a bias supplied by the caller and left
/// behind when the run ends.
///
/// For a caller running several chains under one budget. The well-tempered
/// bias is a memory of the landscape rather than of the chain that walked it,
/// and a funnel one chain has filled is filled for the next one. Rebuilding it
/// per chain throws that away, which is not a small effect: at 75 points the
/// crossing takes on the order of a hundred thousand hops of accumulation, and
/// a bank of sixteen chains each starting from an empty bias solved 2 seeds in
/// 8 where one long chain solved 9 in 16.
///
/// Only for a single-rung run. Replica exchange gives each rung its own bias by
/// construction and there is nothing for one external bias to be.
pub fn run_with_bias<'g, R: Rng + Clone>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    grad: Option<&mut GradFn<'g>>,
    bias: &mut BasinBias<ClusterFingerprint>,
    rng: &mut R,
) -> Result<Outcome, SearchError> {
    assert!(
        cfg.replicas <= 1,
        "a shared bias and a replica ladder are different things: \
         each rung owns its own bias"
    );
    let mut checkpoint = continue_without_checkpoint;
    run_full(
        cfg,
        start,
        ledger,
        relax,
        grad,
        None,
        Some(bias),
        None,
        None,
        None,
        &mut checkpoint,
        rng,
        None,
    )
}

/// As [`run_with_bias`], exposing periodic observations without ending the
/// live chain or rebuilding any adaptive state.
pub fn run_with_bias_at_checkpoints<'g, R, H>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    grad: Option<&mut GradFn<'g>>,
    bias: &mut BasinBias<ClusterFingerprint>,
    rng: &mut R,
    checkpoint_interval: usize,
    checkpoint: &mut H,
) -> Result<Outcome, SearchError>
where
    R: Rng + Clone,
    H: for<'a> FnMut(ChainCheckpoint<'a>) -> CheckpointAction,
{
    assert!(
        checkpoint_interval > 0,
        "checkpoint interval must be positive"
    );
    assert!(
        cfg.replicas <= 1,
        "a shared bias and a replica ladder are different things: \
         each rung owns its own bias"
    );
    run_full(
        cfg,
        start,
        ledger,
        relax,
        grad,
        None,
        Some(bias),
        None,
        None,
        Some(checkpoint_interval),
        checkpoint,
        rng,
        None,
    )
}

/// As [`run_with_gradient`], reporting every certified quench and every
/// adoption to a minimum history.
///
/// [`run_with_history_at_checkpoints`] without the observations, for a
/// chain whose only channel to its peers is the history itself.
pub fn run_with_history<'g, R: Rng + Clone>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    grad: Option<&mut GradFn<'g>>,
    history: Option<&mut dyn HistoryHook>,
    rng: &mut R,
) -> Result<Outcome, SearchError> {
    let mut checkpoint = continue_without_checkpoint;
    run_full(
        cfg,
        start,
        ledger,
        relax,
        grad,
        None,
        None,
        None,
        history,
        None,
        &mut checkpoint,
        rng,
        None,
    )
}

/// As [`run_with_history`], polishing each new incumbent.
pub(crate) fn run_with_history_polished<'g, 'p, R: Rng + Clone>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    grad: Option<&mut GradFn<'g>>,
    history: Option<&mut dyn HistoryHook>,
    improve: Option<&mut ImprovePolish<'p>>,
    rng: &mut R,
) -> Result<Outcome, SearchError> {
    let mut checkpoint = continue_without_checkpoint;
    run_full(
        cfg,
        start,
        ledger,
        relax,
        grad,
        None,
        None,
        None,
        history,
        None,
        &mut checkpoint,
        rng,
        improve,
    )
}

/// As [`run_with_gradient_settle`], reporting every certified quench and
/// every adoption to a minimum history, with periodic observations.
///
/// The history is the communication channel of a cooperating ensemble: a
/// private one is the isolated control, and one shared behind a lock is the
/// communicating arm. The chain keeps its coordinates, random stream,
/// allocator and bias; what it receives is exact identity and visit counts,
/// which feed the escape controller under [`Config::minima_hopping`] and the
/// per-basin deposits otherwise ([`Config::shared_deposits`]).
pub fn run_with_history_at_checkpoints<'g, R, H>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    grad: Option<&mut GradFn<'g>>,
    settle: Option<Settle<'_>>,
    history: Option<&mut dyn HistoryHook>,
    rng: &mut R,
    checkpoint_interval: usize,
    checkpoint: &mut H,
) -> Result<Outcome, SearchError>
where
    R: Rng + Clone,
    H: for<'a> FnMut(ChainCheckpoint<'a>) -> CheckpointAction,
{
    assert!(
        checkpoint_interval > 0,
        "checkpoint interval must be positive"
    );
    run_full(
        cfg,
        start,
        ledger,
        relax,
        grad,
        None,
        None,
        settle,
        history,
        Some(checkpoint_interval),
        checkpoint,
        rng,
        None,
    )
}

/// Learned stall response. Each enabled escape is one arm under the
/// same depth-rewarded Thompson allocation the move set uses: a stall
/// draws one response and the draw is rewarded with the deepening the
/// escape realized, a signed number every stall produces, under a
/// Normal-Gamma posterior whose predictive needs no reward scale. A
/// success bit was the first version and is exactly the sparse reward
/// DepthAllocator documents as failing to switch a wrong arm off.
/// Every arm is domain-free: the trail is the objective's own descent
/// history, the climb needs a gradient alone, the restart draws fresh
/// coordinates. An arm that cannot act is redrawn among the arms not
/// yet tried for that stall, and only the arm that acts is scored, on
/// the energy that action reached. With one arm enabled the allocator
/// is never consulted, so single-flag behaviour is unchanged.
fn stall_arms(cfg: &Config) -> Vec<&'static str> {
    [
        cfg.trail_on_stall.then_some("trail"),
        cfg.escape_on_stall.then_some("climb"),
        // RESTART_STALL_ARM=0 keeps the restart out of the stall allocator,
        // so a restart happens only on the charged-patience rule. Measured:
        // with the stall arm in, a chain restarted 9 to 16 times a run
        // whatever RESTART_PATIENCE said, every 5 to 8k hops, shorter than
        // the descent to the shelf. A rigid chain never takes it: its
        // stall moves within the chain's own archive instead.
        (cfg.restart_on_stall
            && !cfg.move_library.is_rigid_body()
            && !std::env::var("RESTART_STALL_ARM").is_ok_and(|v| v == "0"))
        .then_some("restart"),
        (cfg.cap_twist
            && !cfg.move_library.is_rigid_body()
            && cfg.move_library.declared_groups().is_none()
            && cfg.species.is_none()
            && cfg.active_region.is_none()
            && cfg.frozen.is_none())
        .then_some("cap"),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// Whether `name` can move the chain with what the stall already knows.
///
/// The trail leaves through a recorded entry. With none, the draw cannot
/// act, and scoring it would teach the posterior about a move that did
/// not happen. The climb and the restart are attempted as drawn: a climb
/// may still decline inside its own attempt.
fn stall_arm_ready(name: &str, entry_recorded: bool) -> bool {
    match name {
        "trail" => entry_recorded,
        _ => true,
    }
}

/// The stall arm that may act.
///
/// `drawn` stands when that arm can move the chain. Otherwise the draw is
/// set aside and another arm is taken from those not yet tried for this
/// stall. A directed leave is not a bandit draw, and a single arm has
/// nothing to redraw to, so `bandit == false` returns `drawn` unchanged.
/// Nothing is scored here. The caller scores the arm that acts, on the
/// energy that action reached.
#[cfg(test)]
fn redraw_idle_stall_arm<R: Rng + ?Sized>(
    allocator: &crate::allocate::DepthAllocator,
    arms: &[&str],
    drawn: Option<usize>,
    entry_recorded: bool,
    bandit: bool,
    rng: &mut R,
) -> Option<usize> {
    if !bandit {
        return drawn;
    }
    let n = arms.len();
    if n == 0 {
        return None;
    }
    if n > u64::BITS as usize {
        let mut closed = vec![false; n];
        let mut arm = drawn;
        for _ in 0..n {
            let candidate = arm?;
            let index = if candidate < n && !closed[candidate] {
                candidate
            } else {
                (0..n).find(|&i| !closed[i])?
            };
            if stall_arm_ready(arms[index], entry_recorded) {
                return Some(index);
            }
            closed[index] = true;
            if closed.iter().all(|shut| *shut) {
                return None;
            }
            arm = Some(allocator.select_where(rng, |candidate| !closed[candidate]));
        }
        return None;
    }
    let full_mask = if n == u64::BITS as usize {
        u64::MAX
    } else {
        (1u64 << n) - 1
    };
    let mut closed_mask = 0u64;
    let mut arm = drawn;
    for _ in 0..n {
        let candidate = arm?;
        let index = if candidate < n && (closed_mask & (1u64 << candidate)) == 0 {
            candidate
        } else {
            (0..n).find(|&i| (closed_mask & (1u64 << i)) == 0)?
        };
        if stall_arm_ready(arms[index], entry_recorded) {
            return Some(index);
        }
        closed_mask |= 1u64 << index;
        if closed_mask == full_mask {
            return None;
        }
        arm =
            Some(allocator.select_where(rng, |candidate| (closed_mask & (1u64 << candidate)) == 0));
    }
    None
}

/// Draws the arm that answers a stall, or `None` when every arm is a no-op.
///
/// `acts` proposes for the drawn arm and says whether the proposal moves
/// the state. A no-op is not scored: its zero deepening would outrank the
/// real escapes, which are taken whatever their energy and so mostly land
/// higher, and a no-op the allocator rewarded would keep being bought. As
/// with an identity SOAP kernel, the arm is not an arm for this state, so
/// the draw is repeated over the arms not yet tried.
fn draw_stall_arm<R, F>(
    allocator: &crate::allocate::DepthAllocator,
    rng: &mut R,
    mut acts: F,
) -> Option<usize>
where
    R: Rng + ?Sized,
    F: FnMut(usize, &mut R) -> bool,
{
    let n = allocator.arms();
    if n == 0 {
        return None;
    }
    if n <= u64::BITS as usize {
        let mut tried_mask = 0u64;
        for _ in 0..n {
            let drawn = if tried_mask == 0 {
                allocator.select(rng)
            } else {
                allocator.select_where(rng, |arm| (tried_mask & (1u64 << arm)) == 0)
            };
            let arm = if drawn < n && (tried_mask & (1u64 << drawn)) == 0 {
                drawn
            } else if let Some(fallback) = (0..n).find(|&i| (tried_mask & (1u64 << i)) == 0) {
                fallback
            } else {
                break;
            };
            if acts(arm, rng) {
                return Some(arm);
            }
            tried_mask |= 1u64 << arm;
        }
        return None;
    }
    let mut tried = vec![false; n];
    for step in 0..n {
        let drawn = if step == 0 {
            allocator.select(rng)
        } else {
            allocator.select_where(rng, |arm| !tried[arm])
        };
        let arm = if drawn < n && !tried[drawn] {
            drawn
        } else if let Some(fallback) = (0..n).find(|&i| !tried[i]) {
            fallback
        } else {
            break;
        };
        if acts(arm, rng) {
            return Some(arm);
        }
        tried[arm] = true;
    }
    None
}

fn note_stall_reward(
    allocator: &mut crate::allocate::DepthAllocator,
    arm: usize,
    name: &'static str,
    gain: f64,
) {
    allocator.update(arm, gain);
    #[cfg(test)]
    STALL_SCORES.with(|scores| scores.borrow_mut().push((name, gain)));
    #[cfg(not(test))]
    let _ = name;
}

#[cfg(test)]
thread_local! {
    static STALL_SCORES: std::cell::RefCell<Vec<(&'static str, f64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
fn take_stall_scores() -> Vec<(&'static str, f64)> {
    STALL_SCORES.with(|scores| std::mem::take(&mut *scores.borrow_mut()))
}

/// As [`draw_stall_arm`], drawing through [`crate::allocate::DepthAllocator::select_leaving`]
/// so an arm that keeps returning to a quarantined shelf is bought less often.
fn draw_leaving_stall_arm<R, F>(
    allocator: &crate::allocate::DepthAllocator,
    non_leaves: &[usize],
    rng: &mut R,
    mut acts: F,
) -> Option<usize>
where
    R: Rng + ?Sized,
    F: FnMut(usize, &mut R) -> bool,
{
    let n = allocator.arms();
    if n == 0 {
        return None;
    }
    let mut tried = vec![false; n];
    for _ in 0..n {
        let runnable: Vec<bool> = tried.iter().map(|shut| !*shut).collect();
        if !runnable.iter().any(|open| *open) {
            break;
        }
        let drawn = allocator.select_leaving(non_leaves, &runnable, rng);
        let arm = if drawn < n && !tried[drawn] {
            drawn
        } else if let Some(fallback) = (0..n).find(|&i| !tried[i]) {
            fallback
        } else {
            break;
        };
        if acts(arm, rng) {
            return Some(arm);
        }
        tried[arm] = true;
    }
    None
}

#[cfg(test)]
fn select_stall_arm<R: Rng + ?Sized>(
    arms: &[&str],
    allocator: &crate::allocate::DepthAllocator,
    non_leaves: &[usize],
    trail_ready: bool,
    climb_ready: bool,
    rng: &mut R,
) -> Option<usize> {
    if arms.is_empty() {
        return None;
    }
    if arms.len() == 1 {
        return Some(0);
    }
    let runnable: Vec<bool> = arms
        .iter()
        .map(|&arm| match arm {
            "trail" => trail_ready,
            "climb" => climb_ready,
            _ => true,
        })
        .collect();
    runnable
        .iter()
        .any(|&available| available)
        .then(|| allocator.select_leaving(non_leaves, &runnable, rng))
}

fn directed_stall_source(
    align: bool,
    directed_leave: bool,
    best_state: Option<&Array1<f64>>,
) -> Option<Array1<f64>> {
    (align && directed_leave)
        .then(|| best_state.cloned())
        .flatten()
}

/// A side call may start only while this run is still taking charges.
///
/// The target and the caller stop close the run even when the original
/// allocation has not been spent. [`Ledger::budget`] ignores both, so a
/// side path that consults it keeps evaluating after the walk has stopped.
fn side_call_allowed(ledger: &Ledger) -> bool {
    !ledger.target_reached() && !ledger.stopped() && ledger.remaining() > 0
}

fn claim_observed_basis_probe(
    cfg: &Config,
    ledger: &Ledger,
    evidence: usize,
    basin: impl FnOnce() -> usize,
    seen: &mut std::collections::HashSet<usize>,
) -> bool {
    !cfg.move_library.is_rigid_body()
        && !cfg.move_library.is_molecular()
        && cfg.active_region.is_none()
        && cfg.frozen.is_none()
        && side_call_allowed(ledger)
        && ledger.remaining() >= evidence
        && seen.insert(basin())
}

/// Each rung's temperature as a multiple of the one a single chain would hop
/// at: `ladder_top^(k/(R-1))` for rung `k` of `R`, and exactly one for a
/// single chain.
///
/// Geometric, so swap acceptance is spaced evenly along the ladder rather than
/// bunched at one end.
fn rung_ratios(replicas: usize, ladder_top: f64) -> Vec<f64> {
    let n_rep = replicas.max(1);
    (0..n_rep)
        .map(|k| {
            if n_rep == 1 {
                1.0
            } else {
                ladder_top.powf(k as f64 / (n_rep - 1) as f64)
            }
        })
        .collect()
}

/// The temperature a single chain hops at from a state at energy `e`, given the
/// one the budget-window law or the configuration holds it at.
///
/// Under [`Config::statistical_temperature`] the entropy's slope where the
/// chain stands takes over once the density of states has been refreshed,
/// clamped to a band around the configured value so a slope estimated from few
/// counts cannot freeze the chain or boil it. The band is wide enough that the
/// adaptation has somewhere to go and narrow enough that a bad estimate is
/// survivable.
fn single_chain_temperature(
    cfg: &Config,
    held: f64,
    dos: Option<&crate::dos::DensityOfStates>,
    e: f64,
) -> f64 {
    let mut single = held;
    if cfg.statistical_temperature
        && let Some(d) = dos
        && d.refreshes > 0
    {
        let (t, _) = d.temperature(e);
        if t.is_finite() && t > 0.0 {
            single = t.clamp(0.2 * cfg.temperature, 5.0 * cfg.temperature);
        }
    }
    single
}

/// The temperature a rung at `ratio` hops at from a state at energy `e`, given
/// the one the budget-window law or the configuration holds a single chain at.
///
/// The ratio multiplies what a single chain standing there would hop at, so
/// the coldest rung is that chain whichever temperature rule is in force. The
/// statistical temperature's clamp comes before the ratio, so each rung's band
/// sits around its own ladder temperature.
fn rung_temperature(
    cfg: &Config,
    ratio: f64,
    held: f64,
    dos: Option<&crate::dos::DensityOfStates>,
    e: f64,
) -> f64 {
    single_chain_temperature(cfg, held, dos, e) * ratio
}

/// The temperature a rung at `ratio` would hop at from a state at energy `e`,
/// by the rule a hop uses and without counting a step of the law.
///
/// For a rung that is not hopping: the swap weighs each state at the
/// temperature its rung would hop at, and the energy bias is built and filled
/// at the coldest rung's.
fn standing_temperature(
    cfg: &Config,
    law: &BudgetWindowTemperature,
    ledger: &Ledger,
    ratio: f64,
    dos: Option<&crate::dos::DensityOfStates>,
    e: f64,
) -> f64 {
    let held = if cfg.budget_window {
        law.peek((e - ledger.best).abs().max(1e-12), ledger.remaining())
    } else {
        cfg.temperature
    };
    rung_temperature(cfg, ratio, held, dos, e)
}

/// Deposit height on a rung at `ratio` of a ladder of `n_rep`.
///
/// Under [`Config::bias_by_rung`] it follows the rung's temperature, so a
/// deposit weighs the same against the temperature each rung hops at and the
/// hottest carries the configured height.
fn rung_height(cfg: &Config, n_rep: usize, ratio: f64) -> f64 {
    if cfg.bias_by_rung && n_rep > 1 {
        cfg.bias_height * ratio / cfg.ladder_top
    } else {
        cfg.bias_height
    }
}

/// Log acceptance of rungs `k` and `j` exchanging the states they hold.
///
/// Rung `k` hops on `exp(-(E + V_k + S) / T_k)`, with `V_k` its own bias and
/// `S` the biases every rung shares. `own_k` is `E + V_k` at the state rung
/// `k` holds and at the one rung `j` holds, `own_j` is `E + V_j` at the state
/// rung `j` holds and at rung `k`'s, and `shared` is `S` at rung `k`'s state
/// and at rung `j`'s. `S` is one function on every rung, so it enters only
/// through the difference of the inverse temperatures and drops out of a flat
/// ladder.
#[cfg(test)]
fn swap_log_acceptance(
    own_k: [f64; 2],
    own_j: [f64; 2],
    shared: [f64; 2],
    t_k: f64,
    t_j: f64,
) -> f64 {
    (own_k[0] - own_k[1]) / t_k
        + (own_j[0] - own_j[1]) / t_j
        + (shared[0] - shared[1]) * (1.0 / t_k - 1.0 / t_j)
}

/// What a rung's acceptance can read at one state besides the rung's own bias.
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
struct HopTerms {
    energy: f64,
    funnel: f64,
    pile: f64,
    energy_bias: f64,
}

/// What every rung's acceptance weighs a state by, and so what a swap between
/// two of them has to exchange.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
enum RungWeight {
    /// `exp(-(E + V_k + F + P + B) / T_k)`, with `V_k` the rung's own bias,
    /// `F` the funnel bias, `P` the packing pile and `B` the energy bias: the
    /// Metropolis rule. Minima hopping's threshold has no weight of its own,
    /// and its ladder is swapped by this one.
    Boltzmann,
    /// `exp(-(E + V_k + F + P) / T_k)`: the flat-histogram rule's first sweep,
    /// before its cost exists, which does not read the energy bias.
    FirstSweep,
    /// `exp(-c(E) - (V_k + F) / T_k)`, with `c` the flat-histogram cost, one
    /// function of the energy that every rung reads and none divides by its
    /// temperature.
    Flat,
}

#[cfg(test)]
impl RungWeight {
    /// The weight the acceptance test applies, given whether the
    /// flat-histogram cost exists yet.
    fn of(cfg: &Config, flat_cost: bool) -> Self {
        if !cfg.flat_histogram || cfg.minima_hopping {
            Self::Boltzmann
        } else if flat_cost {
            Self::Flat
        } else {
            Self::FirstSweep
        }
    }
}

/// Log acceptance of rungs `k` and `j` exchanging the states they hold, for
/// rungs that weigh a state by `weight`.
///
/// `at_k` is what the weight can read at the state rung `k` holds and `at_j`
/// at the one rung `j` holds; `own_k` is `V_k` at those two states and `own_j`
/// is `V_j` at rung `j`'s state and at rung `k`'s. The flat cost is the same
/// on both rungs at either state, so it cancels from the factor and takes the
/// energy with it: under that weight a swap exchanges the biases alone.
#[cfg(test)]
fn exchange_log_acceptance(
    weight: RungWeight,
    at_k: HopTerms,
    at_j: HopTerms,
    own_k: [f64; 2],
    own_j: [f64; 2],
    t_k: f64,
    t_j: f64,
) -> f64 {
    let energy = |at: HopTerms| match weight {
        RungWeight::Flat => 0.0,
        RungWeight::Boltzmann | RungWeight::FirstSweep => at.energy,
    };
    let shared = |at: HopTerms| match weight {
        RungWeight::Boltzmann => at.funnel + at.pile + at.energy_bias,
        RungWeight::FirstSweep => at.funnel + at.pile,
        RungWeight::Flat => at.funnel,
    };
    swap_log_acceptance(
        [energy(at_k) + own_k[0], energy(at_j) + own_k[1]],
        [energy(at_j) + own_j[0], energy(at_k) + own_j[1]],
        [shared(at_k), shared(at_j)],
        t_k,
        t_j,
    )
}

/// Lowest unrelaxed exchange of an inner large atom with an outer small one.
///
/// Sixteen pair trials, each one evaluation. The geometry is the incumbent
/// minimum with those two coordinates exchanged. A trial whose unrelaxed
/// energy sits above `ceiling` is discarded. `None` when every trial does,
/// or the budget runs out before a keeper.
fn best_wide_exchange<F>(
    x: ArrayView1<f64>,
    sigma: &[f64],
    ceiling: f64,
    mut evaluate: F,
) -> Option<Array1<f64>>
where
    F: FnMut(ArrayView1<f64>) -> Option<f64>,
{
    let n = sigma.len();
    if x.len() != 3 * n || n < 4 {
        return None;
    }
    let mean = sigma.iter().copied().sum::<f64>() / n as f64;
    let mut centre = [0.0; 3];
    for i in 0..n {
        for k in 0..3 {
            centre[k] += x[3 * i + k];
        }
    }
    for value in &mut centre {
        *value /= n as f64;
    }
    let radii: Vec<f64> = (0..n)
        .map(|i| {
            let mut radius = 0.0;
            for k in 0..3 {
                let delta = x[3 * i + k] - centre[k];
                radius += delta * delta;
            }
            radius
        })
        .collect();
    let mut large: Vec<usize> = (0..n).filter(|&i| sigma[i] > mean + 1e-12).collect();
    let mut small: Vec<usize> = (0..n).filter(|&i| sigma[i] <= mean + 1e-12).collect();
    if large.is_empty() || small.is_empty() {
        return None;
    }
    large.sort_by(|&left, &right| radii[left].total_cmp(&radii[right]));
    small.sort_by(|&left, &right| radii[right].total_cmp(&radii[left]));
    large.truncate(4);
    small.truncate(4);
    let mut best_energy = f64::INFINITY;
    let mut best: Option<Array1<f64>> = None;
    for &large_i in &large {
        for &small_i in &small {
            if large_i == small_i {
                continue;
            }
            let mut y = x.to_owned();
            for k in 0..3 {
                y.swap(3 * large_i + k, 3 * small_i + k);
            }
            let Some(energy) = evaluate(y.view()) else {
                break;
            };
            if energy < best_energy {
                best_energy = energy;
                best = Some(y);
            }
        }
    }
    best.filter(|_| best_energy <= ceiling)
}

/// Drop below another energy that counts as strictly lower, so rounding noise is no improvement.
const STRICT_IMPROVEMENT: f64 = 1e-10;

/// Body count at and below which the rigid factor may climb to 24.
///
/// An all-body kick on a ten-water chart still falls into the target
/// basin at that factor. A larger chart caps the factor at
/// [`RIGID_FACTOR_CAP_LARGE`] and can still cool when the acceptance
/// rate is high.
const RIGID_HOT_BODIES: usize = 10;
/// Highest rigid factor on a chart with more than [`RIGID_HOT_BODIES`] bodies.
const RIGID_FACTOR_CAP_LARGE: f64 = 4.0;
/// Metropolis acceptance the orientation amplitude aims at.
///
/// The ratio a Cartesian basin-hopping step is adjusted toward, and the
/// default of GMIN's acceptance-ratio update. A chart with more than ten
/// bodies keeps its acceptance temperature at the factor cap and moves this
/// amplitude instead, so the two controls do not chase the same ratio.
const RIGID_ACCEPT_TARGET: f64 = 0.5;
/// Quenched trials between orientation-amplitude updates.
const RIGID_ACCEPT_BLOCK: usize = 50;
/// Patience windows with no new lowest minimum before a second rigid chain
/// walks another oxygen cage.
///
/// The main walker is not moved and its generator is not advanced. Forty
/// windows is a quiet stretch long enough to be a stalled cage, and the
/// walk itself is capped at the same length so the main chain resumes.
const RIGID_CAGE_WINDOWS: usize = 40;

/// Seats retained by each rigid-body basin index.
///
/// The lookup walks every seat the triangle test cannot skip, so an open
/// list makes every later hop slower. Atomic indexes remain uncapped because
/// basin identities participate in their search trajectory.
const RIGID_BASIN_CAP: usize = 2_048;
/// Orientation steps in the shell turn that opens the second walk.
///
/// Two steps still quench back into the cage. Three steps, the preset
/// orientation amplitude taken three times, land in a different basin.
const RIGID_SHELL_STEPS: f64 = 3.0;
/// Multiplier applied when a block misses [`RIGID_ACCEPT_TARGET`].
const RIGID_STEP_FACTOR: f64 = 1.05;

/// Next orientation amplitude after one acceptance block.
///
/// Above the target the step grows, below it the step shrinks, and the
/// result stays inside `(1e-3, 1]`. One is the orientation cap already
/// stored on the move: a larger kick is the regime the factor cap exists
/// to keep a large water chart out of.
/// True when some rigid centre has moved by more than `tol`.
///
/// A cycle reversal turns bodies about their own centres. That is a new
/// proton arrangement of the same cage, not a new oxygen framework.
fn rigid_centres_parted(
    before: ArrayView1<f64>,
    after: ArrayView1<f64>,
    n: usize,
    tol: f64,
) -> bool {
    if n == 0 || before.len() < 3 * n || after.len() < 3 * n {
        return false;
    }
    let tol2 = tol * tol;
    (0..n).any(|i| {
        let mut d2 = 0.0;
        for k in 0..3 {
            let d = before[3 * i + k] - after[3 * i + k];
            d2 += d * d;
        }
        d2 > tol2
    })
}

fn rigid_cage_kernel(mv: &ClusterMove) -> bool {
    matches!(
        mv,
        ClusterMove::RigidRelocate { .. }
            | ClusterMove::RigidReorient { .. }
            | ClusterMove::RigidTranslateOne { .. }
            | ClusterMove::RigidKick { .. }
    )
}

/// Quantised oxygen-oxygen distances, so proton isomers of one cage share a key.
///
/// The bin width is a fraction of the preset contact length. A rearrangement
/// that changes a contact moves at least one distance by more than that bin.
fn rigid_cage_key(state: ArrayView1<f64>, n: usize, quantum: f64) -> u64 {
    let quantum = if quantum > 0.0 { quantum } else { 1.0 };
    if n < 2 || state.len() < 3 * n {
        return 0;
    }
    let mut bins = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            let mut distance = 0.0;
            for k in 0..3 {
                let delta = state[3 * i + k] - state[3 * j + k];
                distance += delta * delta;
            }
            bins.push((distance.sqrt() / quantum).round() as i64);
        }
    }
    bins.sort_unstable();
    let mut hash = 0xcbf29ce484222325u64;
    hash ^= n as u64;
    hash = hash.wrapping_mul(0x100000001b3);
    for bin in bins {
        hash ^= bin as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Turn the outer half of a rigid cage about its core.
///
/// The angle is a multiple of the preset orientation step. The inner half
/// stays, so the turn is a rearrangement of the surface about the hollow
/// rather than a rigid rotation of the whole cluster.
fn rigid_shell_turn(state: ArrayView1<f64>, n: usize, axis: usize, angle: f64) -> Array1<f64> {
    let mut y = state.to_owned();
    if n < 4 || y.len() < 6 * n || !angle.is_finite() {
        return y;
    }
    let mut com = [0.0; 3];
    for i in 0..n {
        for k in 0..3 {
            com[k] += y[3 * i + k];
        }
    }
    for value in &mut com {
        *value /= n as f64;
    }
    let mut radial = vec![0.0; n];
    for i in 0..n {
        let mut r = 0.0;
        for k in 0..3 {
            let d = y[3 * i + k] - com[k];
            r += d * d;
        }
        radial[i] = r;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| radial[a].total_cmp(&radial[b]));
    let (sin, cos) = angle.sin_cos();
    let a = (axis + 1) % 3;
    let b = (axis + 2) % 3;
    for &i in &order[n / 2..] {
        let mut p = [0.0; 3];
        for k in 0..3 {
            p[k] = y[3 * i + k] - com[k];
        }
        let pa = cos * p[a] - sin * p[b];
        let pb = sin * p[a] + cos * p[b];
        p[a] = pa;
        p[b] = pb;
        for k in 0..3 {
            y[3 * i + k] = com[k] + p[k];
        }
    }
    y
}

/// True when every pair of rigid centres is at least `min_d` apart.
fn rigid_centres_clear(state: ArrayView1<f64>, n: usize, min_d: f64) -> bool {
    if n < 2 || state.len() < 3 * n || !(min_d > 0.0) {
        return false;
    }
    let min2 = min_d * min_d;
    for i in 0..n {
        for j in (i + 1)..n {
            let mut d2 = 0.0;
            for k in 0..3 {
                let d = state[3 * i + k] - state[3 * j + k];
                d2 += d * d;
            }
            if d2 < min2 {
                return false;
            }
        }
    }
    true
}

/// Counts of the rigid side walks, one search at a time.
///
/// The archive-entry breakpoint sees only the later walk. These counts
/// also cover the shell walk and every auxiliary record decision. A rigid
/// search returns them in [`Outcome::rigid_path`] and prints nothing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RigidPathDiag {
    /// Shell walks entered.
    pub shell: u64,
    /// Archive walks entered.
    pub archive: u64,
    /// Auxiliary quenches kept as incumbent candidates.
    pub recorded: u64,
    /// Auxiliary quenches withheld for a non-finite energy.
    pub withhold_nonfinite: u64,
    /// Auxiliary quenches withheld for an insane energy or geometry.
    pub withhold_insane: u64,
    /// Auxiliary quenches withheld for two centres closer than half a contact.
    pub withhold_overlap: u64,
    /// Auxiliary quenches withheld for a gradient above the record tolerance.
    pub withhold_gradient: u64,
}

thread_local! {
    static RIGID_PATH_DIAG: std::cell::Cell<RigidPathDiag> =
        const { std::cell::Cell::new(RigidPathDiag {
            shell: 0,
            archive: 0,
            recorded: 0,
            withhold_nonfinite: 0,
            withhold_insane: 0,
            withhold_overlap: 0,
            withhold_gradient: 0,
        }) };
}

fn rigid_diag_reset() {
    RIGID_PATH_DIAG.with(|cell| cell.set(RigidPathDiag::default()));
}

fn rigid_diag_update(update: impl FnOnce(&mut RigidPathDiag)) {
    RIGID_PATH_DIAG.with(|cell| {
        let mut diag = cell.get();
        update(&mut diag);
        cell.set(diag);
    });
}

fn rigid_diag_note_shell() {
    rigid_diag_update(|diag| diag.shell += 1);
}

fn rigid_diag_note_archive() {
    rigid_diag_update(|diag| diag.archive += 1);
}

fn rigid_diag_take() -> RigidPathDiag {
    RIGID_PATH_DIAG.with(|cell| cell.replace(RigidPathDiag::default()))
}

/// Records an auxiliary rigid quench when it can be the incumbent.
///
/// The energy and the coordinates have to be finite and sane, the centres
/// have to clear half a contact, and a supplied gradient has to meet the
/// rigid record tolerance. A caller that did not pass a gradient is not
/// given a stationarity test. A gradient the relaxation already paid for
/// is reused; a missing one is not a new evaluation. The record updates
/// the published incumbent and not the main chain's escape target.
/// Returns whether the ledger's target is now reached, so the walk can
/// stop before another evaluation.
fn record_auxiliary_rigid(
    cfg: &Config,
    ledger: &mut Ledger,
    grad: &mut Option<&mut GradFn<'_>>,
    energy: f64,
    state: ArrayView1<f64>,
) -> bool {
    if !energy.is_finite() {
        rigid_diag_update(|diag| diag.withhold_nonfinite += 1);
        return ledger.target_reached();
    }
    if !quench_is_sane(cfg, energy, state) {
        rigid_diag_update(|diag| diag.withhold_insane += 1);
        return ledger.target_reached();
    }
    if !rigid_centres_clear(state, cfg.n_points, 0.5 * cfg.min_separation) {
        rigid_diag_update(|diag| diag.withhold_overlap += 1);
        return ledger.target_reached();
    }
    ledger.set_gradient_reuse_only(true);
    let stationary = match grad.as_deref_mut() {
        None => true,
        Some(evaluate) => evaluate(ledger, state)
            .is_some_and(|values| answer_gradient_ok(cfg, values.view(), state.len())),
    };
    ledger.set_gradient_reuse_only(false);
    if !stationary {
        rigid_diag_update(|diag| diag.withhold_gradient += 1);
        return ledger.target_reached();
    }
    ledger.record_auxiliary(energy, state);
    rigid_diag_update(|diag| diag.recorded += 1);
    ledger.target_reached()
}

fn rigid_step_scale(scale: f64, accepted: usize, trials: usize) -> f64 {
    if trials == 0 {
        return scale;
    }
    let rate = accepted as f64 / trials as f64;
    let next = if rate > RIGID_ACCEPT_TARGET {
        scale * RIGID_STEP_FACTOR
    } else if rate < RIGID_ACCEPT_TARGET {
        scale / RIGID_STEP_FACTOR
    } else {
        scale
    };
    next.clamp(1.0e-3, 1.0)
}

#[cfg(test)]
mod rigid_step_tests {
    use super::cycles::tests::{bond_sets, tadpole};
    use super::{
        Config, HopStop, Ledger, MoveLibrary, Outcome, RIGID_CAGE_WINDOWS, RigidPathDiag,
        rigid_step_scale, run,
    };
    use ndarray::{Array1, ArrayView1};
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use std::collections::BTreeSet;

    #[test]
    fn a_low_acceptance_shrinks_the_orientation_step_and_a_high_one_grows_it() {
        let shrunk = rigid_step_scale(1.0, 10, 50);
        assert!(
            (shrunk - 1.0 / 1.05).abs() < 1e-12,
            "low acceptance left the step at {shrunk}"
        );
        let grown = rigid_step_scale(0.8, 40, 50);
        assert!(
            (grown - 0.84).abs() < 1e-12,
            "high acceptance left the step at {grown}"
        );
        assert_eq!(
            rigid_step_scale(1.0, 40, 50),
            1.0,
            "the step grew past the orientation cap"
        );
        assert!(
            (rigid_step_scale(0.9, 25, 50) - 0.9).abs() < 1e-12,
            "an acceptance of one half moved the step"
        );
    }

    fn spread(n: usize) -> Array1<f64> {
        Array1::from_iter((0..6 * n).map(|k| if k < 3 * n { 3.0 * (k / 3) as f64 } else { 0.0 }))
    }

    fn drive<F>(cfg: &Config, start: Array1<f64>, budget: usize, energy: F) -> (Outcome, Ledger)
    where
        F: Fn(usize, ArrayView1<f64>) -> f64 + Sync,
    {
        let mut relax = |ledger: &mut Ledger, x: ArrayView1<f64>, _| {
            let _ = ledger.charge();
            (energy(ledger.spent(), x), x.to_owned())
        };
        let mut ledger = Ledger::new(budget);
        let mut rng = StdRng::seed_from_u64(3);
        let outcome = run(cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("valid");
        (outcome, ledger)
    }

    fn quiet_rigid(n: usize) -> Config {
        let mut cfg = Config::recommended_tip4p(n);
        cfg.restart_patience = 1;
        cfg.relax_steps = 1;
        cfg
    }

    #[test]
    fn stalled_rigid_walk_rewires_and_records_the_deeper_cage() {
        let n = 5;
        let start = tadpole();
        let target = BTreeSet::from([(0, 1), (0, 4), (1, 0), (2, 1), (3, 2), (4, 3)]);
        let mut cfg = Config::recommended_tip4p(n);
        cfg.restart_patience = 1;
        cfg.relax_steps = 1;
        cfg.move_library = MoveLibrary::RigidBody {
            n_molecules: n,
            translate_step: 1.0e-4,
            rotate_step: 1.0e-4,
            local: false,
            reverse_cycles: true,
            relocate: false,
        };
        let mut relax = |ledger: &mut Ledger, x: ArrayView1<f64>, _| {
            let _ = ledger.charge();
            let candidate = x.to_owned();
            let (directed, _) = bond_sets(n, &candidate);
            if directed == target {
                (-20.0, candidate)
            } else {
                (-10.0, start.clone())
            }
        };
        let mut ledger = Ledger::new(400);
        let mut rng = StdRng::seed_from_u64(7);
        let outcome = run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("valid");
        assert_eq!(outcome.best, -20.0);
    }

    #[test]
    fn the_stock_rigid_preset_rewires_a_stalled_chain() {
        let n = 5;
        let start = tadpole();
        let target = BTreeSet::from([(0, 1), (0, 4), (1, 0), (2, 1), (3, 2), (4, 3)]);
        let geometry = crate::potentials::Tip4pCluster::new(n).rigid_geometry();
        let mut cfg = Config::recommended(n).with_rigid_bodies(geometry);
        assert!(matches!(
            cfg.move_library,
            MoveLibrary::RigidBody {
                reverse_cycles: false,
                ..
            }
        ));
        cfg.restart_patience = 1;
        cfg.relax_steps = 1;
        let mut relax = |ledger: &mut Ledger, x: ArrayView1<f64>, _| {
            let _ = ledger.charge();
            let candidate = x.to_owned();
            let (directed, _) = bond_sets(n, &candidate);
            if directed == target {
                (-20.0, candidate)
            } else {
                (-10.0, start.clone())
            }
        };
        let mut ledger = Ledger::new(400);
        let mut rng = StdRng::seed_from_u64(7);
        let outcome = run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("valid");
        assert_eq!(outcome.best, -20.0);
    }

    #[test]
    fn a_rigid_chain_leaves_for_a_side_walk_only_after_cage_patience() {
        let rigid = quiet_rigid(3);
        let patience = rigid.restart_patience * RIGID_CAGE_WINDOWS;
        let budget = 2 * patience;
        let (outcome, _) = drive(&rigid, spread(3), budget, |_, _| -1.0);
        assert_eq!(outcome.charged, budget);
        assert_eq!(
            outcome.hops, patience,
            "the rigid chain did not leave after {patience} quiet calls"
        );
        let (outcome, _) = drive(&rigid, spread(3), budget, |call, _| -(call as f64));
        assert_eq!(outcome.charged, budget);
        assert_eq!(
            outcome.hops,
            budget - 1,
            "a chain that keeps descending spent calls off its main walk"
        );
    }

    #[test]
    fn the_side_walk_waits_a_full_patience_after_each_new_lowest() {
        let cfg = quiet_rigid(3);
        let patience = cfg.restart_patience * RIGID_CAGE_WINDOWS;
        for found in [10usize, 30] {
            let budget = found + 2 * patience;
            let (outcome, _) = drive(&cfg, spread(3), budget, |call, _| {
                if call >= found { -5.0 } else { -1.0 }
            });
            assert_eq!(
                outcome.hops,
                found - 1 + patience,
                "a new lowest at call {found} did not restart the quiet clock"
            );
        }
    }

    #[test]
    fn a_side_quench_is_stamped_with_the_count_that_found_it() {
        let cfg = quiet_rigid(4);
        let patience = cfg.restart_patience * RIGID_CAGE_WINDOWS;
        let budget = patience + 1 + 24;
        // Each call creeps lower by far less than a rigid new lowest, so the
        // main chain still stalls. Its own hop has no centre test and still
        // records a clash. The side walk starts on the next call, and a clash
        // there is not an incumbent.
        let energy = |call: usize| -1.0 - 1.0e-6 * call as f64;
        let gap = 0.5 * cfg.min_separation;
        let mut clashes = Vec::new();
        let mut relax = |ledger: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
            let _ = ledger.charge();
            let call = ledger.spent();
            if !super::rigid_centres_clear(x, cfg.n_points, gap) {
                clashes.push(call);
            }
            (energy(call), x.to_owned())
        };
        let mut ledger = Ledger::new(budget);
        let mut rng = StdRng::seed_from_u64(3);
        let outcome =
            run(&cfg, spread(4).view(), &mut ledger, &mut relax, &mut rng).expect("valid");
        assert_eq!(outcome.charged, budget);
        assert!(
            outcome.hops < budget - 1,
            "the run never entered its side walk"
        );
        let side_from = patience + 2;
        assert!(
            clashes.iter().any(|call| *call >= side_from),
            "the side walk never quenched a centre clash"
        );
        let found: Vec<(usize, f64)> = (1..=budget)
            .filter(|call| *call < side_from || !clashes.contains(call))
            .map(|call| (call, energy(call)))
            .collect();
        assert_eq!(
            ledger.encounters(),
            found.as_slice(),
            "a clear quench was not stamped with the call that found it"
        );
    }

    #[test]
    fn the_archive_walk_stops_at_the_run_bound() {
        let cfg = quiet_rigid(3);
        let cage = cfg.restart_patience * RIGID_CAGE_WINDOWS;
        let archive = cage * 4;
        // Constant energy skips both shell-turn twists, so the shell phase
        // spends 3 turns + `cage` stored hops + 3 turns = `cage + 6` calls,
        // and the archive walk spends `archive` calls.
        let shell_calls = cage + 6;
        let end_of_archive = 1 + archive + shell_calls + archive;
        for (budget, expected_hops) in
            [(end_of_archive, archive), (end_of_archive + 1, archive + 1)]
        {
            let (outcome, ledger) = drive(&cfg, spread(3), budget, |_, _| -1.0);
            assert_eq!(ledger.spent(), budget);
            assert_eq!(
                outcome.hops, expected_hops,
                "a {budget}-call run did not return to its main chain after the archive walk"
            );
        }
    }

    #[test]
    fn coincident_bodies_do_not_end_the_archive_walk() {
        let cfg = quiet_rigid(4);
        let cage = cfg.restart_patience * RIGID_CAGE_WINDOWS;
        let archive = cage * 4;
        let shell_calls = cage + 6;
        let budget = 1 + archive + shell_calls + archive;
        let (outcome, ledger) = drive(&cfg, Array1::zeros(24), budget, |_, x| {
            if x.iter().all(|value| value.is_finite()) {
                -1.0
            } else {
                f64::NAN
            }
        });
        assert_eq!(ledger.spent(), budget);
        assert_eq!(
            outcome.hops, archive,
            "the archive walk ended before its bound on coincident bodies"
        );
    }

    /// Four centres of a regular tetrahedron, 2.8 apart, rotations at zero.
    fn tetra_centres() -> Array1<f64> {
        let raw = [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ];
        let mut edge = 0.0_f64;
        for k in 0..3 {
            let delta = raw[0][k] - raw[1][k];
            edge += delta * delta;
        }
        let scale = 2.8 / edge.sqrt();
        let mut state = Array1::zeros(24);
        for (body, point) in raw.iter().enumerate() {
            for k in 0..3 {
                state[3 * body + k] = point[k] * scale;
            }
        }
        state
    }

    fn stalled_rigid_search() -> Outcome {
        let n = 4;
        let mut cfg = Config::recommended_tip4p(n);
        cfg.restart_patience = 1;
        cfg.relax_steps = 1;
        cfg.move_library = MoveLibrary::RigidBody {
            n_molecules: n,
            translate_step: 1.0e-6,
            rotate_step: std::f64::consts::PI / 3.0,
            local: true,
            reverse_cycles: false,
            relocate: false,
        };
        cfg.rigid_body_geometry = None;
        let start = tetra_centres();
        let mut relax = |ledger: &mut Ledger, _x: ArrayView1<f64>, _steps: usize| {
            let _ = ledger.charge();
            (-1.0, start.clone())
        };
        let patience = cfg.restart_patience * RIGID_CAGE_WINDOWS;
        let mut ledger = Ledger::new(patience + 16);
        let mut rng = StdRng::seed_from_u64(11);
        run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("valid")
    }

    #[test]
    fn a_rigid_search_returns_its_side_walk_counts() {
        let diag = stalled_rigid_search()
            .rigid_path
            .expect("a rigid search reports its counts");
        assert!(diag.shell > 0, "the shell walk never ran: {diag:?}");
        assert!(diag.recorded > 0, "no auxiliary quench was kept: {diag:?}");
    }

    #[test]
    fn a_rigid_search_stopped_during_opening_quench_keeps_rigid_path() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let n = 4;
        let mut cfg = Config::recommended_tip4p(n);
        cfg.relax_steps = 1;
        cfg.rigid_body_geometry = None;
        let start = tetra_centres();

        // Stopped before the opening quench begins.
        let mut stopped_before = Ledger::with_stop(16, Arc::new(AtomicBool::new(true)));
        let mut relax = |ledger: &mut Ledger, _x: ArrayView1<f64>, _steps: usize| {
            let _ = ledger.charge();
            (-1.0, start.clone())
        };
        let mut rng = StdRng::seed_from_u64(11);
        let out_before = run(
            &cfg,
            start.view(),
            &mut stopped_before,
            &mut relax,
            &mut rng,
        )
        .expect("caller stop is not a refused start");
        assert_eq!(out_before.stop, Some(HopStop::CallerStop));
        assert_eq!(out_before.rigid_path, Some(RigidPathDiag::default()));

        // Stopped inside a refused opening quench, even with prior thread-local activity.
        assert!(stalled_rigid_search().rigid_path.is_some());
        let flag = Arc::new(AtomicBool::new(false));
        let mut refused_relax = |ledger: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
            assert!(ledger.charge());
            flag.store(true, Ordering::Relaxed);
            (f64::NAN, x.to_owned())
        };
        let mut stopped_inside = Ledger::with_stop(16, Arc::clone(&flag));
        let out_inside = run(
            &cfg,
            start.view(),
            &mut stopped_inside,
            &mut refused_relax,
            &mut rng,
        )
        .expect("caller stop inside refused start returns outcome");
        assert_eq!(out_inside.stop, Some(HopStop::CallerStop));
        assert_eq!(out_inside.rigid_path, Some(RigidPathDiag::default()));

        // Stopped at the opening quench by a 1-call budget or immediate target hit.
        let mut tiny_budget = Ledger::new(1);
        let out_budget =
            run(&cfg, start.view(), &mut tiny_budget, &mut relax, &mut rng).expect("valid start");
        assert_eq!(out_budget.stop, Some(HopStop::Budget));
        assert_eq!(out_budget.hops, 0);
        assert_eq!(out_budget.rigid_path, Some(RigidPathDiag::default()));

        let mut target_ledger = Ledger::new(16);
        target_ledger.stop_below(0.0);
        let out_target =
            run(&cfg, start.view(), &mut target_ledger, &mut relax, &mut rng).expect("valid start");
        assert_eq!(out_target.stop, Some(HopStop::Target));
        assert_eq!(out_target.hops, 0);
        assert_eq!(out_target.rigid_path, Some(RigidPathDiag::default()));

        // Atomic search stopped during the opening quench keeps rigid_path = None.
        let atomic = Config::for_cluster(n);
        let atomic_start = Array1::zeros(3 * n);
        let mut atomic_stop = Ledger::with_stop(16, Arc::new(AtomicBool::new(true)));
        let out_atomic = run(
            &atomic,
            atomic_start.view(),
            &mut atomic_stop,
            &mut relax,
            &mut rng,
        )
        .expect("caller stop is not a refused start");
        assert_eq!(out_atomic.stop, Some(HopStop::CallerStop));
        assert!(out_atomic.rigid_path.is_none());
    }

    #[test]
    fn a_rigid_search_writes_nothing_to_stderr_by_default() {
        const CHILD: &str = "ANNEAL_RIGID_STDERR_CHILD";
        if std::env::var_os(CHILD).is_some() {
            assert!(stalled_rigid_search().rigid_path.is_some());
            return;
        }
        let run = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args([
                "--exact",
                "methods::cluster_hopping::rigid_step_tests::a_rigid_search_writes_nothing_to_stderr_by_default",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env_remove("ANNEAL_HOP_TRACE")
            .output()
            .expect("spawn the test binary");
        let stdout = String::from_utf8_lossy(&run.stdout);
        assert!(run.status.success(), "child failed: {stdout}");
        assert!(stdout.contains("1 passed"), "child ran no test: {stdout}");
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(
            stderr.is_empty(),
            "a rigid search wrote to stderr: {stderr}"
        );
    }

    #[test]
    fn an_overlapping_shell_quench_does_not_become_the_incumbent() {
        let n = 4;
        let mut cfg = Config::recommended_tip4p(n);
        cfg.restart_patience = 1;
        cfg.relax_steps = 1;
        cfg.move_library = MoveLibrary::RigidBody {
            n_molecules: n,
            translate_step: 1.0e-6,
            rotate_step: std::f64::consts::PI / 3.0,
            local: true,
            reverse_cycles: false,
            relocate: false,
        };
        cfg.rigid_body_geometry = None;
        let start = tetra_centres();
        let gap = 0.5 * cfg.min_separation;
        let angle = 3.0 * std::f64::consts::PI / 3.0;
        assert!(
            (0..3).any(|axis| {
                !super::rigid_centres_clear(
                    super::rigid_shell_turn(start.view(), n, axis, angle).view(),
                    n,
                    gap,
                )
            }),
            "the shell turn never built an overlapping candidate"
        );
        let clear_energy = -1.0;
        let overlap_energy = -80.0;
        let mut offered = 0usize;
        let mut relax = |ledger: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
            let _ = ledger.charge();
            if super::rigid_centres_clear(x, n, gap) {
                (clear_energy, start.clone())
            } else {
                offered += 1;
                (overlap_energy, x.to_owned())
            }
        };
        let patience = cfg.restart_patience * RIGID_CAGE_WINDOWS;
        let mut ledger = Ledger::new(patience + 16);
        let mut rng = StdRng::seed_from_u64(11);
        let outcome = run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("valid");
        assert!(offered > 0, "the side walk never quenched an overlap");
        assert_eq!(outcome.best, clear_energy);
        assert_eq!(ledger.best, clear_energy);
        let held = ledger
            .best_state
            .expect("the clear cage stays the incumbent");
        assert!(super::rigid_centres_clear(held.view(), n, gap));
        assert!(
            outcome
                .improvements
                .iter()
                .all(|(_, _, _, energy)| *energy > overlap_energy + 1.0)
        );
    }

    #[test]
    fn an_overlapping_archive_quench_does_not_become_the_incumbent() {
        let n = 4;
        let mut cfg = Config::recommended_tip4p(n);
        cfg.relax_steps = 1;
        cfg.rigid_body_geometry = Some(crate::potentials::Tip4pCluster::new(n).rigid_geometry());
        let clear = spread(n);
        let overlap = Array1::zeros(6 * n);
        let kernels = vec![super::ClusterMove::RigidOrientAll {
            n_molecules: n,
            step: 0.2,
        }];
        let mut ledger = Ledger::new(8);
        ledger.record(-1.0, clear.view());
        let mut relax = |ledger: &mut Ledger, _x: ArrayView1<f64>, _steps: usize| {
            let _ = ledger.charge();
            (-50.0, overlap.clone())
        };
        let mut archive = crate::methods::stall_archive::StallArchive::new(4, 8);
        let mut grad = None;
        super::stall_bridge::walk_armed_rigid_archive(
            &cfg,
            &mut ledger,
            &mut relax,
            &mut grad,
            &mut archive,
            &kernels,
            super::ClusterMove::propose_scaled,
            -1.0,
            clear.view(),
            0,
            cfg.min_separation / 50.0,
            1.0,
            5.0e-2,
            100,
        );
        assert!(ledger.spent() > 0, "the archive walk never quenched");
        assert_eq!(ledger.best, -1.0);
        assert_eq!(ledger.encounters(), &[(0, -1.0)]);
        let held = ledger
            .best_state
            .expect("the clear cage stays the incumbent");
        assert!(super::rigid_centres_clear(
            held.view(),
            n,
            0.5 * cfg.min_separation
        ));
    }

    #[test]
    fn the_archive_walk_survives_an_identity_hop_with_no_kernel() {
        let n = 4;
        let mut cfg = Config::recommended_tip4p(n);
        cfg.relax_steps = 1;
        cfg.rigid_body_geometry = Some(crate::potentials::Tip4pCluster::new(n).rigid_geometry());
        let clear = spread(n);
        let walk = |cfg: &Config| {
            let mut ledger = Ledger::new(8);
            ledger.record(-1.0, clear.view());
            let mut relax = |ledger: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
                let _ = ledger.charge();
                (-1.0, x.to_owned())
            };
            let mut archive = crate::methods::stall_archive::StallArchive::new(4, 8);
            let mut grad = None;
            super::stall_bridge::walk_armed_rigid_archive(
                cfg,
                &mut ledger,
                &mut relax,
                &mut grad,
                &mut archive,
                &[],
                super::ClusterMove::propose_scaled,
                -1.0,
                clear.view(),
                0,
                cfg.min_separation / 50.0,
                1.0,
                5.0e-2,
                100,
            );
            ledger.spent()
        };
        assert_eq!(walk(&cfg), 0, "a walk with no proposer still evaluated");
        cfg.rigid_body_geometry = None;
        assert_eq!(walk(&cfg), 0, "a walk with no arm still evaluated");
    }

    #[test]
    fn an_auxiliary_record_refuses_non_finite_non_stationary_and_overlapping() {
        let n = 4;
        let cfg = Config::recommended_tip4p(n);
        let clear = spread(n);
        let mut ledger = Ledger::new(8);
        ledger.record(-1.0, clear.view());
        let mut grad = None;
        assert!(!super::record_auxiliary_rigid(
            &cfg,
            &mut ledger,
            &mut grad,
            f64::NAN,
            clear.view(),
        ));
        let mut broken = clear.clone();
        broken[0] = f64::NAN;
        assert!(!super::record_auxiliary_rigid(
            &cfg,
            &mut ledger,
            &mut grad,
            -100.0,
            broken.view(),
        ));
        let overlap = Array1::zeros(6 * n);
        assert!(!super::record_auxiliary_rigid(
            &cfg,
            &mut ledger,
            &mut grad,
            -100.0,
            overlap.view(),
        ));
        let mut steep = |_ledger: &mut Ledger, state: ArrayView1<f64>| {
            Some(Array1::from_elem(state.len(), 1.0))
        };
        let mut grad = Some(&mut steep as &mut super::GradFn);
        assert!(!super::record_auxiliary_rigid(
            &cfg,
            &mut ledger,
            &mut grad,
            -100.0,
            clear.view(),
        ));
        assert_eq!(ledger.best, -1.0);
        assert_eq!(ledger.encounters(), &[(0, -1.0)]);
        let mut flat =
            |_ledger: &mut Ledger, state: ArrayView1<f64>| Some(Array1::zeros(state.len()));
        let mut grad = Some(&mut flat as &mut super::GradFn);
        ledger.stop_below(-50.0);
        assert!(super::record_auxiliary_rigid(
            &cfg,
            &mut ledger,
            &mut grad,
            -80.0,
            clear.view(),
        ));
        assert_eq!(ledger.best, -80.0);
        assert_eq!(
            ledger.walker_best(),
            -1.0,
            "an auxiliary record moved the chain's own minimum"
        );
        let held = ledger.walker_state().expect("the chain keeps its geometry");
        assert_eq!(held.as_slice(), clear.as_slice());
    }

    #[test]
    fn an_auxiliary_hit_ends_the_search_before_another_evaluation() {
        let n = 4;
        let mut cfg = Config::recommended_tip4p(n);
        cfg.restart_patience = 1;
        cfg.relax_steps = 1;
        let start = spread(n);
        let patience = cfg.restart_patience * RIGID_CAGE_WINDOWS;
        let side_from = patience + 2;
        let mut calls = 0usize;
        let mut relax = |ledger: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
            let _ = ledger.charge();
            calls += 1;
            let call = ledger.spent();
            if call >= side_from {
                (-30.0, start.clone())
            } else {
                (-1.0, x.to_owned())
            }
        };
        let mut ledger = Ledger::new(patience + 16);
        ledger.stop_below(-10.0);
        let mut rng = StdRng::seed_from_u64(11);
        let outcome = run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("search");
        assert_eq!(calls, side_from);
        assert_eq!(ledger.spent(), side_from);
        assert_eq!(outcome.best, -30.0);
        assert_eq!(outcome.stop, Some(HopStop::Target));
        assert!(ledger.target_reached());
    }

    #[test]
    fn an_archive_hit_does_not_evaluate_again() {
        let n = 4;
        let mut cfg = Config::recommended_tip4p(n);
        cfg.relax_steps = 1;
        cfg.rigid_body_geometry = Some(crate::potentials::Tip4pCluster::new(n).rigid_geometry());
        let clear = spread(n);
        let kernels = vec![super::ClusterMove::RigidOrientAll {
            n_molecules: n,
            step: 0.2,
        }];
        let mut ledger = Ledger::new(8);
        ledger.record(-1.0, clear.view());
        ledger.stop_below(-10.0);
        let mut calls = 0usize;
        let mut relax = |ledger: &mut Ledger, _x: ArrayView1<f64>, _steps: usize| {
            let _ = ledger.charge();
            calls += 1;
            (-40.0, clear.clone())
        };
        let mut archive = crate::methods::stall_archive::StallArchive::new(4, 8);
        let mut grad = None;
        super::stall_bridge::walk_armed_rigid_archive(
            &cfg,
            &mut ledger,
            &mut relax,
            &mut grad,
            &mut archive,
            &kernels,
            super::ClusterMove::propose_scaled,
            -1.0,
            clear.view(),
            0,
            cfg.min_separation / 50.0,
            1.0,
            5.0e-2,
            100,
        );
        assert_eq!(calls, 1);
        assert_eq!(ledger.best, -40.0);
        assert!(ledger.target_reached());
    }
}

/// Lowest temperature [`biased_metropolis`] divides by, so a zero temperature refuses every rise.
const METROPOLIS_TEMPERATURE_FLOOR: f64 = 1e-12;

/// Metropolis on the rise in energy plus deposits from `here` to `offer`,
/// each an energy and a state, the test an ordinary hop faces at
/// `temperature`.
fn biased_metropolis<R: Rng + ?Sized>(
    biases: &[&dyn Bias],
    here: (f64, ArrayView1<f64>),
    offer: (f64, ArrayView1<f64>),
    temperature: f64,
    rng: &mut R,
) -> bool {
    let deposits = |state: ArrayView1<f64>| {
        biases
            .iter()
            .map(|b| b.potential(b.cv(state).view()))
            .sum::<f64>()
    };
    // The energies are differenced before the deposits are added. A deposit
    // added to a Sutton-Chen total near 7e4 first loses its low bits, and an
    // offer at the chain's own energy in its own basin then rounds to either
    // side of zero, which decides whether a random number is drawn.
    let rise = offer.0 - here.0 + deposits(offer.1) - deposits(here.1);
    let d = rise / temperature.max(METROPOLIS_TEMPERATURE_FLOOR);
    d < 0.0 || rng.random::<f64>() < portable_exp(-d)
}

/// Whether `state` lies in a basin the history has deposited on, by the
/// bias's own fingerprint and merge radius.
fn returns_to_deposit<F: Fingerprint>(bias: &BasinBias<F>, state: ArrayView1<f64>) -> bool {
    bias.potential(bias.cv(state).view()) > 0.0
}

/// Whether `state` lies in the same deposited basin as `best`, the lowest
/// structure the run has seen, by the bias's own lookup.
fn returns_to_best<F: Fingerprint>(
    bias: &BasinBias<F>,
    best: Option<&Array1<f64>>,
    state: ArrayView1<f64>,
) -> bool {
    let well = |x: ArrayView1<f64>| bias.index().lookup(bias.cv(x).view());
    match (well(state), best) {
        (Some(here), Some(b)) => well(b.view()) == Some(here),
        _ => false,
    }
}

/// Euclidean length of the difference of two fingerprints.
///
/// An empty descriptor, or two of different length, is not a match.
fn fingerprint_distance(left: ArrayView1<f64>, right: ArrayView1<f64>) -> f64 {
    if left.len() != right.len() || left.is_empty() {
        return f64::INFINITY;
    }
    left.iter()
        .zip(right.iter())
        .map(|(p, q)| (p - q) * (p - q))
        .sum::<f64>()
        .sqrt()
}

/// Whether `landing` lies within `radius` of a quarantined fingerprint.
fn tabu_covers(tabu: &[Array1<f64>], landing: ArrayView1<f64>, radius: f64) -> bool {
    if !(radius.is_finite() && radius >= 0.0) {
        return false;
    }
    tabu.iter()
        .any(|held| fingerprint_distance(held.view(), landing) <= radius)
}

fn valid_shelf_length(length: f64) -> bool {
    length.is_finite() && length > 0.0 && (2.0 * length).is_finite()
}

/// Record `(occupied, energy)` unless that minimum is already quarantined.
///
/// The geometry comparison is the escape step, not the merge radius: the
/// merge ball of a distance fingerprint contains neighbouring minima, and
/// refusing those refuses the walk that leaves a shelf. A neighbour on a
/// denser surface can still sit inside that step, so the quenched energy
/// has to agree as well. `capacity` is how many minima are held at once;
/// zero holds none, and a new lowest minimum drops entries that sit above
/// it ([`decay_shelves_above`]).
fn quarantine_geometry(
    tabu: &mut Vec<(Array1<f64>, f64)>,
    occupied: Array1<f64>,
    energy: f64,
    length: f64,
    capacity: usize,
) {
    if capacity == 0
        || occupied.is_empty()
        || !energy.is_finite()
        || !valid_shelf_length(length)
        || occupied.iter().any(|value| !value.is_finite())
        || tabu
            .iter()
            .any(|(held, stored)| same_shelf(held.view(), *stored, occupied.view(), energy, length))
    {
        return;
    }
    while tabu.len() >= capacity {
        tabu.remove(0);
    }
    tabu.push((occupied, energy));
}

/// Record `occupied` unless a quarantine already covers it.
fn quarantine_fingerprint(
    tabu: &mut Vec<Array1<f64>>,
    occupied: Array1<f64>,
    radius: f64,
    capacity: usize,
) {
    // Zero holds nothing. A positive capacity that is already full drops the
    // oldest, so a long run cannot keep every funnel it has failed to leave.
    if capacity == 0
        || occupied.is_empty()
        || !(radius.is_finite() && radius >= 0.0)
        || occupied.iter().any(|value| !value.is_finite())
        || tabu_covers(tabu, occupied.view(), radius)
    {
        return;
    }
    while tabu.len() >= capacity {
        tabu.remove(0);
    }
    tabu.push(occupied);
}

/// Whether two distance fingerprints are one geometry.
///
/// A point that moves by `length` changes a pair distance by at most twice
/// that. `length` is the escape finite-difference step, so a larger
/// discrepancy is a different structure and a smaller one is the occupied
/// minimum written down again.
fn same_distance_geometry(left: ArrayView1<f64>, right: ArrayView1<f64>, length: f64) -> bool {
    if left.len() != right.len() || left.is_empty() || !valid_shelf_length(length) {
        return false;
    }
    let limit = 2.0 * length;
    left.iter()
        .zip(right.iter())
        .all(|(p, q)| p.is_finite() && q.is_finite() && (p - q).abs() <= limit)
}

/// Whether two quenched energies are one minimum.
///
/// Whether two energies agree within a finite, zero-independent allowance.
fn same_minimum_energy(stored: f64, landing: f64, allowance: f64) -> bool {
    if !(stored.is_finite() && landing.is_finite()) {
        return false;
    }
    (stored - landing).abs() <= allowance
}

/// Roundoff carried by comparing two independently converged energies.
fn converged_energy_roundoff() -> f64 {
    2.0 * f64::EPSILON.sqrt()
}

/// Geometry and energy of one quarantined minimum.
fn same_shelf(
    held: ArrayView1<f64>,
    stored_energy: f64,
    landing: ArrayView1<f64>,
    landing_energy: f64,
    length: f64,
) -> bool {
    // Two independently converged geometries can each carry sqrt(epsilon)
    // numerical error, so their comparison carries the sum. Identical
    // coordinates have no geometric convergence error and admit one rounding
    // step only. Both allowances are fixed under shifts of the energy zero.
    let exact_geometry = held.iter().zip(landing).all(|(left, right)| left == right);
    let allowance = if exact_geometry {
        f64::EPSILON
    } else {
        converged_energy_roundoff()
    };
    same_distance_geometry(held, landing, length)
        && same_minimum_energy(stored_energy, landing_energy, allowance)
}

/// Whether `landing` is a minimum the shelf already holds.
fn shelf_holds(
    shelf: &[(Array1<f64>, f64)],
    landing: ArrayView1<f64>,
    energy: f64,
    length: f64,
) -> bool {
    shelf
        .iter()
        .any(|(held, stored)| same_shelf(held.view(), *stored, landing, energy, length))
}

/// Shared refusal gate for every learned stall-response arm.
fn stall_landing_on_shelf(
    cfg: &Config,
    shelf: &[(Array1<f64>, f64)],
    bias: &BasinBias<ClusterFingerprint>,
    landing: ArrayView1<f64>,
    energy: f64,
) -> bool {
    effective_keying(cfg) == Keying::Distances
        && !shelf.is_empty()
        && shelf_holds(shelf, bias.cv(landing).view(), energy, cfg.escape_epsilon)
}

/// Drop quarantines that sit strictly above a new lowest minimum.
///
/// `standing` is the energy the chain is on now. That shelf stays even when
/// a better minimum was recorded somewhere else, because the chain has not
/// left it. Every other higher plateau is a basin the search has already
/// beaten, and keeping it would push the one still being repeated out of a
/// fixed list.
fn decay_shelves_above(shelf: &mut Vec<(Array1<f64>, f64)>, best: f64, standing: f64) {
    if !best.is_finite() {
        return;
    }
    shelf.retain(|(_, stored)| {
        *stored <= best
            || same_minimum_energy(*stored, best, converged_energy_roundoff())
            || same_minimum_energy(*stored, standing, converged_energy_roundoff())
    });
}

// Energies left on the active shelf and on each parked shelf after the
// run reports. The parked-decay test reads this on the same thread.
#[cfg(test)]
std::thread_local! {
    static LAST_SHELF_ENERGIES: std::cell::RefCell<(Vec<f64>, Vec<Vec<f64>>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

#[cfg(test)]
fn remember_shelf_energies(
    shelf: &[(Array1<f64>, f64)],
    parked_shelves: &[Vec<(Array1<f64>, f64)>],
) {
    LAST_SHELF_ENERGIES.with(|slot| {
        *slot.borrow_mut() = (
            shelf.iter().map(|(_, energy)| *energy).collect(),
            parked_shelves
                .iter()
                .map(|shelf| shelf.iter().map(|(_, energy)| *energy).collect())
                .collect(),
        );
    });
}

#[cfg(test)]
fn last_shelf_energies() -> (Vec<f64>, Vec<Vec<f64>>) {
    LAST_SHELF_ENERGIES.with(|slot| slot.borrow().clone())
}

/// Decay both the active rung's shelf and every parked rung's shelf against
/// `best`, keeping each rung's own standing energy.
fn decay_all_shelves(
    shelf: &mut Vec<(Array1<f64>, f64)>,
    parked_shelves: &mut [Vec<(Array1<f64>, f64)>],
    chains: &[OccupiedMinimum],
    best: f64,
    standing: f64,
) {
    if !shelf.is_empty() {
        decay_shelves_above(shelf, best, standing);
    }
    for (parked_shelf, parked_chain) in parked_shelves.iter_mut().zip(chains.iter()) {
        if !parked_shelf.is_empty() {
            decay_shelves_above(parked_shelf, best, parked_chain.energy);
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ShelfDecaySite {
    LoopHead,
    BeforeProposal,
    BeforeVeto,
    BeforeStall,
}

#[cfg(test)]
std::thread_local! {
    static VISITED_SHELF_DECAY_SITES: std::cell::RefCell<Vec<ShelfDecaySite>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static STUCK_AFTER_JUMP: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static HOME_STALL_CLOCKS: std::cell::RefCell<Vec<(&'static str, bool, usize, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static RUNG_SHELF_HANDOFF: std::cell::RefCell<
        Option<(Vec<(Array1<f64>, f64)>, bool, bool)>,
    > = const { std::cell::RefCell::new(None) };
}

fn decay_shelves_at(
    site: ShelfDecaySite,
    shelf: &mut Vec<(Array1<f64>, f64)>,
    parked_shelves: &mut [Vec<(Array1<f64>, f64)>],
    chains: &[OccupiedMinimum],
    best: f64,
    standing: f64,
) {
    #[cfg(test)]
    VISITED_SHELF_DECAY_SITES.with(|visited| visited.borrow_mut().push(site));
    #[cfg(not(test))]
    let _ = site;
    decay_all_shelves(shelf, parked_shelves, chains, best, standing);
}

#[cfg(test)]
fn reset_visited_shelf_decay_sites() {
    VISITED_SHELF_DECAY_SITES.with(|visited| visited.borrow_mut().clear());
}

#[cfg(test)]
fn visited_shelf_decay_site(site: ShelfDecaySite) -> bool {
    VISITED_SHELF_DECAY_SITES.with(|visited| visited.borrow().contains(&site))
}

fn clear_stuck_after_jump(stuck: &mut bool) {
    *stuck = false;
    #[cfg(test)]
    STUCK_AFTER_JUMP.with(|value| value.set(Some(*stuck)));
}

fn finish_stall_leave(
    _arm: &'static str,
    landed_home: bool,
    quiet: &mut usize,
    longest_quiet: &mut usize,
) -> bool {
    #[cfg(test)]
    let before = *quiet;
    if !landed_home {
        *quiet = 0;
        *longest_quiet = 0;
    }
    #[cfg(test)]
    HOME_STALL_CLOCKS.with(|values| {
        values
            .borrow_mut()
            .push((_arm, landed_home, before, *quiet));
    });
    !landed_home
}

fn park_rung_shelf(
    parked_shelves: &mut Vec<Vec<(Array1<f64>, f64)>>,
    rep: usize,
    shelf: &mut Vec<(Array1<f64>, f64)>,
) {
    #[cfg(test)]
    let held = shelf.clone();
    parked_shelves.insert(rep, std::mem::take(shelf));
    #[cfg(test)]
    RUNG_SHELF_HANDOFF.with(|record| {
        *record.borrow_mut() = Some((held, shelf.is_empty(), false));
    });
}

#[cfg(test)]
fn record_rung_shelf_landing(landing: ArrayView1<f64>, energy: f64, length: f64) {
    RUNG_SHELF_HANDOFF.with(|record| {
        if let Some((held, _, matches)) = record.borrow_mut().as_mut() {
            *matches = shelf_holds(held, landing, energy, length);
        }
    });
}

fn gate_restart_adoption(adopt: bool, exchange_accept: bool, restart_home: bool) -> bool {
    adopt && exchange_accept && !restart_home
}

/// Stuck means stuck for longer than this chain has ever been stuck before,
/// not stuck for some number someone chose. On a 75-point trace, a
/// successful run goes tens of thousands of hops between improvements on its
/// way to the crossing, so a fixed patience of 400 fires about 180 climbs
/// into a healthy search.
fn stalled(cfg: &Config, quiet: usize, longest_quiet: usize) -> bool {
    quiet
        >= cfg
            .escape_stall_patience
            .max((cfg.escape_stall_factor * longest_quiet as f64) as usize)
}

#[cfg(test)]
mod biased_metropolis_tests {
    use super::{Config, biased_metropolis, returns_to_best, returns_to_deposit, stalled};
    use crate::bias::{BasinBias, Bias, SortedPairs};
    use ndarray::Array1;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    /// Flat coordinates of the chain's three-point structure.
    const HERE: [f64; 3 * POINTS] = [0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 1.1, 0.0];
    /// Flat coordinates of the offered three-point structure, a different basin from [`HERE`].
    const OFFER: [f64; 3 * POINTS] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.9, 0.0];
    /// Points in [`HERE`] and [`OFFER`].
    const POINTS: usize = 3;
    /// Bias merge radius, small enough that [`HERE`] and [`OFFER`] are two basins.
    const MERGE_RADIUS: f64 = 0.05;
    /// Fixed deposit height, the 511 of the traced basin's deposits.
    const DEPOSIT: f64 = 511.0;
    /// Well-tempered factor of the bias.
    const GAMMA: f64 = 5.0;
    /// Search temperature of the trace.
    const TEMPERATURE: f64 = 30.0;
    /// Energy of [`OFFER`] below [`HERE`] in the trace.
    const DROP: f64 = 200.0;
    /// Seed of the traced run, reused for the acceptance draws.
    const TRACE_SEED: u64 = 14100;
    /// Acceptance tests drawn per bias, enough that a nonzero rate would show.
    const TRIALS: usize = 1000;
    /// Points of the configuration the stall test reads its patience from.
    const STALL_POINTS: usize = 13;

    fn bias() -> BasinBias<SortedPairs> {
        BasinBias::new(
            SortedPairs { n_points: POINTS },
            MERGE_RADIUS,
            DEPOSIT,
            GAMMA,
        )
    }

    /// The seed 14100 trace on Sutton-Chen 12-6 at 73 points: a completion
    /// 200 below the chain at temperature 30, into a basin 511 deeper in
    /// deposits. On raw energy it is always taken; with the deposits it
    /// is a rise of 311, and refused.
    #[test]
    fn deposits_at_the_offer_refuse_a_drop_in_energy() {
        let here = Array1::from(HERE.to_vec());
        let offer = Array1::from(OFFER.to_vec());
        let empty = bias();
        let mut filled = bias();
        let s = filled.cv(offer.view());
        filled.deposit(s.view(), TEMPERATURE);
        assert_eq!(filled.potential(s.view()), DEPOSIT);
        let mut rng = StdRng::seed_from_u64(TRACE_SEED);
        let mut taken = |bias: &dyn Bias| {
            (0..TRIALS)
                .filter(|_| {
                    biased_metropolis(
                        &[bias],
                        (0.0, here.view()),
                        (-DROP, offer.view()),
                        TEMPERATURE,
                        &mut rng,
                    )
                })
                .count()
        };
        assert_eq!(taken(&empty), TRIALS);
        assert_eq!(taken(&filled), 0);
    }

    #[test]
    fn only_a_deposited_basin_is_a_return() {
        let here = Array1::from(HERE.to_vec());
        let offer = Array1::from(OFFER.to_vec());
        let mut bias = bias();
        assert!(!returns_to_deposit(&bias, offer.view()));
        let s = bias.cv(offer.view());
        bias.deposit(s.view(), TEMPERATURE);
        assert!(returns_to_deposit(&bias, offer.view()));
        assert!(!returns_to_deposit(&bias, here.view()));
    }

    #[test]
    fn only_the_basin_of_the_best_is_a_return_to_it() {
        let here = Array1::from(HERE.to_vec());
        let offer = Array1::from(OFFER.to_vec());
        let mut bias = bias();
        assert!(!returns_to_best(&bias, Some(&offer), offer.view()));
        for x in [&here, &offer] {
            let s = bias.cv(x.view());
            bias.deposit(s.view(), TEMPERATURE);
        }
        assert!(returns_to_best(&bias, Some(&offer), offer.view()));
        assert!(!returns_to_best(&bias, Some(&here), offer.view()));
        assert!(!returns_to_best(&bias, None, offer.view()));
    }

    #[test]
    fn a_chain_is_stalled_past_twice_its_longest_quiet_stretch() {
        let cfg = Config::with_scales(STALL_POINTS, 1.0, 1.0);
        let patience = cfg.escape_stall_patience;
        assert!(!stalled(&cfg, patience - 1, 0));
        assert!(stalled(&cfg, patience, 0));
        assert!(!stalled(&cfg, 2 * patience - 1, patience));
        assert!(stalled(&cfg, 2 * patience, patience));
    }
}

fn rigid_factor_cap(n_bodies: usize) -> f64 {
    if n_bodies > RIGID_HOT_BODIES {
        RIGID_FACTOR_CAP_LARGE
    } else {
        24.0
    }
}

/// True when two species differ in diameter by at least a fifth.
///
/// At that mismatch an exchange of every misplaced label leaves the
/// low-energy funnel. The hop proposes a soft constant-energy (NVE)
/// escape instead. Without the `rgsaddle` feature that escape is not
/// compiled, the run stops, and [`Outcome::nve_unavailable`] is set.
/// The library kick is not substituted.
fn species_count(species: &[u32]) -> usize {
    let mut labels = species.to_vec();
    labels.sort_unstable();
    labels.dedup();
    labels.len()
}

fn has_multiple_species_labels(cfg: &Config) -> bool {
    cfg.species
        .as_deref()
        .is_some_and(|species| species_count(species) >= 2)
}

/// The all-pairs quench is an atomic binary homotop.
///
/// Water carries oxygen and hydrogen labels too, and so does a rigid
/// body. Swapping those atoms breaks the molecule. The polish belongs
/// on an atomic library, where the labels are the sites being ordered.
fn polishes_unlike_pairs(cfg: &Config) -> bool {
    if cfg.move_library.is_molecular() || cfg.move_library.is_rigid_body() {
        return false;
    }
    has_multiple_species_labels(cfg)
}

/// Atoms an exchange must not move: the inactive part of an active region,
/// otherwise the frozen mask.
fn frame_atoms(cfg: &Config, x: ArrayView1<f64>) -> Option<Vec<bool>> {
    match (&cfg.active_region, &cfg.species) {
        (Some((seeds, shells)), Some(z)) => Some(
            active_mask(x, z, seeds, *shells, cfg.bond_tolerance)
                .into_iter()
                .map(|active| !active)
                .collect(),
        ),
        _ => cfg.frozen.clone(),
    }
}

/// Energy reads one exchange descent may spend after a full quench.
const HOMOTOP_READS: usize = 96;

/// Exchanges a ranked polish quenches per round.
const HOMOTOP_RANKED: usize = 48;

fn species_groups(species: &[u32]) -> (Vec<usize>, Vec<usize>) {
    let mut labels = Vec::new();
    for label in species {
        if !labels.contains(label) {
            labels.push(*label);
        }
    }
    let a = labels.first().copied().unwrap_or(0);
    let b = labels.get(1).copied().unwrap_or(a);
    let group_a: Vec<usize> = species
        .iter()
        .enumerate()
        .filter_map(|(index, label)| (*label == a).then_some(index))
        .collect();
    let group_b: Vec<usize> = species
        .iter()
        .enumerate()
        .filter_map(|(index, label)| (*label == b).then_some(index))
        .collect();
    (group_a, group_b)
}

fn large_diameter_ratio(cfg: &Config) -> bool {
    let Some(sigma) = cfg.species_sigma.as_ref() else {
        return false;
    };
    if sigma.len() < 2 {
        return false;
    }
    let mut smallest = f64::INFINITY;
    let mut largest = 0.0_f64;
    for value in sigma {
        if value.is_finite() && *value > 0.0 {
            smallest = smallest.min(*value);
            largest = largest.max(*value);
        }
    }
    smallest.is_finite() && largest / smallest >= 1.2
}
/// How far a partial relaxation still had to descend, over the recent trials
/// that went on to a full relaxation.
///
/// The energy screen compares a partially relaxed trial with the incumbent, so
/// the margin it needs is the descent the screening pass leaves undone, and
/// that is a property of the potential and the screening length rather than a
/// constant. On rigid TIP4P a 15-step screen leaves tens of kJ/mol; on LJ a
/// 25-step screen leaves a few epsilon.
///
/// Trials the screen passes are the ones that had little left to descend, so
/// a window of those alone underestimates the descent of the trials it
/// refuses and the screen tightens on itself: on TIP4P20 it refused 99.7 per
/// cent of hops. Every [`ScreenDescent::AUDIT`]th refusal is relaxed in full
/// instead, so the window also samples the population the screen judges.
#[derive(Debug, Default, Clone)]
struct ScreenDescent {
    drops: std::collections::VecDeque<f64>,
    allowance: f64,
    refusals: usize,
}

impl ScreenDescent {
    const WINDOW: usize = 256;
    const WARMUP: usize = 8;
    const QUANTILE: f64 = 0.9;
    const AUDIT: usize = 8;

    /// Called on a refusal; true when this one is audited instead.
    fn audit(&mut self) -> bool {
        self.refusals += 1;
        self.refusals.is_multiple_of(Self::AUDIT)
    }

    fn observe(&mut self, drop: f64) {
        if !drop.is_finite() {
            return;
        }
        if self.drops.len() == Self::WINDOW {
            self.drops.pop_front();
        }
        self.drops.push_back(drop.max(0.0));
        if self.drops.len() >= Self::WARMUP {
            let mut sorted: Vec<f64> = self.drops.iter().copied().collect();
            let rank = ((sorted.len() - 1) as f64 * Self::QUANTILE).round() as usize;
            let (_, q, _) = sorted.select_nth_unstable_by(rank, f64::total_cmp);
            self.allowance = *q;
        }
    }

    /// The descent a screened trial is credited with: zero until the warmup
    /// has been observed, then the upper decile of the window.
    fn allowance(&self) -> f64 {
        self.allowance
    }
}

/// Continue a full relaxation that ended below the incumbent until it stops
/// descending, `steps` at a time and at most [`FINISH_ROUNDS`] more times.
///
/// Only a converged structure can be recorded, so a relaxation that stopped
/// on its step cap below the incumbent is the one trial whose convergence
/// decides whether the run has found anything. A continuation from a
/// converged point stops at its first gradient.
fn finish_improving(
    ledger: &mut Ledger,
    relax: Relax<'_>,
    mut out: (f64, Array1<f64>),
    steps: usize,
) -> (f64, Array1<f64>) {
    for _ in 0..FINISH_ROUNDS {
        if !(out.0 < ledger.best - STRICT_IMPROVEMENT) || ledger.remaining() == 0 {
            break;
        }
        let more = relax(ledger, out.1.view(), steps);
        let descended = more.0 < out.0 - 1e-10 * (1.0 + out.0.abs());
        if more.0 <= out.0 {
            out = more;
        }
        if !descended {
            break;
        }
    }
    out
}

/// Continuations [`finish_improving`] grants one relaxation.
const FINISH_ROUNDS: usize = 8;

/// Energy per atom, in configured wells, above which that well is not the
/// potential's unit. Lennard-Jones bulk is under ten. Rigid water stays
/// under this. A Sutton-Chen cluster sits far above it.
const STEEP_WELL_PER_ATOM: f64 = 64.0;

/// Contacts inside 1.25 times the median nearest-neighbour distance.
fn contact_count(x: ArrayView1<f64>, n: usize) -> usize {
    if n < 2 || x.len() < 3 * n {
        return 1;
    }
    let mut nearest = vec![f64::MAX; n];
    for i in 0..n {
        for j in (i + 1)..n {
            let mut distance = 0.0;
            for k in 0..3 {
                let delta = x[3 * i + k] - x[3 * j + k];
                distance += delta * delta;
            }
            distance = distance.sqrt();
            nearest[i] = nearest[i].min(distance);
            nearest[j] = nearest[j].min(distance);
        }
    }
    let mut ordered = nearest;
    ordered.sort_by(|left, right| left.total_cmp(right));
    let cutoff = 1.25 * ordered[n / 2];
    if !(cutoff > 0.0) {
        return 1;
    }
    let mut bonds = 0usize;
    for i in 0..n {
        for j in (i + 1)..n {
            let mut distance = 0.0;
            for k in 0..3 {
                let delta = x[3 * i + k] - x[3 * j + k];
                distance += delta * delta;
            }
            if distance.sqrt() < cutoff {
                bonds += 1;
            }
        }
    }
    bonds.max(1)
}

/// Quenched energy per contact, in units of the configured well.
/// One when the quench is already on that scale, or the chart is rigid.
fn contact_factor(cfg: &Config, energy: f64, x: ArrayView1<f64>) -> f64 {
    if cfg.move_library.is_rigid_body() || !energy.is_finite() || cfg.n_points < 2 {
        return 1.0;
    }
    let per_atom = energy.abs() / cfg.n_points as f64;
    if per_atom <= STEEP_WELL_PER_ATOM * cfg.energy_scale.max(1e-12) {
        return 1.0;
    }
    let per_contact = energy.abs() / contact_count(x, cfg.n_points) as f64;
    (per_contact / cfg.energy_scale.max(1e-12)).max(1.0)
}

/// Convergence and the return screen follow the contact energy.
/// Temperature and the bias height do not: a bias as tall as a contact
/// inverts a funnel whose rival sits only a few units higher.
fn apply_contact_convergence(cfg: &mut Config, factor: f64) {
    if !(factor > 1.0) {
        return;
    }
    cfg.screen_margin *= factor;
    cfg.record_gradient *= factor;
    let longer = ((cfg.relax_steps as f64) * factor.sqrt().clamp(1.0, 16.0)).round();
    cfg.relax_steps = longer.max(cfg.relax_steps as f64) as usize;
}

/// Moves the temperature toward one half acceptance.
///
/// A block inside a quarter of one half leaves the temperature bit for
/// bit. The ceiling is the contact energy when the configured well is
/// wrong, and the preset itself when it is not, so a matched unit cannot move.
struct AcceptDial {
    window: usize,
    yes: usize,
    temperature: f64,
    floor: f64,
    cap: f64,
    /// Quenched energy changes of the opening hops while
    /// [`Config::measured_energy_scale`] is still reading them.
    rises: Option<Vec<f64>>,
}

impl AcceptDial {
    const BLOCK: usize = 40;

    fn new(temperature: f64, contact: f64) -> Self {
        let floor = temperature;
        let cap = temperature * contact.max(1.0);
        Self {
            window: 0,
            yes: 0,
            temperature,
            floor,
            cap,
            rises: None,
        }
    }

    /// Reads the energy scale from the opening hops, [`Self::measure`].
    fn measuring(mut self, on: bool) -> Self {
        self.rises = on.then(Vec::new);
        self
    }

    fn temperature(&self) -> f64 {
        self.temperature
    }

    /// Takes one hop's quenched energy change. Once the opening hops are
    /// in, the temperature moves by the ratio of their median size to
    /// `energy_scale`, and that ratio is returned for the bias height.
    /// No hop that changed the energy leaves everything where it was.
    fn measure(&mut self, rise: f64, energy_scale: f64) -> Option<f64> {
        let rises = self.rises.as_mut()?;
        if rise.is_finite() {
            rises.push(rise.abs());
        }
        if rises.len() < config::MEASURED_SCALE_HOPS {
            return None;
        }
        let mut rises = self.rises.take()?;
        rises.sort_by(f64::total_cmp);
        let median = rises[rises.len() / 2];
        if !(median > 0.0) || !(energy_scale > 0.0) {
            return None;
        }
        let factor = median / energy_scale;
        self.temperature *= factor;
        self.floor *= factor;
        self.cap *= factor;
        Some(factor)
    }

    fn observe(&mut self, accepted: bool) {
        if self.cap <= self.floor * (1.0 + 1e-12) {
            return;
        }
        self.window += 1;
        if accepted {
            self.yes += 1;
        }
        if self.window < Self::BLOCK {
            return;
        }
        let rate = self.yes as f64 / self.window as f64;
        self.window = 0;
        self.yes = 0;
        if (rate - 0.5).abs() <= 0.25 {
            return;
        }
        let factor = if rate < 0.5 { 1.25 } else { 0.8 };
        self.temperature = (self.temperature * factor).clamp(self.floor, self.cap);
    }
}

#[cfg(test)]
mod contact_unit_tests {
    use super::*;
    use ndarray::Array1;

    #[test]
    fn a_measuring_dial_takes_the_median_opening_change_once() {
        let mut dial = AcceptDial::new(0.8, 1.0).measuring(true);
        for k in 0..config::MEASURED_SCALE_HOPS - 1 {
            let rise = if k % 2 == 0 { 0.02 } else { -0.06 };
            assert_eq!(dial.measure(rise, 1.0), None);
        }
        let factor = dial.measure(0.04, 1.0).expect("the opening hops are in");
        assert!((factor - 0.04).abs() < 1e-12);
        assert!((dial.temperature() - 0.032).abs() < 1e-12);
        assert_eq!(dial.measure(1.0, 1.0), None, "measured once");
        let mut fixed = AcceptDial::new(0.8, 1.0);
        for _ in 0..2 * config::MEASURED_SCALE_HOPS {
            assert_eq!(fixed.measure(0.5, 1.0), None);
        }
        assert_eq!(fixed.temperature(), 0.8);
    }

    fn tetrahedron() -> Array1<f64> {
        Array1::from_vec(vec![
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.87, 0.0, 0.5, 0.29, 0.82,
        ])
    }

    #[test]
    fn a_lennard_jones_well_does_not_move_temperature_or_bias() {
        let mut cfg = Config::recommended(4);
        let temperature = cfg.temperature;
        let bias = cfg.bias_height;
        let steps = cfg.relax_steps;
        let factor = contact_factor(&cfg, -8.0, tetrahedron().view());
        assert_eq!(factor, 1.0);
        apply_contact_convergence(&mut cfg, factor);
        assert_eq!(cfg.temperature, temperature);
        assert_eq!(cfg.bias_height, bias);
        assert_eq!(cfg.relax_steps, steps);
        let mut dial = AcceptDial::new(cfg.temperature, factor);
        for _ in 0..AcceptDial::BLOCK {
            dial.observe(false);
        }
        assert_eq!(dial.temperature(), temperature);
    }

    #[test]
    fn a_steep_quench_lengthens_the_descent_and_acceptance_sets_the_temperature() {
        let mut cfg = Config::recommended(4);
        let temperature = cfg.temperature;
        let bias = cfg.bias_height;
        let factor = contact_factor(&cfg, -400.0, tetrahedron().view());
        assert!(factor > 10.0, "factor {factor}");
        apply_contact_convergence(&mut cfg, factor);
        assert_eq!(cfg.temperature, temperature);
        assert_eq!(cfg.bias_height, bias);
        assert!(cfg.relax_steps > 200, "steps {}", cfg.relax_steps);
        assert!(cfg.record_gradient > 1e-3);
        assert!(cfg.screen_margin > 2.0);
        let mut dial = AcceptDial::new(temperature, factor);
        for _ in 0..AcceptDial::BLOCK {
            dial.observe(false);
        }
        assert!(dial.temperature() > temperature);
        assert!(dial.temperature() <= temperature * factor + 1e-9);
        let mut even = AcceptDial::new(temperature, factor);
        for i in 0..AcceptDial::BLOCK {
            even.observe(i % 2 == 0);
        }
        assert_eq!(even.temperature(), temperature);
    }
}

/// Keep relaxing a rigid trial until the root-mean-square force is at the
/// record tolerance, or the block stops descending.
///
/// A fixed step cap on a rigid chart converges a small fraction of the
/// quenches. A trial that has reached the global basin is then not a
/// record, and the chain walks on. The continuation is the same block
/// length, up to [`FINISH_ROUNDS`] more times, whether or not the trial
/// is below the incumbent.
fn finish_rigid<'g>(
    cfg: &Config,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    grad: &mut Option<&mut GradFn<'g>>,
    mut out: (f64, Array1<f64>),
) -> (f64, Array1<f64>) {
    if !cfg.move_library.is_rigid_body() {
        return out;
    }
    for _ in 0..FINISH_ROUNDS {
        if ledger.remaining() == 0 {
            break;
        }
        let rms = match grad.as_deref_mut() {
            Some(evaluate) => match evaluate(ledger, out.1.view()) {
                Some(gradient) => crate::methods::rigid_quench::rms_force(gradient.view()),
                None => break,
            },
            None => break,
        };
        if rms <= cfg.record_gradient {
            break;
        }
        let more = relax(ledger, out.1.view(), cfg.relax_steps);
        let descended = more.0 < out.0 - 1e-10 * (1.0 + out.0.abs());
        if more.0 <= out.0 {
            out = more;
        }
        if !descended {
            break;
        }
    }
    out
}

/// Relative energy drop that counts as a lower minimum for
/// [`Config::branch_on_stall`].
const BRANCH_LOWER: f64 = 1e-9;

/// Relative energy gap under which a branch's lowest quench is a minimum
/// the walker holds or an earlier branch stalled in.
const BRANCH_SAME: f64 = 1e-7;

/// Stalled branch minima kept for [`Config::branch_on_stall`].
const BRANCH_ENDS: usize = 256;

/// Encounter list scoring reads, one row per incumbent [`Ledger::record`] stored.
///
/// `pushed` carries the hop and basin count the search loop wrote beside a
/// record it named. The charged count stays the one on the ledger, taken at
/// the record. Orbit completion and the other auxiliary quenches call
/// [`Ledger::record`] and do not push; those incumbents are still rows, or a
/// minimum that exists only on the ledger is scored as a miss.
fn improvements_from_encounters(
    pushed: &[(usize, usize, usize, f64)],
    encounters: &[(usize, f64)],
) -> Vec<(usize, usize, usize, f64)> {
    let mut out = Vec::with_capacity(encounters.len());
    for &(spent, energy) in encounters {
        if out.len() == IMPROVEMENT_CAP {
            break;
        }
        let noted = pushed
            .iter()
            .find(|(_, _, _, noted_energy)| *noted_energy == energy);
        let (hop, basins) = noted
            .map(|(hop, _, basins, _)| (*hop, *basins))
            .unwrap_or((0, 0));
        out.push((hop, spent, basins, energy));
    }
    out
}

/// A ledger that already carries a nested overrun, for the tests of every
/// path that reports a charge. A slice of ten settles ten calls and forty
/// more past its own cap onto a parent of thirty, so the parent holds thirty
/// spent, twenty past the budget and no room left.
#[cfg(test)]
pub(crate) fn ledger_with_nested_overrun() -> Ledger {
    let mut parent = Ledger::new(30);
    let mut child = parent.slice(10);
    assert!(child.charge_many(10));
    assert!(!child.charge_many(40));
    parent.settle_child(&child, 0);
    assert_eq!(parent.spent(), 30);
    assert_eq!(parent.settled_beyond_cap(), 20);
    assert_eq!(parent.remaining(), 0);
    parent
}

impl Outcome {
    /// Sets the reported charge from `ledger`.
    ///
    /// [`Outcome::charged`] is every settled call, [`Ledger::spent`] plus the
    /// part that passed the budget, and [`Outcome::settled_beyond_cap`] is
    /// that part. Every path that reports a ledger's charge goes through here,
    /// so none drops an overrun.
    pub fn carry_charge(&mut self, ledger: &Ledger) {
        self.charged = ledger.charged();
        self.settled_beyond_cap = ledger.settled_beyond_cap();
    }
}

/// A caller stop during the opening quench is not a refused potential.
///
/// The ledger may hold no finite minimum yet. The search still returns
/// that record, and it does not draw another start.
fn outcome_when_start_was_stopped<const RIGID: bool>(
    ledger: &Ledger,
    x: &Array1<f64>,
    energy: f64,
) -> Outcome {
    Outcome {
        best: ledger.best,
        best_state: ledger.best_state.clone(),
        final_state: Some(x.clone()),
        final_energy: energy,
        charged: ledger.charged(),
        settled_beyond_cap: ledger.settled_beyond_cap(),
        stop: Some(HopStop::CallerStop),
        rigid_path: RIGID.then(rigid_diag_take),
        ..Outcome::default()
    }
}

/// The preset sphere and neighbour shell are a reduced unit. After the
/// opening quench, a nearest neighbour outside that unit means the cluster
/// is physical. Containing every proposal in the reduced sphere erases the
/// move, and a shell shorter than a bond counts every atom as isolated.
/// Both grow by that neighbour. Move amplitudes stay on the preset:
/// stretching those spends the budget inside each quench. A reduced-unit
/// quench returns `None`, so its call counts stay put. A rigid body stores
/// centres and rotations in one vector; that length is not a bond.
fn lengths_of_quenched_cluster(cfg: &Config, x: ArrayView1<f64>) -> Option<Config> {
    if cfg.move_library.is_rigid_body() || cfg.move_library.is_molecular() {
        return None;
    }
    let n = x.len() / 3;
    if n < 2 || cfg.length_scale <= 0.0 {
        return None;
    }
    let mut nearest = Vec::with_capacity(n);
    for i in 0..n {
        let mut best = f64::MAX;
        for j in 0..n {
            if i == j {
                continue;
            }
            let mut distance = 0.0;
            for k in 0..3 {
                let delta = x[3 * i + k] - x[3 * j + k];
                distance += delta * delta;
            }
            best = best.min(distance);
        }
        nearest.push(best.sqrt());
    }
    nearest.sort_by(|a, b| a.total_cmp(b));
    let nn = nearest[n / 2];
    if !nn.is_finite() || nn < 2.0 {
        return None;
    }
    let factor = nn / cfg.length_scale;
    if (factor - 1.0).abs() <= 1.0e-8 {
        return None;
    }
    let mut scaled = cfg.clone();
    scaled.container *= factor;
    scaled.neighbour_cutoff *= factor;
    Some(scaled)
}

/// A dimer with every spectator moved to the machine-precision far field.
///
/// The objective keeps its full dimension. Spectators are not interpreted by
/// species; their reciprocal separation is the square root of machine epsilon.
fn isolated_pair(n: usize, distance: f64) -> Array1<f64> {
    let mut point = Array1::zeros(3 * n);
    point[0] = -0.5 * distance;
    point[3] = 0.5 * distance;
    let far = f64::EPSILON.sqrt().recip();
    for atom in 2..n {
        point[3 * atom + 1] = far * (atom - 1) as f64;
    }
    point
}

/// One isolated-pair evaluation.
///
/// The flag reports whether the potential was evaluated, which is when the
/// ledger advanced. A non-finite energy is still an evaluation and still
/// spent budget, so the caller must count it.
fn pair_probe<F>(ledger: &mut Ledger, relax: &mut F, n: usize, distance: f64) -> (bool, Option<f64>)
where
    F: FnMut(&mut Ledger, ArrayView1<f64>, usize) -> (f64, Array1<f64>) + ?Sized,
{
    if !(distance.is_finite() && distance > 0.0) || ledger.remaining() == 0 {
        return (false, None);
    }
    let before = ledger.spent();
    let (energy, _) = relax(ledger, isolated_pair(n, distance).view(), 0);
    let evaluated = ledger.spent() != before;
    (
        evaluated,
        (evaluated && energy.is_finite()).then_some(energy),
    )
}

/// Measure the potential's isolated-pair minimum under the caller's ledger.
///
/// Bracketing expands geometrically from the coordinate unit, then golden
/// section search spends at most one mantissa bit per refinement. These are
/// numerical rules, not potential, species, motif, or atom-count thresholds.
fn measured_pair_minimum<F>(
    ledger: &mut Ledger,
    relax: &mut F,
    n: usize,
    probe_limit: usize,
) -> Option<f64>
where
    F: FnMut(&mut Ledger, ArrayView1<f64>, usize) -> (f64, Array1<f64>) + ?Sized,
{
    if n < 2 || probe_limit < 3 {
        return None;
    }
    let used = std::cell::Cell::new(0usize);
    let mut evaluate = |distance: f64| {
        if used.get() >= probe_limit {
            return None;
        }
        let (evaluated, value) = pair_probe(ledger, relax, n, distance);
        if evaluated {
            used.set(used.get() + 1);
        }
        value
    };
    let mut middle = 1.0;
    let mut middle_energy = evaluate(middle)?;
    let mut low = middle / 2.0;
    let mut high = middle * 2.0;
    let mut low_energy = evaluate(low).unwrap_or(f64::INFINITY);
    let mut high_energy = evaluate(high).unwrap_or(f64::INFINITY);
    while used.get() < probe_limit && (low_energy < middle_energy || high_energy < middle_energy) {
        if low_energy <= high_energy {
            high = middle;
            middle = low;
            middle_energy = low_energy;
            low /= 2.0;
            low_energy = evaluate(low).unwrap_or(f64::INFINITY);
        } else {
            low = middle;
            middle = high;
            middle_energy = high_energy;
            high *= 2.0;
            high_energy = evaluate(high).unwrap_or(f64::INFINITY);
        }
    }
    if !middle_energy.is_finite() {
        return None;
    }

    let ratio = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut left = low;
    let mut right = high;
    let mut c = right - ratio * (right - left);
    let mut d = left + ratio * (right - left);
    let mut fc = evaluate(c).unwrap_or(f64::INFINITY);
    let mut fd = evaluate(d).unwrap_or(f64::INFINITY);
    while used.get() < probe_limit
        && right - left > f64::EPSILON.sqrt() * left.abs().max(right.abs()).max(1.0)
    {
        if fc <= fd {
            right = d;
            d = c;
            fd = fc;
            c = right - ratio * (right - left);
            fc = evaluate(c).unwrap_or(f64::INFINITY);
        } else {
            left = c;
            c = d;
            fc = fd;
            d = left + ratio * (right - left);
            fd = evaluate(d).unwrap_or(f64::INFINITY);
        }
    }
    let (distance, energy) = if fc <= fd { (c, fc) } else { (d, fd) };
    energy.is_finite().then_some(distance)
}

/// The energy screen a packing candidate passes before its full relaxation.
///
/// The test is the walk's own: a relaxation of [`Config::screen_steps`]
/// and the descent the walk measured such a pass to leave undone,
/// `ScreenDescent::allowance`. A candidate whose partial energy less that
/// credit cannot come below the bar is not finished. The bar is the lower
/// of the walk's incumbent and the best candidate already held, since a
/// candidate above either is discarded after its full relaxation anyway.
///
/// The credit is an upper decile, not a bound, so a refusal can be wrong.
/// A refusal defers the candidate rather than dropping it: its placement is
/// kept, once per distinct placement, and [`audit_refused_packings`]
/// relaxes every deferred candidate in full when the walk offers the
/// catalogue again. The screen holds a copy of the walk's descent, and
/// every full relaxation feeds that copy's window without moving the
/// walk's own.
#[derive(Debug, Clone)]
struct PackingScreen {
    steps: usize,
    bar: f64,
    descent: ScreenDescent,
    deferred: Vec<DeferredPacking>,
    audited: usize,
}

/// A refused packing candidate: its placement, the steps its full
/// relaxation was to take, the energy its screening pass reached, how far
/// that energy less the credit came above the bar that refused it, and the
/// calls its last audit paid before the budget or a caller stop cut it,
/// zero if none was cut.
#[derive(Debug, Clone)]
struct DeferredPacking {
    point: Array1<f64>,
    steps: usize,
    partial: f64,
    gap: f64,
    cut_at: usize,
}

impl PackingScreen {
    fn new(steps: usize, bar: f64, descent: ScreenDescent) -> Self {
        Self {
            steps,
            bar,
            descent,
            deferred: Vec::new(),
            audited: 0,
        }
    }

    /// No screen: every candidate is relaxed in full, in one pass.
    #[cfg(test)]
    fn open() -> Self {
        Self::new(0, f64::INFINITY, ScreenDescent::default())
    }

    fn splits(&self, bar: f64, steps: usize) -> bool {
        bar.is_finite() && self.steps > 0 && self.steps < steps
    }

    /// Keeps a refused placement for its audit. An identical placement
    /// already waiting is not kept twice.
    fn defer(&mut self, point: ArrayView1<f64>, steps: usize, partial: f64, gap: f64) {
        let same = |held: &DeferredPacking| {
            held.point.len() == point.len()
                && held
                    .point
                    .iter()
                    .zip(point.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
        };
        if !self.deferred.iter().any(same) {
            self.deferred.push(DeferredPacking {
                point: point.to_owned(),
                steps,
                partial,
                gap,
                cut_at: 0,
            });
        }
    }
}

/// How far below the incumbent an adopted packing must land.
const PACKING_IMPROVEMENT: f64 = 1e-10;

fn beats(energy: f64, bar: f64) -> bool {
    energy < bar - PACKING_IMPROVEMENT
}

/// Relax one packing candidate to `steps`, or stop after the screening pass.
///
/// `None` is a candidate the screen refused and deferred to its audit. Its
/// screening pass is charged like every other call. A pass that ends the
/// budget or meets a caller stop returns its point, as an unscreened
/// relaxation would. A finished candidate is relaxed again from its
/// placement: continuing from the partial point restarts the relaxer's
/// curvature memory, and on LJ75 that ended two of the eight candidates 9
/// and 10 epsilon above their one-pass minima.
fn screened_relax<F>(
    ledger: &mut Ledger,
    relax: &mut F,
    point: ArrayView1<f64>,
    steps: usize,
    screen: &mut PackingScreen,
    held: f64,
) -> Option<(f64, Array1<f64>)>
where
    F: FnMut(&mut Ledger, ArrayView1<f64>, usize) -> (f64, Array1<f64>) + ?Sized,
{
    let bar = screen.bar.min(held);
    if !screen.splits(bar, steps) {
        return Some(relax(ledger, point, steps));
    }
    let (partial, at) = relax(ledger, point, screen.steps);
    if ledger.stopped() || ledger.remaining() == 0 {
        return Some((partial, at));
    }
    let estimate = partial - screen.descent.allowance();
    if !beats(estimate, bar) {
        screen.defer(point, steps, partial, estimate - bar);
        return None;
    }
    let full = relax(ledger, point, steps);
    screen.descent.observe(partial - full.0);
    Some(full)
}

/// Relax every candidate the screen deferred, in full, and keep the lowest
/// that beats the lower of the screen's bar and `held`.
///
/// The candidate whose screening pass came closest to the bar that refused
/// it goes first, the earlier refusal first on a tie, so a budget that ends
/// the audit has spent it on the refusals the screen was least sure of.
///
/// A candidate relaxed to its full step count is audited and leaves the
/// screen. Every call is charged to `ledger`. A relaxation that the budget
/// or a caller stop cut short of its step count ends the audit; that
/// candidate stays deferred with every one after it, in its place, so a
/// later audit relaxes it in full from its placement. Its paid point is
/// still offered like any other. From its placement the relaxation retraces
/// the calls the cut one paid, so a cut candidate is started again only
/// when more calls than that remain; the closest of the others goes first
/// meanwhile. The spend at the find is counted from the ledger's spend on
/// entry.
fn audit_refused_packings<F>(
    cfg: &Config,
    ledger: &mut Ledger,
    relax: &mut F,
    screen: &mut PackingScreen,
    held: f64,
) -> Option<(f64, Array1<f64>, usize)>
where
    F: FnMut(&mut Ledger, ArrayView1<f64>, usize) -> (f64, Array1<f64>) + ?Sized,
{
    let start = ledger.spent();
    let mut best: Option<(f64, Array1<f64>, usize)> = None;
    while !ledger.stopped() && ledger.remaining() > 0 {
        let Some(closest) = (0..screen.deferred.len())
            .filter(|&index| screen.deferred[index].cut_at < ledger.remaining())
            .min_by(|&a, &b| screen.deferred[a].gap.total_cmp(&screen.deferred[b].gap))
        else {
            break;
        };
        let mut candidate = screen.deferred.remove(closest);
        let steps = candidate.steps.min(ledger.remaining());
        let paid_from = ledger.spent();
        let closed_before = ledger.closed_charge_attempts();
        let (energy, relaxed) = relax(ledger, candidate.point.view(), steps);
        let closed = ledger.stopped() || ledger.remaining() == 0;
        let cut =
            closed && (steps < candidate.steps || ledger.closed_charge_attempts() > closed_before);
        if cut {
            candidate.cut_at = ledger.spent().saturating_sub(paid_from);
            screen.deferred.insert(closest, candidate);
        } else {
            screen.audited += 1;
            screen.descent.observe(candidate.partial - energy);
        }
        let bar = screen
            .bar
            .min(held)
            .min(best.as_ref().map_or(f64::INFINITY, |(held, _, _)| *held));
        if energy.is_finite() && quench_is_sane(cfg, energy, relaxed.view()) && beats(energy, bar) {
            best = Some((energy, relaxed, ledger.spent().saturating_sub(start)));
            if ledger
                .target()
                .is_some_and(|target| crate::energy_hits(energy, target, 0.0))
            {
                break;
            }
        }
    }
    best
}

struct GenericPackingProbe<'a, F: ?Sized> {
    ledger: &'a mut Ledger,
    relax: &'a mut F,
    steps: usize,
    screen: &'a mut PackingScreen,
    held: f64,
}

impl<F> binary_geometry::QuenchProbe for GenericPackingProbe<'_, F>
where
    F: FnMut(&mut Ledger, ArrayView1<f64>, usize) -> (f64, Array1<f64>) + ?Sized,
{
    fn energy(&mut self, point: ArrayView1<f64>) -> Option<f64> {
        if self.ledger.remaining() == 0 || self.ledger.stopped() {
            return None;
        }
        let (value, _) = (self.relax)(self.ledger, point, 0);
        value.is_finite().then_some(value)
    }

    fn quench(&mut self, point: ArrayView1<f64>) -> Option<(f64, Array1<f64>)> {
        if self.ledger.remaining() == 0 || self.ledger.stopped() {
            return None;
        }
        let result = screened_relax(
            self.ledger,
            self.relax,
            point,
            self.steps,
            self.screen,
            self.held,
        )?;
        result.0.is_finite().then_some(result)
    }
}

/// Structures the generic packing catalogue quenches: seven in the candidate
/// loop and the axial one after them. `binary_geometry::packing_candidates`
/// returns all eight.
const PACKING_CANDIDATES: usize = 8;

/// Hops the walk makes before the generic packing catalogue is offered.
///
/// The catalogue quenches `PACKING_CANDIDATES` structures, about one hop
/// each, after a pair-minimum search of at most one mantissa's worth of
/// calls. The search is counted as one more hop-sized unit, so the offer
/// comes after [`Config::packing_deferral`] times `PACKING_CANDIDATES + 1`
/// hops. A capped walk offers it at its last hop at the latest.
fn packing_offer_hops(cfg: &Config) -> usize {
    packing_offer_due(cfg, 0)
}

/// The hop of the offer one deferral after `from`, at the last hop of a
/// capped walk at the latest. The audit of the catalogue's refusals comes
/// one deferral after the catalogue.
fn packing_offer_due(cfg: &Config, from: usize) -> usize {
    let wanted = from.saturating_add(cfg.packing_deferral.saturating_mul(PACKING_CANDIDATES + 1));
    cfg.max_hops
        .map_or(wanted, |cap| wanted.min(cap.saturating_sub(1)))
}

fn generic_packings_apply(cfg: &Config, n: usize, dim: usize) -> bool {
    cfg.energy_lattice
        && !cfg.suppress_generic_packings
        && !cfg.move_library.is_molecular()
        && !cfg.move_library.is_rigid_body()
        && cfg.rigid_body_geometry.is_none()
        && cfg.frozen.is_none()
        && cfg.active_region.is_none()
        && n >= 2
        && dim == 3 * n
}

fn generic_packing_candidate_with_encounter<F>(
    cfg: &Config,
    ledger: &mut Ledger,
    relax: &mut F,
    screen: &mut PackingScreen,
) -> Option<(f64, Array1<f64>, usize)>
where
    F: FnMut(&mut Ledger, ArrayView1<f64>, usize) -> (f64, Array1<f64>) + ?Sized,
{
    let n = cfg.n_points;
    if n < 2 || cfg.move_library.is_molecular() || cfg.move_library.is_rigid_body() {
        return None;
    }
    let candidate_count = PACKING_CANDIDATES;
    if ledger.remaining() <= candidate_count || ledger.stopped() {
        return None;
    }
    let probe_start = ledger.spent();
    let probe_limit =
        (ledger.remaining() / (candidate_count + 2)).min(f64::MANTISSA_DIGITS as usize);
    let nearest = measured_pair_minimum(ledger, relax, n, probe_limit)?;
    let mut best: Option<(f64, Array1<f64>, usize)> = None;
    let mut hit_target = false;
    let mut candidates = binary_geometry::packing_candidates(n, nearest);
    let axial = candidates.pop()?;
    for (index, candidate) in candidates.iter().enumerate() {
        if ledger.stopped() || ledger.remaining() == 0 {
            break;
        }
        let candidates_left = candidates.len() - index;
        let steps = cfg
            .relax_steps
            .min(ledger.remaining().saturating_sub(candidates_left));
        let held = best.as_ref().map_or(f64::INFINITY, |(held, _, _)| *held);
        let Some((energy, relaxed)) =
            screened_relax(ledger, relax, candidate.view(), steps, screen, held)
        else {
            continue;
        };
        if energy.is_finite()
            && quench_is_sane(cfg, energy, relaxed.view())
            && best.as_ref().is_none_or(|(held, _, _)| energy < *held)
        {
            let found_at = ledger.spent().saturating_sub(probe_start);
            best = Some((energy, relaxed, found_at));
            if ledger
                .target()
                .is_some_and(|target| crate::energy_hits(energy, target, 0.0))
            {
                hit_target = true;
                break;
            }
        }
    }
    if !hit_target && !ledger.stopped() && ledger.remaining() > 0 {
        let steps = cfg.relax_steps.min(ledger.remaining());
        let held = best.as_ref().map_or(f64::INFINITY, |(held, _, _)| *held);
        let mut probe = GenericPackingProbe {
            ledger,
            relax,
            steps,
            screen,
            held,
        };
        if let Some((energy, relaxed)) = binary_geometry::quench_as_placed(axial, &mut probe)
            && quench_is_sane(cfg, energy, relaxed.view())
            && best.as_ref().is_none_or(|(held, _, _)| energy < *held)
        {
            best = Some((
                energy,
                relaxed,
                probe.ledger.spent().saturating_sub(probe_start),
            ));
        }
    }
    best
}

/// Quench every generic packing and retain the lowest measured energy.
///
/// Candidate generation itself is free. The pair search and every relaxation
/// use the supplied ledger, so all potential evaluations are charged. No
/// second-neighbour or potential-family switch is consulted.
#[cfg(test)]
pub(crate) fn generic_packing_candidate<F>(
    cfg: &Config,
    ledger: &mut Ledger,
    relax: &mut F,
) -> Option<(f64, Array1<f64>)>
where
    F: FnMut(&mut Ledger, ArrayView1<f64>, usize) -> (f64, Array1<f64>) + ?Sized,
{
    generic_packing_candidate_with_encounter(cfg, ledger, relax, &mut PackingScreen::open())
        .map(|(energy, state, _)| (energy, state))
}

/// Bookkeeping for a stalled rigid-body archive walk.
///
/// The fields live in one heap box so an inactive path keeps them out of
/// hot potential calls. Unlike `charged_at_best`, this clock is not reset
/// by unsuccessful `escape_on_stall` leaves on the stock rigid preset.
struct RigidStallBook {
    archive_best_seen: f64,
    charged_at_archive_best: usize,
}

#[inline(never)]
fn note_rigid_stall_best(book: &mut RigidStallBook, best: f64, spent: usize, new_lowest: f64) {
    if best < book.archive_best_seen - new_lowest {
        book.archive_best_seen = best;
        book.charged_at_archive_best = spent;
    }
}

#[inline(never)]
fn rigid_archive_due(book: &RigidStallBook, archive_patience: usize, spent: usize) -> bool {
    spent.saturating_sub(book.charged_at_archive_best) >= archive_patience
}

/// Polishes the ledger's incumbent after it improved.
///
/// An off preset returns before any charge, so its call sequence is the
/// one the hop would have made without this option. The closure's point
/// replaces the incumbent only when it is lower. Recording a point at the
/// stop target makes the caller stop with [`HopStop::Target`].
fn polish_improved_incumbent(
    cfg: &Config,
    ledger: &mut Ledger,
    improve: &mut Option<&mut ImprovePolish<'_>>,
    improvements: &mut Vec<(usize, usize, usize, f64)>,
    hops: usize,
    basins: usize,
) {
    if !cfg.polish_on_improve {
        return;
    }
    let Some(polish) = improve.as_mut() else {
        return;
    };
    if ledger.target_reached() || ledger.stopped() || ledger.remaining() == 0 {
        return;
    }
    let Some(state) = ledger.best_state.clone() else {
        return;
    };
    let Some((energy, point)) = polish(ledger, state.view()) else {
        return;
    };
    if energy < ledger.best && quench_is_sane(cfg, energy, point.view()) {
        ledger.record(energy, point.view());
        if improvements.len() < 512 {
            improvements.push((hops, ledger.spent(), basins, energy));
        }
    }
}

fn run_full<'g, R, H>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    grad: Option<&mut GradFn<'g>>,
    energy_grad: Option<&mut EnergyGradFn<'g>>,
    external_bias: Option<&mut BasinBias<ClusterFingerprint>>,
    settle: Option<Settle<'_>>,
    history: Option<&mut dyn HistoryHook>,
    checkpoint_interval: Option<usize>,
    checkpoint: &mut H,
    rng: &mut R,
    improve: Option<&mut ImprovePolish<'_>>,
) -> Result<Outcome, SearchError>
where
    R: Rng + Clone,
    H: for<'a> FnMut(ChainCheckpoint<'a>) -> CheckpointAction,
{
    // One decision for the whole run. The atomic copy of this search
    // does not contain the rigid chain, and a rigid run keeps it.
    if cfg.move_library.is_rigid_body() {
        run_search::<R, H, true>(
            cfg,
            start,
            ledger,
            relax,
            grad,
            energy_grad,
            external_bias,
            settle,
            history,
            checkpoint_interval,
            checkpoint,
            rng,
            improve,
        )
    } else {
        run_search::<R, H, false>(
            cfg,
            start,
            ledger,
            relax,
            grad,
            energy_grad,
            external_bias,
            settle,
            history,
            checkpoint_interval,
            checkpoint,
            rng,
            improve,
        )
    }
}

fn run_search<'g, R, H, const RIGID: bool>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    mut grad: Option<&mut GradFn<'g>>,
    mut energy_grad: Option<&mut EnergyGradFn<'g>>,
    mut external_bias: Option<&mut BasinBias<ClusterFingerprint>>,
    mut settle: Option<Settle<'_>>,
    mut history: Option<&mut dyn HistoryHook>,
    checkpoint_interval: Option<usize>,
    checkpoint: &mut H,
    rng: &mut R,
    mut improve: Option<&mut ImprovePolish<'_>>,
) -> Result<Outcome, SearchError>
where
    R: Rng + Clone,
    H: for<'a> FnMut(ChainCheckpoint<'a>) -> CheckpointAction,
{
    // Reserve the second stream outside the worker. This gives every worker
    // exit one release point, including an exhausted or non-finite start.
    let mut forked = (cfg.adaptive_search && cfg.stream_hold).then(|| rng.clone());
    let mut escape_hold = if forked.is_some() {
        let room = ledger.remaining();
        let tail = room.saturating_sub((1usize << 19).min(room));
        Some(ledger.hold_tail(tail))
    } else {
        None
    };
    let escape_tail = escape_hold.as_ref().map_or(0, TailHold::calls);
    let held = run_stream::<R, H, RIGID>(
        cfg,
        start,
        ledger,
        &mut *relax,
        grad.as_deref_mut(),
        energy_grad.as_deref_mut(),
        external_bias.as_deref_mut(),
        reborrow_settle(&mut settle),
        reborrow_history(&mut history),
        checkpoint_interval,
        checkpoint,
        rng,
        improve.as_deref_mut(),
    );
    if let Some(hold) = escape_hold.as_mut() {
        ledger.release_tail(hold);
    }
    let mut held = held?;
    if escape_tail == 0 || ledger.target_reached() {
        return Ok(held);
    }

    let Some(forked) = forked.as_mut() else {
        return Ok(held);
    };
    let held_best = ledger.best;
    let held_state = ledger.best_state.clone();
    let held_encounters = std::mem::take(&mut ledger.encounters);
    ledger.best = f64::INFINITY;
    ledger.best_state = None;
    // Fractional debt belongs to the stream that incurred it.
    ledger.fract = 0.0;
    let mut escape_cfg = cfg.clone();
    escape_cfg.stream_hold = false;
    let escaped = run_stream::<R, H, RIGID>(
        &escape_cfg,
        start,
        ledger,
        &mut *relax,
        grad,
        energy_grad,
        external_bias,
        settle,
        history,
        checkpoint_interval,
        checkpoint,
        forked,
        improve,
    );
    match escaped {
        Ok(escaped) if ledger.best.is_finite() && ledger.best < held_best => Ok(escaped),
        _ => {
            ledger.best = held_best;
            ledger.best_state = held_state;
            ledger.encounters = held_encounters;
            held.carry_charge(ledger);
            held.stop = Some(HopStop::of_closed(ledger));
            Ok(held)
        }
    }
}

fn run_stream<'g, R, H, const RIGID: bool>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    mut grad: Option<&mut GradFn<'g>>,
    mut energy_grad: Option<&mut EnergyGradFn<'g>>,
    external_bias: Option<&mut BasinBias<ClusterFingerprint>>,
    mut settle: Option<Settle<'_>>,
    mut history: Option<&mut dyn HistoryHook>,
    checkpoint_interval: Option<usize>,
    checkpoint: &mut H,
    rng: &mut R,
    mut improve: Option<&mut ImprovePolish<'_>>,
) -> Result<Outcome, SearchError>
where
    R: Rng + Clone,
    H: for<'a> FnMut(ChainCheckpoint<'a>) -> CheckpointAction,
{
    // Chosen once, with the copy of this search. An atomic library never
    // evaluates the rigid arms and never keeps a second incumbent.
    ledger.set_chain_is_separate(RIGID);
    if RIGID {
        rigid_diag_reset();
    }
    let _caller_stop = ledger.bind_stop();
    // Charges before this call belong to an outer walk. The plateau clock
    // is this walk's own records, not that earlier spend.
    let walk_origin = ledger.spent();
    let mut floored = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
        relax_off_call_floor(cfg, &mut *relax, led, x, steps)
    };
    let relax: Relax<'_> = &mut floored;
    cfg.validate()
        .map_err(|err| SearchError::InvalidConfig(err.0))?;
    cfg.check_start(start.len())?;
    if let Some(floor) = cfg.call_floor {
        assert!(
            floor.is_finite() && floor > 0.0,
            "call floor must be a positive distance, not {floor}"
        );
    }
    if let Some(elements) = cfg.call_floor_elements.as_ref() {
        assert_eq!(
            elements.len(),
            cfg.n_points,
            "call-floor elements must name every point"
        );
    }
    // A target on the configuration is the same stop a caller can raise
    // on the ledger. A ledger target already set is left alone, so an
    // explicit `stop_below` still wins.
    if ledger.target().is_none()
        && let Some(energy) = cfg.target_energy
    {
        ledger.stop_below(energy);
    }
    let n = cfg.n_points;
    let continuous_symmetry_classes = match cfg.continuous_symmetry {
        ContinuousSymmetry::Off => None,
        ContinuousSymmetry::Inversion { interval }
        | ContinuousSymmetry::Measure { interval, .. } => {
            assert!(
                interval > 0,
                "continuous-symmetry interval must be positive"
            );
            assert!(
                cfg.active_region.is_none() && cfg.frozen.is_none(),
                "continuous-symmetry projection requires a free non-periodic point set"
            );
            let classes = cfg.species.clone().unwrap_or_else(|| vec![0; n]);
            assert_eq!(
                classes.len(),
                n,
                "continuous-symmetry classes must match n_points"
            );
            Some(classes)
        }
    };
    // The descriptor and the metric have to agree. A shape distance is
    // computed from coordinates, so keying on it means passing coordinates
    // through rather than reducing them to a sorted distance spectrum first;
    // handing the spectrum to a shape metric would compare the wrong objects
    // and quietly return distances that mean nothing.
    // One chain per rung, each with its own bias, alive for the whole run.
    //
    // The bias has to persist per replica. Advancing a rung by calling this
    // function again would construct a fresh one every slice, and a
    // well-tempered bias rebuilt every fifty hops has nothing to accumulate:
    // measured that way an LJ38 run registered 18 basins instead of about 200.
    let n_rep = cfg.replicas.max(1);
    let ratios = rung_ratios(n_rep, cfg.ladder_top);
    // The first quench supplies a stable canonical reference before the bias
    // is built. Reporting it as a minimum additionally requires the same
    // geometry and gradient contract as every subsequent quench.
    let attempts = ledger.start_attempts.max(1);
    let mut x = start.to_owned();
    let mut e = f64::NAN;
    let mut initial_validation_gradient: Option<Array1<f64>> = None;
    let mut initial_recordable = false;
    let gradient_required = grad.is_some();
    for attempt in 0..attempts {
        // `remaining` is also zero when the caller has stopped. That is a
        // finished search, not a potential that refused every start.
        if ledger.stopped() {
            return Ok(outcome_when_start_was_stopped::<RIGID>(ledger, &x, e));
        }
        if attempt > 0 {
            if ledger.remaining() == 0 {
                return Err(SearchError::NoFiniteStart { attempts: attempt });
            }
            let mut fresh = random_cluster_in_radius(
                n,
                cfg.start_radius().max(cfg.min_separation),
                cfg.min_separation,
                rng,
            );
            if fresh.len() != x.len() {
                fresh = x.clone();
                if let Some(coord) = fresh.first_mut() {
                    *coord += 0.25;
                }
            }
            ledger.note_start_redraw(fresh.view());
            x = fresh;
        }
        let quenched = relax(ledger, x.view(), cfg.relax_steps);
        e = quenched.0;
        x = quenched.1;
        if !e.is_finite() {
            if ledger.stopped() {
                return Ok(outcome_when_start_was_stopped::<RIGID>(ledger, &x, e));
            }
            if attempt + 1 == attempts {
                return Err(SearchError::NoFiniteStart {
                    attempts: attempt + 1,
                });
            }
            continue;
        }
        let initial_sane = quench_is_sane(cfg, e, x.view());
        let nested = initial_sane.then(|| {
            grad.as_deref_mut().and_then(|g| {
                g(ledger, x.view()).filter(|values| answer_gradient_ok(cfg, values.view(), x.len()))
            })
        });
        initial_validation_gradient = nested.flatten();
        initial_recordable = answer_is_recordable(
            cfg,
            ledger,
            e,
            x.view(),
            false,
            gradient_required,
            initial_validation_gradient.is_some(),
        );
        break;
    }
    if !e.is_finite() {
        if ledger.stopped() {
            return Ok(outcome_when_start_was_stopped::<RIGID>(ledger, &x, e));
        }
        return Err(SearchError::NoFiniteStart { attempts });
    }
    // Convergence and the return screen take the contact energy when the
    // quench is far above the configured well. The bias stays at the
    // preset: a deposit as large as a contact pushes a face-centred
    // minimum aside for a twin a few units higher. Temperature starts at
    // the preset and moves only while acceptance is outside a quarter of
    // one half, and never above one contact.
    let mut scaled = cfg.clone();
    // The budget-window law is not forced on for a labeled cluster.
    // It cools from the gap and the calls still left, and it does not
    // read acceptance, so a binary chain sat in the first deep basin for
    // the rest of the budget. The acceptance dial is the temperature, as
    // it is for a one-species chain: it heats when fewer than a quarter
    // of moves are accepted and cools when more than three quarters are.
    // The proposal length stays the configured step.
    let contact = contact_factor(&scaled, e, x.view());
    apply_contact_convergence(&mut scaled, contact);
    let mut dial = AcceptDial::new(scaled.temperature, contact)
        .measuring(scaled.measured_energy_scale && n_rep == 1);
    let cfg = &mut scaled;
    if initial_recordable {
        ledger.record(e, x.view());
        ledger.mark_last_recorded(true);
    }
    let mut current_validation_gradient = initial_validation_gradient;
    // The opening quench is the potential's own length. A reduced-unit
    // cluster stays on the preset. A physical cluster would otherwise
    // be packed back into a sphere built for σ = 1 before every hop,
    // and the move would not survive to the quench.
    let scaled_lengths;
    let cfg = if let Some(scaled) = lengths_of_quenched_cluster(cfg, x.view()) {
        scaled_lengths = scaled;
        &scaled_lengths
    } else {
        cfg
    };
    let canonical_reference = x.clone();
    let mut biases: Vec<BasinBias<ClusterFingerprint>> = ratios
        .iter()
        .map(|&ratio| {
            BasinBias::new(
                ClusterFingerprint::of_config(cfg, &canonical_reference),
                cfg.merge_radius,
                rung_height(cfg, n_rep, ratio),
                cfg.bias_gamma,
            )
        })
        .collect();
    // Geometric ladder, so swap acceptance is spaced evenly rather than
    // bunched at one end.
    let mut temps: Vec<f64> = ratios.iter().map(|r| cfg.temperature * r).collect();
    // Under `LadderMode::NonReversible` the geometric schedule is a
    // placeholder that the pilot replaces with a ladder built from the
    // measured energy fluctuation, and the barrier estimator moves afterwards.
    let mut ladder = (n_rep > 1 && cfg.ladder_mode.sweeps())
        .then(|| crate::tempering::Ladder::from_temperatures(&temps, cfg.ladder_mode.scheme()));
    // The index process runs under every mode, so the arms are compared on
    // transport and not only on swap counts.
    let mut transport = (n_rep > 1).then(|| crate::tempering::IndexProcess::new(n_rep));
    let mut sweeps = 0usize;
    let mut cyclic_offers = 0usize;
    let mut adaptations = 0usize;
    // Welford accumulator over the cold rung's energies, which the first
    // ladder is built from.
    let mut pilot: (u64, f64, f64) = (0, 0.0, 0.0);
    let mut ladder_built = !cfg.ladder_mode.adapts();
    let _exchange = MetropolisExchange;
    let mut swaps_tried = 0usize;
    let mut swaps_accepted = 0usize;
    let mut rep = 0usize;
    let mut since_swap = 0usize;
    // A caller's bias is used in place of the first rung's, and put back when
    // the run ends, so the next chain starts where this one left off.
    let (mut bias, carried) = match external_bias {
        Some(b) => {
            let fresh = biases.remove(0);
            (std::mem::replace(b, fresh), Some(b))
        }
        None => (biases.remove(0), None),
    };
    let mut chains: Vec<OccupiedMinimum> = Vec::new();
    // One sampler per rung, parked and taken alongside the bias.
    //
    // Per chain and not global. A hot rung crosses barriers a cold rung cannot
    // and its trajectories see a differently conditioned region, so the two
    // converge to different step sizes and different metric estimates. A swap
    // moves configurations between rungs; the adaptation stays with the
    // temperature it was learned at, which is why this is parked with the bias
    // rather than carried with the state.
    let mut hop_parked: Vec<crate::hmc::hop::HopChain> = Vec::new();
    let mut hop = cfg.hmc.as_ref().map(crate::hmc::hop::HopChain::new);
    if let Some(hmc) = cfg.hmc.as_ref() {
        for _ in 1..n_rep {
            hop_parked.push(crate::hmc::hop::HopChain::new(hmc));
        }
    }
    #[cfg(feature = "ira")]
    if cfg.shape_keyed {
        bias = bias.with_metric(Box::new(crate::shape::IraMetric::default()));
    }
    #[cfg(not(feature = "ira"))]
    assert!(
        !cfg.shape_keyed,
        "shape keying needs the `ira` feature; without it the threshold would \
         silently remain a descriptor-space number"
    );

    let mut kernels = search_kernels(cfg);
    let mut general_taboo = general::FingerprintTaboo::default();
    let mut collective = general::CollectiveShare::default();
    let mut regrow_share = general::CollectiveShare::patient();
    let mut regrow_temperature = general::MoveTemperature::default();
    // Which kernel to propose from is learned rather than drawn uniformly. The
    // useful move changes as the search moves through the landscape, so the
    // evidence is discounted and a decaying floor keeps every kernel reachable.
    let mut allocator = FlooredThompson::new(kernels.len());
    // A water rewire is the move that improves the incumbent. The prior
    // starts it ahead of the shake; the improvement rate takes over.
    if cfg.improvement_rewards {
        for (index, kernel) in kernels.iter().enumerate() {
            if matches!(kernel, ClusterMove::GroupRewire { .. }) {
                allocator.credit(index, crate::catalog::molecular::WATER_REWIRE_PRIOR);
            }
        }
    }
    // Rewarded by the depth a move reaches rather than by whether it was
    // accepted. See [`crate::allocate::DepthAllocator`].
    let mut depth_allocator = crate::allocate::DepthAllocator::new(kernels.len());
    // Unlike-pair exchanges start on the fixed fourth-hop cadence and then
    // follow their own acceptance. A one-species library never reads it.
    let mut swap_share = general::SwapShare::default();
    // Per-arm draws and accepts. The crate's own methods note says a solve
    // count cannot tell a mechanism that works poorly from one that does not
    // run, and a move set is exactly where that applies: an arm the allocator
    // learns to avoid and an arm that fires and is always rejected produce the
    // same total.
    let mut arm_draws = vec![0usize; kernels.len()];
    let mut arm_accepts = vec![0usize; kernels.len()];
    let mut arm_best = vec![f64::INFINITY; kernels.len()];
    // Delayed acceptance: a surrogate for the quenched energy decides the
    // first stage for one evaluation, and only survivors are quenched. The
    // incumbent's surrogate value travels with the chain, because reversibility
    // needs the same number on both sides of the ratio.
    let mut surrogate = if cfg.delayed_acceptance {
        Some(crate::delayed::Surrogate::new())
    } else {
        None
    };
    let mut surrogate_here: Option<f64> = None;
    let mut unconverged_records = usize::from(!initial_recordable);
    let mut pending_raw: Option<(f64, f64)> = None;
    let mut pending_design: Option<Array1<f64>> = None;
    // A posterior over what to build, consulted when a growth move is drawn.
    // The allocator decides which move; this decides the move's parameters,
    // which is the one place a model can change what a hop reaches rather than
    // where it goes. Costs no charged evaluations: candidates are built and
    // featured without calling the objective.
    let mut constructor = if cfg.move_library.learns_construction() {
        Some(crate::construct::Constructor::new(cfg.construct_width))
    } else {
        None
    };
    let mut pending_features: Option<Array1<f64>> = None;
    // The temperature is the law rather than a setting: the design point
    // clamped between the sphere-model descent ceiling and the birth-death
    // escape floor, with the barrier estimated from the uphill steps the chain
    // declines. On a funnelled landscape the window is routinely empty, which
    // is counted rather than hidden.
    let mut law = BudgetWindowTemperature::new(3 * n, cfg.theta);
    // The deposit height is set from the escape gaps observed rather than
    // fixed, since a height above the gap empties a basin on one revisit and
    // the gap is a property of the landscape.
    let mut bias_height = cfg.bias_height;
    let mut height = AdaptiveHeight::new(0.1, cfg.height_revisits, bias_height);
    // Starts at the configured radius and narrows. The paper's rule takes the
    // start from the spread of an initial population; here the configured value
    // is the start, so a run that does not anneal is unchanged and one that does
    // begins where the fixed version sat rather than somewhere new.
    let mut diversity =
        DiversityAnnealer::from_initial(cfg.merge_radius).with_final_fraction(cfg.diversity_floor);
    let mut stall = StallDetector::new(cfg.stall_patience);
    let mut quenched: Vec<(usize, usize, f64, bool)> = Vec::new();
    // The transition graph the absorbing-chain escape solves, and the archive
    // it lands on; allocated only when asked for.
    let mut superbasin = if cfg.superbasin_report || cfg.superbasin_escape {
        Some(crate::superbasin::SuperbasinEscape::new())
    } else {
        None
    };
    let mut sb_last_jump = 0usize;
    let mut trace: Option<Vec<f64>> = if cfg.energy_trace {
        Some(Vec::new())
    } else {
        None
    };
    let mut improvements: Vec<(usize, usize, usize, f64)> = Vec::new();
    if initial_recordable {
        improvements.push((0, ledger.spent(), 0, e));
    }
    let mut soft_escapes = 0usize;
    let mut soft_crossed = 0usize;
    // Kept here rather than in a StallDetector because the threshold is not a
    // constant: it is set from the longest quiet stretch this chain has already
    // survived.
    let mut radius = StepCalibrator::new(
        cfg.calibrate_quantile,
        cfg.calibrate_warmup,
        cfg.merge_radius,
    );
    // The pair-energy ratio, tuned to the paper's acceptance target. Started
    // at their reported converged value so a short run is not spent finding it.
    let mut angular_ratio = 0.42_f64;
    let mut angular_tried = 0usize;
    let mut angular_accepted = 0usize;
    // Intercept, screened energy, how far the partial relaxation moved in
    // descriptor space, and the incumbent's distance from it. All cheap, all
    // already computed by the margin screen.
    let mut contextual = ContextualAllocator::new(kernels.len(), 3, cfg.contextual_floor);
    let mut screen = Screen::new(
        4,
        cfg.bayes_warmup,
        cfg.bayes_exploration,
        cfg.bayes_threshold,
    );
    let mut tabu: Vec<Array1<f64>> = Vec::new();
    // Exact geometries the call plateau has already failed to leave.
    // Held apart from [`tabu`]: a neighbouring minimum can sit inside the
    // merge ball of a distance fingerprint.
    let mut shelf: Vec<(Array1<f64>, f64)> = Vec::new();
    let mut tabu_hits = 0usize;
    let mut funnels = crate::funnel_spectral::FunnelSpectrum::new();
    let mut funnel_split: Option<crate::funnel_spectral::Partition> = None;
    // Spectral funnel bias: same fingerprint as the discrete basin bias, CV =
    // Fiedler coordinate of the accepted-hop graph. Only allocated when
    // track_funnels is on so a plain run pays nothing.
    let mut spectral: Option<crate::spectral::SpectralBias<ClusterFingerprint>> =
        if cfg.track_funnels {
            let mut sb = crate::spectral::SpectralBias::new(
                ClusterFingerprint::of_config(cfg, &canonical_reference),
                cfg.merge_radius,
                cfg.bias_height,
                cfg.bias_gamma,
                0.35,
            );
            sb.refit_every = cfg.funnel_period.max(8);
            sb.min_nodes = 8;
            Some(sb)
        } else {
            None
        };
    // The packing pile. Off unless asked for, because it costs a single
    // linkage test the first time each basin is seen, and on unless the
    // caller has a reason: the cell-grain pile alone has never taken an
    // LJ75 chain out of the icosahedral funnel.
    let mut pave: Option<crate::catalog::PackingPave> = std::env::var("CATALOG_PACKING_PAVE")
        .is_ok_and(|value| value == "1")
        .then(crate::catalog::PackingPave::new);
    // The seam bank. Shares partial progress along the road out of the
    // occupied packing: every accepted quench is offered by its DECAF
    // distance from the run's floor, and a stuck chain restarts from the
    // furthest banked structure instead of from the floor. Nothing here
    // touches the acceptance rule -- that is what Hop.road_priced
    // requires and what the community pile violated.
    let mut seam: Option<crate::catalog::SeamBank> = std::env::var("CATALOG_SEAM_LADDER")
        .is_ok_and(|value| value == "1")
        .then(crate::catalog::SeamBank::new);
    // How long a chain walks without improvement before it reseeds from
    // the frontier. The splitting gain is per round: n p arrivals per
    // stage only accumulates over repeated episodes, and a patience tied
    // to the escape machinery's 5000 gives one or two episodes in a
    // twelve-thousand-hop run, which is no ensemble at all. Basins here
    // are about 8.5 accepted hops apart, so 800 quiet hops is roughly a
    // hundred basins without improvement: locally exhausted, cheap to
    // abandon for the frontier.
    let seam_patience: usize = std::env::var("CATALOG_SEAM_PATIENCE")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(800);
    // Print the seam coordinate of every accepted hop, so whether the
    // gap from the floor orders progress toward the other funnel is a
    // measurement rather than an assumption: icosahedral isomers reach
    // L1 0.56 from the floor while Marks sits at 0.4267, so a bank keyed
    // on this coordinate may be holding sideways isomers as its
    // frontier. Tracing a winning plain seed answers it.
    let seam_trace = std::env::var("CATALOG_SEAM_TRACE").is_ok_and(|value| value == "1");
    // Minima other chains have validated, held as (descriptor, energy,
    // structure) so the return screen can recognise a descent into any of
    // them. Recognition is monotone in this set and the acceptance still
    // sees a real quenched energy, so widening it can only refund cost.
    // The env var is the catalog exchange path. Recognition also fills
    // this bank from certified quenches on this chain, which is the
    // Pedersen skip analog: abort a descent into a basin already on file.
    let recognition_skip = matches!(cfg.shared_visit_policy, SharedVisitPolicy::Recognition);
    let shared_screen =
        recognition_skip || std::env::var("CATALOG_SHARED_SCREEN").is_ok_and(|value| value == "1");
    let multi_species = has_multiple_species_labels(cfg);
    // The ensemble frontier ladder: raw doorway states ship out to the
    // coordinator, and other chains' posts fold into this chain's seam
    // bank, so the ladder holds population at every occupied stage of
    // the road instead of one chain's private progress.
    let frontier_exchange =
        std::env::var("CATALOG_FRONTIER_EXCHANGE").is_ok_and(|value| value == "1");
    let acc_trace = std::env::var_os("ANNEAL_ACC_TRACE").is_some();
    let curve_path = std::env::var_os("ANNEAL_CURVE");
    let mut screen_bank: Vec<(Array1<f64>, f64, Array1<f64>)> = Vec::new();
    // Destinations a binary plateau has already taken. The population step
    // skips these so two seats do not trade places on every patience window.
    let mut diverse_bar: std::collections::VecDeque<f64> = std::collections::VecDeque::new();
    // The run's own environment codebook, grown from every accepted
    // recordable structure, so the trace can report each arrival's
    // unseen-environment share before the arrival is added.
    let mut trace_book = seam_trace.then(crate::catalog::PackingBook::default);
    let mut restarts = 0usize;
    let mut exchanges_refused = 0usize;
    let mut jumps = 0usize;
    let mut symmetrised = 0usize;
    let mut symmetry_gain = 0.0_f64;
    let mut continuous_symmetry_attempts = 0usize;
    // Project when the interval is due and the ledger has a new lowest
    // energy. Repeating the projection on a basin that is not the
    // incumbent spends the force budget and, on the six-seed panel,
    // finds fewer Cambridge minima.
    let mut new_incumbent = true;
    let mut continuous_symmetry_quenches = 0usize;
    let mut continuous_symmetry_gain = 0.0_f64;
    let mut quiet = 0usize;
    let mut longest_quiet = 0usize;
    let mut stall_escapes = 0usize;
    let mut stall_escape_gain = 0.0_f64;
    let mut trail_escapes = 0usize;
    let mut cap_escapes = 0usize;
    // Evaluated screen state of the trial that entered the current basin,
    // kept as the exit point a stalled chain leaves through.
    let mut basin_entry: Option<Array1<f64>> = None;
    let stall_arms = stall_arms(cfg);
    let mut stall_allocator = crate::allocate::DepthAllocator::new(stall_arms.len().max(1));
    // The call-plateau leave is the climb alone unless the cap turn is on,
    // and then it is a learned draw between the two.
    let leave_arms: Vec<usize> = ["climb", "cap"]
        .iter()
        .filter_map(|name| stall_arms.iter().position(|arm| arm == name))
        .collect();
    let mut leave_allocator = crate::allocate::DepthAllocator::new(leave_arms.len().max(1));
    // This is the failure half of each arm's leave-rate posterior, over the
    // allocator's whole lifetime. A successful leave updates the other half;
    // resetting failures there would measure streak length instead of rate.
    let mut stall_non_leaves = vec![0usize; stall_arms.len().max(1)];
    let mut last_polish_spent = 0usize;
    let mut soft_lambda = 0.0_f64;
    // The escape scale starts at the move library's own amplitude, so a run
    // without feedback and one with it begin identically.
    let mut feedback = EscapeFeedback::new(1.0, cfg.temperature.max(1e-6));
    if RIGID {
        // The shrink on every accept otherwise closes the window below
        // the barriers between rigid cages. The preset temperature is
        // the floor, so a rise of that size stays acceptable.
        feedback.set_threshold_floor(cfg.temperature.max(1e-6));
    }
    // The entropy the chain accepts against, and the weight frozen for the
    // sweep in progress. Both stay empty until the first sweep has said what
    // range of quenched energies this problem occupies: the window is read off
    // the run rather than supplied, so nothing here is specific to Lennard-Jones
    // or to a cluster size.
    let mut dos: Option<crate::dos::DensityOfStates> = None;
    let mut flat_weight: Option<crate::dos::CutWeight> = None;
    let mut flat_seen: Vec<f64> = Vec::new();
    let mut flat_since = 0usize;
    let flat_sweep = cfg.flat_sweep.max(32);
    let mut ebias: Option<crate::dos::EnergyBias> = None;
    let mut soft_cache: Option<(f64, Vec<f64>, Vec<Array1<f64>>)> = None;
    // Ring buffer of accepted quenched displacements for the learned proposal.
    let mut cov_buf: Vec<Array1<f64>> = Vec::new();
    let mut cov_next = 0usize;
    let mut soft_fired = 0usize;
    let mut soft_recomputes = 0usize;
    // The basin the *chain* stands in, not the one the last quench produced.
    // A rejected trial leaves the chain where it was, so keying "same" on the
    // previous quench counts a rejected excursion as a departure and the
    // controller escalates against the wrong history.
    let mut here: Option<usize> = None;
    // Basin identity for the controller, kept apart from the bias.
    //
    // The two mechanisms share a notion of "the same basin" and nothing else,
    // and this map is never deposited into. Reading identity off the bias
    // instead would break under replica exchange, where each rung owns its own
    // bias and the indices of one rung mean nothing in another.
    let mut identity = BasinIndex::new(
        ClusterFingerprint::of_config(cfg, &canonical_reference),
        cfg.merge_radius,
    );
    if RIGID {
        identity.set_cap(RIGID_BASIN_CAP);
        bias.cap_basins(RIGID_BASIN_CAP);
        for parked in &mut biases {
            parked.cap_basins(RIGID_BASIN_CAP);
        }
    }
    if cfg.minima_hopping {
        let initial_basin = identity.basin_of(x.view());
        feedback.register_driver_local_initial(initial_basin);
        here = Some(initial_basin);
    }
    // The history's identity of the occupied minimum, numbered by the history
    // and not by `identity`: under a shared history the numbering is the
    // population's, and this chain's local index means nothing to it.
    let mut history_here: Option<usize> = None;
    let mut occupancy_generation = 0u64;
    // Global visit count of each history minimum at this chain's last look,
    // so a later look deposits only what other chains added in between.
    let mut history_seen: std::collections::HashMap<usize, u64> = std::collections::HashMap::new();
    // Deposit cursors belong to bias owners, not to the coordinates that
    // exchange between rungs. Parked maps have the same ordering as biases.
    let mut parked_history_seen: Vec<std::collections::HashMap<usize, u64>> = (1..n_rep)
        .map(|_| std::collections::HashMap::new())
        .collect();
    // The shelf belongs to the rung that failed to leave it. A shared list
    // would refuse that geometry on a rung that has not stalled there.
    let mut parked_shelves: Vec<Vec<(Array1<f64>, f64)>> = (1..n_rep).map(|_| Vec::new()).collect();
    let mut history_observations = 0usize;
    let mut history_new = 0usize;
    let mut shared_deposits = 0usize;
    let mut gossip_rounds = 0usize;
    let mut md_attempts = 0usize;
    let mut md_steps = 0usize;
    let mut md_failed = 0usize;
    let mut nve_unavailable = false;
    // Wide size mismatch. Random identity exchange leaves the funnel, so the
    // ordinary proposal is a softened microcanonical escape whose total
    // kinetic energy grows when the quench returns and shrinks when the
    // energy falls. Every eighth hop tries one inner-large/outer-small
    // exchange instead, and only if the unrelaxed energy stays near the
    // minimum. The preset temperature is the Metropolis temperature.
    let species_wide = large_diameter_ratio(cfg);
    // A build without the escape stops at the first hop that asks for it.
    // The labeled side probes would otherwise spend the budget first and
    // the run would end without saying so.
    let escape_refused = !cfg!(feature = "rgsaddle")
        && ((species_wide && energy_grad.is_some())
            || (cfg.minima_hopping && cfg.md_escape && grad.is_some()));
    let mut species_kinetic = (16.0 * cfg.energy_scale).max(f64::MIN_POSITIVE);
    let species_kinetic_floor = (4.0 * cfg.energy_scale).max(f64::MIN_POSITIVE);
    let species_kinetic_cap = (1.5 * n as f64 * cfg.energy_scale).max(species_kinetic);
    let mut orbits_completed = 0usize;
    let mut orbit_duplicates = 0usize;
    let mut orbit_gain = 0.0_f64;
    let surface_hops = (0usize, 0usize, 0.0_f64);
    let mut accepted_transitions = Vec::new();
    // All live-state replacement consumes one complete destination record.
    // Ordinary hops supply their paid history report; auxiliary adoptions
    // observe their paid certificate once without issuing another PES call.
    macro_rules! adopt_minimum {
        ($energy:expr, $state:expr, $gradient:expr, $local_minimum:expr, $evidence:expr,
         $local_feedback:expr, $action:expr, $hop:expr) => {{
            let mut destination = OccupiedMinimum {
                energy: $energy,
                coordinates: $state,
                gradient: $gradient,
                history_minimum: None,
                local_minimum: $local_minimum,
                generation: occupancy_generation.saturating_add(1),
                pending_initial: false,
            };
            let evidence = $evidence;
            let local_feedback: Option<(Option<usize>, usize)> = $local_feedback;
            let action: Option<&str> = $action;
            let fresh = matches!(&evidence, AdoptionHistory::Fresh);
            let report = match evidence {
                AdoptionHistory::Fresh => {
                    match (history.as_deref_mut(), destination.gradient.as_ref()) {
                        (Some(h), Some(g)) => {
                            h.observe(destination.energy, destination.coordinates.view(), g.view())
                        }
                        _ => None,
                    }
                }
                AdoptionHistory::Observed(report) => report,
            };
            if fresh {
                if let Some(report) = report {
                    history_observations += 1;
                    history_new += usize::from(report.is_new);
                    if cfg.minima_hopping {
                        let reached = match destination.local_minimum {
                            Some(reached) => reached,
                            None => identity.basin_of(destination.coordinates.view()),
                        };
                        destination.local_minimum = Some(reached);
                        match cfg.shared_visit_policy {
                            SharedVisitPolicy::Tabu => {
                                feedback.remember_driver_local(reached);
                                feedback.observe_shared(
                                    history_here,
                                    report.minimum,
                                    report.is_new,
                                    report.visits,
                                );
                            }
                            SharedVisitPolicy::Recognition => {
                                feedback.observe_driver_local(here, reached);
                            }
                        }
                    } else if let Some((from, reached)) = local_feedback {
                        feedback.observe_driver_local(from, reached);
                    }
                } else if let Some((from, reached)) = local_feedback {
                    feedback.observe_driver_local(from, reached);
                }
            }
            if let (Some(h), Some(report)) = (history.as_deref_mut(), report) {
                h.mark_accepted(report.minimum);
                destination.history_minimum = Some(report.minimum);
                if fresh {
                    let seen = history_seen.entry(report.minimum).or_insert(0);
                    *seen = seen.saturating_add(1).min(report.visits.max(1));
                } else if report.visits == 0 {
                    history_seen.insert(report.minimum, 1);
                }
            }
            if let Some(action) = action {
                if acc_trace {
                    eprintln!(
                        "ACCTRACE hop {} e {:.6} arm {action} ord 0/0/0",
                        $hop, destination.energy
                    );
                }
                accepted_transitions.push(AcceptedTransition {
                    hop: $hop,
                    action: String::from(action),
                    from_energy: e,
                    from_state: x.clone(),
                    from_gradient: current_validation_gradient.clone(),
                    to_energy: destination.energy,
                    to_state: destination.coordinates.clone(),
                    to_gradient: destination.gradient.clone(),
                    validated: quench_is_sane(
                        cfg,
                        destination.energy,
                        destination.coordinates.view(),
                    ) && (!gradient_required || destination.gradient.is_some()),
                    adopted: true,
                });
            }
            (
                e,
                x,
                current_validation_gradient,
                history_here,
                occupancy_generation,
                here,
            ) = destination.into_live();
            decay_all_shelves(&mut shelf, &mut parked_shelves, &chains, ledger.best, e);
        }};
    }
    if let (Some(h), Some(g)) = (history.as_deref_mut(), current_validation_gradient.as_ref()) {
        // The start is part of the history even though no hop reached it,
        // exactly as the controller registers it: a later return to it must
        // classify as known.
        if let Some(report) = h.observe(e, x.view(), g.view()) {
            h.mark_accepted(report.minimum);
            history_here = Some(report.minimum);
            // Own start visit is seen; every other chain's visit to this
            // minimum is owed and paid at the first look that reaches it.
            history_seen.insert(report.minimum, 1);
        }
    }
    // Structures kept for path endpoints. Only ones far from every member are
    // added, because interpolating between two structures in one funnel lands
    // back in it, which is what archive-based escape moves holding a single
    // funnel's structures already showed.
    let mut archive: Vec<(f64, Array1<f64>)> = Vec::new();
    let mut paths_run = 0usize;
    let mut path_escapes = 0usize;
    let mut path_improvements = 0usize;
    let mut path_gain = 0.0_f64;

    // Every rung's start is held to the first one's contract before it is
    // recorded, and keeps its validation gradient for the first step the rung
    // takes from it.
    let mut initial_anchors: Vec<Array1<f64>> = if cfg.adaptive_search && n_rep > 1 {
        vec![bias.cv(x.view())]
    } else {
        Vec::new()
    };
    // Quenching a second replica first records a minimum the incumbent has
    // not reached and changes which of its own moves count as improvements.
    // The held walk leaves that quench until the fork, which draws it on
    // the copied stream.
    let population_now = !cfg.adaptive_search || !cfg.stream_hold;
    if population_now {
        for _ in 1..n_rep {
            // A rigid chart holds six coordinates per body, not the three a plain
            // centre draw gives; its rungs start from a fresh rigid cluster, or the
            // six-per-body potential rejects the three-per-body length.
            let s0 = if RIGID {
                random_rigid_cluster(n, cfg.min_separation, rng)
            } else if cfg.adaptive_search {
                let picked = diverse_cluster_start(cfg, &bias, &initial_anchors, rng);
                initial_anchors.push(bias.cv(picked.view()));
                picked
            } else {
                random_cluster_in_radius(n, cfg.start_radius(), cfg.min_separation, rng)
            };
            let (e0, x0) = relax(ledger, s0.view(), cfg.relax_steps);
            let gradient = record_quenched_answer(
                cfg,
                ledger,
                &mut grad,
                e0,
                x0.view(),
                &mut unconverged_records,
            );
            let (chain_e, chain_x, chain_g, pending_initial) = if quench_is_sane(cfg, e0, x0.view())
            {
                (e0, x0, gradient, true)
            } else {
                (e, x.clone(), current_validation_gradient.clone(), false)
            };
            chains.push(OccupiedMinimum {
                energy: chain_e,
                coordinates: chain_x,
                gradient: chain_g,
                history_minimum: None,
                local_minimum: None,
                generation: 0,
                pending_initial,
            });
        }
    }
    let mut screened_out = 0usize;
    let mut returned = 0usize;
    let mut descent = ScreenDescent::default();
    let mut accepted = 0usize;
    let mut arm_counts: Vec<ArmCount> = Vec::new();
    let mut step_scales = vec![1.0_f64; n_rep];
    let mut temp_scales = vec![1.0_f64; n_rep];
    let mut acc_windows = vec![0usize; n_rep];
    let mut acc_yes = vec![0usize; n_rep];
    let mut ret_windows = vec![0usize; n_rep];
    let mut ret_yes = vec![0usize; n_rep];
    let mut revisit_kick = vec![false; n_rep];
    // Set when an adaptive restart has left the opening proposals. The
    // single-chain preset never reads it.
    let mut record_escape = false;
    let mut adaptive_best_seen = ledger.best;
    let effort_divisor = if cfg.adaptive_search && chains.is_empty() {
        1
    } else {
        n_rep
    };
    let initial_record_effort =
        (ledger.spent().saturating_sub(walk_origin) / effort_divisor).max(1);
    let mut replica_improve_spent = vec![0usize; n_rep];
    let mut replica_record_quiet = vec![initial_record_effort; n_rep];
    let mut replica_own_spent = vec![0usize; n_rep];
    let mut prev_ledger_spent = ledger.spent();
    let mut orbit_checks = 0usize;
    let mut orbit_misses = 0usize;
    let mut orbit_skip_mod = 1usize;
    // A rigid chart is not in the preset's reduced energy unit. Charts of
    // ten bodies or fewer start at the top of the acceptance window and let
    // the rate pull the factor down. A chart with more bodies stays at the
    // lower cap: the orientation amplitude, not the temperature, is what
    // tracks the acceptance ratio. Letting that factor climb back to 24
    // leaves the hydrogen-bond funnel.
    let mut rigid_factor: f64 = if RIGID {
        rigid_factor_cap(cfg.n_points)
    } else {
        1.0
    };
    let mut rigid_window = 0usize;
    let mut rigid_hits = 0usize;
    // Large rigid charts hold the acceptance temperature at the factor cap.
    // The orientation amplitude is what moves toward a one-half acceptance
    // ratio. Charts of ten bodies and fewer leave both untouched.
    let mut orient_scale = 1.0_f64;
    let mut orient_window = 0usize;
    let mut orient_yes = 0usize;
    let mut hops = 0usize;
    let mut proposal_overlaps = 0usize;
    let mut checkpoint_hops = 0usize;
    let mut checkpoint_quench_start = 0usize;
    let mut checkpoint_transition_start = 0usize;
    let mut next_checkpoint = checkpoint_interval;
    let mut next_reoccupy = cfg.reoccupy_interval;
    let mut best_seen = if RIGID {
        ledger.walker_best()
    } else {
        ledger.best
    };
    // Energy last polished by an unlike-pair quench. `NaN` until the first
    // binary incumbent, so a one-species chain never enters the sweep.
    let mut polished_best = f64::NAN;
    // Reorders of a stalled incumbent so far, and the call before which
    // the walk runs on its own again.
    let mut reorder_tries: u64 = 0;
    let mut reorder_wait = 0usize;
    // Tries in a row that left the lowest where it was, counted from the
    // lowest they started at.
    let mut reorder_misses = 0u32;
    let mut reorder_from = 0usize;
    let mut charged_at_best = ledger.spent();
    // Basis order belongs to a basin, not to the run. Test each basin at most
    // once, whether or not another basin previously exhibited that order.
    let mut observed_basis_seen: std::collections::HashSet<usize> =
        std::collections::HashSet::new();
    // A side reconstruction may win the answer without becoming the walk's
    // incumbent. It is merged only after the walk has finished.
    let mut observed_basis_best: Option<(f64, Array1<f64>)> = None;
    // Calls charged by side reconstructions, carried so `branch_on_stall`
    // measures the walk's own progress while the stall clocks advance by the
    // same cost.
    let mut observed_basis_spent = 0usize;
    // Multiple of the preset temperature the walk hops at. It stays one
    // unless `plateau_heat` is on.
    let mut heat = 1.0_f64;
    // Fresh-start branches (`Config::branch_on_stall`): calls charged to
    // them, the walk's own clock at its last lower minimum and the longest
    // stretch the walk took between two, the walk's clock before which it
    // does not branch again, the branches drawn, the minima they stalled
    // in, and the lowest one held for the end of the run.
    let mut branch_spent = 0usize;
    let mut branch_seen = ledger.best;
    let mut branch_low_at = 0usize;
    let mut branch_gap = 0usize;
    let mut branch_records = 0usize;
    let mut branch_wait = 0usize;
    let mut branch_draws = 0u64;
    let mut branch_ends: Vec<f64> = Vec::new();
    // Energy, geometry, the parent spend at the find, and the hop and basin
    // count the walk had when it was found.
    let mut branch_held: Option<(f64, Array1<f64>, usize, usize, usize)> = None;
    // A primitive basis needs four observed points. Its evidence floor is the
    // number of distinct tetrahedra the current point count can present.
    let basis_evidence = (0..4).fold(1usize, |count, chosen| {
        count.saturating_mul(n.saturating_sub(chosen)) / (chosen + 1)
    });
    // Hops elapsed when the ledger last recorded a lower minimum.
    // A rigid stall measures 1000 hops from that hop count.
    let mut hops_at_lowest = 0usize;
    // Water restarts from a stored basin on its own clock, and then
    // stays there for a few hops before the incumbent gap applies.
    let mut last_basin_restart = 0usize;
    let mut basin_hold = 0usize;
    // Set after a rigid stall when the preset relocates one molecule.
    // Cleared when a new lowest minimum is recorded.
    let mut cage_edit = false;
    let hop_room = |hops: usize| cfg.max_hops.is_none_or(|cap| hops < cap);
    // Distinct minima a rigid chain has quenched. Its stall moves to one.
    let mut stall_archive = crate::methods::stall_archive::StallArchive::default();
    // One seat per oxygen cage. The energy archive fills with proton
    // isomers of the lowest cage and then has nowhere else to walk.
    let mut cage_archive = crate::methods::stall_archive::StallArchive::new(
        crate::methods::stall_archive::CAGE_SEATS,
        crate::methods::stall_archive::MEMORY,
    );
    let cage_quantum = cfg.min_separation / 50.0;
    let mut cage_walked = false;
    let mut archive_walked = false;
    let mut stall_book = if RIGID {
        Some(Box::new(RigidStallBook {
            archive_best_seen: ledger.walker_best(),
            charged_at_archive_best: ledger.spent(),
        }))
    } else {
        None
    };
    if RIGID {
        stall_archive.offer(e, x.view());
        cage_archive.offer_cage(
            e,
            x.view(),
            rigid_cage_key(x.view(), cfg.n_points, cage_quantum),
        );
    } else if cfg.improvement_rewards {
        stall_archive.offer(e, x.view());
    }

    // Descriptor and seat of the geometry the chain is standing on.
    // A rejected proposal leaves both in place, so the next hop does
    // not scan for them again. Opening any other seat drops the seat
    // count out of agreement and the scan runs.
    let mut held_bits: Vec<u64> = Vec::new();
    let mut held_cv: Option<Array1<f64>> = None;
    let mut held_seat: Option<usize> = None;
    let mut held_count: usize = 0;
    // The hop the catalogue was offered at, and the screen that holds the
    // candidates it refused and no audit has finished, with the hop their
    // audit is offered at. An audit the budget cuts short hands the screen
    // back, due one deferral later.
    let mut packings_offered: Option<usize> = None;
    let mut packing_audit: Option<(PackingScreen, usize)> = None;
    // The probe runs at the top of the hop loop once the walk has made
    // `packing_offer_hops` hops: 36 by default, fewer when `max_hops` caps
    // the walk, and zero when `packing_deferral` is zero. A candidate that
    // beats the incumbent is held until the walk finishes unless it already
    // hits the stop target, so a deep wrong-funnel packing does not trap
    // the walk at the hop where it was found.
    // Energy, geometry, the parent spend at the find, and the hop and basin
    // count of the find. The catalogue's charge is already on the ledger;
    // adoption only has to record it, at the hop it was found on and not
    // the hop the walk ends on.
    let mut pending_packing: Option<(f64, Array1<f64>, usize, usize, usize)> = None;

    if cfg.polish_on_improve {
        polish_improved_incumbent(
            cfg,
            ledger,
            &mut improve,
            &mut improvements,
            0,
            bias.n_basins(),
        );
    }
    let stop = loop {
        // An untried escape arm has a wide posterior, so the depth draw
        // selects it at once or, when it loses, still spends the random
        // sample and shifts every later arm. Acceptance scaling and a
        // forced return move do the same. They stay parked for this walk.
        // The forked walk is a later call with the hold off.
        let hold_stream = cfg.adaptive_search && cfg.stream_hold && !record_escape;
        // A finished checkpoint interval is delivered before the budget
        // exit. The loop otherwise returns here with nothing left to
        // charge, and the callback that the last hop completed never runs.
        let interval_finished = matches!(
            (checkpoint_interval, next_checkpoint),
            (Some(_), Some(threshold))
                if hops > checkpoint_hops && ledger.spent() >= threshold
        );
        if ledger.stopped()
            || ledger.target_reached()
            || (ledger.remaining() == 0 && !interval_finished)
        {
            break HopStop::of_closed(ledger);
        }
        // The cap is read here because every early `continue` returns here,
        // and most of them have just taken a hop.
        if !hop_room(hops) {
            break HopStop::MaxHops;
        }
        if ledger.target_reached() {
            break HopStop::of_closed(ledger);
        }
        let packing_due = match (&packings_offered, &packing_audit) {
            (None, _) => hops >= packing_offer_hops(cfg),
            (Some(_), Some((_, due))) => hops >= *due,
            (Some(_), None) => false,
        };
        if packing_due
            && !escape_refused
            && generic_packings_apply(cfg, n, x.len())
            && ledger.remaining() > 0
        {
            let room = ledger.remaining().div_ceil(2);
            let (mut probe, probe_offset) = ledger.side_probe(room);
            let held = pending_packing
                .as_ref()
                .map_or(f64::INFINITY, |(energy, ..)| *energy);
            // The walk adopts no candidate before it ends, so the catalogue's
            // quenches are diagnostic and leave the walk's adaptive kernels
            // as they were. The second offer finishes the candidates the
            // first one's screen refused.
            let offered = {
                let mut scope = probe.diagnostic_scope();
                if let Some((mut screen, _)) = packing_audit.take() {
                    screen.bar = ledger.best;
                    let audited = audit_refused_packings(cfg, &mut scope, relax, &mut screen, held);
                    if !screen.deferred.is_empty() {
                        packing_audit = Some((screen, packing_offer_due(cfg, hops)));
                    }
                    audited
                } else {
                    packings_offered = Some(hops);
                    let mut screen =
                        PackingScreen::new(cfg.screen_steps, ledger.best, descent.clone());
                    let offered = generic_packing_candidate_with_encounter(
                        cfg,
                        &mut scope,
                        relax,
                        &mut screen,
                    );
                    if !screen.deferred.is_empty() {
                        let due = packing_offer_due(cfg, hops);
                        packing_audit = Some((screen, due));
                    }
                    offered
                }
            };
            let before = ledger.spent();
            let candidate = offered.filter(|(energy, state, _)| {
                *energy < ledger.best.min(held) - PACKING_IMPROVEMENT
                    && quench_is_sane(cfg, *energy, state.view())
            });
            // Certify on the side ledger so the gradient is part of the
            // catalogue cost. The parent is charged once, below.
            let cut_gradient = candidate.as_ref().and_then(|(_, state, _)| {
                grad.as_deref_mut().and_then(|evaluate| {
                    evaluate(&mut probe, state.view())
                        .filter(|values| answer_gradient_ok(cfg, values.view(), state.len()))
                })
            });
            let charged_before = ledger.spent();
            ledger.settle_child(&probe, probe_offset);
            charged_at_best =
                charged_at_best.saturating_add(ledger.spent().saturating_sub(charged_before));
            if let Some((cut_energy, cut_state, cut_at_offset)) = candidate {
                let cut_at = before + cut_at_offset;
                // The same contract as every other quench: a target hit or a
                // caller stop raised inside the probe closes the run and keeps
                // the lowest point it paid for, with or without a certifying
                // gradient. An open run needs a converged gradient when one
                // is required.
                let recordable = answer_is_recordable(
                    cfg,
                    ledger,
                    cut_energy,
                    cut_state.view(),
                    false,
                    gradient_required,
                    cut_gradient.is_some(),
                );
                if recordable {
                    if closes_run(ledger, cut_energy) {
                        ledger.record(cut_energy, cut_state.view());
                        ledger.stamp_encounter(cut_energy, cut_at);
                        if improvements.len() < 512 {
                            improvements.push((hops, cut_at, bias.n_basins(), cut_energy));
                        }
                        break HopStop::of_closed(ledger);
                    }
                    pending_packing = Some((cut_energy, cut_state, cut_at, hops, bias.n_basins()));
                } else {
                    unconverged_records += 1;
                }
            }
            if ledger.stopped() || ledger.target_reached() {
                break HopStop::of_closed(ledger);
            }
        }
        // A rigid quench creeps by far less than an isomer gap. Treating
        // that creep as a new lowest restarts the stall clock forever, so
        // the chain never edits the cage.
        let new_lowest = if RIGID { 5.0e-2 } else { 1e-9 };
        // The stall clock follows the main chain. An auxiliary minimum can
        // be lower and still must not restart this clock or the heat.
        let chain_best = if RIGID {
            ledger.walker_best()
        } else {
            ledger.best
        };
        if chain_best < best_seen - new_lowest {
            best_seen = chain_best;
            charged_at_best = ledger.spent();
            heat = 1.0;
            hops_at_lowest = hops;
            cage_edit = false;
            new_incumbent = true;
        }
        if RIGID && let Some(book) = stall_book.as_mut() {
            note_rigid_stall_best(book, chain_best, ledger.spent(), new_lowest);
        }
        // Shelf validity depends on both the global best and every rung's
        // current occupancy. Recheck the invariant even when the best did not
        // change: a shelf spared while occupied expires as soon as its rung
        // leaves it.
        decay_shelves_at(
            ShelfDecaySite::LoopHead,
            &mut shelf,
            &mut parked_shelves,
            &chains,
            ledger.best,
            e,
        );
        // Every unlike pair, quenched, kept when it is lower. One random
        // exchange every fourth hop does not finish the ordering. Absent
        // unless two labels are present, so an unlabeled chain is unchanged.
        // A frozen atom is the frame: exchanging it moves the substrate.
        let frame_frozen = frame_atoms(cfg, x.view());
        let atom_is_frame = |atom: usize| {
            frame_frozen
                .as_ref()
                .is_some_and(|mask| mask.get(atom).copied().unwrap_or(false))
        };
        // A molecular or rigid library keeps its atoms inside a body.
        if polishes_unlike_pairs(cfg)
            && !escape_refused
            && ledger.best.is_finite()
            && (polished_best.is_nan() || ledger.best < polished_best - 1e-8)
            && let Some(best_state) = ledger.best_state.clone()
            && let Some(species) = cfg.species.as_deref()
        {
            let mut current = best_state;
            let mut current_e = ledger.best;
            let (group_a, group_b) = species_groups(species);
            'rounds: for _round in 0..3 {
                if ledger.remaining() == 0 {
                    break;
                }
                let mut gained = false;
                let order: Vec<(usize, usize)> = if cfg.homotop_ranked {
                    let pairs = exchange::unlike_pairs(species, atom_is_frame);
                    exchange::ranked_exchanges(current.view(), &pairs, HOMOTOP_RANKED, |y| {
                        (ledger.remaining() > 0).then(|| relax(ledger, y, 0).0)
                    })
                } else {
                    group_a
                        .iter()
                        .flat_map(|&i| group_b.iter().map(move |&j| (i, j)))
                        .filter(|&(i, j)| !atom_is_frame(i) && !atom_is_frame(j))
                        .collect()
                };
                for &(i, j) in order.iter().take(800) {
                    if ledger.remaining() == 0 {
                        break;
                    }
                    let mut swapped = current.clone();
                    for axis in 0..3 {
                        swapped.swap(3 * i + axis, 3 * j + axis);
                    }
                    let (eq, xq) = relax(ledger, swapped.view(), cfg.relax_steps);
                    if species_wide && !cfg!(feature = "rgsaddle") {
                        // One exchange evaluation can spend the budget.
                        // Further swaps are not a stand-in for the
                        // missing constant-energy escape.
                        break 'rounds;
                    }
                    if !quench_is_sane(cfg, eq, xq.view()) || !(eq < current_e - 1e-6) {
                        continue;
                    }
                    let gradient = record_quenched_answer(
                        cfg,
                        ledger,
                        &mut grad,
                        eq,
                        xq.view(),
                        &mut unconverged_records,
                    );
                    if gradient.is_none() && grad.is_some() {
                        continue;
                    }
                    let from_basin = identity.basin_of(current.view());
                    let reached = identity.basin_of(xq.view());
                    adopt_minimum!(
                        eq,
                        xq,
                        gradient,
                        Some(reached),
                        AdoptionHistory::Fresh,
                        Some((Some(from_basin), reached)),
                        Some("homotop"),
                        hops
                    );
                    current = x.clone();
                    current_e = e;
                    gained = true;
                }
                if !gained {
                    break;
                }
            }
            polished_best = ledger.best;
        }
        // A stalled incumbent is reordered from its own packing: the
        // smaller label on the innermost sites, ranked by site energy and
        // refined by quenched exchanges. A stall is longer since the last
        // lowest than it took to reach it. A reorder spends at most the
        // stalled calls and half of what is left, and is followed by at
        // least as many calls of the walk, doubled after each try in a
        // row that leaves the lowest where it was. A lower ordering is
        // recorded but not adopted: a lower homotop of the wrong packing
        // would hold the walker in that packing. After the first try the
        // packing is a step of the walk's own moves, relaxed under one
        // well, so a try does not repeat the last one.
        let lowest_at = improvements.last().map_or(0, |improvement| improvement.1);
        let stalled_for = ledger.spent().saturating_sub(lowest_at);
        if cfg.homotop_reorder
            && polishes_unlike_pairs(cfg)
            && !escape_refused
            && !kernels.is_empty()
            && ledger.remaining() > 0
            && !ledger.target_reached()
            && ledger.best.is_finite()
            && ledger.spent() >= reorder_wait
            && lowest_at > 0
            && stalled_for > lowest_at
            && let Some(species) = cfg.species.as_deref()
            && let Some(best_state) = ledger.best_state.clone()
        {
            let start = ledger.spent();
            let mut side_rng = StdRng::seed_from_u64(
                reorder_tries
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(ledger.best.to_bits()),
            );
            let packing = if reorder_tries == 0 {
                best_state
            } else {
                let arm = side_rng.random_range(0..kernels.len());
                let mut trial = kernels[arm].propose_scaled(
                    best_state.view(),
                    cfg.temperature,
                    orient_scale,
                    &mut side_rng,
                );
                recentre(&mut trial, cfg.n_points);
                contain_trial(cfg, &mut trial, cfg.n_points);
                binary_geometry::label_blind(trial.view())
            };
            reorder_tries += 1;
            let sigma = cfg.species_sigma.as_deref();
            let placed = binary_geometry::place_smaller_inside(packing.view(), species, |label| {
                binary_geometry::label_radius(species, sigma, label)
            });
            struct Walk<'a> {
                ledger: &'a mut Ledger,
                relax: Relax<'a>,
                steps: usize,
                low: f64,
                low_at: usize,
            }
            impl binary_geometry::QuenchProbe for Walk<'_> {
                fn energy(&mut self, point: ArrayView1<f64>) -> Option<f64> {
                    if self.ledger.remaining() == 0 || self.ledger.stopped() {
                        return None;
                    }
                    let (value, _) = (self.relax)(self.ledger, point, 0);
                    value.is_finite().then_some(value)
                }

                fn quench(&mut self, point: ArrayView1<f64>) -> Option<(f64, Array1<f64>)> {
                    if self.ledger.remaining() == 0 || self.ledger.stopped() {
                        return None;
                    }
                    let (value, relaxed) = (self.relax)(self.ledger, point, self.steps);
                    if !value.is_finite() {
                        return None;
                    }
                    if value < self.low - 1e-9 {
                        self.low = value;
                        self.low_at = self.ledger.spent();
                    }
                    Some((value, relaxed))
                }
            }
            let mut side_ledger =
                Ledger::new(stalled_for.min(ledger.remaining().div_ceil(2)).max(1));
            let mut walk = Walk {
                ledger: &mut side_ledger,
                relax: &mut *relax,
                steps: cfg.relax_steps,
                low: f64::INFINITY,
                low_at: 0,
            };
            let found = binary_geometry::polish(placed, species, &mut walk);
            let found_at = start + walk.low_at;
            ledger.settle_child(&side_ledger, 0);
            if reorder_from != lowest_at {
                reorder_from = lowest_at;
                reorder_misses = 0;
            }
            let lowers = found
                .as_ref()
                .is_some_and(|(found_energy, _)| *found_energy < ledger.best - 1e-10);
            reorder_misses = if lowers {
                0
            } else {
                reorder_misses.saturating_add(1)
            };
            let backoff = 1usize << reorder_misses.saturating_sub(1).min(20);
            reorder_wait = ledger
                .spent()
                .saturating_add(side_ledger.spent().saturating_mul(backoff));
            if let Some((found_energy, found_state)) = found
                && found_energy < e - 1e-10
                && quench_is_sane(cfg, found_energy, found_state.view())
            {
                let found_gradient = grad.as_deref_mut().and_then(|gradient| {
                    gradient(ledger, found_state.view())
                        .filter(|values| answer_gradient_ok(cfg, values.view(), found_state.len()))
                });
                if answer_is_recordable(
                    cfg,
                    ledger,
                    found_energy,
                    found_state.view(),
                    false,
                    gradient_required,
                    found_gradient.is_some(),
                ) {
                    let improved = found_energy < ledger.best - 1e-10;
                    ledger.record(found_energy, found_state.view());
                    if improved && improvements.len() < 512 {
                        improvements.push((hops, found_at, bias.n_basins(), found_energy));
                    }
                } else {
                    unconverged_records += 1;
                }
            }
        }
        // The main walker stays put and its generator is not advanced.
        // After many patience windows with no new lowest minimum, the calls
        // that remain are spent on another cage the chain already quenched.
        // A chain that is still descending never enters, so its proposals
        // and its evaluation count stay what they were.
        let cage_patience = cfg
            .restart_patience
            .saturating_mul(RIGID_CAGE_WINDOWS)
            .max(1);
        if RIGID
            && !cage_walked
            && !kernels.is_empty()
            && ledger.spent().saturating_sub(charged_at_best) >= cage_patience
        {
            cage_walked = true;
            rigid_diag_note_shell();
            let shell_mark = ledger.spent();
            // Start from the walker itself. Touching the shared cage archive
            // here would change the later walk's destination.
            let key = rigid_cage_key(x.view(), cfg.n_points, cage_quantum);
            let (mut side_energy, mut side_state) = (e, x.clone());
            // A fresh generator, not a draw on the walker's.
            let mut side_rng = StdRng::seed_from_u64(
                (hops as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(key)
                    .wrapping_add(side_energy.to_bits()),
            );
            let side_scale = orient_scale;
            macro_rules! hop_side {
                ($rng:ident, $energy:ident, $state:ident) => {{
                    let mut going = false;
                    if ledger.remaining() > 0 && !ledger.stopped() && !ledger.target_reached() {
                        let arm = $rng.random_range(0..kernels.len());
                        let mut trial = kernels[arm].propose_scaled(
                            $state.view(),
                            cfg.temperature,
                            side_scale,
                            &mut $rng,
                        );
                        recentre(&mut trial, cfg.n_points);
                        contain_trial(cfg, &mut trial, cfg.n_points);
                        let (quenched, relaxed) = relax(ledger, trial.view(), cfg.relax_steps);
                        if quenched.is_finite() && relaxed.len() == $state.len() {
                            let reached = record_auxiliary_rigid(
                                cfg,
                                ledger,
                                &mut grad,
                                quenched,
                                relaxed.view(),
                            );
                            let rise = (quenched - $energy) / cfg.temperature.max(1e-12);
                            if rise <= 0.0 || $rng.random::<f64>() < (-rise).exp() {
                                $energy = quenched;
                                $state = relaxed;
                            }
                            going = !reached;
                        }
                    }
                    going
                }};
            }
            // The outer half turns about the core by three orientation
            // steps. A single-molecule move into a hollow quenches back
            // into the same cage; this turn does not.
            if !ledger.stopped() && ledger.remaining() > 0 && !ledger.target_reached() {
                let angle = match cfg.move_library {
                    MoveLibrary::RigidBody { rotate_step, .. } => RIGID_SHELL_STEPS * rotate_step,
                    _ => 0.0,
                };
                let mut turned: Option<(f64, Array1<f64>)> = None;
                if angle > 0.0 {
                    for axis in 0..3 {
                        if ledger.target_reached() || ledger.remaining() == 0 || ledger.stopped() {
                            break;
                        }
                        let trial = rigid_shell_turn(side_state.view(), cfg.n_points, axis, angle);
                        let (quenched, relaxed) = relax(ledger, trial.view(), cfg.relax_steps);
                        if quenched.is_finite() && relaxed.len() == side_state.len() {
                            let reached = record_auxiliary_rigid(
                                cfg,
                                ledger,
                                &mut grad,
                                quenched,
                                relaxed.view(),
                            );
                            if rigid_centres_clear(
                                relaxed.view(),
                                cfg.n_points,
                                0.5 * cfg.min_separation,
                            ) && turned.as_ref().is_none_or(|(held, _)| quenched < *held)
                            {
                                turned = Some((quenched, relaxed));
                            }
                            if reached {
                                break;
                            }
                        }
                    }
                }
                if !ledger.target_reached()
                    && let Some((energy, state)) = turned
                    && (energy - side_energy).abs() > 1.0e-3
                {
                    side_energy = energy;
                    side_state = state;
                    let twist_end = ledger.spent().saturating_add(cage_patience);
                    while ledger.spent() < twist_end
                        && !ledger.target_reached()
                        && hop_side!(side_rng, side_energy, side_state)
                    {}
                }
            }
            // The shell of the walker is one leave. When it comes up short,
            // walk a stored cage and turn that shell. The stored-cage turn
            // is what reaches the contact the walker's own shell does not.
            if !ledger.stopped() && ledger.remaining() > 0 && !ledger.target_reached() {
                cage_archive.offer_cage(e, x.view(), key);
                if let Some(best) = ledger.walker_state() {
                    cage_archive.offer_cage(
                        ledger.walker_best(),
                        best.view(),
                        rigid_cage_key(best.view(), cfg.n_points, cage_quantum),
                    );
                }
                if let Some((energy, state)) = cage_archive.escape_other_cage(key)
                    && state.len() == x.len()
                {
                    side_energy = energy;
                    side_state = state;
                }
                side_rng = StdRng::seed_from_u64(
                    (hops as u64)
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(key)
                        .wrapping_add(side_energy.to_bits()),
                );
                let stored_end = ledger.spent().saturating_add(cage_patience);
                let mut stored_hops = 0usize;
                while ledger.spent() < stored_end
                    && !ledger.target_reached()
                    && hop_side!(side_rng, side_energy, side_state)
                {
                    if stored_hops > 0
                        && stored_hops.is_multiple_of(crate::methods::rigid_quench::STAGNATION_HOPS)
                    {
                        let next_key =
                            rigid_cage_key(side_state.view(), cfg.n_points, cage_quantum);
                        if let Some((energy, state)) = cage_archive.escape_other_cage(next_key)
                            && state.len() == side_state.len()
                        {
                            side_energy = energy;
                            side_state = state;
                        }
                    }
                    stored_hops += 1;
                }
                if !ledger.stopped() && ledger.remaining() > 0 && !ledger.target_reached() {
                    let angle = match cfg.move_library {
                        MoveLibrary::RigidBody { rotate_step, .. } => {
                            RIGID_SHELL_STEPS * rotate_step
                        }
                        _ => 0.0,
                    };
                    let mut turned: Option<(f64, Array1<f64>)> = None;
                    if angle > 0.0 {
                        for axis in 0..3 {
                            if ledger.target_reached()
                                || ledger.remaining() == 0
                                || ledger.stopped()
                            {
                                break;
                            }
                            let trial =
                                rigid_shell_turn(side_state.view(), cfg.n_points, axis, angle);
                            let (quenched, relaxed) = relax(ledger, trial.view(), cfg.relax_steps);
                            if quenched.is_finite() && relaxed.len() == side_state.len() {
                                let reached = record_auxiliary_rigid(
                                    cfg,
                                    ledger,
                                    &mut grad,
                                    quenched,
                                    relaxed.view(),
                                );
                                if rigid_centres_clear(
                                    relaxed.view(),
                                    cfg.n_points,
                                    0.5 * cfg.min_separation,
                                ) && turned.as_ref().is_none_or(|(held, _)| quenched < *held)
                                {
                                    turned = Some((quenched, relaxed));
                                }
                                if reached {
                                    break;
                                }
                            }
                        }
                    }
                    if !ledger.target_reached()
                        && let Some((energy, state)) = turned
                        && (energy - side_energy).abs() > 1.0e-3
                    {
                        side_energy = energy;
                        side_state = state;
                        let twist_end = ledger.spent().saturating_add(cage_patience);
                        while ledger.spent() < twist_end
                            && !ledger.target_reached()
                            && hop_side!(side_rng, side_energy, side_state)
                        {
                        }
                    }
                }
            }
            if ledger.target_reached() {
                break HopStop::Target;
            }
            // The calls just spent are not a new lowest of the main chain.
            // Leaving them on the quiet clock would start the later walk
            // before the main chain has actually stalled.
            let shell_spent = ledger.spent().saturating_sub(shell_mark);
            charged_at_best = charged_at_best.saturating_add(shell_spent);
            if let Some(book) = stall_book.as_mut() {
                book.charged_at_archive_best =
                    book.charged_at_archive_best.saturating_add(shell_spent);
            }
        }
        // The shell turn above is the early leave. A longer walk on a stored
        // cage is what reaches the minimum when the shell lands short of it,
        // and it waits out a longer quiet stretch so a chain that is still
        // descending is not spent here.
        let archive_patience = cfg
            .restart_patience
            .saturating_mul(RIGID_CAGE_WINDOWS.saturating_mul(4))
            .max(1);
        let archive_due = RIGID
            && !archive_walked
            && !kernels.is_empty()
            && stall_book
                .as_ref()
                .is_some_and(|book| rigid_archive_due(book, archive_patience, ledger.spent()));
        if archive_due {
            archive_walked = true;
            let propose: fn(&ClusterMove, ArrayView1<f64>, f64, f64, &mut StdRng) -> Array1<f64> =
                ClusterMove::propose_scaled;
            let archive_end = ledger.spent().saturating_add(archive_patience);
            stall_bridge::walk_armed_rigid_archive(
                cfg,
                ledger,
                relax,
                &mut grad,
                &mut cage_archive,
                &kernels,
                propose,
                e,
                x.view(),
                hops,
                cage_quantum,
                orient_scale,
                new_lowest,
                archive_end,
            );
            if ledger.target_reached() {
                break HopStop::Target;
            }
        }
        if RIGID && crate::methods::rigid_quench::stalled(hops, hops_at_lowest) {
            // The stop target is never read here, and no cluster is drawn.
            // The walker moves to the lowest minimum the main chain quenched
            // that is neither its own nor a recent stall destination. An
            // auxiliary minimum is not offered: escaping to it is what moves
            // the chain off the walk that found the reference.
            hops_at_lowest = hops;
            if let Some(state) = ledger.walker_state() {
                stall_archive.offer(ledger.walker_best(), state.view());
            }
            if let Some((energy, state)) = stall_archive.escape(e)
                && state.len() == x.len()
            {
                let gradient = grad.as_deref_mut().and_then(|g| g(ledger, state.view()));
                let ok = gradient
                    .as_ref()
                    .is_some_and(|values| answer_gradient_ok(cfg, values.view(), state.len()));
                e = energy;
                x = state;
                current_validation_gradient = gradient.filter(|_| ok);
            }
            // Translation, rotation and cycle reversal leave the oxygen cage
            // where it is. After a thousand hops with no new lowest minimum,
            // the proposals that follow move one molecule onto a missing contact.
            if matches!(
                cfg.move_library,
                MoveLibrary::RigidBody { relocate: true, .. }
            ) {
                cage_edit = true;
            }
        }
        if cfg.improvement_rewards
            && hops.saturating_sub(hops_at_lowest)
                >= crate::catalog::molecular::WATER_BASIN_STALL_HOPS
            && hops.saturating_sub(last_basin_restart)
                >= crate::catalog::molecular::WATER_BASIN_STALL_HOPS
        {
            // The proposals have stopped lowering the best. Leave from
            // another stored minimum instead of the basin the chain is in.
            last_basin_restart = hops;
            if let Some(state) = ledger.walker_state() {
                stall_archive.offer(ledger.walker_best(), state.view());
            }
            if let Some((energy, state)) = stall_archive.escape(e)
                && state.len() == x.len()
            {
                let gradient = grad.as_deref_mut().and_then(|g| g(ledger, state.view()));
                let ok = gradient
                    .as_ref()
                    .is_some_and(|values| answer_gradient_ok(cfg, values.view(), state.len()));
                e = energy;
                x = state;
                current_validation_gradient = gradient.filter(|_| ok);
                basin_hold = crate::catalog::molecular::WATER_BASIN_HOLD;
            }
        }
        // A walk that has gone longer without a lower minimum than it took
        // to reach the one it holds, and longer than twice its longest
        // productive stretch, is stalled the way a fresh start would not
        // be. The branch is that fresh start, on its own ledger slice and
        // generator; the walk does not see it. Its clocks count only its
        // own calls, so after a branch it continues as if the branch had
        // not run. A branch at or below the stop target ends the run; a
        // lower minimum short of it is recorded when the walk ends.
        if cfg.branch_on_stall
            && !RIGID
            && hops > 0
            && x.len() == 3 * n
            && ledger.best.is_finite()
            && !ledger
                .target()
                .is_some_and(|target| crate::energy_hits(ledger.best, target, 1e-3))
            && !ledger.target_reached()
        {
            let walked = ledger
                .spent()
                .saturating_sub(branch_spent)
                .saturating_sub(observed_basis_spent);
            if ledger.best < branch_seen - BRANCH_LOWER * ledger.best.abs().max(1.0) {
                branch_gap = branch_gap.max(walked.saturating_sub(branch_low_at));
                branch_seen = ledger.best;
                branch_low_at = walked;
                branch_records = branch_records.saturating_add(1);
            }
            let floor = cfg.restart_patience.max(1);
            let patience = branch_low_at.max(branch_gap.saturating_mul(2)).max(floor);
            let walk_longest = branch_gap.max(branch_low_at).max(floor);
            let room = ledger.remaining();
            if walked.saturating_sub(branch_low_at) > patience
                && walked >= branch_wait
                && room > walk_longest
                && branch_spent.saturating_mul(20) < walked
            {
                branch_draws += 1;
                let mut branch_rng = StdRng::seed_from_u64(
                    branch_draws
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(ledger.best.to_bits()),
                );
                let fresh = random_cluster_in_radius(
                    n,
                    cfg.start_radius(),
                    cfg.min_separation,
                    &mut branch_rng,
                );
                let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                let mut branch = Ledger::with_stop(room, flag.clone());
                if let Some(target) = ledger.target() {
                    branch.stop_below(target);
                }
                // The inner search binds its own flag on this thread, so the
                // caller's stop is carried in by hand.
                let outer_stop = crate::caller_stop::bound();
                let walker_best = ledger.best;
                let ends = &branch_ends;
                let mut low = f64::INFINITY;
                let mut low_at = 0usize;
                let mut repeated = false;
                let mut branch_lows = 0usize;
                // The branch stops once it has gone longer without a lower
                // quench than it took to reach its lowest, or as soon as that
                // lowest is a minimum the walker holds or an earlier branch
                // stalled in: from there it repeats a descent already paid for.
                let mut paced = |inner: &mut Ledger, point: ArrayView1<f64>, steps: usize| {
                    let out = relax(inner, point, steps);
                    if out.0 < low - BRANCH_LOWER * out.0.abs().max(1.0) {
                        low = out.0;
                        low_at = inner.spent();
                        branch_lows = branch_lows.saturating_add(1);
                        let same = |end: f64| (low - end).abs() <= BRANCH_SAME * end.abs().max(1.0);
                        repeated = same(walker_best) || ends.iter().any(|&end| same(end));
                    }
                    let quiet = inner.spent().saturating_sub(low_at);
                    let below_walk_rate = branch_records > 0
                        && branch_lows > 0
                        && inner.spent() > floor
                        && (branch_lows as u128) * (walked.max(1) as u128)
                            < (branch_records as u128) * (inner.spent().max(1) as u128);
                    if repeated
                        || below_walk_rate
                        || quiet > low_at.max(floor)
                        || outer_stop
                            .as_ref()
                            .is_some_and(|stop| stop.load(std::sync::atomic::Ordering::Relaxed))
                    {
                        flag.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    out
                };
                let mut inner_cfg = cfg.clone();
                inner_cfg.branch_on_stall = false;
                inner_cfg.target_energy = None;
                // The parent already quenched the generic packing catalogue.
                // The branch keeps the lattice move and skips a second catalogue.
                inner_cfg.suppress_generic_packings = true;
                let before = ledger.spent();
                let ran = run_with_gradient(
                    &inner_cfg,
                    fresh.view(),
                    &mut branch,
                    &mut paced,
                    grad.as_deref_mut(),
                    &mut branch_rng,
                );
                ledger.settle_child(&branch, 0);
                if branch.best.is_finite() && branch_ends.len() < BRANCH_ENDS {
                    branch_ends.push(branch.best);
                }
                let held_below = branch_held
                    .as_ref()
                    .map_or(ledger.best, |(held, _, _, _, _)| held.min(ledger.best));
                if ran.is_ok()
                    && branch.best < held_below - 1e-10
                    && let Some(state) = branch.best_state.clone()
                    && state.len() == x.len()
                    && quench_is_sane(cfg, branch.best, state.view())
                {
                    let energy = branch.best;
                    let found_at = before
                        + branch
                            .encounters()
                            .iter()
                            .rev()
                            .find(|(_, value)| *value == energy)
                            .map_or(branch.spent(), |(at, _)| *at);
                    let certified = grad.as_deref_mut().map(|gradient| {
                        gradient(ledger, state.view()).is_some_and(|values| {
                            answer_gradient_ok(cfg, values.view(), state.len())
                        })
                    });
                    if certified == Some(false) {
                        unconverged_records += 1;
                    } else if ledger.below_target(energy) {
                        ledger.record(energy, state.view());
                        if improvements.len() < 512 {
                            improvements.push((hops, found_at, bias.n_basins(), energy));
                        }
                    } else {
                        branch_held = Some((energy, state, found_at, hops, bias.n_basins()));
                    }
                }
                let cost = ledger.spent().saturating_sub(before);
                branch_spent = branch_spent.saturating_add(cost);
                charged_at_best = charged_at_best.saturating_add(cost);
                last_polish_spent = last_polish_spent.saturating_add(cost);
                next_reoccupy = next_reoccupy.saturating_add(cost);
                reorder_wait = reorder_wait.saturating_add(cost);
                branch_wait = walked.saturating_add(cost);
                if std::env::var("ANNEAL_BRANCH_TRACE").is_ok() {
                    eprintln!(
                        "BRANCH hop {hops} at {before} cost {cost} best {:.6} walker {:.6} aside {branch_spent}",
                        branch.best, ledger.best
                    );
                }
            }
        }
        // The reoccupation move runs inside the chain and charges the
        // ledger directly; its result enters the same adoption path as an
        // external proposal.
        let mut internal_action: Option<CheckpointAction> = None;
        if let Some(lattice) = cfg.reoccupy.as_ref()
            && hops > 0
            && ledger.spent() >= next_reoccupy
        {
            next_reoccupy = ledger.spent().saturating_add(cfg.reoccupy_interval.max(1));
            let rebuilt = crate::methods::lattice_search::reoccupy(lattice, ledger, x.view());
            let (energy, relaxed) = relax(ledger, rebuilt.view(), cfg.relax_steps);
            if energy.is_finite() && energy < e - 1e-9 && relaxed.len() == x.len() {
                internal_action = Some(CheckpointAction::ExternalAdopt {
                    state: relaxed,
                    action: "reoccupy".to_owned(),
                    external_calls: 0,
                });
            }
        }
        // A fresh cluster on this clock returns to the Mackay icosahedron
        // (Doye, J. Chem. Phys. 111, 8417 (1999)). When the climb is on,
        // the same clock is one directed leave, not that redraw. The hop
        // patience is thousands of hops and does not fall inside a paper
        // force budget, so this call plateau is the leave that runs.
        let call_due = hops > 0
            && ledger.spent().saturating_sub(charged_at_best) >= cfg.restart_patience.max(1);
        let mut directed_leave = false;
        if cfg.general_collective
            && !RIGID
            && call_due
            && internal_action.is_none()
            && collective.stride() <= 16
        {
            let mut best_plane: Option<(f64, Array1<f64>)> = None;
            for _ in 0..4 {
                if ledger.remaining() == 0 {
                    break;
                }
                let trial = moves::plane_rearrangement(x.view(), x.len() / 3, rng);
                let (energy, relaxed) = relax(ledger, trial.view(), cfg.relax_steps);
                if energy.is_finite()
                    && relaxed.len() == x.len()
                    && quench_is_sane(cfg, energy, relaxed.view())
                    && best_plane.as_ref().is_none_or(|(held, _)| energy < *held)
                {
                    best_plane = Some((energy, relaxed));
                }
            }
            if let Some((energy, relaxed)) = best_plane {
                let recorded = energy < ledger.best - 1e-6;
                if recorded {
                    ledger.record(energy, relaxed.view());
                }
                // A cut that loses to the chain must not replace it. That
                // spends the plateau on a worse basin. The chain moves only
                // when the quenched cut beats the incumbent.
                if energy < e {
                    collective.observe(true, recorded);
                    x = relaxed;
                    e = energy;
                    here = None;
                    soft_cache = None;
                    current_validation_gradient = None;
                } else {
                    collective.observe(false, recorded);
                }
            } else {
                collective.observe(false, false);
            }
        }
        if internal_action.is_none()
            && cfg.restart_on_stall
            && !cfg.escape_on_stall
            && !RIGID
            && call_due
        {
            let fresh = cfg.scaled_liquid_start(x.len() / 3, rng);
            let (energy, relaxed) = relax(ledger, fresh.view(), cfg.relax_steps);
            charged_at_best = ledger.spent();
            best_seen = ledger.best;
            if energy.is_finite() && relaxed.len() == x.len() {
                internal_action = Some(CheckpointAction::ExternalAdopt {
                    state: relaxed,
                    action: "restart".to_owned(),
                    external_calls: 0,
                });
            }
        }
        let leave_due = internal_action.is_none() && cfg.escape_on_stall && call_due;
        if leave_due {
            if !cfg.retry_noop_stall_leave {
                charged_at_best = ledger.spent();
            }
            directed_leave = true;
            if cfg.plateau_heat {
                heat = (heat * 2.0).min(PLATEAU_HEAT_CAP);
            }
        }
        let due_interval = match (checkpoint_interval, next_checkpoint) {
            (Some(interval), Some(threshold))
                if hops > checkpoint_hops && ledger.spent() >= threshold =>
            {
                Some(interval)
            }
            _ => None,
        };
        if let Some(mut checkpoint_action) = internal_action.take().or_else(|| {
            due_interval.map(|interval| {
                let snapshot = ChainCheckpoint {
                    current_state: x.view(),
                    current_energy: e,
                    current_gradient: current_validation_gradient.as_ref().map(|g| g.view()),
                    best_state: ledger.best_state.as_ref().map(|state| state.view()),
                    best_energy: ledger.best,
                    quench_boundaries: &ledger.quench_boundaries[checkpoint_quench_start..],
                    accepted_transitions: &accepted_transitions[checkpoint_transition_start..],
                    charged: ledger.charged(),
                    remaining: ledger.remaining(),
                    hops,
                    bias: Some(&bias),
                };
                let checkpoint_action = checkpoint(snapshot);
                checkpoint_hops = hops;
                checkpoint_quench_start = ledger.quench_boundaries.len();
                checkpoint_transition_start = accepted_transitions.len();
                next_checkpoint = ledger
                    .spent()
                    .checked_div(interval)
                    .and_then(|completed| completed.checked_add(1))
                    .and_then(|next| next.checked_mul(interval));
                checkpoint_action
            })
        }) {
            while let CheckpointAction::WithBiasUpdates { updates, action } = checkpoint_action {
                for update in updates {
                    update.apply(
                        &mut bias,
                        cfg.temperature,
                        &mut shared_deposits,
                        &mut gossip_rounds,
                    );
                }
                checkpoint_action = *action;
            }
            if let CheckpointAction::Retire { reason } = checkpoint_action {
                break HopStop::Retired { reason };
            }
            let diagnostic_quench =
                matches!(&checkpoint_action, CheckpointAction::ProbeProposal { .. });
            let proposal = match checkpoint_action {
                CheckpointAction::Continue => None,
                CheckpointAction::Retire { .. } => unreachable!("retire breaks before this match"),
                CheckpointAction::WithBiasUpdates { .. } => {
                    unreachable!("bias wrappers are applied before the state action")
                }
                CheckpointAction::DepositRemote { states } => {
                    for remote in &states {
                        if remote.len() == x.len() {
                            bias.deposit_scaled_n(
                                bias.cv(remote.view()).view(),
                                cfg.temperature,
                                1.0,
                                1,
                            );
                        }
                    }
                    None
                }
                CheckpointAction::MergeBias {
                    wells,
                    weight,
                    complete,
                } => {
                    BiasUpdate::MergeWells {
                        wells,
                        weight,
                        complete,
                    }
                    .apply(
                        &mut bias,
                        cfg.temperature,
                        &mut shared_deposits,
                        &mut gossip_rounds,
                    );
                    None
                }
                CheckpointAction::DepositDescriptors { deposits, weight } => {
                    BiasUpdate::DepositDescriptors { deposits, weight }.apply(
                        &mut bias,
                        cfg.temperature,
                        &mut shared_deposits,
                        &mut gossip_rounds,
                    );
                    None
                }
                CheckpointAction::BoundaryProposal { state, action } => {
                    // The boundary start is the Leave. Re-walking from
                    // the live well is a function of the occupied
                    // tangent and quenches back onto the occupied family.
                    Some((state, action, true))
                }
                CheckpointAction::ProbeProposal { state, action } => Some((state, action, false)),
                CheckpointAction::ExternalWork { external_calls } => {
                    ledger.with_charge_name(ChargeName::Quench, |ledger| {
                        ledger.charge_many(external_calls);
                    });
                    None
                }
                CheckpointAction::ExternalProposal {
                    state,
                    action,
                    external_calls,
                } => {
                    if ledger.with_charge_name(ChargeName::Quench, |ledger| {
                        ledger.charge_many(external_calls)
                    }) {
                        Some((state, action, false))
                    } else {
                        // The engine's own work drained the budget; the
                        // proposal is unaffordable and the debt stands.
                        None
                    }
                }
                CheckpointAction::ExternalAdopt {
                    state,
                    action,
                    external_calls,
                } => {
                    if ledger.with_charge_name(ChargeName::Quench, |ledger| {
                        ledger.charge_many(external_calls)
                    }) {
                        Some((state, action, true))
                    } else {
                        None
                    }
                }
            };
            if let Some((state, action, adopt)) = proposal {
                assert_eq!(
                    state.len(),
                    x.len(),
                    "boundary proposal must match the live Cartesian state"
                );
                let from_energy = e;
                let from_state = x.clone();
                let mut from_gradient = current_validation_gradient.clone();
                let published_prize = action == "catalog_incumbent";
                let soap_push = action == "soap_push";
                if from_gradient.is_none() && (published_prize || soap_push || !adopt) {
                    from_gradient = grad.as_deref_mut().and_then(|g| {
                        g(ledger, from_state.view()).filter(|values| {
                            answer_gradient_ok(cfg, values.view(), from_state.len())
                        })
                    });
                }
                let leave_action = crate::catalog::is_occupancy_leave_action(&action);
                let references = if leave_action {
                    // The well being left is a cell of the packing being
                    // left, and the accept needs the cloud those cells chain
                    // into, not one representative of it.
                    if let Some(here) = from_state.as_slice() {
                        crate::catalog::remember_packing_reference(here);
                    }
                    crate::catalog::packing_references()
                } else {
                    Vec::new()
                };
                // OtherFamily is a catalog draw. Ridge is APE: classify
                // local environments, seed a dimer on a highlighted
                // atom, climb under an energy ceiling. An offered
                // residual is the seed when the checkpoint moved.
                let quenched = if diagnostic_quench {
                    let mut scope = ledger.diagnostic_scope();
                    relax(&mut scope, state.view(), cfg.relax_steps)
                } else if action == "catalog_ridge" {
                    let atoms = from_state.len() / 3;
                    let depth = from_energy.abs() / atoms.max(1) as f64;
                    let ceiling = from_energy + crate::known_basin::LEAVE_WALK_CLIMB * depth;
                    let offered = state
                        .iter()
                        .zip(from_state.iter())
                        .any(|(a, b)| (a - b).abs() > 1e-12);
                    let seed = if offered {
                        state.clone()
                    } else {
                        let queue = from_state
                            .as_slice()
                            .map(crate::catalog::ape_highlight_queue)
                            .unwrap_or_default();
                        let atom = crate::known_basin::take_leave_cover().unwrap_or(0);
                        let atom = if queue.iter().any(|(held, _)| *held == atom) {
                            atom
                        } else {
                            queue.first().map(|(held, _)| *held).unwrap_or(0)
                        };
                        from_state.as_slice().map_or_else(
                            || from_state.to_owned(),
                            |here| {
                                Array1::from(crate::catalog::ape_local_seed(
                                    here,
                                    atom,
                                    cfg.escape_amplitude.max(0.2),
                                    hops,
                                ))
                            },
                        )
                    };
                    if let Some(g) = grad.as_deref_mut() {
                        let act = crate::methods::activation::Activation {
                            step: cfg.escape_amplitude.max(0.15),
                            max_steps: cfg.escape_max_climb.max(48),
                            overshoot: cfg.escape_overshoot.max(1.0),
                            detected_symmetry: cfg.detected_symmetry,
                            ..crate::methods::activation::Activation::default()
                        };
                        crate::methods::activation::activate_from_origin(
                            seed.view(),
                            from_state.view(),
                            |y| {
                                let (energy, _) = relax(ledger, y, 0);
                                if energy.is_finite() && energy <= ceiling {
                                    g(ledger, y)
                                } else {
                                    None
                                }
                            },
                            &act,
                        )
                        .and_then(|o| {
                            if !o.crossed {
                                return None;
                            }
                            let (rise, _) = relax(ledger, o.state.view(), 0);
                            if !(rise.is_finite() && rise <= ceiling) {
                                return None;
                            }
                            let quenched = relax(ledger, o.state.view(), cfg.relax_steps);
                            let left = from_state
                                .as_slice()
                                .zip(quenched.1.as_slice())
                                .is_some_and(|(origin, trial)| {
                                    crate::catalog::leaves_packing(origin, trial, &references)
                                });
                            if left {
                                Some(quenched)
                            } else if o.state.as_slice().is_some_and(|overshoot| {
                                crate::catalog::occupied_unseen_share(overshoot) > 0.0
                            }) {
                                // Quench is the occupied packing projector.
                                // Unseen local classes on the overshoot are
                                // the Leave. The destination packing is not
                                // a target.
                                Some(relax(ledger, o.state.view(), 0))
                            } else {
                                None
                            }
                        })
                    } else {
                        None
                    }
                    .unwrap_or_else(|| relax(ledger, from_state.view(), 0))
                } else if action == "soap_push" {
                    // Off the occupied packing mean, then follow the
                    // ridge until the mode force flips. A quench of the
                    // SOAP step alone is the occupied packing projector.
                    if let Some(g) = grad.as_deref_mut() {
                        let act = crate::methods::activation::Activation {
                            step: cfg.escape_amplitude.max(0.15),
                            max_steps: cfg.escape_max_climb.max(16),
                            overshoot: cfg.escape_overshoot.max(1.0),
                            detected_symmetry: cfg.detected_symmetry,
                            ..crate::methods::activation::Activation::default()
                        };
                        crate::methods::activation::activate(
                            state.view(),
                            |y| g(ledger, y),
                            &act,
                            1.0,
                        )
                        .and_then(|o| {
                            if !o.crossed {
                                return None;
                            }
                            let quenched = relax(ledger, o.state.view(), cfg.relax_steps);
                            let home = from_state
                                .as_slice()
                                .zip(quenched.1.as_slice())
                                .is_some_and(|(origin, trial)| {
                                    !crate::catalog::leaves_packing(
                                        origin,
                                        trial,
                                        &crate::catalog::packing_references(),
                                    )
                                });
                            if home {
                                Some(relax(ledger, o.state.view(), 0))
                            } else {
                                Some(quenched)
                            }
                        })
                    } else {
                        None
                    }
                    .unwrap_or_else(|| relax(ledger, state.view(), 0))
                } else {
                    relax(ledger, state.view(), cfg.relax_steps)
                };
                let (mut candidate_energy, mut candidate) = if leave_action {
                    crate::known_basin::with_disarmed(|| {
                        relax(ledger, quenched.1.view(), cfg.relax_steps)
                    })
                } else {
                    quenched
                };
                let left_packing = |trial: &Array1<f64>| {
                    from_state
                        .as_slice()
                        .zip(trial.as_slice())
                        .is_some_and(|(origin, trial)| {
                            crate::catalog::leaves_packing(origin, trial, &references)
                        })
                };
                // SEAKMC: several searches in the active volume, then
                // flush. The first quench is the offered start. Further
                // starts are packing leftovers restricted to the atoms
                // that carry \(\|h_i-\mu\|\), compacted then polished.
                // Unused starts are discarded. This is not Xu confidence
                // and not a campaign stop.
                if leave_action
                    && !left_packing(&candidate)
                    && let Some((energy, landed, _)) = crate::known_basin::leave_av_walk(
                        from_state.view(),
                        cfg.neighbour_cutoff,
                        crate::known_basin::LEAVE_WALK_HOPS,
                        from_energy,
                        rng,
                        |trial| relax(ledger, trial, cfg.relax_steps),
                    )
                {
                    candidate_energy = energy;
                    candidate = landed;
                }
                let novel = candidate
                    .as_slice()
                    .is_some_and(|trial| crate::catalog::occupied_unseen_share(trial) > 0.0);
                let walked_off = leave_action && (left_packing(&candidate) || novel);
                if leave_action {
                    if let Some(trial) = candidate.as_slice() {
                        let mut book = crate::catalog::PackingBook::default();
                        if let Some(origin) = from_state.as_slice() {
                            book.observe(origin);
                        }
                        if let Some(histogram) = book.histogram(trial) {
                            crate::catalog::observe_leave(
                                &histogram,
                                candidate_energy,
                                None,
                                walked_off,
                            );
                        }
                    }
                    crate::catalog::credit_action(
                        crate::catalog::ACTION_LEAVE,
                        walked_off || candidate_energy < from_energy - 1e-6,
                    );
                }
                let (proposal_energy, proposal_state) = (candidate_energy, candidate);
                #[cfg(not(feature = "featomic"))]
                let walked_off = walked_off || leave_action;
                let leave = crate::catalog::occupancy_leave_adopt(&action, walked_off);
                if leave == Some(crate::catalog::OccupancyLeaveAdopt::Refuse) {
                    hops += 1;
                    continue;
                }
                if leave_action
                    && walked_off
                    && let Some(installed) = proposal_state.as_slice()
                {
                    crate::catalog::remember_packing_reference(installed);
                }
                if leave == Some(crate::catalog::OccupancyLeaveAdopt::HoleStep) {
                    // Zero descent steps: the chain takes the hole geometry
                    // itself, so what it needs is that geometry's energy. A
                    // relaxed energy carried onto the unrelaxed coordinates
                    // biases every later Metropolis test in the chain.
                    let (hole_energy, hole_state) = relax(ledger, state.view(), 0);
                    if !quench_is_sane(cfg, hole_energy, hole_state.view()) {
                        // An exhausted budget answers with an infinite
                        // energy. Moving the chain onto that would accept
                        // every later trial, so the Leave fails instead.
                        continue;
                    }
                    hops += 1;
                    let hole_gradient = record_quenched_answer(
                        cfg,
                        ledger,
                        &mut grad,
                        hole_energy,
                        hole_state.view(),
                        &mut unconverged_records,
                    );
                    let reached = identity.basin_of(hole_state.view());
                    let from = here.unwrap_or_else(|| identity.basin_of(from_state.view()));
                    adopt_minimum!(
                        hole_energy,
                        hole_state,
                        hole_gradient,
                        Some(reached),
                        AdoptionHistory::Fresh,
                        Some((Some(from), reached)),
                        None,
                        hops
                    );
                    accepted += 1;
                    bias.deposit(x.view(), cfg.temperature);
                    accepted_transitions.push(AcceptedTransition {
                        hop: hops,
                        action,
                        from_energy,
                        to_energy: hole_energy,
                        from_state,
                        from_gradient,
                        to_state: x.clone(),
                        to_gradient: current_validation_gradient.clone(),
                        validated: current_validation_gradient.is_some(),
                        adopted: true,
                    });
                    continue;
                }
                let adopt = match leave {
                    Some(crate::catalog::OccupancyLeaveAdopt::Quench) => true,
                    Some(crate::catalog::OccupancyLeaveAdopt::HoleStep) => {
                        unreachable!("hole-step leave relocates before the quench path")
                    }
                    Some(crate::catalog::OccupancyLeaveAdopt::Refuse) => {
                        unreachable!("same-family leave is refused before the quench path")
                    }
                    None => adopt,
                };
                let proposal_sane = quench_is_sane(cfg, proposal_energy, proposal_state.view());
                let gradient_required = grad.is_some();
                let validation_gradient = if proposal_sane {
                    grad.as_deref_mut().and_then(|g| {
                        g(ledger, proposal_state.view()).filter(|values| {
                            answer_gradient_ok(cfg, values.view(), proposal_state.len())
                        })
                    })
                } else {
                    None
                };
                // A published catalog prize is already a validated
                // minimum. Mid-hop from_gradient is often missing, and
                // that gate left every hear of Marks on the ico chain.
                let recordable = proposal_sane
                    && (published_prize
                        || soap_push
                        || !gradient_required
                        || from_gradient.is_some())
                    && (published_prize
                        || soap_push
                        || !gradient_required
                        || validation_gradient.is_some());
                // Catalog hearing relocates one chain; it does not swap a
                // pair of replica states. This receiving-field Metropolis
                // filter is a global-search heuristic, not an equilibrium
                // witness: catalog selection need not be symmetric, and the
                // rule has neither proposal-density nor sender-field terms.
                // Its utility is measured by ensemble discovery and retained
                // search diversity, not by the number of copied minima.
                let exchange_accept = if published_prize && cfg.exchange_metropolis && proposal_sane
                {
                    let v_here = bias.potential(bias.cv(from_state.view()).view());
                    let v_there = bias.potential(bias.cv(proposal_state.view()).view());
                    let d = ((proposal_energy + v_there) - (from_energy + v_here))
                        / cfg.temperature.max(1e-12);
                    d <= 0.0 || rng.random::<f64>() < portable_exp(-d)
                } else {
                    true
                };
                if published_prize && !exchange_accept {
                    exchanges_refused += 1;
                }
                // The call-plateau redraw. Name the plateau being left first,
                // honouring a zero capacity, then refuse a quench that falls
                // onto any minimum this rung holds.
                let restart_home = if action == "restart"
                    && cfg.tabu_on_stall
                    && effective_keying(cfg) == Keying::Distances
                {
                    quarantine_geometry(
                        &mut shelf,
                        bias.cv(from_state.view()),
                        from_energy,
                        cfg.escape_epsilon,
                        cfg.tabu_capacity,
                    );
                    !shelf.is_empty()
                        && shelf_holds(
                            &shelf,
                            bias.cv(proposal_state.view()).view(),
                            proposal_energy,
                            cfg.escape_epsilon,
                        )
                } else {
                    false
                };
                if restart_home {
                    tabu_hits += 1;
                }
                let adopt = gate_restart_adoption(adopt, exchange_accept, restart_home);
                if recordable {
                    // A validated discovery belongs to the answer even when
                    // the live chain does not adopt the diagnostic endpoint.
                    let improved = proposal_energy < ledger.best - STRICT_IMPROVEMENT;
                    ledger.record(proposal_energy, proposal_state.view());
                    if adopt {
                        hops += 1;
                        let reached = identity.basin_of(proposal_state.view());
                        let from = here.unwrap_or_else(|| identity.basin_of(from_state.view()));
                        adopt_minimum!(
                            proposal_energy,
                            proposal_state.clone(),
                            validation_gradient.clone(),
                            Some(reached),
                            AdoptionHistory::Fresh,
                            Some((Some(from), reached)),
                            None,
                            hops
                        );
                        accepted += 1;
                        bias.deposit(x.view(), cfg.temperature);
                    }
                    if improved && improvements.len() < 512 {
                        improvements.push((hops, ledger.spent(), bias.n_basins(), proposal_energy));
                    }
                    accepted_transitions.push(AcceptedTransition {
                        hop: hops,
                        action,
                        from_energy,
                        to_energy: proposal_energy,
                        from_state,
                        from_gradient,
                        to_state: proposal_state,
                        to_gradient: validation_gradient,
                        validated: true,
                        adopted: adopt,
                    });
                } else if adopt {
                    unconverged_records += 1;
                    bias.deposit(x.view(), cfg.temperature);
                } else if action == "probe" {
                    // Failed diagnostics are part of the probe denominator.
                    // They carry no validated destination and cannot move the
                    // live chain or certify that its region is exhausted.
                    accepted_transitions.push(AcceptedTransition {
                        hop: hops,
                        action,
                        from_energy,
                        to_energy: proposal_energy,
                        from_state,
                        from_gradient,
                        to_state: proposal_state,
                        to_gradient: validation_gradient,
                        validated: false,
                        adopted: false,
                    });
                }
            }
        }
        if ledger.remaining() == 0 {
            break HopStop::of_closed(ledger);
        }
        // An adoption above can take the last hop the cap allows.
        if !hop_room(hops) {
            break HopStop::MaxHops;
        }
        let continuous_symmetry_due = match cfg.continuous_symmetry {
            ContinuousSymmetry::Off => false,
            ContinuousSymmetry::Inversion { interval }
            | ContinuousSymmetry::Measure { interval, .. } => {
                let quench_index = 1usize
                    .saturating_add(hops)
                    .saturating_add(continuous_symmetry_quenches);
                quench_index.is_multiple_of(interval)
            }
        };
        if continuous_symmetry_due && let Some(classes) = continuous_symmetry_classes.as_deref() {
            continuous_symmetry_attempts += 1;
            let projection = match cfg.continuous_symmetry {
                ContinuousSymmetry::Inversion { .. } => {
                    crate::continuous_symmetry::project_inversion(x.view(), classes)
                        .map(|projected| projected.coordinates)
                }
                ContinuousSymmetry::Measure { .. } => {
                    if !new_incumbent {
                        None
                    } else {
                        new_incumbent = false;
                        crate::csm::propose_for(cfg.detected_symmetry, x.view(), classes)
                            .map(|projected| projected.coordinates)
                    }
                }
                ContinuousSymmetry::Off => None,
            };
            let symmetry_action = match cfg.continuous_symmetry {
                ContinuousSymmetry::Measure { .. } => "continuous-symmetry-csm",
                _ => "continuous-symmetry-ci",
            };
            if let Some(projection) = projection {
                continuous_symmetry_quenches += 1;
                let from_energy = e;
                let from_state = x.clone();
                let from_gradient = current_validation_gradient.clone();
                let (candidate_energy, candidate) =
                    relax(ledger, projection.view(), cfg.relax_steps);
                let candidate_sane = quench_is_sane(cfg, candidate_energy, candidate.view());
                let gradient_required = grad.is_some();
                let candidate_gradient = candidate_sane.then(|| {
                    grad.as_deref_mut().and_then(|gradient| {
                        gradient(ledger, candidate.view()).filter(|values| {
                            answer_gradient_ok(cfg, values.view(), candidate.len())
                        })
                    })
                });
                let candidate_gradient = candidate_gradient.flatten();
                let recordable = answer_is_recordable(
                    cfg,
                    ledger,
                    candidate_energy,
                    candidate.view(),
                    false,
                    gradient_required,
                    candidate_gradient.is_some(),
                );
                let improved = recordable && candidate_energy < ledger.best - STRICT_IMPROVEMENT;
                if recordable {
                    ledger.record(candidate_energy, candidate.view());
                } else {
                    unconverged_records += 1;
                }
                let adopted = recordable && candidate_energy < e - STRICT_IMPROVEMENT;
                if recordable {
                    ledger.mark_last_recorded(adopted);
                }
                if adopted {
                    continuous_symmetry_gain += e - candidate_energy;
                    let from_basin = here.unwrap_or_else(|| identity.basin_of(x.view()));
                    let reached = identity.basin_of(candidate.view());
                    adopt_minimum!(
                        candidate_energy,
                        candidate.clone(),
                        candidate_gradient.clone(),
                        Some(reached),
                        AdoptionHistory::Fresh,
                        Some((Some(from_basin), reached)),
                        None,
                        hops
                    );
                    soft_cache = None;
                    basin_entry = None;
                    quiet = 0;
                    if improved && improvements.len() < 512 {
                        improvements.push((
                            hops,
                            ledger.spent(),
                            bias.n_basins(),
                            candidate_energy,
                        ));
                    }
                }
                if recordable {
                    accepted_transitions.push(AcceptedTransition {
                        hop: hops,
                        action: symmetry_action.to_owned(),
                        from_energy,
                        to_energy: candidate_energy,
                        from_state,
                        from_gradient,
                        to_state: candidate,
                        to_gradient: candidate_gradient,
                        validated: true,
                        adopted,
                    });
                }
            }
            if ledger.remaining() == 0 {
                break HopStop::of_closed(ledger);
            }
        }
        // A leave or a symmetry quench can lower the best after the loop
        // head has passed. The proposal below then uses the preset.
        // An auxiliary minimum is not that leave: heating on it changes
        // the step the main chain would have kept.
        let chain_now = if RIGID {
            ledger.walker_best()
        } else {
            ledger.best
        };
        if chain_now < best_seen - 1e-9 {
            best_seen = chain_now;
            heat = 1.0;
        }
        // Improvements recorded before the hop and occupancy changes both
        // alter which quarantines remain valid.
        decay_shelves_at(
            ShelfDecaySite::BeforeProposal,
            &mut shelf,
            &mut parked_shelves,
            &chains,
            ledger.best,
            e,
        );
        // Gap to the incumbent, which is what the law scales the window by.
        let gap = (e - chain_now).abs().max(1e-12);
        let held = if cfg.budget_window {
            law.temperature(gap, ledger.remaining())
        } else {
            // The dial matches `cfg.temperature` until a steep quench
            // shows acceptance far from one half. Bias and proposal
            // amplitudes keep the preset.
            dial.temperature()
        };
        let single = single_chain_temperature(cfg, held, dos.as_ref(), e);
        let scale = if n_rep > 1 && cfg.ladder_mode.tempers() {
            temps[rep] / cfg.temperature.max(1e-12)
        } else {
            ratios[rep]
        };
        let mut temperature = single * scale;
        if cfg.adaptive_search && !hold_stream {
            temperature *= temp_scales[rep];
        }
        if cfg.general_collective
            && let Some(spread) = general_taboo.spread()
        {
            let floor = 0.25 * cfg.temperature;
            let cap = 4.0 * cfg.temperature;
            temperature = spread.clamp(floor, cap);
        }
        if RIGID {
            // The preset temperature stays in its own energy unit. A rigid
            // water chart is not that unit, so a local factor moves the
            // acceptance rate toward one half without editing the preset.
            temperature *= rigid_factor;
        }
        // `plateau_heat` is an acceptance temperature. The proposal step
        // stays on `cfg.temperature`.
        temperature *= heat;
        // The coldest rung's temperature from the state it holds, which the
        // energy bias is built and filled at. Read here, where that rung's own
        // hop reads its temperature, so the reading is the same whichever rung
        // is hopping.
        let bias_temperature = if rep == 0 || !cfg.energy_bias || chains.is_empty() {
            single
        } else {
            standing_temperature(cfg, &law, ledger, ratios[0], dos.as_ref(), chains[0].energy)
        };

        if cfg.anneal_diversity {
            let progress = 1.0 - (ledger.remaining() as f64 / ledger.budget() as f64);
            bias.set_merge_radius(diversity.threshold(progress));
        }
        // What the chain is standing on, for an allocator that conditions on it.
        //
        // Pair-energy statistics, because that is what distinguishes the
        // situations the moves are for: a structure with one badly bound point
        // wants that point relocated, an evenly bound one does not. The same
        // quantity Wales and Doye use for the angular criterion, read as a
        // continuous context rather than a threshold.
        let context = if cfg.contextual_moves {
            let e = pair_energies_scaled(x.view(), n, cfg.length_scale, cfg.energy_scale);
            let lo = e.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = e.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mean = e.iter().sum::<f64>() / n.max(1) as f64;
            let spread = if lo.abs() > 1e-12 { hi / lo } else { 0.0 };
            let depth = if lo.abs() > 1e-12 { mean / lo } else { 0.0 };
            Some(Array1::from(vec![1.0, spread, depth]))
        } else {
            None
        };
        // The molecules the incumbent actually contains, re-read each hop.
        // A quench that changed the bond graph changes the groups, and the
        // move library follows the structure rather than the declaration.
        // The frozen frame this hop: the static mask, or its dynamic form,
        // everything outside the active region around the seeds.
        let hop_frozen: Option<Vec<bool>> = match (&cfg.active_region, &cfg.species) {
            (Some((seeds, shells)), Some(z)) => Some(
                active_mask(x.view(), z, seeds, *shells, cfg.bond_tolerance)
                    .into_iter()
                    .map(|a| !a)
                    .collect(),
            ),
            _ => cfg.frozen.clone(),
        };
        if let MoveLibrary::Molecular {
            reactive,
            reverse_cycles,
            ..
        } = &cfg.move_library
        {
            let fresh = match cfg.species.as_ref() {
                Some(z) => connectivity_groups_z(x.view(), z, cfg.bond_tolerance),
                None => connectivity_groups(x.view(), n, cfg.covalent_cutoff),
            };
            let movable: Vec<Vec<usize>> = match hop_frozen.as_ref() {
                Some(f) => fresh
                    .into_iter()
                    .map(|g| {
                        g.into_iter()
                            .filter(|&a| !f.get(a).copied().unwrap_or(false))
                            .collect::<Vec<usize>>()
                    })
                    .filter(|g: &Vec<usize>| !g.is_empty())
                    .collect(),
                None => fresh,
            };
            if !movable.is_empty() {
                // Same shape as the initial pool: the allocator's arm
                // statistics stay aligned across the per-hop rebuild.
                // A connectivity change can drop the cycle arm. That
                // shorter list would make the next draw index off the end.
                let mut rebuilt = MoveLibrary::Molecular {
                    groups: movable,
                    reactive: *reactive,
                    reverse_cycles: *reverse_cycles,
                }
                .kernels(cfg);
                if !cfg.prior_soap {
                    rebuilt.retain(|kernel| !matches!(kernel, ClusterMove::Soap { .. }));
                }
                if rebuilt.len() == allocator.len() {
                    kernels = rebuilt;
                }
            }
        }
        // Extra fixed-composition proposal. The wide-ratio escape and the
        // inner-outer exchange below still run on the chain generator. This
        // draw uses its own generator, and the chain moves only when the
        // quenched exchange is strictly downhill, so an uphill homotop cannot
        // throw away the minimum the escape is standing on.
        if species_wide
            && let Some(species) = cfg.species.as_deref()
            && species.len() == n
        {
            let mut side = StdRng::seed_from_u64(
                e.to_bits() ^ (hops as u64).wrapping_mul(0x9E37_79B9) ^ 0xD07E_5A4D,
            );
            if let Some(swapped) = doye_unlike_exchange(x.view(), species, &mut side) {
                let ceiling = e + 15.0 * cfg.energy_scale;
                let raw = energy_grad
                    .as_deref_mut()
                    .and_then(|evaluate| evaluate(ledger, swapped.view()))
                    .map(|(energy, _)| energy);
                if let Some(raw) = raw
                    && raw <= ceiling
                    && ledger.remaining() > 0
                {
                    let (eq, xq) = relax(ledger, swapped.view(), cfg.relax_steps);
                    if quench_is_sane(cfg, eq, xq.view()) && eq < e - 1e-8 {
                        let gradient = record_quenched_answer(
                            cfg,
                            ledger,
                            &mut grad,
                            eq,
                            xq.view(),
                            &mut unconverged_records,
                        );
                        if gradient.is_some() || !gradient_required {
                            let from_basin = here.unwrap_or_else(|| identity.basin_of(x.view()));
                            let reached = identity.basin_of(xq.view());
                            adopt_minimum!(
                                eq,
                                xq,
                                gradient,
                                Some(reached),
                                AdoptionHistory::Fresh,
                                Some((Some(from_basin), reached)),
                                Some("doye-exchange"),
                                hops
                            );
                            soft_cache = None;
                        }
                    }
                }
            }
            if ledger.remaining() == 0 || ledger.target_reached() {
                break HopStop::of_closed(ledger);
            }
        }
        // The labeled cut wins by handing the quench a compact body and an
        // ordering the energy itself prefers. The same two steps, without a
        // named body: grow onto the holes of the best-coordinated atoms, then
        // put one species on the sites an unrelaxed swap ranks lowest. The
        // family waits, and a miss widens the wait, so a search that was
        // already descending is not spent on it.
        if cfg.general_collective
            && !RIGID
            && !cfg.move_library.is_molecular()
            && hops as u64 >= u64::from(regrow_share.stride())
            && regrow_share.due(hops as u64)
            && ledger.remaining() > 32
        {
            let species = cfg.species.clone().unwrap_or_else(|| vec![0; n]);
            let mut score = |point: ArrayView1<f64>| -> Option<f64> {
                if ledger.remaining() == 0 {
                    return None;
                }
                let (value, _) = relax(ledger, point, 0);
                value.is_finite().then_some(value)
            };
            if let Some(grown) = general::regrow_by_energy(x.view(), &mut score) {
                let (group_a, group_b) = species_groups(&species);
                let ordered = if group_a.len().saturating_mul(group_b.len()) > 1
                    && group_a.len() * group_b.len() <= 320
                {
                    binary_geometry::reassign_by_site_energy(
                        grown.view(),
                        &group_a,
                        &group_b,
                        &mut score,
                    )
                    .unwrap_or(grown)
                } else {
                    let mut best = grown.clone();
                    let mut best_value = score(best.view()).unwrap_or(f64::INFINITY);
                    for candidate in general::homotop_candidates(grown.view(), &species) {
                        let Some(value) = score(candidate.view()) else {
                            break;
                        };
                        if value < best_value {
                            best_value = value;
                            best = candidate;
                        }
                    }
                    best
                };
                if ledger.remaining() > 0 {
                    let (energy, state) = relax(ledger, ordered.view(), cfg.relax_steps);
                    if energy.is_finite()
                        && state.len() == x.len()
                        && quench_is_sane(cfg, energy, state.view())
                    {
                        let recorded = energy < ledger.best - 1e-6;
                        if recorded {
                            ledger.record(energy, state.view());
                        }
                        let temperature = regrow_temperature.value(cfg.temperature);
                        let draw = rng.random::<f64>();
                        let accepted = regrow_temperature.accept(energy - e, temperature, draw);
                        if recorded || (accepted && energy < e) {
                            general_taboo.remember(energy, state.view(), &species);
                            x = state;
                            e = energy;
                            here = None;
                            soft_cache = None;
                            current_validation_gradient = None;
                        }
                        regrow_share.observe(energy < e, recorded);
                    } else {
                        regrow_share.observe(false, false);
                    }
                }
            } else {
                regrow_share.observe(false, false);
            }
            if ledger.remaining() == 0 || ledger.target_reached() {
                break HopStop::of_closed(ledger);
            }
        }
        if cfg.general_collective
            && call_due
            && let Some((energy, state)) = general_taboo.lowest()
            && energy < e - 1e-6
            && state.len() == x.len()
        {
            x = state;
            e = energy;
            here = None;
            soft_cache = None;
            current_validation_gradient = None;
        }
        let mut k = choose_arm(
            cfg,
            context.as_ref().map(|value| value.view()),
            &mut contextual,
            &depth_allocator,
            &mut allocator,
            kernels.len(),
            rng,
            |arm| !(hold_stream && matches!(kernels.get(arm), Some(ClusterMove::Twin { .. }))),
        );
        // One unlike-pair exchange on a cadence read from its acceptance.
        // The depth allocator drops the homotop once geometry moves pay
        // more, and a binary minimum is a chemical ordering as well as a
        // geometry. The share starts at every fourth hop. Acceptance above
        // one half shortens that, acceptance below one in five lengthens
        // it. Absent on a one-species library, so a monoatomic chain draws
        // exactly as before.
        if let Some(swap_at) = kernels.iter().position(|kernel| kernel.name() == "swap")
            && swap_share.due(hops as u64)
        {
            k = swap_at;
        }
        if cfg.general_collective
            && let Some(plane_at) = kernels.iter().position(|kernel| kernel.name() == "plane")
            && collective.due(hops as u64)
        {
            k = plane_at;
        }
        // The move scale stays the configured temperature. The law's
        // temperature is an acceptance temperature: it governs which uphill
        // steps are taken, not how far a proposal reaches. Feeding it to the
        // kernel makes a correctly small temperature shrink the proposals to
        // nothing and freeze the chain, which took LJ38 from 1 seed in 8 to 0.
        // The escape scale multiplies the move amplitude. A chain that keeps
        // returning proposes further each time until it leaves.
        // The angular move takes the step when a point is loose enough for the
        // criterion to fire, whatever the allocator picked.
        let angular = cfg.angular_moves
            && worst_bound_scaled(
                x.view(),
                n,
                angular_ratio,
                cfg.length_scale,
                cfg.energy_scale,
            )
            .is_some();
        // The soft-subspace arm competes uniformly with the library's arms.
        // The subspace is cached per incumbent and recomputed when the chain
        // moves, since it is a property of the point the chain stands on.
        // The learned-covariance arm competes uniformly like the others.
        let cov_fire = cfg.cov_perturb && !angular && rng.random_range(0..kernels.len() + 1) == 0;
        let soft_fire = cfg.soft_perturb
            && !angular
            && grad.is_some()
            && rng.random_range(0..kernels.len() + 1) == 0;
        if soft_fire {
            let stale = soft_cache
                .as_ref()
                .map(|(ce, _, _)| *ce != e)
                .unwrap_or(true);
            if stale && let Some(g) = grad.as_deref_mut() {
                let got = crate::curvature::soft_subspace(
                    x.view(),
                    |p| g(ledger, p),
                    cfg.soft_steps,
                    1e-4,
                    cfg.soft_modes,
                );
                if let Some((l, v, _ev)) = got {
                    soft_recomputes += 1;
                    soft_cache = Some((e, l, v));
                }
            }
        }
        // A rigid chart takes the preset step. The minima-hopping escape
        // scale is in a reduced energy unit and either freezes the kick
        // or throws the bodies apart.
        let escape = if cfg.minima_hopping && !RIGID {
            feedback.escape()
        } else {
            1.0
        };
        let proposal_scale = if cfg.adaptive_search && !hold_stream {
            escape * orient_scale * step_scales[rep]
        } else {
            escape * orient_scale
        };
        // Ordinary hops: scale the library move by the escape feedback. Soft
        // mode climbs live under `escape_on_stall` below; they are a few per
        // cent of the budget when the chain has stopped improving, not the
        // default proposal.
        // The Hamiltonian proposal replaces the displacement rather than
        // competing with it as one arm among many: the comparison is between
        // a trajectory and a kick at equal charge.
        let hamiltonian = cfg.hmc.is_some() && energy_grad.is_some() && !angular;
        let mut hmc_trial: Option<Array1<f64>> = None;
        let mut species_escape_trial = false;
        // Goedecker's escape: an NVE trajectory from the occupied minimum,
        // launched with the controller's escape scale as kinetic energy and
        // stopped after two potential minima, replaces the kick. Its end
        // point enters the same screen and quench as any trial, so the
        // comparison is trajectory against kick at equal charge.
        if cfg.minima_hopping
            && cfg.md_escape
            && !angular
            && hmc_trial.is_none()
            && let Some(g) = grad.as_deref_mut()
        {
            let md_config = crate::methods::minima_hopping::MdEscapeConfig {
                dt: cfg.md_escape_dt,
                potential_minima: cfg.md_escape_minima.max(1),
                maximum_steps: cfg.md_escape_max_steps.max(1),
                softening: (cfg.md_escape_soften > 0).then_some(
                    crate::methods::minima_hopping::VelocitySofteningConfig {
                        steps: cfg.md_escape_soften,
                        ..Default::default()
                    },
                ),
                ..Default::default()
            };
            let kinetic = (cfg.md_escape_kinetic * feedback.escape()).max(f64::MIN_POSITIVE);
            let mut evaluate = |p: ArrayView1<f64>| -> Option<(f64, Array1<f64>)> {
                let (energy, _) = relax(ledger, p, 0);
                let gradient = g(ledger, p)?;
                energy.is_finite().then_some((energy, gradient))
            };
            match crate::methods::minima_hopping::nve_escape_with_frozen(
                x.view(),
                kinetic,
                &md_config,
                &mut evaluate,
                rng,
                hop_frozen.as_deref(),
            ) {
                Ok(report) if report.potential_minima >= md_config.potential_minima => {
                    md_attempts += 1;
                    md_steps += report.steps;
                    if md_attempts <= 8 && std::env::var("MD_TRACE").is_ok_and(|v| v == "1") {
                        let displacement = (&report.position - &x).mapv(|d| d * d).sum().sqrt();
                        eprintln!(
                            "md_escape attempt {md_attempts}: kinetic {kinetic:.3} steps {} minima {} \
                             endpoint energy {:.4} from {e:.4} span {:.4} conservation {:.3} displacement {displacement:.3}",
                            report.steps,
                            report.potential_minima,
                            report.energy,
                            report.potential_energy_span,
                            report.energy_conservation_ratio()
                        );
                    }
                    hmc_trial = Some(report.position);
                }
                Ok(report) => {
                    md_attempts += 1;
                    md_steps += report.steps;
                    md_failed += 1;
                }
                Err(crate::methods::minima_hopping::NveError::FeatureDisabled) => {
                    nve_unavailable = true;
                    break HopStop::NveUnavailable;
                }
                Err(_) => {
                    md_attempts += 1;
                    md_failed += 1;
                }
            }
            if ledger.remaining() == 0 {
                break HopStop::of_closed(ledger);
            }
        }
        // Every eighth hop, exchange one inner large atom with one outer
        // small atom and quench that geometry. The pair is kept only when
        // its unrelaxed energy stays within a fixed window of the minimum.
        if hmc_trial.is_none()
            && !angular
            && species_wide
            && hops.is_multiple_of(8)
            && let (Some(sigma), Some(eg)) =
                (cfg.species_sigma.as_deref(), energy_grad.as_deref_mut())
        {
            let ceiling = e + 15.0 * cfg.energy_scale;
            if let Some(swapped) = best_wide_exchange(x.view(), sigma, ceiling, |p| {
                eg(ledger, p).map(|(energy, _)| energy)
            }) {
                hmc_trial = Some(swapped);
                species_escape_trial = true;
            }
        }
        // The exchange above may have spent the budget. That end is a
        // budget stop. When the budget remains, an uncompiled escape still
        // stops the run: the exchange is not a kick that continues it.
        if species_wide && !cfg!(feature = "rgsaddle") {
            if ledger.remaining() == 0 || ledger.stopped() {
                break HopStop::of_closed(ledger);
            }
            nve_unavailable = true;
            break HopStop::NveUnavailable;
        }
        // A large diameter ratio makes an all-pairs identity exchange climb
        // out of the funnel (Sicher, Mohr, Goedecker). The ordinary proposal
        // is a softened constant-energy (NVE) escape that has to travel
        // before it counts, then a full quench and the preset Metropolis
        // test. A trajectory that stays in the well falls through to the
        // library and the next launch is hotter. An escape that is not
        // compiled stops the run instead of falling through.
        if hmc_trial.is_none()
            && !angular
            && species_wide
            && let Some(eg) = energy_grad.as_deref_mut()
        {
            let escape_floor = 0.80 * cfg.length_scale;
            let md_config = crate::methods::minima_hopping::MdEscapeConfig {
                dt: 0.02,
                potential_minima: 2,
                maximum_steps: 800,
                minimum_rise: 0.50 * cfg.energy_scale,
                max_rms: 2.5 * cfg.length_scale,
                min_well_rms: 0.0,
                softening: Some(crate::methods::minima_hopping::VelocitySofteningConfig {
                    steps: 5,
                    displacement: 0.10 * cfg.length_scale,
                    mixing: 0.25,
                }),
                ..Default::default()
            };
            let kinetic = species_kinetic;
            let mut evaluate = |p: ArrayView1<f64>| eg(ledger, p);
            match crate::methods::minima_hopping::nve_escape_with_frozen(
                x.view(),
                kinetic,
                &md_config,
                &mut evaluate,
                rng,
                hop_frozen.as_deref(),
            ) {
                Ok(report) if report.potential_minima >= 2 || report.far_rms >= escape_floor => {
                    md_attempts += 1;
                    md_steps += report.steps;
                    let position = if report.potential_minima >= 2 {
                        report.position
                    } else {
                        report.far_position
                    };
                    hmc_trial = Some(position);
                    species_escape_trial = true;
                }
                Ok(report) => {
                    md_attempts += 1;
                    md_steps += report.steps;
                    md_failed += 1;
                    species_kinetic = (species_kinetic * 1.3).min(species_kinetic_cap);
                }
                Err(crate::methods::minima_hopping::NveError::FeatureDisabled) => {
                    nve_unavailable = true;
                    break HopStop::NveUnavailable;
                }
                Err(_) => {
                    md_attempts += 1;
                    md_failed += 1;
                    species_kinetic = (species_kinetic * 1.3).min(species_kinetic_cap);
                }
            }
            if ledger.remaining() == 0 {
                break HopStop::of_closed(ledger);
            }
        }
        if hamiltonian
            && let (Some(hc), Some(chain), Some(eg)) =
                (cfg.hmc.as_ref(), hop.as_mut(), energy_grad.as_deref_mut())
        {
            let mut eg_ref: crate::hmc::hop::Energy<'_> = eg;
            hmc_trial = chain
                .propose(hc, ledger, x.view(), e, &mut eg_ref, rng)
                .map(|p| p.x);
            if hmc_trial.is_none() {
                // The ledger ran out inside the trajectory, or the sampler
                // could not start one from this state.
                break if ledger.remaining() == 0 {
                    HopStop::of_closed(ledger)
                } else {
                    HopStop::NoTrajectory
                };
            }
        }
        // A high accepted minimum is a poor place to spend the next
        // proposal. Water sets `incumbent_gap` so the hop leaves from
        // the best minimum once the chain has climbed past that gap.
        if basin_hold > 0 {
            basin_hold -= 1;
        } else if cfg.incumbent_gap > 0.0
            && e > chain_now + cfg.incumbent_gap
            && let Some(state) = (if RIGID {
                ledger.walker_state().cloned()
            } else {
                ledger.best_state.clone()
            })
            && state.len() == x.len()
        {
            x = state;
            e = chain_now;
        }
        let mut trial = if let Some(t) = hmc_trial {
            t
        } else if cov_fire {
            let dim = x.len();
            let m = cov_buf.len();
            // Evidence weight: nothing at a cold start, most of the draw once
            // the buffer holds a history.
            let gamma = m as f64 / (m as f64 + 8.0);
            let sigma0 = 0.22 * escape;
            let mut t = x.to_owned();
            let mut gauss = || {
                let u1: f64 = rng.random::<f64>().max(1e-12);
                let u2: f64 = rng.random::<f64>();
                portable_sqrt(-2.0 * portable_ln(u1)) * portable_cos(std::f64::consts::TAU * u2)
            };
            let iso = (1.0 - gamma).sqrt() * sigma0;
            for i in 0..dim {
                t[i] += iso * gauss();
            }
            if m > 0 {
                let w = (gamma / m as f64).sqrt();
                for d in cov_buf.iter() {
                    let z = gauss();
                    for i in 0..dim {
                        t[i] += w * z * d[i];
                    }
                }
            }
            t
        } else if soft_fire && let Some((_, lambdas, modes)) = soft_cache.as_ref() {
            soft_fired += 1;
            let mut t = x.to_owned();
            for (lam, mode) in lambdas.iter().zip(modes.iter()) {
                // Thermal amplitude in the quadratic model: c ~ N(0, T/lambda),
                // floored where a shoulder sends an eigenvalue to zero, so the
                // draw is the truncated N(0, T H^{-1}) rather than a blow-up.
                let z = {
                    let u1: f64 = rng.random::<f64>().max(1e-12);
                    let u2: f64 = rng.random::<f64>();
                    portable_sqrt(-2.0 * portable_ln(u1)) * portable_cos(std::f64::consts::TAU * u2)
                };
                let c = z * (cfg.temperature / lam.max(0.05)).sqrt() * escape;
                for i in 0..t.len() {
                    t[i] += c * mode[i];
                }
            }
            t
        } else if angular {
            // The criterion decides this is the right move, so it takes the
            // step rather than competing as one arm among many.
            angular_tried += 1;
            ClusterMove::Angular {
                n_points: n,
                length_scale: cfg.length_scale,
                energy_scale: cfg.energy_scale,
            }
            .propose(x.view(), cfg.temperature, rng)
        } else {
            match (&mut constructor, &kernels[k]) {
                (Some(c), ClusterMove::Reseed { n_points, .. }) => {
                    let (cand, f) = c.propose(x.view(), *n_points, rng);
                    pending_features = Some(f);
                    cand
                }
                _ => {
                    if matches!(kernels[k], ClusterMove::EnergyLattice) {
                        energy_lattice_proposal(cfg, ledger, x.view(), rng, heat)
                    } else {
                        kernels[k].propose_scaled(x.view(), cfg.temperature, proposal_scale, rng)
                    }
                }
            }
        };
        // Identity SOAP is not an arm. Thompson must not buy a no-op:
        // reselect a real kernel, or skip the hop.
        // A cycle reversal that finds no cycle returns the state unchanged too.
        let may_idle = |name: &str| name == "soap" || name == "rcycle" || name == "hbrewire";
        if !species_escape_trial
            && !cov_fire
            && !soft_fire
            && !angular
            && may_idle(&kernels[k].name())
            && hop_is_identity(x.view(), trial.view())
        {
            let mut swapped = false;
            for _ in 0..kernels.len() {
                let k2 = choose_arm(
                    cfg,
                    context.as_ref().map(|value| value.view()),
                    &mut contextual,
                    &depth_allocator,
                    &mut allocator,
                    kernels.len(),
                    rng,
                    |arm| {
                        !(hold_stream && matches!(kernels.get(arm), Some(ClusterMove::Twin { .. })))
                    },
                );
                if may_idle(&kernels[k2].name()) {
                    continue;
                }
                k = k2;
                trial = match (&mut constructor, &kernels[k]) {
                    (Some(c), ClusterMove::Reseed { n_points, .. }) => {
                        let (cand, f) = c.propose(x.view(), *n_points, rng);
                        pending_features = Some(f);
                        cand
                    }
                    _ => {
                        if matches!(kernels[k], ClusterMove::EnergyLattice) {
                            energy_lattice_proposal(cfg, ledger, x.view(), rng, heat)
                        } else {
                            kernels[k].propose_scaled(
                                x.view(),
                                cfg.temperature,
                                proposal_scale,
                                rng,
                            )
                        }
                    }
                };
                swapped = true;
                break;
            }
            if !swapped {
                continue;
            }
        }
        if cfg.general_collective
            && collective.due(hops as u64)
            && matches!(kernels.get(k), Some(ClusterMove::Plane { .. }))
        {
            let species = cfg.species.clone().unwrap_or_else(|| vec![0; x.len() / 3]);
            let cuts = moves::plane_cuts(x.view(), x.len() / 3, rng);
            let mut best_cut: Option<(f64, Array1<f64>)> = None;
            for cut in cuts {
                if ledger.remaining() == 0 {
                    break;
                }
                let (energy, relaxed) = relax(ledger, cut.view(), cfg.relax_steps);
                if !(energy.is_finite()
                    && relaxed.len() == x.len()
                    && quench_is_sane(cfg, energy, relaxed.view()))
                {
                    continue;
                }
                if general_taboo.forbids(energy, relaxed.view(), &species) {
                    continue;
                }
                if best_cut.as_ref().is_none_or(|(held, _)| energy < *held) {
                    best_cut = Some((energy, relaxed));
                }
            }
            if let Some((mut energy, mut state)) = best_cut {
                let accepted = energy < e;
                if accepted {
                    let mut best_swap: Option<(f64, Array1<f64>)> = None;
                    for candidate in general::homotop_candidates(state.view(), &species) {
                        if ledger.remaining() == 0 {
                            break;
                        }
                        let (raw, _) = relax(ledger, candidate.view(), 0);
                        if raw.is_finite() && best_swap.as_ref().is_none_or(|(held, _)| raw < *held)
                        {
                            best_swap = Some((raw, candidate));
                        }
                    }
                    if let Some((_, candidate)) = best_swap
                        && ledger.remaining() > 0
                    {
                        let (swapped, swapped_state) =
                            relax(ledger, candidate.view(), cfg.relax_steps);
                        if swapped.is_finite()
                            && swapped < energy
                            && swapped_state.len() == x.len()
                            && quench_is_sane(cfg, swapped, swapped_state.view())
                            && !general_taboo.forbids(swapped, swapped_state.view(), &species)
                        {
                            energy = swapped;
                            state = swapped_state;
                        }
                    }
                }
                let recorded = energy < ledger.best - 1e-6;
                if recorded {
                    ledger.record(energy, state.view());
                }
                if accepted {
                    general_taboo.remember(energy, state.view(), &species);
                    x = state;
                    e = energy;
                    here = None;
                    soft_cache = None;
                    current_validation_gradient = None;
                }
                collective.observe(accepted, recorded);
            } else {
                collective.observe(false, false);
            }
            hops += 1;
            continue;
        }
        // One accepted return to the same fingerprint schedules one return
        // move. A forced response cannot schedule itself.
        let forced_return_twin =
            cfg.adaptive_search && !hold_stream && std::mem::take(&mut revisit_kick[rep]);
        if forced_return_twin {
            trial = ClusterMove::Twin {
                n_points: cfg.n_points,
            }
            .propose(x.view(), cfg.temperature, rng);
        }
        let editing_cage = cage_edit;
        if editing_cage {
            // One edit, then the library again. Replacing every later
            // proposal locks the chain on the relocation and it never
            // returns to the kick that was deepening the cage.
            trial = ClusterMove::RigidRelocate {
                n_molecules: cfg.n_points,
                min_separation: cfg.min_separation,
            }
            .propose(x.view(), cfg.temperature, rng);
            cage_edit = false;
            hops_at_lowest = hops;
        }
        let proposal_action = if forced_return_twin {
            "twin".to_owned()
        } else if cov_fire {
            "covariance".to_owned()
        } else if soft_fire && soft_cache.is_some() {
            "soft_mode".to_owned()
        } else if angular {
            "angular".to_owned()
        } else {
            kernels[k].name().to_owned()
        };
        begin_arm(&mut arm_counts, &proposal_action);
        // Stage one of the staged quench: settle the moved atoms against the
        // frozen environment at fractional price, before recentring shifts
        // every coordinate and hides which atoms the move touched.
        if cfg.staged_quench
            && let Some(st) = settle.as_deref_mut()
        {
            let moved = crate::neighbors::NeighborTable::moved_between(x.view(), trial.view());
            if !moved.is_empty() && moved.len() * 8 <= n {
                trial = ledger.with_charge_name(ChargeName::Settle, |ledger| {
                    st(ledger, trial.view(), &moved, cfg.settle_iters)
                });
            }
        }
        // A frozen frame is the frame: no recentring, since that drags the
        // free atoms relative to the substrate. Containment stays, taken
        // relative to the frozen atoms' bounding box: without it a desorbed
        // molecule drifts into the infinite flat region where every energy is
        // the separated limit, and the run measured exactly that, an intact
        // H2 four billion Angstrom above its slab. The free atoms are clamped
        // to within `container` of the frame.
        match hop_frozen.as_ref() {
            None => {
                recentre(&mut trial, n);
                contain_trial(cfg, &mut trial, n);
            }
            Some(f) => {
                // The proposal may have moved the frame. Put those atoms
                // back before the box is read, so a later quench pins them
                // where the chain left them.
                for i in 0..n {
                    if f.get(i).copied().unwrap_or(false) {
                        for k in 0..3 {
                            trial[3 * i + k] = x[3 * i + k];
                        }
                    }
                }
                let mut lo = [f64::INFINITY; 3];
                let mut hi = [f64::NEG_INFINITY; 3];
                for i in 0..n {
                    if f.get(i).copied().unwrap_or(false) {
                        for k in 0..3 {
                            lo[k] = lo[k].min(trial[3 * i + k]);
                            hi[k] = hi[k].max(trial[3 * i + k]);
                        }
                    }
                }
                if lo[0].is_finite() {
                    for i in 0..n {
                        if !f.get(i).copied().unwrap_or(false) {
                            for k in 0..3 {
                                trial[3 * i + k] = trial[3 * i + k]
                                    .clamp(lo[k] - cfg.container, hi[k] + cfg.container);
                            }
                        }
                    }
                }
            }
        }
        if RIGID && let Some(slice) = trial.as_slice_mut() {
            crate::potentials::fold_rotation_vectors(n, slice);
        }

        // A molecular potential refuses a pair closer than the overlap rule
        // before it will compute an energy. The hop has to hand that potential
        // a geometry the rule already accepts. Separation is geometry only.
        // The raw overlapping proposal is not an energy call.
        // [`Config::call_floor`] is the same rule for an objective that
        // declares its own floor, with or without species.
        // A move that cannot define its step on this geometry must not hand
        // the objective a coordinate it cannot read. The proposal is refused
        // as an overlapping one is: it costs a hop and no energy call, and a
        // run that proposes nothing else is stopped by the same bound.
        if trial.iter().any(|value| !value.is_finite()) {
            proposal_overlaps += 1;
            hops += 1;
            bias.deposit(x.view(), temperature);
            if proposal_overlaps > ledger.budget().saturating_mul(4) {
                break HopStop::Budget;
            }
            continue;
        }
        let overlapping = match CallFloor::of(cfg) {
            Some(floor) => !floor.clears(trial.view()),
            None => cfg.species.is_some() && !structure_is_sane(trial.view(), OVERLAP_CALL_LIMIT),
        };
        if overlapping {
            proposal_overlaps += 1;
            let floor = CallFloor::of(cfg).unwrap_or_else(CallFloor::overlap);
            let separated = open_for_call(cfg, &mut trial, floor, hop_frozen.as_deref());
            if !separated {
                hops += 1;
                bias.deposit(x.view(), temperature);
                if proposal_overlaps > ledger.budget().saturating_mul(4) {
                    break HopStop::Budget;
                }
                continue;
            }
        }
        // Screen cheaply, then carry on regardless. A screened trial does not
        // leave the chain: it goes through the acceptance test on its screened
        // energy and, whether accepted or not, a hill is deposited on wherever
        // the chain now stands.
        //
        // Skipping the rest of the iteration on a screened trial was the port
        // error behind this driver scoring 2 seeds in 8 on LJ38 where the
        // reference implementation scores 8. Around three quarters of trials
        // are screened out, so returning early deposited bias about four times
        // less often and the basins filled at a quite different rate. The
        // screen is there to avoid paying for a full relaxation, not to remove
        // the step from the chain.
        // First stage. One evaluation of the raw energy, one surrogate lookup,
        // and a Metropolis test against the surrogate target. A rejection here
        // costs the chain a hop and costs the ledger nothing beyond that
        // evaluation, which is the whole saving: the quench is never paid.
        let mut stage_one_reject = false;
        let mut pending_surrogate = None;
        if let Some(sur) = surrogate.as_mut() {
            // A zero-step relaxation is the raw energy for the price of the
            // evaluation the stage is allowed.
            let (raw_y, _) = relax(ledger, trial.view(), 0);
            // Recorded whatever the posterior can say, because the training
            // pair is produced by the quench this hop is about to pay for
            // anyway. Keeping it inside the branch that consults the posterior
            // was a deadlock: the surrogate is trained only where it is used,
            // it is used only after a warmup, and the warmup could never
            // arrive. Measured, the first stage ran 0 times in 5561 hops while
            // costing two evaluations each.
            // The gradient at the unrelaxed point, which is what says how far
            // it will fall: in a locally quadratic basin the depth goes as
            // |g|^2 / 2 lambda. One evaluation against the twenty-five a
            // quench costs.
            let gvec = match grad.as_deref_mut().and_then(|g| g(ledger, trial.view())) {
                Some(v) => v.to_owned(),
                None => Array1::zeros(trial.len()),
            };
            let gnorm = gvec.iter().fold(0.0_f64, |a, q| a + q * q).sqrt();
            pending_raw = Some((raw_y, gnorm));
            let design =
                crate::delayed::features_with_depth(trial.view(), n, raw_y, gvec.view(), x.view());
            pending_design = Some(design.clone());
            // The first stage speaks only where the posterior is sharp against
            // the temperature that scales the acceptance ratio.
            let tol = cfg.surrogate_tolerance * temperature;
            match sur.predict_features(design.view(), raw_y, tol) {
                None => sur.abstained += 1,
                Some(pred_y) => {
                    let pred_x = match surrogate_here {
                        Some(v) => v,
                        None => {
                            // The incumbent has no surrogate value yet, so give it
                            // one from its own raw energy rather than comparing
                            // against nothing.
                            let (raw_x, _) = relax(ledger, x.view(), 0);
                            let v = sur.predict(x.view(), n, raw_x).unwrap_or(e);
                            surrogate_here = Some(v);
                            v
                        }
                    };
                    sur.stage_one += 1;
                    let a1 = sur.stage_one_probability(pred_x, pred_y, temperature);
                    if rng.random::<f64>() >= a1 {
                        sur.stage_one_rejected += 1;
                        stage_one_reject = true;
                    }
                    pending_surrogate = Some((pred_y, raw_y));
                }
            }
        }
        let best_before_iteration = ledger.best;
        let mut moved_basin = false;
        if stage_one_reject {
            // The chain stays. A rejected proposal still deposits on where the
            // chain stands, exactly as a rejection through the ordinary
            // acceptance test does, so the bias accumulates at the same rate.
            hops += 1;
            bias.deposit(x.view(), temperature);
            continue;
        }
        // A rigid partial quench is not a basin. The return test and the
        // Metropolis step both need the minimum, so the rigid trial is
        // relaxed once, to the full iteration cap, and that result is the
        // trial. The Cartesian screen stays a short prefix of a second pass.
        let rigid_quench = RIGID;
        // The species escape is already a point past a barrier. A 25-step
        // screen of that point falls back into the well it left, and the
        // return test then skips the quench. Relax it once, in full.
        let quenched_in_place = rigid_quench || species_escape_trial || cfg.quench_once;
        ledger.set_screening_relax(!quenched_in_place);
        let (e_screen, x_screen) = relax(
            ledger,
            trial.view(),
            if quenched_in_place {
                cfg.relax_steps
            } else {
                cfg.screen_steps
            },
        );
        ledger.set_screening_relax(false);
        if ledger.stopped() {
            // The caller already stopped. This screen paid for `e_screen`,
            // and dropping it returns an older minimum above an energy the
            // run computed. The same predicate records an auxiliary quench.
            if answer_is_recordable(cfg, ledger, e_screen, x_screen.view(), true, true, false) {
                ledger.record(e_screen, x_screen.view());
            } else {
                unconverged_records += 1;
            }
            break HopStop::of_closed(ledger);
        }
        let entry_snapshot = if cfg.trail_on_stall {
            Some(x_screen.clone())
        } else {
            None
        };
        // Two reasons to stop before the full relaxation. The trial is going
        // nowhere useful by energy, or it is going back where the chain already
        // is, which the energy screen cannot see because a returning trial
        // carries the incumbent's energy.
        // SOAP leftover on a packing shell is a local reconstruction.
        // Skipping the return and energy screens for every non-identity
        // packing SOAP paid a full quench that polished back onto the
        // icosahedral shelf and cut LJ75 Marks from 10/48 to 4/48.
        // The ordinary screens stay on. Molecule and slab leftover
        // never hit this packing path.
        if frontier_exchange && let Some(seam) = seam.as_mut() {
            for (gap, energy, coordinates) in crate::catalog::drain_frontier_arrivals() {
                seam.offer(gap, energy, &coordinates);
            }
        }
        if shared_screen {
            for (energy, coordinates) in crate::catalog::take_known_minima() {
                if coordinates.len() == x.len() {
                    let held = Array1::from(coordinates);
                    screen_bank.push((bias.cv(held.view()), energy, held));
                }
            }
        }
        // A trial descending into a basin any chain has already validated
        // is recognised here the same way a return to the incumbent is,
        // and the stored minimum stands in for the rest of the descent:
        // the Metropolis test still sees a real quenched energy for that
        // basin, so the per-attempt rate is untouched and the remaining
        // force calls are refunded.
        let ds = bias.cv(x_screen.view());
        let dc = bias.cv(x.view());
        // SOAP projection learns its basis while descriptors arrive. Every
        // other key is a pure function, so its incumbent descriptor can be
        // carried through the hop instead of sorted again.
        let reusable_descriptor = effective_keying(cfg) != Keying::Soap;
        let known_stand_in: Option<(f64, Array1<f64>)> = if shared_screen && !screen_bank.is_empty()
        {
            let radius2 = cfg.merge_radius * cfg.merge_radius;
            screen_bank
                .iter()
                .filter_map(|(cv, energy, coords)| {
                    let mut d2 = 0.0;
                    for (p, q) in ds.iter().zip(cv.iter()) {
                        d2 += (p - q) * (p - q);
                        if d2 >= radius2 {
                            return None;
                        }
                    }
                    Some((d2, energy, coords))
                })
                .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(_, energy, coords)| (*energy, coords.clone()))
        } else {
            None
        };
        let drift: f64 = ds
            .iter()
            .zip(dc.iter())
            .map(|(p, q)| (p - q) * (p - q))
            .sum::<f64>()
            .sqrt();
        let returning = cfg.return_screen && drift < cfg.merge_radius;
        if returning {
            returned += 1;
        }
        // Screen under every mode, including minima hopping. Turning the screen
        // off under MH paid full quenches for every scatter: ~228 force per hop
        // against ~37 with the screen. A screened trial still goes through
        // Metropolis on the plain path (deposit rate and chain motion); under
        // MH it is a rejection and a same-basin observation, because the
        // controller needs a quenched minimum to classify.
        // Features of the partial relaxation: an intercept, the screened
        // energy, how far the partial relaxation moved in descriptor space, and
        // their product. All of it is already computed above by the return
        // screen, so consulting the posterior costs no evaluations.
        let feats = Array1::from(vec![1.0, e_screen, drift, e_screen * drift]);
        let screened_this = if cfg.bayes_screen {
            // Refusing is what "screened" means here: the posterior says
            // finishing this relaxation is unlikely to improve on the
            // incumbent, so the evaluations go elsewhere.
            //
            // Never refused while the partial energy already beats the
            // incumbent, whatever the posterior says. A screened structure has
            // not been relaxed, so recording one as the run's best reports a
            // point that is not a minimum. The margin screen cannot do this,
            // because it refuses only above `best + margin`; a posterior has no
            // such guarantee, and a run of this arm returned a structure whose
            // gradient was 0.31 where every other arm returns about 1e-6.
            e_screen >= ledger.best
                && !screen.decide(feats.view(), ledger.best, rng.random::<f64>())
        } else if cfg.calibrated_screen {
            // A cage-changing proposal starts far above the incumbent. A
            // short screen then refuses it, and the centres never move.
            // That move is quenched in full.
            let relocating = editing_cage || kernels.get(k).is_some_and(rigid_cage_kernel);
            !relocating
                && e_screen - descent.allowance() > ledger.best + cfg.screen_margin
                && !descent.audit()
        } else {
            // A rigid partial quench sits far above the incumbent by an
            // absolute margin copied from a reduced-unit cluster. Skipping
            // that test still honours the return screen, and the full quench
            // runs unless the trial is returning.
            !RIGID && e_screen > ledger.best + cfg.screen_margin
        };
        let (e_new, x_new) = if quenched_in_place && known_stand_in.is_none() {
            let mut out = (e_screen, x_screen);
            // The rigid path stops at its cap. A water one-pass quench
            // still continues while a point below the incumbent is
            // descending, which is what the split path's second stage
            // does through `finish_improving`.
            if cfg.quench_once && cfg.finish_improving {
                out = finish_improving(ledger, relax, out, cfg.relax_steps);
            }
            out
        } else if let Some((known_e, known_x)) = known_stand_in {
            // The refund: the basin is on file, its minimum stands in for
            // the descent, and the force calls the relaxation would have
            // spent go to the next attempt instead.
            (known_e, known_x)
        } else if returning
            && cfg.return_polish > 0
            && (cfg.return_polish_after == 0 || ledger.spent() >= cfg.return_polish_after)
        {
            // `return_polish_after == 0` finishes every returning trial.
            // A positive threshold keeps the early hop as skip-return.
            relax(ledger, x_screen.view(), cfg.return_polish)
        } else if screened_this || returning {
            if screened_this && !returning {
                screened_out += 1;
            }
            (e_screen, x_screen)
        } else {
            let mut out = relax(ledger, x_screen.view(), cfg.relax_steps);
            if cfg.finish_improving {
                out = finish_improving(ledger, relax, out, cfg.relax_steps);
            }
            if cfg.homotop_descent
                && polishes_unlike_pairs(cfg)
                && out.0.is_finite()
                && let Some(species) = cfg.species.as_deref()
            {
                let fixed = frame_atoms(cfg, out.1.view());
                let pairs = exchange::unlike_pairs(species, |atom| {
                    fixed
                        .as_ref()
                        .is_some_and(|mask| mask.get(atom).copied().unwrap_or(false))
                });
                let (found, _) = exchange::exchange_descent(
                    out.1.view(),
                    out.0,
                    &pairs,
                    HOMOTOP_READS,
                    (hops as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ out.0.to_bits(),
                    |y| (ledger.remaining() > 0).then(|| relax(ledger, y, 0).0),
                );
                if let Some((_, reordered)) = found
                    && ledger.remaining() > 0
                {
                    let mut again = relax(ledger, reordered.view(), cfg.relax_steps);
                    if cfg.finish_improving {
                        again = finish_improving(ledger, relax, again, cfg.relax_steps);
                    }
                    if again.0 < out.0 {
                        out = again;
                    }
                }
            }
            out = finish_rigid(cfg, ledger, relax, &mut grad, out);
            if cfg.bayes_screen {
                // The answer to the question the posterior was asked.
                screen.observe(feats.view(), out.0);
            }
            descent.observe(e_screen - out.0);
            out
        };
        if ledger.stopped() {
            // Same closed-run rule as an auxiliary quench: the point this
            // hop quench returned is the answer, gradient or not.
            if answer_is_recordable(cfg, ledger, e_new, x_new.view(), false, true, false) {
                ledger.record(e_new, x_new.view());
            } else {
                unconverged_records += 1;
            }
            break HopStop::of_closed(ledger);
        }
        if !quench_is_sane(cfg, e_new, x_new.view()) {
            unconverged_records += 1;
            hops += 1;
            bias.deposit(x.view(), temperature);
            continue;
        }
        // A screened or returning structure has only a partial relaxation.
        // It can train screens and count as a rejected attempt, but the live
        // chain remains on the quenched landscape under every acceptance law.
        // A rigid trial was relaxed to the iteration cap before this test.
        // The Cartesian screen still hands back a partial descent, and that
        // partial descent is not a recordable minimum.
        let unquenched = !quenched_in_place && (screened_this || returning);
        if species_escape_trial {
            let same = (e_new - e).abs() <= 5.0e-2;
            if same {
                species_kinetic = (species_kinetic * 1.3).min(species_kinetic_cap);
            } else if e_new < e - 0.05 {
                species_kinetic = (species_kinetic / 1.15).max(species_kinetic_floor);
            }
        }
        // Every quench trains the surrogate, including the ones taken before
        // it had an opinion. This is where its training data comes from.
        if let (Some(sur), Some((raw_y, gnorm))) = (surrogate.as_mut(), pending_raw.take()) {
            if let Some(design) = pending_design.take() {
                sur.observe_features(design.view(), raw_y, e_new);
            } else {
                sur.observe_full(trial.view(), n, raw_y, gnorm, e_new);
            }
            // And the relaxed end of the same quench, whose depth is zero.
            //
            // Without it the model sees only unrelaxed structures and is asked
            // about a relaxed one at every first stage, because the chain state
            // is a quenched minimum: its true value is its own energy and its
            // depth is zero by definition. Trained on one regime and consulted
            // in another it extrapolated, so every acceptance ratio was formed
            // against a meaningless incumbent estimate. Measured, the second
            // stage rejected 98 per cent of what the first passed.
            //
            // The pair is free: it is the other end of a quench already paid
            // for, and it is what teaches the model that a vanishing gradient
            // means a vanishing depth.
            sur.observe_full(x_new.view(), n, e_new, 0.0, e_new);
        }
        // The reward and the quiet clock follow the main chain. An auxiliary
        // minimum is published, and it is not an improvement the chain made.
        // Paying the move allocator for it, or withholding that payment,
        // changes the arm the next hop draws.
        let chain_incumbent = if RIGID {
            ledger.walker_best()
        } else {
            ledger.best
        };
        let improved = e_new < chain_incumbent - STRICT_IMPROVEMENT;
        // A structure the ledger records can be reported as the run's answer,
        // so it has to be a minimum. Two paths reach here with one that is not.
        //
        // A trial leaving through the screen carries a 25-step partial quench.
        // The posterior screen guards against recording one, by refusing to
        // screen anything already below the incumbent; the return screen has no
        // such guard and is on in every arm measured. Instrumenting the record
        // sites on a failing seed found three successive new bests tagged as
        // returning, at maximum absolute gradients of 1.23, 0.87 and 0.87.
        //
        // The full relaxation is not safe either. It stops on its iteration cap
        // or on a line-search failure, and the driver takes the result
        // regardless: one recorded best came back at 2.02e-1, where re-relaxing
        // the same structure for 4000 steps reaches 1.7e-6 at an energy 1.1e-3
        // lower.
        //
        // Both are guarded here rather than at either branch, so a path added
        // later inherits the guarantee. Anything not converged still moves the
        // chain and still deposits bias; it is only barred from being recorded
        // as an answer, which is the one thing it cannot be. A caller stop is
        // the exception, shared with the auxiliary quenches: the run is over,
        // so this point is the answer even without a converged gradient.
        let gradient_required = grad.is_some();
        let quenched_gradient = if unquenched {
            None
        } else {
            grad.as_deref_mut().and_then(|g| g(ledger, x_new.view()))
        };
        // A chain already holding a free atom, as a random start can, still
        // moves, so it is not held where every hop is refused. Without a
        // gradient the current state is judged by its geometry alone.
        if let Some(g) = quenched_gradient.as_ref()
            && sheds_free_atom(cfg, x_new.view(), Some(g.view()))
            && !sheds_free_atom(cfg, x.view(), None)
        {
            hops += 1;
            continue;
        }
        let validation_gradient =
            quenched_gradient.filter(|values| answer_gradient_ok(cfg, values.view(), x_new.len()));
        let recordable = answer_is_recordable(
            cfg,
            ledger,
            e_new,
            x_new.view(),
            unquenched,
            gradient_required,
            validation_gradient.is_some(),
        );
        // Every certified quench is reported, adopted or not: the history's
        // membership policy decides what counts, not the chain.
        let history_report = match (history.as_deref_mut(), validation_gradient.as_ref()) {
            (Some(h), Some(g)) if recordable => h.observe(e_new, x_new.view(), g.view()),
            _ => None,
        };
        // The reached minimum's bias key, taken before an acceptance moves
        // the coordinates into the chain.
        let history_cv = history_report.map(|_| bias.cv(x_new.view()));
        if let Some(report) = history_report {
            history_observations += 1;
            if report.is_new {
                history_new += 1;
            }
        }
        // The floor the fivefold channel reads is the incumbent before this
        // record. Gap and energy are not that comparison.
        let channel_floor_energy = ledger.best;
        let channel_floor_state = seam.as_ref().and_then(|_| ledger.best_state.clone());
        if recordable {
            ledger.record(e_new, x_new.view());
            if ledger.target_reached() {
                hops += 1;
                if improved && improvements.len() < 512 {
                    improvements.push((hops, ledger.spent(), bias.n_basins(), e_new));
                }
                break HopStop::Target;
            }
            // Recognition refunds the rest of a later descent into this
            // basin. HistoryHook still returns identity only; the bank
            // holds coordinates the loop already paid to certify.
            // A two-species climb reads the same seats. Tabu does not
            // refund a descent and does not publish the minimum, but the
            // plateau still has to be able to move to one that was stored.
            // The record above already updated the ledger, so a seat is
            // never below that best; the climb compares it with the chain.
            if (recognition_skip || (multi_species && polishes_unlike_pairs(cfg)))
                && screen_bank.len() < 512
            {
                screen_bank.push((bias.cv(x_new.view()), e_new, x_new.clone()));
                if recognition_skip && let Some(coords) = x_new.as_slice() {
                    crate::catalog::offer_known_minimum(e_new, coords);
                }
            }
        } else {
            unconverged_records += 1;
        }
        hops += 1;
        // Only where a full relaxation actually ran: a screened or returning
        // trial carries the energy of a partial descent.
        if cfg.trace_quenched && !unquenched && !screened_this && !returning {
            quenched.push((ledger.spent(), bias.n_basins(), e_new, recordable));
        }
        if recordable && improved && improvements.len() < 512 {
            improvements.push((hops, ledger.spent(), bias.n_basins(), e_new));
            // The anatomy of the draw that produced a new best, for the
            // question no mechanism arm has answered: what does a crossing
            // perturbation look like? Written to stderr under an environment
            // switch so a campaign can collect it without an API change.
            if std::env::var("ANNEAL_IMP_TRACE").is_ok() {
                let pnorm: f64 = trial
                    .iter()
                    .zip(x.iter())
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
                    .sqrt();
                let dnorm: f64 = x_new
                    .iter()
                    .zip(x.iter())
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
                    .sqrt();
                // Participation of the realised displacement over atoms: one
                // when every atom moves equally, 1/n when one atom carries it.
                let n_at = x.len() / 3;
                let mut tot = 0.0_f64;
                let mut p2 = 0.0_f64;
                for i in 0..n_at {
                    let a = (0..3)
                        .map(|c| {
                            let d = x_new[3 * i + c] - x[3 * i + c];
                            d * d
                        })
                        .sum::<f64>();
                    tot += a;
                    p2 += a * a;
                }
                let part = if tot > 0.0 {
                    tot * tot / (n_at as f64 * p2)
                } else {
                    0.0
                };
                let arm = if soft_fire {
                    "soft".to_string()
                } else if cov_fire {
                    "cov".to_string()
                } else if angular {
                    "angular".to_string()
                } else {
                    kernels[k].name()
                };
                // Local order of the structure this improvement produced and
                // of the incumbent it came from, so the trace shows where in
                // the improvement chain a funnel entry actually happens rather
                // than only the finishing step. Classification only: nothing
                // downstream steers by it.
                let count = |v: ArrayView1<f64>| {
                    let m = crate::structure::ptm(v, n, 0.12);
                    let mut fcc = 0usize;
                    let mut hcp = 0usize;
                    let mut ico = 0usize;
                    for t in &m {
                        match t.template {
                            crate::structure::Template::FaceCentredCubic => fcc += 1,
                            crate::structure::Template::HexagonalClosePacked => hcp += 1,
                            crate::structure::Template::Icosahedral => ico += 1,
                            _ => {}
                        }
                    }
                    (fcc, hcp, ico)
                };
                let (f_new, h_new, i_new) = count(x_new.view());
                let (f_old, h_old, i_old) = count(x.view());
                eprintln!(
                    "IMPTRACE hop {hops} e {e_new:.6} arm {arm} pnorm {pnorm:.4} dnorm {dnorm:.4} part {part:.4} new {f_new}/{h_new}/{i_new} old {f_old}/{h_old}/{i_old}"
                );
            }
        }
        // Kept before the acceptance branch, which may move `x_new` into the
        // chain. The archive wants the structure this hop produced whether or
        // not the chain took it: a rejected structure in a different funnel is
        // exactly the path endpoint that is otherwise never seen again.
        let produced = if cfg.path_on_stall {
            Some((e_new, x_new.clone()))
        } else {
            None
        };

        // Where the chain stands before the acceptance test, so an accepted
        // hop can be recorded as an edge from here to there. Taken only when
        // the tracker is on, since it costs a descriptor and a lookup.
        let here_before = if cfg.track_funnels || superbasin.is_some() {
            Some(*here.get_or_insert_with(|| identity.basin_of(x.view())))
        } else {
            None
        };
        // Paving at the packing grain, beside the paving at the cell grain.
        //
        // BasinBias opens an account per cluster fingerprint, so every
        // icosahedral isomer gets its own, and the icosahedral shelf of
        // LJ75 holds hundreds of minima that the book splits into about
        // thirty-two families. A quarter of an eps a visit, fragmented
        // that far, never approaches the 8.69 eps between the funnels.
        // The packing pile holds one account for the whole shelf, so
        // arriving anywhere on it is expensive to the acceptance test.
        //
        // No walk out of the icosahedral minimum leaves it, measured; what
        // reaches Marks is plain hopping, over a sequence of ordinary
        // moves. Tilting that sequence is the lever the measurements leave
        // standing.
        let (pave_old, pave_new) = if let Some(pave) = pave.as_mut() {
            let from = *here.get_or_insert_with(|| identity.basin_of(x.view()));
            let reached = identity.basin_of(x_new.view());
            let old = x
                .as_slice()
                .map(|slice| {
                    pave.community(from as u64, slice);
                    pave.potential(from as u64)
                })
                .unwrap_or(0.0);
            let new = x_new
                .as_slice()
                .map(|slice| {
                    pave.community(reached as u64, slice);
                    pave.potential(reached as u64)
                })
                .unwrap_or(0.0);
            (old, new)
        } else {
            (0.0, 0.0)
        };
        // Uphill in the bare energy, and not a stride step. The basin
        // scan is what those proposals were paying for. A downhill
        // proposal is still described, because a filled destination can
        // turn it back, and one step in `basin_stride` is exact either way.
        let stride = cfg.basin_stride.max(1);
        let skip_basin = stride > 1 && !hops.is_multiple_of(stride) && e_new > e;
        let held_live = held_cv.as_ref().is_some_and(|_| {
            held_count == bias.n_basins()
                && held_bits.len() == x.len()
                && held_bits
                    .iter()
                    .zip(x.iter())
                    .all(|(bits, value)| *bits == value.to_bits())
        });
        let (s_old, v_old_held, seat_old) = if skip_basin {
            (Array1::zeros(0), 0.0, None)
        } else if held_live && let Some(cv) = held_cv.clone() {
            let height = held_seat.map(|i| bias.height_at(i)).unwrap_or(0.0);
            (cv, height, held_seat)
        } else if reusable_descriptor {
            let cv = dc;
            let (height, seat) = bias.locate(cv.view());
            (cv, height, seat)
        } else {
            let cv = bias.cv(x.view());
            let (height, seat) = bias.locate(cv.view());
            (cv, height, seat)
        };
        let (s_new, v_new_held, seat_new) = if skip_basin {
            (Array1::zeros(0), 0.0, None)
        } else {
            let cv = bias.cv(x_new.view());
            let (height, seat) = bias.locate(cv.view());
            (cv, height, seat)
        };
        // A draw from the region's density of states, recorded before the
        // acceptance rule reweights it towards the low tail.
        if let (Some(t), false) = (trace.as_mut(), unquenched) {
            t.push(e_new);
        }
        // The transition this proposal represents for the unbiased chain,
        // weighted by the acceptance it would have had with no deposits: the
        // move kernel never sees the deposits, so only the acceptance is
        // bias-dependent, and this replaces it rather than corrects it.
        if let (Some(sb), Some(from)) = (superbasin.as_mut(), here_before) {
            if unquenched {
                sb.observe(from, Some(from), 0.0);
            } else {
                let a = if e_new <= e {
                    1.0
                } else {
                    portable_exp(-(e_new - e) / temperature.max(1e-12))
                };
                sb.observe(from, identity.lookup(x_new.view()), a);
            }
        }
        // Biased rise. The bias is part of the landscape the chain walks; a
        // threshold or Metropolis on raw energy alone ignores the deposits and
        // re-enters filled basins freely. Measured: MH accepting on raw delta
        // solved 1 of 4 LJ38 seeds at 400k where the biased Metropolis path
        // solved the same seed in ~10k hops.
        //
        // When track_funnels is on, the spectral term is well-tempered MetaD
        // on the Fiedler coordinate of the hop graph (SpectralBias): it fills
        // the *funnel* the chain is stuck in, not only the current basin.
        let spectral_old = if skip_basin {
            0.0
        } else {
            spectral
                .as_ref()
                .map(|sp| sp.potential(sp.cv(x.view()).view()))
                .unwrap_or(0.0)
        };
        let spectral_new = if skip_basin {
            0.0
        } else {
            spectral
                .as_ref()
                .map(|sp| sp.potential(sp.cv(x_new.view()).view()))
                .unwrap_or(0.0)
        };
        let v_old = v_old_held + spectral_old;
        let v_new = v_new_held + spectral_new;
        let delta = (e_new + v_new + pave_new) - (e + v_old + pave_old);
        // Unquenched trials are not answers. They still face Metropolis,
        // which is how the measured LJ38 run discovers basins from a
        // 25-step screen. Gating accept on recordable froze that path
        // at fifteen basins.
        let mut trial_local_minimum = here;
        let accept = if cfg.minima_hopping {
            let from = *here.get_or_insert_with(|| identity.basin_of(x.view()));
            if unquenched {
                feedback.observe_driver_local(Some(from), from);
                false
            } else {
                // Threshold on the *biased* rise. Adapts like Goedecker's E_diff
                // while still feeling the per-basin deposits. A self-return
                // updates escape strength but is not an acceptance trial.
                let reached = identity.basin_of(x_new.view());
                let ok = if let Some(report) = history_report {
                    // The population's identity and counts drive the
                    // controller: a minimum first found by another chain is
                    // known here too, and only a minimum new under the
                    // membership policy is offered to the threshold.
                    let visit = match cfg.shared_visit_policy {
                        SharedVisitPolicy::Tabu => {
                            feedback.remember_driver_local(reached);
                            feedback.observe_shared(
                                history_here,
                                report.minimum,
                                report.is_new,
                                report.visits,
                            )
                        }
                        SharedVisitPolicy::Recognition => {
                            feedback.observe_driver_local(Some(from), reached)
                        }
                    };
                    visit == Visit::New && feedback.accept(delta)
                } else {
                    // A rigid basin above the incumbent by more than the
                    // preset temperature is not a discovery, and neither is
                    // a proton rearrangement that leaves the centres put.
                    // Counting either as a discovery shrinks the kick.
                    let cage_changed = RIGID
                        && rigid_centres_parted(
                            x.view(),
                            x_new.view(),
                            cfg.n_points,
                            0.5 * cfg.min_separation,
                        );
                    // The kick follows the main chain's incumbent. An
                    // auxiliary minimum would mark a real cage change as
                    // uncompetitive and shrink the step.
                    let kick_best = if RIGID {
                        ledger.walker_best()
                    } else {
                        ledger.best
                    };
                    let competitive = !RIGID
                        || (cage_changed && e_new <= kick_best + cfg.temperature)
                        || e_new < kick_best - 5.0e-2;
                    feedback.observe_driver_local_scored(Some(from), reached, competitive);
                    reached != from && feedback.accept(delta)
                };
                if ok {
                    trial_local_minimum = Some(reached);
                }
                ok
            }
        } else if let (Some(sur), Some((pred_y, _raw_y))) = (surrogate.as_mut(), pending_surrogate)
        {
            // Second stage. The surrogate difference is subtracted back out, so
            // what is tested is the error the surrogate made on this pair, and
            // the composite step is reversible with respect to the true target
            // whatever that error was.
            let pred_x = surrogate_here.unwrap_or(e);
            sur.stage_two += 1;
            let a2 = sur.stage_two_probability(pred_x, pred_y, e, e_new, temperature);
            let ok = rng.random::<f64>() < a2;
            if !ok {
                sur.stage_two_rejected += 1;
            } else {
                // The accepted state carries its surrogate value forward,
                // because the next first stage needs the same number this one
                // used or the ratio does not telescope.
                surrogate_here = Some(pred_y);
            }
            ok
        } else if cfg.flat_histogram {
            // Metropolis against 1/g rather than against exp(-E~/T). The bias
            // deposits still enter, so a mechanism that pushes the chain out of
            // a basin it has already paid for keeps working; what changes is
            // that the multiplicity of the destination no longer decides.
            // The density of states is held over the bare quenched energy.
            // Binning the biased energy instead puts the histogram on a
            // coordinate that drifts as deposits accumulate, so the bias enters
            // the exponent additively the way it does under Metropolis rather
            // than moving the axis.

            match flat_weight.as_ref() {
                Some(w) => {
                    let bias_delta = (v_new - v_old) / temperature.max(1e-12);
                    rng.random::<f64>() < w.accept_prob(e, e_new, bias_delta)
                }
                // Before the window exists there is no entropy to accept
                // against, so the first sweep runs the rule it is replacing and
                // its energies are what set the window.
                None => {
                    delta < 0.0
                        || rng.random::<f64>() < portable_exp(-delta / temperature.max(1e-12))
                }
            }
        } else {
            // The energy bias enters the exponent alongside the per-basin one,
            // so the two compose rather than one replacing the other.
            let eb = ebias
                .as_ref()
                .map(|b| b.delta(e, e_new, temperature))
                .unwrap_or(0.0);
            let d = delta / temperature.max(1e-12) + eb;
            d < 0.0 || rng.random::<f64>() < portable_exp(-d)
        };
        let mut accept = accept;
        if RIGID && !unquenched {
            // Metropolis at the preset temperature. The threshold rule
            // collapses under a run of small accepts and then cannot
            // cross the gap between rigid cages.
            let rise = (e_new - e) / cfg.temperature.max(1e-12);
            accept = rise <= 0.0 || rng.random::<f64>() < (-rise).exp();
        }
        if RIGID && cfg.n_points > RIGID_HOT_BODIES {
            orient_window += 1;
            if accept {
                orient_yes += 1;
            }
            if orient_window >= RIGID_ACCEPT_BLOCK {
                orient_scale = rigid_step_scale(orient_scale, orient_yes, orient_window);
                orient_window = 0;
                orient_yes = 0;
            }
        }
        // AS-KMC (Chatterjee–Voter 2010): after N_f sightings the
        // intra-packing hop is a frequent process. Raise its barrier
        // (α = 2, their usual superbasin tolerance) so the rare exit
        // is selected. Not another deposit: that is well-tempered
        // filling. This is rate scaling.
        if accept && cfg.adaptive_height {
            let cap = bias_height * cfg.height_revisits.max(1.0);
            if bias.frequent_superbasin(s_old.view(), s_new.view(), cap)
                && rng.random::<f64>() * 2.0 > 1.0
            {
                accept = false;
            }
        }
        // Counted before the tabu veto, so the figure describes the acceptance
        // rule rather than the rule plus whatever the veto happens to remove.
        // White and Mayne report plain basin hopping running near a half, and
        // the temperature that produces it is the parameter every other
        // mechanism here sits downstream of; it has never been measured in this
        // driver.
        if RIGID && returning && (e_new - e).abs() <= 5.0e-2 {
            // Same quenched energy and the same distance key. Adopting it
            // does not leave the basin, so it is not an acceptance the
            // temperature window should see.
            accept = false;
        }
        if RIGID && cfg.n_points <= RIGID_HOT_BODIES && (!returning || (e_new - e).abs() > 5.0e-2) {
            // Same-basin accepts have no energy change, and counting them
            // keeps a rigid chart cold. Only a move that lands on a
            // different minimum says whether the temperature is high enough.
            let changed = accept && (e_new - e).abs() > 5.0e-2;
            rigid_window += 1;
            if changed {
                rigid_hits += 1;
            }
            if rigid_window >= 8 {
                let rate = rigid_hits as f64 / rigid_window as f64;
                let cap = rigid_factor_cap(cfg.n_points);
                if rate < 0.25 {
                    rigid_factor = (rigid_factor * 2.0).min(cap);
                } else if rate > 0.6 {
                    rigid_factor = (rigid_factor / 1.5).max(1.0);
                }
                rigid_window = 0;
                rigid_hits = 0;
            }
        }
        // An uphill step the bare rule accepted is checked with the
        // deposits before the chain moves. A filled destination can
        // still refuse it. The random draw already happened.
        if skip_basin && accept && !RIGID {
            let old_cv = bias.cv(x.view());
            let new_cv = bias.cv(x_new.view());
            let biased =
                (e_new + bias.potential(new_cv.view())) - (e + bias.potential(old_cv.view()));
            if biased > e_new - e {
                accept = false;
            }
        }
        if let Some(factor) = dial.measure(e_new - e, cfg.energy_scale) {
            bias_height *= factor;
            height = AdaptiveHeight::new(0.1, cfg.height_revisits, bias_height);
            bias.set_height(height.height());
        }
        dial.observe(accept);
        if cfg.adaptive_search && !hold_stream {
            ret_windows[rep] += 1;
            if returning {
                ret_yes[rep] += 1;
            } else {
                acc_windows[rep] += 1;
                if accept {
                    acc_yes[rep] += 1;
                }
            }
            if ret_windows[rep] >= 40 && acc_windows[rep] >= 20 {
                let ret_rate = ret_yes[rep] as f64 / ret_windows[rep] as f64;
                let acc_rate = acc_yes[rep] as f64 / acc_windows[rep] as f64;
                ret_windows[rep] = 0;
                ret_yes[rep] = 0;
                acc_windows[rep] = 0;
                acc_yes[rep] = 0;
                if ret_rate > 0.45 || acc_rate > 0.55 {
                    step_scales[rep] = (step_scales[rep] * 1.10).min(1.6);
                } else if acc_rate < 0.12 {
                    step_scales[rep] = (step_scales[rep] * 0.90).max(0.70);
                }
                if acc_rate < 0.15 {
                    temp_scales[rep] = (temp_scales[rep] * 1.10).min(1.5);
                } else if acc_rate > 0.60 {
                    temp_scales[rep] = (temp_scales[rep] * 0.90).max(0.65);
                }
            }
        }
        if accept {
            accepted += 1;
            // Every accepted quench within the window is a candidate stage
            // of the road out of the floor. Offered before the floor can
            // move: a new incumbent redraws every gap, and the bank tolerates
            // stale bands because only the frontier is ever read.
            if seam_trace
                && recordable
                && let (Some(floor), Some(trial)) = (
                    ledger
                        .best_state
                        .as_ref()
                        .and_then(|b| b.as_slice().map(<[f64]>::to_vec)),
                    x_new.as_slice(),
                )
            {
                let gap = crate::catalog::packing_seam_gap(&floor, trial);
                // The two template shares that separate the funnels on the
                // sealed pair: FCC 0.013 against 0.120 and icosahedral
                // 0.307 against 0.120. Whether the isomers smear across
                // that separation the way they smeared across the DECAF
                // gap is what the trace is for.
                let novel = trace_book
                    .as_mut()
                    .and_then(|book| {
                        let share = book.unseen_share(trial);
                        book.observe(trial);
                        share
                    })
                    .unwrap_or(f64::NAN);
                println!(
                    "{{\"kind\":\"seam_trace\",\"hop\":{hops},\"gap\":{gap:.4},\"e\":{e_new:.6},\"novel\":{novel:.4}}}"
                );
            }
            if let Some(seam) = seam.as_mut()
                && recordable
                && let (Some(floor_state), Some(trial)) =
                    (channel_floor_state.as_ref(), x_new.as_slice())
            {
                let share = crate::catalog::icosahedral_share(x_new.view());
                let floor_share = crate::catalog::icosahedral_share(floor_state.view());
                if crate::catalog::fivefold_channel(e_new, channel_floor_energy, share, floor_share)
                    && seam.offer(share, e_new, trial)
                    && frontier_exchange
                {
                    crate::catalog::offer_frontier_post(share, e_new, trial);
                }
            }
            // One arrival on the packing the chain has just moved onto.
            // The pile is what makes returning to the icosahedral shelf
            // expensive, and it only means anything if it counts arrivals
            // the chain actually made.
            if let Some(pave) = pave.as_mut()
                && let Some(slice) = x_new.as_slice()
            {
                let reached = identity.basin_of(x_new.view());
                pave.deposit(
                    reached as u64,
                    slice,
                    cfg.bias_height,
                    cfg.bias_gamma,
                    cfg.temperature,
                );
            }
        }
        // A quarantined funnel is refused whatever the energy. Checked after
        // the acceptance test rather than instead of it, so the veto is
        // visible as a veto rather than folded into the rule.
        // A full quench can fall back onto a geometry the call plateau has
        // already named. The partial-relaxation screen misses it when the
        // screened point is still outside the merge radius, the energy
        // change is then zero, and the hop is accepted. Refusing that
        // geometry before a plateau has named it would move the short
        // searches that never reach the plateau.
        // Empty shelf: the test is the one the short searches take, and it
        // must not describe the landing. A fresh fingerprint would move the
        // pair cache and the trajectory with it.
        decay_shelves_at(
            ShelfDecaySite::BeforeVeto,
            &mut shelf,
            &mut parked_shelves,
            &chains,
            ledger.best,
            e,
        );
        if accept && !shelf.is_empty() && !improved && effective_keying(cfg) == Keying::Distances {
            let veto = if skip_basin {
                let landing = bias.cv(x_new.view());
                shelf_holds(&shelf, landing.view(), e_new, cfg.escape_epsilon)
            } else {
                shelf_holds(&shelf, s_new.view(), e_new, cfg.escape_epsilon)
            };
            if veto {
                accept = false;
                tabu_hits += 1;
            }
        }
        if !tabu.is_empty() && accept && tabu_covers(&tabu, s_new.view(), bias.merge_radius()) {
            accept = false;
            tabu_hits += 1;
        }
        finish_arm(&mut arm_counts, &proposal_action, accept, improved);
        // The quench was recorded before this test. The minima file already
        // has the line; this sets the acceptance column.
        if recordable {
            ledger.mark_last_recorded(accept);
        }
        // The energy bias is one function on every rung, so its factor and its
        // deposits read one temperature whichever rung fills the sample or
        // deposits: the one the coldest rung hops at from the state it holds,
        // at which (gamma - 1) T is the sample's spread. Each rung reads the
        // bias over its own temperature.
        if cfg.energy_bias {
            let occupied = if accept { e_new } else { e };
            if occupied.is_finite() {
                match ebias.as_mut() {
                    Some(b) => {
                        b.deposit(occupied, bias_temperature);
                        if std::env::var("EBIAS_TRACE").is_ok() && b.deposits % 200 == 0 {
                            eprintln!("ebias deposits {} peak {:.4}", b.deposits, b.peak());
                        }
                    }
                    None => {
                        flat_seen.push(occupied);
                        if flat_seen.len() >= flat_sweep {
                            ebias = crate::dos::EnergyBias::from_sample(
                                &flat_seen,
                                bias_temperature,
                                crate::dos::BINS,
                            );
                            flat_seen.clear();
                        }
                    }
                }
            }
        }
        // Under the statistical temperature only the ratio-one rungs record. A
        // rung walking at r times the entropy's slope stands with weight
        // exp(-S/r), which is not the occupancy the estimator fits, so its
        // counts bias the estimate. Measured on a two-rung LJ13 ladder ten
        // times hotter at the top, they heated every rung: the hot rung's
        // energies widened the window the first sweep sets, to bins about twice
        // as wide, and the fitted entropy came out flatter where the coldest
        // rung stands, its estimate 0.27 against 0.11 after one refresh.
        if (cfg.flat_histogram || cfg.statistical_temperature)
            && (ratios[rep] == 1.0 || !cfg.statistical_temperature)
        {
            // The histogram is over where the chain *stands*, so a rejected
            // trial records the state it stayed in. Recording the proposal
            // instead would measure the move library rather than the
            // occupancy, and the occupancy is what the weight has to flatten.
            let occupied = if accept { e_new } else { e };
            if occupied.is_finite() {
                flat_seen.push(occupied);
            }
            if let Some(d) = dos.as_mut() {
                d.observe(occupied);
            }
            flat_since += 1;
            if flat_since >= flat_sweep {
                flat_since = 0;
                match dos.as_mut() {
                    Some(d) => {
                        d.refresh();
                        // The cut walks down with the energies this sweep
                        // actually reached, so the schedule follows the run's
                        // own progress rather than a cooling curve.
                        if let Some((cut, width)) =
                            crate::dos::cut_from(&flat_seen, cfg.flat_quantile)
                        {
                            flat_weight = Some(crate::dos::CutWeight {
                                weight: d.draw(rng),
                                cut,
                                width,
                            });
                        }
                        flat_seen.clear();
                    }
                    None => {
                        // The window comes from the energies the first sweep
                        // reached, padded below by the range it covered so the
                        // chain has somewhere to go that it has not yet been.
                        // Anything past the padding is handled by the linear
                        // extrapolation rather than by clamping.
                        let lo = flat_seen.iter().cloned().fold(f64::INFINITY, f64::min);
                        let hi = flat_seen.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        if lo.is_finite() && hi > lo {
                            let span = hi - lo;
                            let mut d = crate::dos::DensityOfStates::new(
                                lo - span,
                                hi + 0.3 * span,
                                crate::dos::BINS,
                            );
                            for v in flat_seen.iter() {
                                d.observe(*v);
                            }
                            d.refresh();
                            if let Some((cut, width)) =
                                crate::dos::cut_from(&flat_seen, cfg.flat_quantile)
                            {
                                flat_weight = Some(crate::dos::CutWeight {
                                    weight: d.draw(rng),
                                    cut,
                                    width,
                                });
                            }
                            dos = Some(d);
                        }
                        flat_seen.clear();
                    }
                }
            }
        }
        if angular {
            if accept {
                angular_accepted += 1;
            }
            // R adjusted toward the target acceptance, and the sign is the
            // part that has to be right.
            //
            // A low R is the strict criterion: it fires only when some point is
            // very loosely bound, and relocating such a point almost always
            // helps, so acceptance is high. A high R fires on ordinary surface
            // points, where relocation usually hurts. Acceptance therefore
            // falls as R rises, and accepting too often calls for a larger R.
            //
            // Coupled the other way it is positive feedback and runs to a
            // bound: measured at 75 points, five seeds settled near R = 0.11
            // and two ran to the 0.95 ceiling, firing the move on 30000 and
            // 63000 hops of a hundred thousand and ending at -386.30 and
            // -394.99. Wales and Doye report R converging to between 0.40 and
            // 0.44.
            //
            // Robbins-Monro on the acceptance indicator rather than on a
            // cumulative rate. A cumulative rate stops responding once the run
            // is long, so an early transient is never corrected.
            let hit = if accept { 1.0 } else { 0.0 };
            let step = 0.02 / (1.0 + angular_tried as f64 / 500.0).sqrt();
            angular_ratio = (angular_ratio + step * (hit - cfg.angular_target)).clamp(0.05, 0.95);
        } else if let Some(c) = &context {
            // The context is the one the move was chosen in, not the one the
            // chain now stands in: the reward belongs to the decision.
            contextual.update(k, c.view(), if improved || accept { 1.0 } else { 0.0 });
        } else if cfg.allocate_moves {
            // An angular step is not the allocator's, so it does not carry a
            // reward for whichever arm the allocator happened to pick.
            if cfg.depth_reward {
                // How close the move brought the chain to the best it knows.
                // Dense, because every hop produces one, and informative,
                // because its size says how deep rather than merely whether.
                // An auxiliary minimum is not that best: the gap would pay
                // the arm for a quench the chain did not make.
                let depth_floor = if RIGID {
                    ledger.walker_best()
                } else {
                    ledger.best
                };
                // A quench back onto a geometry the plateau has already
                // named scores zero, and zero is the best an arm can earn
                // without beating the record, so the arm that falls onto
                // that shelf takes the later draws. That landing is not a
                // depth. Before a plateau has named anything, every hop
                // still scores, which is what the short pinned searches do.
                let home = !shelf.is_empty()
                    && effective_keying(cfg) == Keying::Distances
                    && if skip_basin {
                        let landing = bias.cv(x_new.view());
                        shelf_holds(&shelf, landing.view(), e_new, cfg.escape_epsilon)
                    } else {
                        shelf_holds(&shelf, s_new.view(), e_new, cfg.escape_epsilon)
                    };
                if !home || improved {
                    depth_allocator.update(k, -(e_new - depth_floor));
                }
            }
            // A rigid accept that only moves centres, or only turns a
            // hydrogen-bond cycle, is not evidence the arm is useful.
            // Paying for it fills the draw with that arm. An improvement
            // of the incumbent is the payment.
            let reward = if RIGID || cfg.improvement_rewards {
                improved
            } else {
                improved || (accept && !(cfg.novel_reward && returning))
            };
            allocator.update(k, reward);
            arm_draws[k] += 1;
            if accept {
                arm_accepts[k] += 1;
            }
            if proposal_action == "swap" {
                swap_share.observe(accept);
            }
            arm_best[k] = arm_best[k].min(e_new);
            // The quench the construction actually reached, which is the only
            // feedback the posterior gets and the reason it costs nothing
            // extra: this relaxation was paid for by the move regardless.
            if let (Some(c), Some(f)) = (&mut constructor, pending_features.take()) {
                c.observe(f.view(), e_new, e);
            }
        }
        // Every hop, accepted or not, so a basin census can tell a minimum
        // that was never proposed from one that was proposed and then lost
        // to the return screen, the record gate or the acceptance test.
        if std::env::var("ANNEAL_HOP_TRACE").is_ok() {
            let max_gradient = validation_gradient
                .as_ref()
                .map(|g| g.iter().fold(0.0_f64, |m, v| m.max(v.abs())))
                .unwrap_or(f64::NAN);
            let coordinates: Vec<String> = x_new.iter().map(|v| format!("{v:.6}")).collect();
            eprintln!(
                "HOPTRACE {{\"hop\":{hops},\"spent\":{},\"arm\":\"{proposal_action}\",\"e\":{e:.8},\"e_screen\":{e_screen:.8},\"e_new\":{e_new:.8},\"best\":{:.8},\"drift\":{drift:.6},\"returning\":{returning},\"screened\":{screened_this},\"unquenched\":{unquenched},\"recordable\":{recordable},\"max_gradient\":{max_gradient:.6e},\"accept\":{accept},\"x\":[{}]}}",
                ledger.spent(),
                ledger.best,
                coordinates.join(",")
            );
        }
        if accept && cfg.calibrate_radius {
            // How far this hop actually moved, in the metric the bias keys on.
            let d: f64 = s_old
                .iter()
                .zip(s_new.iter())
                .map(|(p, q)| (p - q) * (p - q))
                .sum::<f64>()
                .sqrt();
            radius.observe(d);
            if radius.warm() {
                let r = radius.threshold();
                if (r - bias.merge_radius()).abs() > 1e-12 {
                    bias.set_merge_radius(r);
                    identity.set_merge_radius(r);
                }
            }
        }
        if cfg.general_collective && accept && !unquenched {
            let species = cfg
                .species
                .clone()
                .unwrap_or_else(|| vec![0; x_new.len() / 3]);
            if general_taboo.forbids(e_new, x_new.view(), &species) {
                accept = false;
            } else {
                general_taboo.remember(e_new, x_new.view(), &species);
            }
        }
        if accept {
            if !unquenched && (RIGID || cfg.improvement_rewards) {
                stall_archive.offer(e_new, x_new.view());
                cage_archive.offer_cage(
                    e_new,
                    x_new.view(),
                    rigid_cage_key(x_new.view(), cfg.n_points, cage_quantum),
                );
            }
            // An accepted uphill step to a different basin samples the escape
            // distribution, which is the quantity the deposit height has to be
            // commensurate with.
            if cfg.adaptive_height && e_new > e {
                height.observe(e_new - e);
                bias.set_height(height.height());
            }
            // The chain carries the *quenched* geometry, not the perturbed one
            // that produced it. That is White and Mayne's distinction between
            // same-structure and random-structure basin hopping, and they
            // report the first as the better operator: the next proposal is
            // made from a minimum rather than from a point part-way down a
            // slope, so a rejected step does not leave the chain somewhere the
            // landscape was never sampled at.
            //
            // Stated here because "plain basin hopping" is ambiguous without
            // it, and a baseline that is quietly the weaker operator flatters
            // everything measured against it.
            if cfg.cov_perturb {
                // The displacement that was actually accepted, minimum to
                // minimum, with the incumbent's rigid components projected out
                // so net drift of the free cluster does not masquerade as a
                // useful direction.
                let mut d = &x_new - &x;
                let rb = crate::curvature::rigid_basis(x.view());
                crate::curvature::project_rigid_with(&mut d, &rb);
                let norm: f64 = d.iter().map(|v| v * v).sum::<f64>().sqrt();
                if norm > 1e-9 {
                    if cov_buf.len() < 32 {
                        cov_buf.push(d);
                    } else {
                        cov_buf[cov_next] = d;
                        cov_next = (cov_next + 1) % 32;
                    }
                }
            }
            // The chain's own trajectory, not only its record: funnel entry
            // happens through accepted moves that are worse than the best so
            // far, which the improvement trace cannot see.
            if acc_trace {
                let m = crate::structure::ptm(x_new.view(), n, 0.12);
                let mut fcc = 0usize;
                let mut hcp = 0usize;
                let mut ico = 0usize;
                for t in &m {
                    match t.template {
                        crate::structure::Template::FaceCentredCubic => fcc += 1,
                        crate::structure::Template::HexagonalClosePacked => hcp += 1,
                        crate::structure::Template::Icosahedral => ico += 1,
                        _ => {}
                    }
                }
                let arm = if soft_fire {
                    "soft".to_string()
                } else if cov_fire {
                    "cov".to_string()
                } else if angular {
                    "angular".to_string()
                } else {
                    kernels[k].name()
                };
                eprintln!("ACCTRACE hop {hops} e {e_new:.6} arm {arm} ord {fcc}/{hcp}/{ico}");
            }
            // Convergence curves: charged evaluations against the accepted
            // energy, one line per accept; the reader takes the running
            // minimum. ANNEAL_CURVE names the file.
            if let Some(ref path) = curve_path {
                use std::io::Write as _;
                if let Ok(mut fh) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                {
                    let _ = writeln!(fh, "{} {e_new:.8}", ledger.spent());
                }
            }
            accepted_transitions.push(AcceptedTransition {
                hop: hops,
                action: proposal_action,
                from_energy: e,
                to_energy: e_new,
                from_state: x.clone(),
                from_gradient: current_validation_gradient.clone(),
                to_state: x_new.clone(),
                to_gradient: validation_gradient.clone(),
                validated: recordable,
                adopted: true,
            });
            if !returning && let Some(snapshot) = entry_snapshot {
                basin_entry = Some(snapshot);
            }
            moved_basin = !returning;
            adopt_minimum!(
                e_new,
                x_new,
                validation_gradient,
                trial_local_minimum,
                AdoptionHistory::Observed(history_report),
                None,
                None,
                hops
            );
        } else if cfg.budget_window {
            // The biased delta, which is what the chain actually declined, not
            // the raw energy difference. The bias is part of the barrier the
            // chain faces, and estimating the barrier without it measures a
            // landscape the chain is not walking on.
            //
            // Divided by the rung's ratio, because the law sets the coldest
            // rung's temperature: a rise declined at `r T` weighs what one `r`
            // times smaller does at `T`, so the escape floor asks each rung to
            // clear, at its own temperature, what it is failing to cross. The
            // larger rises a hot rung declines would otherwise heat every rung.
            law.observe_rejection(delta / ratios[rep]);
        }
        if !skip_basin {
            let (occupied, seat) = if accept {
                (s_new.view(), seat_new)
            } else {
                (s_old.view(), seat_old)
            };
            let landed_seat = bias.deposit_at(occupied, seat, temperature);
            held_bits.clear();
            held_bits.extend(x.iter().map(|value| value.to_bits()));
            held_cv = Some(if accept { s_new.clone() } else { s_old.clone() });
            held_seat = Some(landed_seat);
            held_count = bias.n_basins();
        }
        // Visits other chains made to the minimum this quench reached, paid
        // into this chain's bias as if it had made them. The count is under
        // the history's membership policy, so with accepted membership only
        // minima some chain stood in are filled. Capped per look, because a
        // shelf the population has sat on for a hundred thousand hops is
        // filled well before the cap and an uncapped loop is pure cost.
        if !cfg.minima_hopping
            && cfg.shared_deposits > 0
            && let (Some(report), Some(cv)) = (history_report, history_cv.as_ref())
        {
            let seen = history_seen.entry(report.minimum).or_insert(0);
            // This chain's own observation is already in its hop deposits.
            let foreign = report
                .visits
                .saturating_sub(*seen)
                .saturating_sub(1)
                .min(cfg.shared_deposits as u64);
            for _ in 0..foreign {
                // Counted as this chain's own visits: the rung owes what the
                // other rung recorded while this bias was parked.
                bias.deposit(cv.view(), temperature);
                shared_deposits += 1;
            }
            *seen = report.visits;
            // Under accepted membership this chain's own adoption raises the
            // count from zero to one after the look; that visit is its own.
            if accept && report.visits == 0 {
                *seen = 1;
            }
        }
        // Core symmetrisation of a newly entered basin (Oakley, Johnston,
        // Wales 2013), quenched and offered to the same acceptance rule as a
        // hop. Once per new basin: the arm form of this move was measured to
        // take half of all draws at 83 per cent acceptance on 75 points,
        // because a symmetric minimum re-symmetrises to itself and an
        // accepted return is still an accept.
        if cfg.point_symmetrise_on_new
            && accept
            && hop_room(hops)
            && !ledger.target_reached()
            && !ledger.stopped()
            && (moved_basin || cfg.point_symmetrise_every_accept)
            && let Some(y) = crate::symmetrise::symmetrise_core_for(
                cfg.detected_symmetry,
                x.view(),
                n,
                cfg.symmetry_tolerance,
                cfg.symmetry_merge_radius,
                cfg.symmetrise_core_fraction,
            )
        {
            let (es, xs) = relax(ledger, y.view(), cfg.relax_steps);
            if es.is_finite() && xs.len() == x.len() {
                let sym_gradient = record_quenched_answer(
                    cfg,
                    ledger,
                    &mut grad,
                    es,
                    xs.view(),
                    &mut unconverged_records,
                );
                hops += 1;
                symmetrised += 1;
                let d = (es - e) / temperature.max(1e-12);
                if d < 0.0 || rng.random::<f64>() < portable_exp(-d) {
                    if es < e {
                        symmetry_gain += e - es;
                    }
                    adopt_minimum!(
                        es,
                        xs,
                        sym_gradient,
                        None,
                        AdoptionHistory::Fresh,
                        None,
                        Some("point-symmetrise"),
                        hops
                    );
                }
            }
        }
        // Orbit completion of a newly entered basin: the core's point group
        // applied to the whole cluster, so surface atoms move onto the empty
        // orbit positions the core implies. Once per new basin, every
        // candidate the core asks for is quenched and recorded, and the
        // lowest is offered to the raw Metropolis test. When the chain is
        // stuck and the completion ends in the filled basin of the lowest
        // structure seen, it faces the biased test a hop faces instead: on
        // raw energy alone it carries the chain back to the shelf it is
        // stuck on. A filled basin above that shelf is often where the
        // chain goes on to the minimum, so a return there stays raw.
        // Under a shared history each minimum is completed by one chain only,
        // and every product is reported, so other chains recognise it.
        let mut orbit_offer = None;
        let run_orbit_now = if cfg.adaptive_search && !hold_stream {
            if cfg.packing_surface().orbit_on_new
                && accept
                && hop_room(hops)
                && (moved_basin || cfg.point_symmetrise_every_accept)
            {
                orbit_checks += 1;
                orbit_checks.is_multiple_of(orbit_skip_mod.min(8))
            } else {
                false
            }
        } else {
            true
        };
        let orbit_best_before = ledger.best;
        if run_orbit_now
            && cfg.packing_surface().orbit_on_new
            && accept
            && hop_room(hops)
            && !ledger.target_reached()
            && !ledger.stopped()
            && (moved_basin || cfg.point_symmetrise_every_accept)
            && history_here
                .zip(history.as_deref_mut())
                .is_none_or(|(m, h)| h.claim_completion(m))
        {
            let candidates = crate::packing::orbit_candidates_for(
                cfg.detected_symmetry,
                x.view(),
                n,
                cfg.orbit_core,
                cfg.symmetry_tolerance,
                cfg.symmetry_merge_radius,
                cfg.symmetrise_core_fraction,
                cfg.min_separation,
            );
            for (k, y) in candidates.iter().enumerate() {
                if ledger.target_reached() || ledger.stopped() {
                    break;
                }
                if candidates[..k]
                    .iter()
                    .any(|earlier| hop_is_identity(earlier.view(), y.view()))
                {
                    orbit_duplicates += 1;
                    continue;
                }
                let (es, xs) = relax(ledger, y.view(), cfg.relax_steps);
                if es.is_finite() && xs.len() == x.len() {
                    let sym_gradient = record_quenched_answer(
                        cfg,
                        ledger,
                        &mut grad,
                        es,
                        xs.view(),
                        &mut unconverged_records,
                    );
                    hops += 1;
                    orbits_completed += 1;
                    let product_report = match (history.as_deref_mut(), sym_gradient.as_ref()) {
                        (Some(h), Some(g)) => {
                            let report = h.observe(es, xs.view(), g.view());
                            if let Some(r) = report {
                                history_observations += 1;
                                history_new += usize::from(r.is_new);
                            }
                            report
                        }
                        _ => None,
                    };
                    if orbit_offer
                        .as_ref()
                        .is_none_or(|(lowest, _, _, _)| es < *lowest)
                    {
                        orbit_offer = Some((es, xs, sym_gradient, product_report));
                    }
                }
            }
        }
        if let Some((es, xs, sym_gradient, product_report)) = orbit_offer {
            let orbit_improved_best = ledger.best < orbit_best_before - STRICT_IMPROVEMENT;
            if cfg.adaptive_search {
                if orbit_improved_best {
                    orbit_misses = 0;
                    orbit_skip_mod = 1;
                } else {
                    orbit_misses += 1;
                    if orbit_misses >= 8 {
                        orbit_skip_mod = (orbit_skip_mod * 2).min(8);
                        orbit_misses = 0;
                    }
                }
            }
            let mut biases: Vec<&dyn Bias> = Vec::new();
            if stalled(cfg, quiet, longest_quiet)
                && returns_to_deposit(&bias, xs.view())
                && returns_to_best(&bias, ledger.best_state.as_ref(), xs.view())
            {
                biases.push(&bias);
                if let Some(sp) = spectral.as_ref() {
                    biases.push(sp);
                }
            }
            if biased_metropolis(&biases, (e, x.view()), (es, xs.view()), temperature, rng) {
                if es < e {
                    orbit_gain += e - es;
                }
                let evidence = match product_report {
                    Some(report) => AdoptionHistory::Observed(Some(report)),
                    None => AdoptionHistory::Fresh,
                };
                adopt_minimum!(
                    es,
                    xs,
                    sym_gradient,
                    None,
                    evidence,
                    None,
                    Some("orbit-completion"),
                    hops
                );
            }
        }
        // Graph edge + Fiedler deposit at the chain's current basin. Called
        // every hop (accepted or not) so the coordinate tracks occupation;
        // only accepted moves grow the graph (visit records last→current).
        if let Some(sp) = spectral.as_mut() {
            sp.visit(x.view(), temperature);
        }

        // A climb out of the funnel, when nothing else is working.
        //
        // Under minima hopping the escape scale also multiplies the overshoot:
        // a chain that has been revisiting is thrown further past the ridge it
        // just crossed, which is the same feedback law on a quantity that can
        // actually leave a basin.
        if improved {
            longest_quiet = longest_quiet.max(quiet);
            quiet = 0;
        } else {
            quiet += 1;
        }
        let mut stuck = stalled(cfg, quiet, longest_quiet);
        // Basin hopping with occasional jumping (Iwamatsu and Okabe, Chem.
        // Phys. Lett. 399, 396 (2004)): after `jump_patience` hops without
        // improvement, take `jump_steps` collective displacements with no
        // quench and no acceptance test, then quench and continue from
        // wherever that lands. The walk keeps most of the structure, so the
        // landing is a neighbouring region rather than a random start,
        // which is what the measured shelf needs: the control at ten times
        // the budget left the icosahedral shelf about once per several
        // hundred thousand hops, and a fresh random start pays the descent
        // again and lands on the shelf with the same odds.
        if cfg.jump_on_stall
            && hop_room(hops)
            && !ledger.target_reached()
            && !ledger.stopped()
            && cfg.jump_patience > 0
            && quiet >= cfg.jump_patience
            && quiet.is_multiple_of(cfg.jump_patience)
        {
            let mut y = x.clone();
            for _ in 0..cfg.jump_steps.max(1) {
                for v in y.iter_mut() {
                    *v += rng.random_range(-cfg.jump_step..cfg.jump_step);
                }
            }
            let (ej, xj) = relax(ledger, y.view(), cfg.relax_steps);
            if ej.is_finite() && xj.len() == x.len() && quench_is_sane(cfg, ej, xj.view()) {
                let jump_gradient = record_quenched_answer(
                    cfg,
                    ledger,
                    &mut grad,
                    ej,
                    xj.view(),
                    &mut unconverged_records,
                );
                hops += 1;
                jumps += 1;
                adopt_minimum!(
                    ej,
                    xj,
                    jump_gradient,
                    None,
                    AdoptionHistory::Fresh,
                    None,
                    Some("stall-jump"),
                    hops
                );
                longest_quiet = longest_quiet.max(quiet);
                quiet = 0;
                clear_stuck_after_jump(&mut stuck);
            }
        }
        // Where the chain stands after the acceptance test, computed once for
        // every consumer that wants it.
        let landed = if accept && here_before.is_some() {
            let now = identity.basin_of(x.view());
            here = Some(now);
            Some(now)
        } else {
            None
        };
        if cfg.adaptive_search
            && !hold_stream
            && !forced_return_twin
            && let (Some(previous), Some(now)) = (here_before, landed)
            && previous == now
        {
            revisit_kick[rep] = true;
        }
        if let (Some(sb), Some(from), Some(now)) = (superbasin.as_mut(), here_before, landed) {
            sb.observe_accepted(from, now);
            // Every accepted state is a landing point: the chain is standing
            // on it and continuing from it.
            if !unquenched {
                sb.keep(now, e, x.view());
            }
        }
        if cfg.track_funnels {
            // Accepted hops only. A rejected proposal says the chain declined
            // to move, which is a statement about the acceptance rule rather
            // than about reachability.
            if let (Some(prev), Some(now)) = (here_before, landed) {
                funnels.record(prev, now);
            }
            if funnels.pending() >= cfg.funnel_period && funnels.len() >= 8 {
                funnel_split = funnels.split().ok();
            }
        }
        // A stuck chain restarts from the shared frontier rather than
        // symmetrising or escaping in place. This is the cloning step of
        // the seam ladder: the stage the ensemble has already reached is
        // restored to full population before the next attempt, so the
        // frontier arrival rate stays constant in the depth of the road
        // instead of decaying by one factor per stage
        // (Hop.cloning_dominates). The jump replaces the state and its
        // energy and nothing else; Metropolis continues raw.
        if quiet >= seam_patience
            && !ledger.target_reached()
            && !ledger.stopped()
            && let Some(bank) = seam.as_ref()
            && let Some((_, frontier_energy, frontier_state)) =
                bank.restart(0.25, rng.random::<f64>())
            && frontier_state.len() == x.len()
        {
            let frontier_coords = Array1::from(frontier_state.to_vec());
            if quench_is_sane(cfg, frontier_energy, frontier_coords.view()) {
                adopt_minimum!(
                    frontier_energy,
                    frontier_coords,
                    None,
                    None,
                    AdoptionHistory::Fresh,
                    None,
                    Some("seam-frontier"),
                    hops
                );
                quiet = 0;
                longest_quiet = 0;
                restarts += 1;
                continue;
            }
        }
        if cfg.symmetrise_on_stall
            && stuck
            && hop_room(hops)
            && !ledger.target_reached()
            && !ledger.stopped()
        {
            let withhold = cfg.active_region.is_some() || cfg.frozen.is_some();
            if withhold {
                // Withhold Ih-preserving symmetrise on a packing cluster,
                // and never run CNA or point-group symmetrise on a slab.
                // A molecule without a frozen frame still uses the branch
                // below. The 555 fraction is an observation, not a hop
                // target.
                quiet = 0;
                longest_quiet = 0;
            } else {
                // The stall counter is cleared here, not only in the escape
                // branches below. Without it a stuck chain satisfies the condition
                // on every subsequent hop and symmetrises on every one: measured at
                // 98 points, 57989 firings in a single run, about one hop in seven,
                // and the seed came back at -539.81 against a target of -543.67.
                quiet = 0;
                longest_quiet = 0;
                // The structure is pushed onto whatever approximate symmetry it
                // has and quenched. Taken only when it improves: unlike a funnel
                // escape, this is a guess about where the answer is, not a way out
                // of where the chain is.
                // The whole point group, not one axis. A tetrahedral structure is
                // not produced by averaging orbits under a single three-fold
                // rotation; the tetrahedral group is generated by a three-fold and
                // a two-fold together, and the 98-point global minimum is
                // tetrahedral. Detecting several axes and closing them into a group
                // is what makes this the published scheme rather than an axial
                // constraint wearing its name.
                if n < 2 {
                    continue;
                }
                let symmetrised_state = if cfg.detected_symmetry {
                    let orders = crate::symmetrise::orders_held(n);
                    let cands = crate::symmetrise::detect_orders(
                        x.view(),
                        n,
                        &orders,
                        cfg.symmetry_tolerance,
                    );
                    let detected_orders: Vec<usize> =
                        cands.iter().map(|candidate| candidate.order).collect();
                    match crate::symmetrise::generate_closed_group(&cands, 120) {
                        Some(group) if group.len() > 1 => Some(match cfg.species.as_deref() {
                            Some(species) if species.len() == n => {
                                crate::symmetrise::symmetrise_group_within(
                                    x.view(),
                                    n,
                                    &group,
                                    cfg.symmetry_merge_radius,
                                    species,
                                )
                            }
                            _ => crate::symmetrise::symmetrise_group(
                                x.view(),
                                n,
                                &group,
                                cfg.symmetry_merge_radius,
                            ),
                        }),
                        Some(_) => crate::symmetrise::symmetrise_detected(
                            x.view(),
                            n,
                            &detected_orders,
                            cfg.symmetry_tolerance,
                            cfg.symmetry_merge_radius,
                        )
                        .map(|(y, _)| y),
                        None => None,
                    }
                } else {
                    let mut cands: Vec<crate::symmetrise::Candidate> = Vec::new();
                    for order in [2usize, 3, 4, 5, 6] {
                        if let Some(c) = crate::symmetrise::detect_crystallographic(
                            x.view(),
                            n,
                            &[order],
                            cfg.symmetry_tolerance,
                        ) {
                            cands.push(c);
                        }
                    }
                    if let Some(group) =
                        crate::symmetrise::generate_group_for(cfg.detected_symmetry, &cands, 60)
                        && group.len() > 1
                    {
                        Some(match cfg.species.as_deref() {
                            Some(species) if species.len() == n => {
                                crate::symmetrise::symmetrise_group_within(
                                    x.view(),
                                    n,
                                    &group,
                                    cfg.symmetry_merge_radius,
                                    species,
                                )
                            }
                            _ => crate::symmetrise::symmetrise_group(
                                x.view(),
                                n,
                                &group,
                                cfg.symmetry_merge_radius,
                            ),
                        })
                    } else {
                        crate::symmetrise::symmetrise_detected_crystallographic(
                            x.view(),
                            n,
                            &[2, 3, 4, 5, 6],
                            cfg.symmetry_tolerance,
                            cfg.symmetry_merge_radius,
                        )
                        .map(|(y, _)| y)
                    }
                };
                if let Some(y) = symmetrised_state {
                    let (es, xs) = relax(ledger, y.view(), cfg.relax_steps);
                    let sym_gradient = record_quenched_answer(
                        cfg,
                        ledger,
                        &mut grad,
                        es,
                        xs.view(),
                        &mut unconverged_records,
                    );
                    hops += 1;
                    symmetrised += 1;
                    if es < e && quench_is_sane(cfg, es, xs.view()) {
                        symmetry_gain += e - es;
                        adopt_minimum!(
                            es,
                            xs,
                            sym_gradient,
                            None,
                            AdoptionHistory::Fresh,
                            None,
                            Some("stall-symmetrise"),
                            hops
                        );
                        stuck = false;
                        directed_leave = false;
                    }
                }
            }
        }
        decay_shelves_at(
            ShelfDecaySite::BeforeStall,
            &mut shelf,
            &mut parked_shelves,
            &chains,
            ledger.best,
            e,
        );
        if cfg.tabu_on_stall && stuck && effective_keying(cfg) != Keying::Distances {
            // The funnel the chain has been unable to leave, named by where it
            // is standing. Distance keying names that place on the shelf
            // below. A second fingerprint would count the same stall twice.
            quarantine_fingerprint(
                &mut tabu,
                bias.cv(x.view()),
                bias.merge_radius(),
                cfg.tabu_capacity,
            );
        }
        if cfg.tabu_on_stall
            && (stuck || directed_leave)
            && effective_keying(cfg) == Keying::Distances
        {
            // Distance keying records the stall here. The funnel list stays
            // empty, so the outcome counts one quarantine. The hop counter
            // that list waits on does not fall inside a paper budget: the
            // call plateau above is the leave that runs. That leave used to
            // clear the quiet count before the landing was known, so the
            // funnel list stayed empty and a quench back onto this same
            // geometry was accepted again after every restart. The merge
            // ball is the wrong width for that refusal.
            // A neighbouring minimum can sit inside that merge ball, so
            // refusing the ball can stop a walk that still reaches a new
            // minimum.
            quarantine_geometry(
                &mut shelf,
                bias.cv(x.view()),
                e,
                cfg.escape_epsilon,
                cfg.tabu_capacity,
            );
        }
        // Tabu names the basin. It does not redraw the cluster.
        // Coupling the two sampled Doye's wide icosahedral funnel
        // (J. Chem. Phys. 111, 8417 (1999)): a random restart lands
        // back on Mackay. The call plateau above is the directed leave
        // when the climb is on, and it is not a draw among the stall arms.
        // Each stall arm can take a hop, and the quench above may have taken
        // the last one the cap allows. The climb can take up to three, one
        // per lattice growth and one for its activation quench, so each of
        // those rechecks.
        let mut leave_pick: Option<usize> = None;
        let cap_arm = stall_arms.iter().position(|arm| *arm == "cap");
        let mut cap_turn: Option<Array1<f64>> = None;
        let has_entry = basin_entry.is_some();
        let stall_response = {
            let mut acts = |arm: usize, rng: &mut R| {
                if !stall_arm_ready(stall_arms[arm], has_entry) {
                    return false;
                }
                // A climb with no gradient cannot activate. The draw still
                // enters it, and that entry clears the stall clock below.
                if Some(arm) != cap_arm {
                    return true;
                }
                begin_arm(&mut arm_counts, "cap");
                let turned = crate::cap_twist::propose(x.view(), n, rng);
                if hop_is_identity(x.view(), turned.view()) {
                    finish_arm(&mut arm_counts, "cap", false, false);
                    false
                } else {
                    cap_turn = Some(turned);
                    true
                }
            };
            // A closed run does not start another stall arm. The cap turn
            // and the climb both stay on the develop side of this choice.
            if !hop_room(hops) || ledger.target_reached() || ledger.stopped() {
                None
            } else if directed_leave && leave_arms.len() > 1 {
                leave_pick = draw_stall_arm(&leave_allocator, rng, |pick, rng| {
                    acts(leave_arms[pick], rng)
                });
                leave_pick.map(|pick| leave_arms[pick])
            } else if directed_leave {
                stall_arms.iter().position(|arm| *arm == "climb")
            } else if stuck && stall_arms.len() > 1 {
                draw_leaving_stall_arm(&stall_allocator, &stall_non_leaves, rng, &mut acts)
            } else if stuck && stall_arms.len() == 1 && stall_arms[0] == "climb" {
                // A lone climb still answers the stall without a gradient.
                // It cannot activate, but entering the arm clears the stall
                // clock so the same stall is not answered on every hop.
                Some(0)
            } else if stuck && !stall_arms.is_empty() {
                Some(0).filter(|&arm| acts(arm, rng))
            } else {
                None
            }
        };
        // Uniform failure rule for all stall arms (`restart`, `trail`, `cap`,
        // `climb`): every arm that attempts an escape records `begin_arm` on
        // proposal. If the relaxed state passes `quench_is_sane`, the arm
        // resets `quiet`/`longest_quiet`, records `finish_arm(..., true,
        // improved)`, adopts the minimum, and sets `stall_outcome` so the
        // bandit allocator updates on the reached depth. A rejected or
        // uncompleted attempt records a failed proposal (`finish_arm(...,
        // false, false)`) and leaves `stall_outcome = None` so the allocator
        // receives no synthetic reward. A rejected `restart`, `trail` or
        // `cap` quench also preserves `quiet`/`longest_quiet` and
        // `basin_entry`. The `climb` arm clears `quiet`/`longest_quiet` when
        // it is entered, including a gradient-free draw and a multi-species
        // seat move, so `stuck` does not refire on every subsequent iteration.
        let stalled_from = e;
        let mut stall_outcome: Option<f64> = None;
        let mut stall_attempted = false;
        if stall_response.map(|arm| stall_arms[arm] == "restart") == Some(true) {
            begin_arm(&mut arm_counts, "stall-restart");
            stall_attempted = true;
            let fresh = if let Some(groups) = cfg.move_library.declared_groups() {
                // Keep each rigid group's internal geometry; only the
                // packing is redrawn. An atomic redraw overlaps waters.
                repack_rigid_groups(start, groups, cfg.length_scale, rng)
            } else {
                random_cluster_in_radius(n, cfg.start_radius(), cfg.min_separation, rng)
            };
            let (ef, xf) = relax(ledger, fresh.view(), cfg.relax_steps);
            let restart_gradient = record_quenched_answer(
                cfg,
                ledger,
                &mut grad,
                ef,
                xf.view(),
                &mut unconverged_records,
            );
            if quench_is_sane(cfg, ef, xf.view()) {
                hops += 1;
                // A redraw that quenches back onto a shelf this rung has already
                // failed to leave is not a restart. Adopting it would clear the
                // stall and the next redraw would do the same, and scoring zero
                // depth would outrank an uphill leave whose gain is negative.
                let restart_home = stall_landing_on_shelf(cfg, &shelf, &bias, xf.view(), ef);
                if restart_home {
                    tabu_hits += 1;
                    finish_arm(&mut arm_counts, "stall-restart", false, false);
                } else {
                    quiet = 0;
                    longest_quiet = 0;
                    restarts += 1;
                    finish_arm(&mut arm_counts, "stall-restart", true, ef < stalled_from);
                    adopt_minimum!(
                        ef,
                        xf,
                        restart_gradient,
                        None,
                        AdoptionHistory::Fresh,
                        None,
                        Some("stall-restart"),
                        hops
                    );
                    stall_outcome = Some(stalled_from - e);
                }
            } else {
                finish_arm(&mut arm_counts, "stall-restart", false, false);
            }
        }
        if stall_response.map(|arm| stall_arms[arm] == "trail") == Some(true)
            && let Some(x_entry) = basin_entry.as_ref()
        {
            begin_arm(&mut arm_counts, "stall-trail");
            stall_attempted = true;
            // Outward is from the minimum toward the entry, continued past it
            // with noise, so the restart leans toward the ridge the chain
            // crossed on the way in rather than back down the funnel.
            let mut exit = x_entry.clone();
            let outward: Vec<f64> = x_entry
                .iter()
                .zip(x.iter())
                .map(|(entry, minimum)| entry - minimum)
                .collect();
            let norm = outward.iter().map(|v| v * v).sum::<f64>().sqrt();
            for (index, value) in exit.iter_mut().enumerate() {
                let along = if norm > 0.0 {
                    outward[index] / norm
                } else {
                    0.0
                };
                *value += cfg.escape_amplitude * (0.5 * along + rng.random::<f64>() - 0.5);
            }
            let (ee, xe) = relax(ledger, exit.view(), cfg.relax_steps);
            let trail_gradient = record_quenched_answer(
                cfg,
                ledger,
                &mut grad,
                ee,
                xe.view(),
                &mut unconverged_records,
            );
            if quench_is_sane(cfg, ee, xe.view()) {
                basin_entry = None;
                hops += 1;
                let trail_home = stall_landing_on_shelf(cfg, &shelf, &bias, xe.view(), ee);
                if !finish_stall_leave("trail", trail_home, &mut quiet, &mut longest_quiet) {
                    tabu_hits += 1;
                    finish_arm(&mut arm_counts, "stall-trail", false, false);
                } else {
                    stall_escapes += 1;
                    trail_escapes += 1;
                    if ee < e {
                        stall_escape_gain += e - ee;
                    }
                    finish_arm(&mut arm_counts, "stall-trail", true, ee < stalled_from);
                    // Taken whatever its energy, exactly as a climb that lands
                    // somewhere else: the chain has shown it cannot improve
                    // from where it stands.
                    adopt_minimum!(
                        ee,
                        xe,
                        trail_gradient,
                        None,
                        AdoptionHistory::Fresh,
                        None,
                        Some("stall-trail"),
                        hops
                    );
                    stall_outcome = Some(stalled_from - e);
                }
            } else {
                finish_arm(&mut arm_counts, "stall-trail", false, false);
            }
        }
        if let Some(turned) = cap_turn.take() {
            stall_attempted = true;
            let (ec, xc) = relax(ledger, turned.view(), cfg.relax_steps);
            let cap_gradient = record_quenched_answer(
                cfg,
                ledger,
                &mut grad,
                ec,
                xc.view(),
                &mut unconverged_records,
            );
            if quench_is_sane(cfg, ec, xc.view()) {
                hops += 1;
                let cap_home = stall_landing_on_shelf(cfg, &shelf, &bias, xc.view(), ec);
                if !finish_stall_leave("cap", cap_home, &mut quiet, &mut longest_quiet) {
                    tabu_hits += 1;
                    finish_arm(&mut arm_counts, "cap", false, false);
                } else {
                    stall_escapes += 1;
                    cap_escapes += 1;
                    if ec < e {
                        stall_escape_gain += e - ec;
                    }
                    finish_arm(&mut arm_counts, "cap", true, ec < stalled_from);
                    // Taken whatever its energy, as the trail is: the turned cap
                    // is a different stacking, and its value is that it is one.
                    adopt_minimum!(
                        ec,
                        xc,
                        cap_gradient,
                        None,
                        AdoptionHistory::Fresh,
                        None,
                        Some("stall-cap"),
                        hops
                    );
                    stall_outcome = Some(stalled_from - e);
                }
            } else {
                finish_arm(&mut arm_counts, "cap", false, false);
            }
        }
        if stall_response.map(|arm| stall_arms[arm] == "climb") == Some(true) {
            // The climb arm clears the stall clock before it moves. A later
            // landing back on the shelf leaves that cleared clock alone.
            quiet = 0;
            longest_quiet = 0;
            // A plateau return through the screen bank is only for a true
            // multi-label chain. A one-label run, even with frozen atoms or an
            // active region, stays on the ordinary activation path below.
            if directed_leave && multi_species {
                let here_key = bias.cv(x.view());
                let barred: Vec<f64> = diverse_bar.iter().copied().collect();
                let seat = general::diverse_seat(
                    &screen_bank,
                    here_key.view(),
                    e,
                    bias.merge_radius(),
                    &barred,
                );
                // Filed seats are already in the ledger, so none of them
                // is below `ledger.best`. The move is a descent from the
                // chain, which is standing above the seat it stored.
                if let Some((other_energy, other_state)) = seat
                    && other_energy < e - 1e-6
                {
                    let other_gradient = record_quenched_answer(
                        cfg,
                        ledger,
                        &mut grad,
                        other_energy,
                        other_state.view(),
                        &mut unconverged_records,
                    );
                    if grad.is_none() || other_gradient.is_some() {
                        diverse_bar.push_back(other_energy);
                        while diverse_bar.len() > crate::methods::stall_archive::MEMORY {
                            diverse_bar.pop_front();
                        }
                        e = other_energy;
                        x = other_state;
                        current_validation_gradient = other_gradient;
                        here = None;
                        soft_cache = None;
                        basin_entry = None;
                    }
                }
            }
            let directed_source = directed_stall_source(
                cfg.align_directed_stall_source,
                directed_leave,
                ledger.best_state.as_ref(),
            );
            if directed_leave
                && hop_room(hops)
                && claim_observed_basis_probe(
                    cfg,
                    ledger,
                    basis_evidence,
                    || *here.get_or_insert_with(|| identity.basin_of(x.view())),
                    &mut observed_basis_seen,
                )
                && let Some(candidate) = crate::lattice::observed_basis_candidate(x.view(), true)
            {
                // The slice is the room left on the walk, not its original
                // allocation. The caller's stop is shared so a flag raised
                // inside the quench refuses every later charge.
                let before = ledger.spent();
                let mut side_ledger = ledger.slice(ledger.remaining());
                let (basis_energy, basis_state) =
                    relax(&mut side_ledger, candidate.view(), cfg.relax_steps);
                let sane = !basis_state.is_empty()
                    && quench_is_sane(cfg, basis_energy, basis_state.view());
                let required = grad.is_some();
                // The quench may have closed the run. The follow-up
                // gradient is another side call and does not start.
                let follow_up = sane
                    && side_call_allowed(ledger)
                    && !side_ledger.stopped()
                    && side_ledger.remaining() > 0;
                let gradient = if follow_up {
                    grad.as_deref_mut().and_then(|evaluate| {
                        if !side_call_allowed(ledger)
                            || side_ledger.stopped()
                            || side_ledger.remaining() == 0
                        {
                            return None;
                        }
                        evaluate(&mut side_ledger, basis_state.view()).filter(|values| {
                            answer_gradient_ok(cfg, values.view(), basis_state.len())
                        })
                    })
                } else {
                    None
                };
                ledger.settle_child(&side_ledger, 0);
                let cost = ledger.spent().saturating_sub(before);
                observed_basis_spent = observed_basis_spent.saturating_add(cost);
                charged_at_best = charged_at_best.saturating_add(cost);
                last_polish_spent = last_polish_spent.saturating_add(cost);
                next_reoccupy = next_reoccupy.saturating_add(cost);
                reorder_wait = reorder_wait.saturating_add(cost);
                let recordable = answer_is_recordable(
                    cfg,
                    ledger,
                    basis_energy,
                    basis_state.view(),
                    false,
                    required,
                    gradient.is_some(),
                );
                if !recordable {
                    unconverged_records += 1;
                } else if ledger.below_target(basis_energy) {
                    // Recording settles the quench that already ran. It is
                    // not another side call, so an empty remainder does not
                    // drop it.
                    ledger.record(basis_energy, basis_state.view());
                } else if observed_basis_best
                    .as_ref()
                    .is_none_or(|(energy, _)| basis_energy < *energy)
                {
                    observed_basis_best = Some((basis_energy, basis_state));
                }
                if ledger.target_reached() || ledger.stopped() || side_ledger.stopped() {
                    break HopStop::of_closed(ledger);
                }
            }
            if stall_outcome.is_none()
                && hop_room(hops)
                && side_call_allowed(ledger)
                && let Some(g) = grad.as_deref_mut()
            {
                begin_arm(&mut arm_counts, "stall-climb");
                stall_attempted = true;
                let scale = if cfg.minima_hopping {
                    feedback.escape()
                } else {
                    1.0
                };
                let act = Activation {
                    step: cfg.escape_amplitude,
                    overshoot: cfg.escape_overshoot * scale,
                    max_steps: cfg.escape_max_climb,
                    lanczos_steps: cfg.escape_lanczos_steps,
                    epsilon: cfg.escape_epsilon,
                    detected_symmetry: cfg.detected_symmetry,
                    ..Activation::default()
                };
                let sign = if rng.random::<bool>() { 1.0 } else { -1.0 };
                let source = directed_source.as_ref().unwrap_or(&x);
                if let Some(o) = activate(
                    source.view(),
                    |y| {
                        if !side_call_allowed(ledger) {
                            return None;
                        }
                        g(ledger, y)
                    },
                    &act,
                    sign,
                ) {
                    soft_escapes += 1;
                    if o.crossed {
                        soft_crossed += 1;
                    }
                    soft_lambda += o.lambda;
                    // A spent budget still quenches: the relaxation charges
                    // nothing and the chain adopts the point already in hand.
                    // A target or a caller stop does not start that quench.
                    if ledger.target_reached() || ledger.stopped() {
                        break HopStop::of_closed(ledger);
                    }
                    let (ee, xe) = relax(ledger, o.state.view(), cfg.relax_steps);
                    let escape_gradient = record_quenched_answer(
                        cfg,
                        ledger,
                        &mut grad,
                        ee,
                        xe.view(),
                        &mut unconverged_records,
                    );
                    if quench_is_sane(cfg, ee, xe.view()) {
                        hops += 1;
                        // Taken whatever its energy when the landing is a
                        // different minimum. The chain has already shown it
                        // cannot improve from where it is, so the value of the
                        // new structure is that it is somewhere else. The same
                        // minimum is the shelf: it is not a leave, so it carries
                        // no depth score. The chain still stands on the
                        // requenched landing. Keeping the pre-climb coordinates
                        // leaves the walk off the funnel the climb returned to.
                        let climb_home = stall_landing_on_shelf(cfg, &shelf, &bias, xe.view(), ee);
                        if !finish_stall_leave("climb", climb_home, &mut quiet, &mut longest_quiet)
                        {
                            tabu_hits += 1;
                            finish_arm(&mut arm_counts, "stall-climb", false, false);
                            adopt_minimum!(
                                ee,
                                xe,
                                escape_gradient,
                                None,
                                AdoptionHistory::Fresh,
                                None,
                                Some("stall-climb"),
                                hops
                            );
                        } else {
                            stall_escapes += 1;
                            if ee < e {
                                stall_escape_gain += e - ee;
                            }
                            finish_arm(&mut arm_counts, "stall-climb", true, ee < stalled_from);
                            // Taken whatever its energy. The chain has already shown it
                            // cannot improve from where it is, so the value of the new
                            // structure is that it is somewhere else.
                            let local_feedback = if cfg.minima_hopping {
                                let from = if directed_source.is_some() {
                                    identity.basin_of(source.view())
                                } else {
                                    here.unwrap_or_else(|| identity.basin_of(x.view()))
                                };
                                let reached = identity.basin_of(xe.view());
                                Some((Some(from), reached))
                            } else {
                                None
                            };
                            adopt_minimum!(
                                ee,
                                xe,
                                escape_gradient,
                                local_feedback.map(|(_, reached)| reached),
                                AdoptionHistory::Fresh,
                                local_feedback,
                                Some("stall-climb"),
                                hops
                            );
                            stall_outcome = Some(stalled_from - e);
                        }
                    } else {
                        finish_arm(&mut arm_counts, "stall-climb", false, false);
                    }
                } else {
                    finish_arm(&mut arm_counts, "stall-climb", false, false);
                }
            }
        }
        if cfg.retry_noop_stall_leave && leave_due && stall_outcome.is_some() {
            charged_at_best = ledger.spent();
        }
        if let (Some(pick), Some(gain)) = (leave_pick, stall_outcome) {
            leave_allocator.update(pick, gain);
        }
        if let Some(arm) = stall_response {
            if let Some(gain) = stall_outcome {
                note_stall_reward(&mut stall_allocator, arm, stall_arms[arm], gain);
            } else if stall_attempted {
                stall_non_leaves[arm] += 1;
            }
        }
        // A new best is the one state worth sharing, and the census a shared
        // run identifies basins in was calibrated at the share tolerance,
        // which neither the ordinary record gate nor an escape's capped
        // relaxation reaches. One choke point covers every route a best can
        // arrive by, hop records and stall escapes alike: whenever this
        // iteration deepened the ledger, its best state is polished through
        // the relax closure, which owns boundary recording and share-grade
        // validation, so the polished minimum enters the boundary record the
        // checkpoint offer loop already reads. Bounded by the number of
        // improvement events and charged like any other relaxation.
        // Two triggers, one mechanism. A deepened record is worth sharing on
        // its own; a move into a fresh basin is worth registering because a
        // census that only knows record-breakers cannot tell a chain it is
        // walking into a basin someone has already searched, and telling it
        // exactly that is what the shared catalog is for. The cooldown
        // bounds the visit trigger so polishing can never take more than
        // about a fifth of the budget on a chain that hops basins every
        // slice.
        let improved_record = ledger.best < best_before_iteration - STRICT_IMPROVEMENT;
        if improved_record && cfg.polish_on_improve {
            polish_improved_incumbent(
                cfg,
                ledger,
                &mut improve,
                &mut improvements,
                hops,
                bias.n_basins(),
            );
        }
        let visit_due = moved_basin
            && ledger.spent().saturating_sub(last_polish_spent)
                >= cfg.polish_records.saturating_mul(4);
        if cfg.polish_records > 0
            && !ledger.target_reached()
            && !ledger.stopped()
            && (improved_record || visit_due)
            && let Some(best_state) = if improved_record {
                ledger.best_state.clone()
            } else {
                Some(x.clone())
            }
        {
            last_polish_spent = ledger.spent();
            let (polished_energy, polished_state) =
                relax(ledger, best_state.view(), cfg.polish_records);
            if std::env::var("ANNEAL_POLISH_TRACE").is_ok() {
                eprintln!(
                    "POLISH hop {hops} from {best} to {polished_energy} spent {spent}",
                    best = best_before_iteration,
                    spent = ledger.spent(),
                );
            }
            if polished_energy < ledger.best
                && quench_is_sane(cfg, polished_energy, polished_state.view())
            {
                let validated = match grad.as_deref_mut() {
                    Some(gradient) => {
                        !ledger.target_reached()
                            && !ledger.stopped()
                            && gradient(ledger, polished_state.view()).is_some_and(|g| {
                                answer_gradient_ok(cfg, g.view(), polished_state.len())
                            })
                    }
                    None => true,
                };
                if validated {
                    ledger.record(polished_energy, polished_state.view());
                    if improvements.len() < 512 {
                        improvements.push((hops, ledger.spent(), bias.n_basins(), polished_energy));
                    }
                } else {
                    unconverged_records += 1;
                }
            }
        }
        if ledger.target_reached() || ledger.stopped() {
            break HopStop::of_closed(ledger);
        }
        // Offered on a period rather than behind the energy stall the other
        // escapes use, because this mechanism carries its own trapping test and
        // that test is sharper. A stall detector says the chain has stopped
        // improving; the absorbing chain says the chain revisits its own states
        // ten times more than crossing them would need, which is the condition
        // being escaped. Stacking the two makes the move rare for a reason
        // unrelated to whether it applies, and this crate has one mechanism
        // already catalogued as inert rather than ineffective for that shape of
        // reason.
        if cfg.superbasin_escape && hops >= sb_last_jump + cfg.superbasin_period {
            sb_last_jump = hops;
            let from = *here.get_or_insert_with(|| identity.basin_of(x.view()));
            if let Some(sb) = superbasin.as_mut() {
                // Refusal is the normal outcome and is not a failure: the
                // algebra declines when the graph is too small, too well mixed,
                // or has no exit with a structure stored, and each of those is
                // a case where jumping would push the chain out of a region it
                // has not finished.
                if let Ok(j) = sb.propose(from, rng)
                    && quench_is_sane(cfg, j.energy, j.state.view())
                {
                    quiet = 0;
                    longest_quiet = 0;
                    // No charged evaluations and no hop. The structure was
                    // quenched and recorded when the run first reached it, so
                    // the ledger has already paid for it, and counting a hop
                    // here would make the charged-per-hop figure describe a
                    // move that costs nothing.
                    if j.energy < e {
                        sb.observe_gain(e - j.energy);
                    }
                    adopt_minimum!(
                        j.energy,
                        j.state,
                        None,
                        Some(j.basin),
                        AdoptionHistory::Fresh,
                        None,
                        Some("superbasin-exit"),
                        hops
                    );
                }
            }
        }

        if cfg.adaptive_search {
            let now_spent = ledger.spent();
            replica_own_spent[rep] += now_spent.saturating_sub(prev_ledger_spent);
            prev_ledger_spent = now_spent;
            if ledger.best < adaptive_best_seen - 1e-9 {
                adaptive_best_seen = ledger.best;
                let record_span = replica_own_spent[rep]
                    .saturating_sub(replica_improve_spent[rep])
                    .max(1);
                replica_record_quiet[rep] = replica_record_quiet[rep].max(record_span);
                replica_improve_spent = replica_own_spent.clone();
            }
            // The calls that produced a record say how long a productive
            // walk can stay quiet. A restart waits for four times the
            // longest such interval on this replica, and a restart that
            // does not improve the record doubles that clock.
            let plateau_calls = replica_record_quiet[rep].saturating_mul(4);
            let threshold = if n_rep > 1 && rep == 0 {
                plateau_calls.saturating_mul(2)
            } else {
                plateau_calls
            };
            if !hold_stream
                && hops > 0
                && !cfg.move_library.is_rigid_body()
                && replica_own_spent[rep].saturating_sub(replica_improve_spent[rep]) >= threshold
                && ledger.remaining() > cfg.relax_steps
                && hop_room(hops)
            {
                let mut anchors: Vec<Array1<f64>> = chains
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| *idx != rep)
                    .map(|(_, ch)| bias.cv(ch.coordinates.view()))
                    .collect();
                anchors.extend(tabu.iter().cloned());
                let fresh = diverse_cluster_start(cfg, &bias, &anchors, rng);
                let (ef, xf) = relax(ledger, fresh.view(), cfg.relax_steps);
                let restart_gradient = record_quenched_answer(
                    cfg,
                    ledger,
                    &mut grad,
                    ef,
                    xf.view(),
                    &mut unconverged_records,
                );
                let after_spent = ledger.spent();
                replica_own_spent[rep] += after_spent.saturating_sub(prev_ledger_spent);
                prev_ledger_spent = after_spent;
                hops += 1;
                restarts += 1;
                quiet = 0;
                longest_quiet = 0;
                step_scales[rep] = 1.0;
                temp_scales[rep] = 1.0;
                acc_windows[rep] = 0;
                acc_yes[rep] = 0;
                ret_windows[rep] = 0;
                ret_yes[rep] = 0;
                replica_record_quiet[rep] = replica_record_quiet[rep]
                    .max(replica_own_spent[rep].saturating_sub(replica_improve_spent[rep]));
                if ef.is_finite() && xf.len() == x.len() {
                    record_escape = true;
                    let reached = identity.basin_of(xf.view());
                    adopt_minimum!(
                        ef,
                        xf,
                        restart_gradient,
                        Some(reached),
                        AdoptionHistory::Fresh,
                        Some((here, reached)),
                        Some("plateau-restart"),
                        hops
                    );
                    soft_cache = None;
                    basin_entry = None;
                }
                if ledger.best < adaptive_best_seen - 1e-9 {
                    adaptive_best_seen = ledger.best;
                    replica_improve_spent = replica_own_spent.clone();
                }
                if ledger.target_reached() {
                    break HopStop::Target;
                }
                if ledger.remaining() == 0 {
                    break HopStop::of_closed(ledger);
                }
            }
        }

        if n_rep > 1 && (!cfg.adaptive_search || !cfg.stream_hold || record_escape) {
            if !ladder_built && rep == 0 {
                // Welford over the cold rung's energies. This is the whole
                // input to the first ladder: a spread in the units of the
                // objective, rather than a multiple of the cold temperature
                // that means something different for every potential.
                pilot.0 += 1;
                let d = e - pilot.1;
                pilot.1 += d / pilot.0 as f64;
                pilot.2 += d * (e - pilot.1);
            }
            since_swap += 1;
            let slice = if ladder_built {
                cfg.swap_period
            } else {
                cfg.ladder_pilot.max(cfg.swap_period)
            };
            if since_swap >= slice {
                since_swap = 0;
                // Park the active rung, offer a swap with the next, then make
                // that one active. Each rung keeps its own bias and its own
                // temperature; only the states move, so a hot rung's crossing
                // lands in a cold rung that can polish it.
                chains.insert(
                    rep,
                    OccupiedMinimum {
                        energy: e,
                        coordinates: x.clone(),
                        gradient: current_validation_gradient.take(),
                        history_minimum: history_here,
                        local_minimum: here,
                        generation: occupancy_generation,
                        pending_initial: false,
                    },
                );
                // A placeholder only; the destination rung's own bias is taken
                // below, so this is never deposited into.
                biases.insert(
                    rep,
                    std::mem::replace(
                        &mut bias,
                        BasinBias::new(
                            ClusterFingerprint::of_config(cfg, &canonical_reference),
                            cfg.merge_radius,
                            cfg.bias_height,
                            cfg.bias_gamma,
                        ),
                    ),
                );
                parked_history_seen.insert(rep, std::mem::take(&mut history_seen));
                park_rung_shelf(&mut parked_shelves, rep, &mut shelf);
                if let (Some(h), Some(hc)) = (hop.take(), cfg.hmc.as_ref()) {
                    // The adaptation stays with the rung, not the state; the
                    // destination rung's own sampler is taken below.
                    hop_parked.insert(rep.min(hop_parked.len()), h);
                    hop = Some(crate::hmc::hop::HopChain::new(hc));
                }
                if !ladder_built {
                    // The ladder the run's own energy scale implies, from the
                    // spread of the energies the cold chain visits.
                    let sigma = if pilot.0 > 1 {
                        (pilot.2 / (pilot.0 - 1) as f64).sqrt()
                    } else {
                        0.0
                    };
                    let built = crate::tempering::Ladder::from_fluctuation(
                        cfg.temperature,
                        sigma,
                        n_rep,
                        cfg.ladder_target_accept,
                        cfg.ladder_mode.scheme(),
                    );
                    temps = built.temperatures();
                    if cfg.bias_by_rung {
                        let top = temps[n_rep - 1];
                        for (k, b) in biases.iter_mut().enumerate() {
                            b.set_height(cfg.bias_height * temps[k] / top);
                        }
                    }
                    ladder = Some(built);
                    ladder_built = true;
                }
                if cfg.ladder_mode.sweeps() {
                    // Every rung is advanced by one slice before any pair is
                    // offered, so a sweep is a sweep.
                    rep += 1;
                    if rep >= n_rep
                        && let Some(l) = ladder.as_mut()
                    {
                        rep = 0;
                        let before = l.swap_counts();
                        let taken = {
                            let ch = &chains;
                            let bi = &biases;
                            let tp = &temps;
                            l.offer(&mut *rng, |k| {
                                let (ek, xk) = (ch[k].energy, ch[k].coordinates.view());
                                let (ej, xj) = (ch[k + 1].energy, ch[k + 1].coordinates.view());
                                let vk_xk = bi[k].potential(bi[k].cv(xk).view());
                                let vk_xj = bi[k].potential(bi[k].cv(xj).view());
                                let vj_xj = bi[k + 1].potential(bi[k + 1].cv(xj).view());
                                let vj_xk = bi[k + 1].potential(bi[k + 1].cv(xk).view());
                                let log_a = crate::tempering::biased_swap_log_ratio(
                                    tp[k],
                                    tp[k + 1],
                                    ek + vk_xk,
                                    ej + vk_xj,
                                    ej + vj_xj,
                                    ek + vj_xk,
                                );
                                if log_a >= 0.0 {
                                    1.0
                                } else {
                                    portable_exp(log_a)
                                }
                            })
                        };
                        for k in taken {
                            chains.swap(k, k + 1);
                        }
                        let after = l.swap_counts();
                        swaps_tried += (after.0 - before.0) as usize;
                        swaps_accepted += (after.1 - before.1) as usize;
                        sweeps += 1;
                        if cfg.ladder_mode.adapts()
                            && sweeps.is_multiple_of(cfg.ladder_window.max(1))
                        {
                            adaptations += 1;
                            // The interior is moved by the barrier estimator;
                            // every third adaptation the endpoint controller
                            // gets a turn.
                            if adaptations.is_multiple_of(3) {
                                l.retune_top(1.0 - cfg.ladder_target_accept, 0.5);
                            } else {
                                l.equalise();
                            }
                            temps = l.temperatures();
                            if cfg.bias_by_rung {
                                let top = temps[n_rep - 1];
                                for (k, b) in biases.iter_mut().enumerate() {
                                    b.set_height(cfg.bias_height * temps[k] / top);
                                }
                            }
                        }
                    }
                } else {
                    let k = rep;
                    let j = (rep + 1) % n_rep;
                    if k != j && cfg.ladder_mode.exchanges() {
                        swaps_tried += 1;
                        // Bias exchange, not plain parallel tempering: each
                        // rung samples exp(-(E + V_k)/T_k), so the factor
                        // evaluates each rung's bias at both states (Piana and
                        // Laio), which is what biased_swap_log_ratio does.
                        let (ek, xk) = (chains[k].energy, chains[k].coordinates.clone());
                        let (ej, xj) = (chains[j].energy, chains[j].coordinates.clone());
                        let vk_xk = biases[k].potential(biases[k].cv(xk.view()).view());
                        let vk_xj = biases[k].potential(biases[k].cv(xj.view()).view());
                        let vj_xj = biases[j].potential(biases[j].cv(xj.view()).view());
                        let vj_xk = biases[j].potential(biases[j].cv(xk.view()).view());
                        let log_a = crate::tempering::biased_swap_log_ratio(
                            temps[k],
                            temps[j],
                            ek + vk_xk,
                            ej + vk_xj,
                            ej + vj_xj,
                            ek + vj_xk,
                        );
                        let p = if log_a >= 0.0 {
                            1.0
                        } else {
                            portable_exp(log_a)
                        };
                        if rng.random::<f64>() < p {
                            swaps_accepted += 1;
                            chains.swap(k, j);
                            if let Some(t) = transport.as_mut() {
                                t.swap(k, j);
                            }
                        }
                        if let Some(t) = transport.as_mut() {
                            t.observe_ends();
                        }
                        // A sweep under this scheme is n_rep offers, one per
                        // rung, so round trips per sweep compare across schemes.
                        cyclic_offers += 1;
                        if cyclic_offers.is_multiple_of(n_rep) {
                            sweeps += 1;
                        }
                    }
                    rep = j;
                }
                history_seen = parked_history_seen.remove(rep);
                shelf = parked_shelves.remove(rep);
                // A rung parked before the ledger moved still holds every
                // plateau it had failed to leave. Drop the ones above the
                // best once its own energy is known; that energy stays.
                let mut next = chains.remove(rep);
                if next.pending_initial {
                    if let (Some(h), Some(g)) = (history.as_deref_mut(), next.gradient.as_ref())
                        && let Some(report) =
                            h.observe(next.energy, next.coordinates.view(), g.view())
                    {
                        h.mark_accepted(report.minimum);
                        next.history_minimum = Some(report.minimum);
                        let seen = history_seen.entry(report.minimum).or_insert(0);
                        *seen = seen.saturating_add(1);
                    }
                    next.pending_initial = false;
                }
                (
                    e,
                    x,
                    current_validation_gradient,
                    history_here,
                    occupancy_generation,
                    here,
                ) = next.into_live();
                #[cfg(test)]
                record_rung_shelf_landing(bias.cv(x.view()).view(), e, cfg.escape_epsilon);
                decay_all_shelves(&mut shelf, &mut parked_shelves, &chains, ledger.best, e);
                bias = biases.remove(rep);
                if cfg.hmc.is_some() && rep < hop_parked.len() {
                    hop = Some(hop_parked.remove(rep));
                }
            }
        }

        if !hop_room(hops) {
            break HopStop::MaxHops;
        }

        if cfg.path_on_stall
            && let Some((pe, px)) = produced
        {
            // Diversity is judged on the descriptor, which is the same notion
            // of sameness the bias is keyed on, so an archive member is one the
            // bias would call a different basin.
            let d_new = bias.cv(px.view());
            let far = archive.iter().all(|(_, a)| {
                let da = bias.cv(a.view());
                da.iter()
                    .zip(d_new.iter())
                    .map(|(p, q)| (p - q) * (p - q))
                    .sum::<f64>()
                    .sqrt()
                    > 4.0 * cfg.merge_radius
            });
            if far && archive.len() < 32 {
                archive.push((pe, px));
            }
            if stall.observe(e) && archive.len() >= 2 {
                // The deepest member that is not where the chain already is.
                let target = archive
                    .iter()
                    .filter(|(_, a)| {
                        let da = bias.cv(a.view());
                        let dc = bias.cv(x.view());
                        da.iter()
                            .zip(dc.iter())
                            .map(|(p, q)| (p - q) * (p - q))
                            .sum::<f64>()
                            .sqrt()
                            > 4.0 * cfg.merge_radius
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .map(|(_, a)| a.clone());
                if let Some(t) = target {
                    paths_run += 1;
                    let start_cv = bias.cv(x.view());
                    let mut path_certificates = Vec::new();
                    let out = interpolate_path(
                        x.view(),
                        t.view(),
                        cfg.path_images,
                        |img| {
                            if !side_call_allowed(ledger) {
                                return None;
                            }
                            let (ev, xv) = relax(ledger, img, cfg.relax_steps);
                            let certificate = record_quenched_answer(
                                cfg,
                                ledger,
                                &mut grad,
                                ev,
                                xv.view(),
                                &mut unconverged_records,
                            );
                            path_certificates.push((ev, xv.clone(), certificate));
                            Some((ev, xv))
                        },
                        |st| {
                            let d = bias.cv(st);
                            d.iter()
                                .zip(start_cv.iter())
                                .map(|(p, q)| (p - q) * (p - q))
                                .sum::<f64>()
                                .sqrt()
                                > cfg.merge_radius
                        },
                    );
                    // The deepest structure that actually left, not the deepest
                    // overall: the deepest is usually a relaxation back home.
                    if let Some(esc) = out.best_escape() {
                        path_escapes += 1;
                        if esc.energy < e {
                            path_improvements += 1;
                            path_gain += e - esc.energy;
                            let certificate = path_certificates.iter().rev().find_map(
                                |(energy, state, gradient)| {
                                    (*energy == esc.energy && *state == esc.state)
                                        .then(|| gradient.clone())
                                        .flatten()
                                },
                            );
                            adopt_minimum!(
                                esc.energy,
                                esc.state.clone(),
                                certificate,
                                None,
                                AdoptionHistory::Fresh,
                                None,
                                Some("path-escape"),
                                hops
                            );
                        }
                    }
                }
            }
        }
    };

    if let Some((energy, state)) = observed_basis_best
        && energy < ledger.best
        && !ledger.target_reached()
    {
        ledger.record(energy, state.view());
    }
    if let Some((energy, state, found_at, found_hop, found_basins)) = branch_held
        && energy < ledger.best - 1e-10
    {
        ledger.record(energy, state.view());
        if improvements.len() < 512 {
            improvements.push((found_hop, found_at, found_basins, energy));
        }
    }

    if let Some((energy, state, found_at, found_hop, found_basins)) = pending_packing
        && energy < ledger.best - 1e-10
    {
        ledger.record(energy, state.view());
        ledger.stamp_encounter(energy, found_at);
        if improvements.len() < 512 {
            improvements.push((found_hop, found_at, found_basins, energy));
        }
    }

    let n_basins = bias.n_basins();
    // The ledger is the list of incumbents. A push beside `Ledger::record`
    // carries the hop and basin count; an auxiliary quench that only records
    // still has to appear, with the charged count from the record itself.
    let improvements = improvements_from_encounters(&improvements, ledger.encounters());
    // Per-rung sampler diagnostics, with the active rung put back at its own
    // index so the report reads in ladder order.
    let hmc_diag: Vec<crate::hmc::hop::HopDiagnostics> = match hop {
        Some(active) => {
            let mut v: Vec<_> = hop_parked.iter().map(|h| h.diag.clone()).collect();
            v.insert(rep.min(v.len()), active.diag.clone());
            v
        }
        None => Vec::new(),
    };
    let final_radius = bias.merge_radius();
    let rigid_path = RIGID.then(rigid_diag_take);
    if let Some(slot) = carried {
        // Handed back so the next chain inherits what this one learned.
        *slot = bias;
    }

    decay_all_shelves(&mut shelf, &mut parked_shelves, &chains, ledger.best, e);
    let held_shelves = shelf.len() + parked_shelves.iter().map(Vec::len).sum::<usize>();
    #[cfg(test)]
    remember_shelf_energies(&shelf, &parked_shelves);

    Ok(Outcome {
        best: ledger.best,
        best_state: ledger.best_state.clone(),
        final_state: Some(x.clone()),
        final_energy: e,
        accepted_transitions,
        hops,
        screened_out,
        basins: n_basins,
        charged: ledger.charged(),
        settled_beyond_cap: ledger.settled_beyond_cap(),
        overlap_rejected: proposal_overlaps,
        returned,
        branch_draws,
        branch_spent,
        escape_scale: feedback.escape(),
        escape_threshold: feedback.threshold(),
        visit_counts: (feedback.n_same, feedback.n_known, feedback.n_new),
        soft_perturbs: soft_fired,
        soft_subspaces: soft_recomputes,
        soft_escapes,
        soft_crossed,
        improvements,
        quenched,
        angular: (angular_tried, angular_accepted, angular_ratio),
        contextual: (contextual.picks.clone(), contextual.forced),
        screen: (
            screen.decided,
            screen.relaxed,
            screen.explored,
            screen.observations(),
        ),
        hmc: hmc_diag,
        tabu: (tabu.len() + held_shelves, tabu_hits),
        funnel: funnel_split.as_ref().map(|p| {
            let (a, b) = p.sizes();
            (a, b, p.connectivity)
        }),
        symmetrised: (symmetrised, symmetry_gain),
        orbits: (orbits_completed, orbit_gain),
        orbit_duplicates,
        surface_hops,
        continuous_symmetry: (continuous_symmetry_attempts, continuous_symmetry_gain),
        restarts,
        exchanges_refused,
        jumps,
        history_visits: (history_observations, history_new),
        shared_deposits,
        gossip_rounds,
        md_escape: (md_attempts, md_steps, md_failed),
        nve_unavailable,
        stop: Some(stop),
        history_seconds: history.as_deref().map_or(0.0, |h| h.cost().2),
        merge_radius: final_radius,
        mean_step: radius.mean_step(),
        stall_escapes,
        trail_escapes,
        cap_escapes,
        stall_escape_gain,
        stall_non_leaves: stall_non_leaves.iter().sum(),
        soft_lambda: if soft_escapes > 0 {
            soft_lambda / soft_escapes as f64
        } else {
            f64::NAN
        },
        rungs: {
            // The active rung is held outside the parked list, so it is put
            // back in place before reporting.
            let mut all: Vec<(f64, usize, f64)> = Vec::with_capacity(n_rep);
            let mut parked = biases.iter().map(|b| b.n_basins());
            let mut energies = chains.iter().map(|minimum| minimum.energy);
            for k in 0..n_rep {
                if k == rep {
                    all.push((temps[k], n_basins, e));
                } else {
                    all.push((
                        temps[k],
                        parked.next().unwrap_or(0),
                        energies.next().unwrap_or(f64::NAN),
                    ));
                }
            }
            all
        },
        swaps_tried,
        transport: match (&ladder, &transport) {
            (Some(l), _) => Some((l.index().round_trips(), l.sweeps(), l.barrier())),
            (None, Some(t)) => Some((
                t.round_trips(),
                sweeps,
                // The barrier a cyclic ladder implies from its one acceptance
                // rate; it does not resolve the profile per pair.
                (n_rep - 1) as f64 * (1.0 - swaps_accepted as f64 / swaps_tried.max(1) as f64),
            )),
            _ => None,
        },
        accepted,
        unconverged_records,
        delayed: surrogate.as_ref().map(|s| {
            (
                s.stage_one,
                s.stage_one_rejected,
                s.stage_two,
                s.stage_two_rejected,
            )
        }),
        arms: kernels
            .iter()
            .enumerate()
            .map(|(i, k)| (k.name(), arm_draws[i], arm_accepts[i], arm_best[i]))
            .collect(),
        proposal_counts: arm_counts,
        swaps_accepted,
        paths: paths_run,
        path_escapes,
        path_improvements,
        path_gain,
        energy_trace: trace,
        superbasin_counts: superbasin
            .as_ref()
            .filter(|_| cfg.superbasin_quotient)
            .map(|sb| sb.counts.clone()),
        superbasin_archive: superbasin
            .as_ref()
            .filter(|_| cfg.superbasin_quotient)
            .map(|sb| sb.archive_entries()),
        superbasin: superbasin.as_ref().map(|sb| {
            let mut r = sb.report();
            if cfg.superbasin_quotient {
                #[cfg(feature = "ira")]
                {
                    // Zero for a structure against its own relabeling and
                    // rotation, order one between different minima: measured
                    // 2.7e-16 for a relabeled copy at 13 points and 2.9e-16 at
                    // 38, against 1.58 for a different basin. The threshold sits
                    // in a gap of fifteen orders of magnitude, and the report
                    // carries the largest accepted and smallest rejected
                    // distance so it can be checked rather than trusted.
                    let metric = crate::shape::IraMetric::default();
                    // The energy filter is wide on purpose. An orbit is a
                    // level set of the energy for exact minima, but the archive
                    // holds accepted chain states and 181 of 12287 relaxations
                    // reach a gradient of 1e-3 within the step cap, so two
                    // members of one orbit can sit further apart in energy than
                    // a converged pair would. 1e-2 is fifty times below the
                    // 0.5 spacing between distinct minima on this landscape, so
                    // it cannot miss a true pair, and the shape distance does
                    // the discriminating.
                    r.quotient = Some(sb.quotient(|a, b| metric.distance(a, b), 1e-3, 1e-2, 16));
                }
                #[cfg(not(feature = "ira"))]
                {
                    // Without a shape distance the only usable test is exact
                    // energy degeneracy, which merges accidental degeneracies
                    // along with real orbits. Refused rather than reported as
                    // if it were the same measurement.
                    r.quotient = None;
                }
            }
            if cfg.superbasin_features {
                // Polyhedral template fractions, the same descriptor the
                // benchmark reports a run's morphology with, so a separability
                // measured here and a morphology quoted there mean the same
                // thing.
                r.separability = sb.separability(|st| crate::structure::ptm_fractions(st, n, 0.12));
            }
            r
        }),
        energy_bias: ebias,
        rigid_path,
    })
}

/// Seeds a non-overlapping configuration at liquid-like density.
///
/// Uniform draws over a container overlap almost surely at the sizes of
/// interest, and a relaxation cannot recover from that.
pub fn random_cluster<R: Rng + ?Sized>(
    n: usize,
    density: f64,
    min_sep: f64,
    rng: &mut R,
) -> Array1<f64> {
    let radius = portable_cbrt(3.0 * n as f64 / (4.0 * std::f64::consts::PI * density));
    random_cluster_in_radius(n, radius, min_sep, rng)
}

/// A fresh centre-and-rotation configuration: `n` non-overlapping centres in a
/// sphere, each with a uniformly random exponential-map rotation.
///
/// The length is `6 n`: centres, then rotation vectors, the layout the rigid
/// move library edits. Centres are at least `min_sep` apart inside a sphere
/// whose radius scales with `min_sep` and `n^(1/3)`, the rigid analogue of the
/// atomic multistart draw. It carries no body-specific geometry.
pub fn random_rigid_cluster<R: Rng + ?Sized>(n: usize, min_sep: f64, rng: &mut R) -> Array1<f64> {
    let radius = 1.35 * min_sep * (n.max(1) as f64).cbrt();
    let centres = random_cluster_in_radius(n, radius, min_sep, rng);
    let mut x = Array1::zeros(6 * n);
    for i in 0..(3 * n).min(centres.len()) {
        x[i] = centres[i];
    }
    for i in 0..n {
        for k in 0..3 {
            x[3 * n + 3 * i + k] = rng.random_range(-std::f64::consts::PI..std::f64::consts::PI);
        }
    }
    if let Some(slice) = x.as_slice_mut() {
        crate::potentials::fold_rotation_vectors(n, slice);
    }
    x
}

/// Seeds a non-overlapping configuration inside a declared sphere radius.
/// Re-place rigid groups on a new sphere, keeping each group's internals.
///
/// The shell dimensions are dimensionless molecular-preset coefficients
/// multiplied by the caller's declared `length_scale`.
pub fn repack_rigid_groups<R: Rng + ?Sized>(
    template: ArrayView1<f64>,
    groups: &[Vec<usize>],
    length_scale: f64,
    rng: &mut R,
) -> Array1<f64> {
    assert!(
        length_scale.is_finite() && length_scale > 0.0,
        "length_scale must be finite and positive"
    );
    let mut y = template.to_owned();
    let r0 = (preset::MolecularPreset::REPACK_RADIUS
        + rng.random::<f64>() * preset::MolecularPreset::REPACK_RADIAL_JITTER)
        * length_scale;
    for (g, atoms) in groups.iter().enumerate() {
        if atoms.is_empty() {
            continue;
        }
        let r = r0 + (g as f64) * preset::MolecularPreset::REPACK_GROUP_SPACING * length_scale;
        let th = rng.random::<f64>() * std::f64::consts::TAU;
        let ct = 2.0 * rng.random::<f64>() - 1.0;
        let st = (1.0 - ct * ct).sqrt();
        let new_c = [r * st * portable_cos(th), r * st * portable_sin(th), r * ct];
        let n = atoms.len() as f64;
        let mut com = [0.0; 3];
        for &i in atoms {
            if 3 * i + 2 < y.len() {
                for d in 0..3 {
                    com[d] += y[3 * i + d];
                }
            }
        }
        for d in 0..3 {
            com[d] /= n;
        }
        for &i in atoms {
            if 3 * i + 2 < y.len() {
                for d in 0..3 {
                    y[3 * i + d] += new_c[d] - com[d];
                }
            }
        }
    }
    y
}

fn hop_is_identity(x: ArrayView1<f64>, y: ArrayView1<f64>) -> bool {
    if x.len() != y.len() || x.is_empty() {
        return false;
    }
    let n = (x.len() / 3).max(1) as f64;
    let mut s = 0.0;
    for i in 0..x.len() {
        let d = y[i] - x[i];
        s += d * d;
    }
    (s / n).sqrt() < 1e-8
}

/// Samples a non-overlapping cluster uniformly inside a sphere.
///
/// When `radius` cannot accommodate all `n` points at `min_sep` within the
/// initial rejection budget, the sampling sphere expands iteratively until
/// every point is placed so the returned vector always has length `3 * n`.
pub fn random_cluster_in_radius<R: Rng + ?Sized>(
    n: usize,
    radius: f64,
    min_sep: f64,
    rng: &mut R,
) -> Array1<f64> {
    let mut pts: Vec<[f64; 3]> = Vec::with_capacity(n);
    let mut tries = 0;
    while pts.len() < n && tries < 20_000 {
        tries += 1;
        let mut v = [0.0; 3];
        let mut norm = 0.0;
        for k in 0..3 {
            // Box-Muller from two uniforms, avoiding a distribution dependency.
            let u1: f64 = rng.random::<f64>().max(1e-12);
            let u2: f64 = rng.random::<f64>();
            v[k] = portable_sqrt(-2.0 * portable_ln(u1))
                * portable_cos(2.0 * std::f64::consts::PI * u2);
            norm += v[k] * v[k];
        }
        let norm = portable_sqrt(norm).max(1e-12);
        let r = radius * portable_cbrt(rng.random::<f64>());
        let p = [v[0] / norm * r, v[1] / norm * r, v[2] / norm * r];
        if pts.iter().all(|q| {
            ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
                >= min_sep
        }) {
            pts.push(p);
        }
    }
    if pts.len() < n {
        let sep = if min_sep.is_finite() && min_sep > 0.0 {
            min_sep
        } else {
            0.0
        };
        let base_r = if radius.is_finite() && radius > 0.0 {
            radius
        } else {
            0.0
        };
        let mut draw_r = base_r.max(sep * portable_cbrt(n.max(1) as f64));
        for _ in 0..12 {
            if pts.len() == n {
                break;
            }
            draw_r = (draw_r * 1.35).max(sep);
            for _ in 0..2_500 {
                if pts.len() == n {
                    break;
                }
                let mut v = [0.0; 3];
                let mut norm = 0.0;
                for k in 0..3 {
                    let u1: f64 = rng.random::<f64>().max(1e-12);
                    let u2: f64 = rng.random::<f64>();
                    v[k] = portable_sqrt(-2.0 * portable_ln(u1))
                        * portable_cos(2.0 * std::f64::consts::PI * u2);
                    norm += v[k] * v[k];
                }
                let norm = portable_sqrt(norm).max(1e-12);
                let r = draw_r * portable_cbrt(rng.random::<f64>());
                let p = [v[0] / norm * r, v[1] / norm * r, v[2] / norm * r];
                if pts.iter().all(|q| {
                    ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
                        >= sep
                }) {
                    pts.push(p);
                }
            }
        }
        if pts.len() < n {
            let step = if sep > 0.0 { sep } else { 1.0 };
            let mut next_x = pts.iter().map(|q| q[0]).fold(0.0_f64, f64::max) + step;
            while pts.len() < n {
                pts.push([next_x, 0.0, 0.0]);
                next_x += step;
            }
        }
    }
    assert_eq!(pts.len(), n);
    let mut out = Array1::zeros(3 * n);
    for (i, p) in pts.iter().enumerate() {
        for k in 0..3 {
            out[3 * i + k] = p[k];
        }
    }
    out
}

/// Convenience entry point seeding its own start.
pub fn optimize(
    cfg: &Config,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    seed: u64,
) -> Result<Outcome, SearchError> {
    optimize_with_gradient(cfg, ledger, relax, None, seed)
}

/// As [`optimize_with_gradient`], with a settle stage for the staged quench.
pub fn optimize_with_settle<'g>(
    cfg: &Config,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    grad: Option<&mut GradFn<'g>>,
    settle: Option<Settle<'_>>,
    seed: u64,
) -> Result<Outcome, SearchError> {
    let mut rng = StdRng::seed_from_u64(seed);
    let start = if cfg.move_library.is_rigid_body() {
        random_rigid_cluster(cfg.n_points, cfg.min_separation, &mut rng)
    } else {
        random_cluster_in_radius(
            cfg.n_points,
            cfg.start_radius(),
            cfg.min_separation,
            &mut rng,
        )
    };
    run_with_gradient_settle(cfg, start.view(), ledger, relax, grad, settle, &mut rng)
}

/// As [`optimize`], with a gradient for the soft-mode escape.
pub fn optimize_with_gradient<'g>(
    cfg: &Config,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    grad: Option<&mut GradFn<'g>>,
    seed: u64,
) -> Result<Outcome, SearchError> {
    let mut rng = StdRng::seed_from_u64(seed);
    let start = if cfg.move_library.is_rigid_body() {
        random_rigid_cluster(cfg.n_points, cfg.min_separation, &mut rng)
    } else {
        random_cluster_in_radius(
            cfg.n_points,
            cfg.start_radius(),
            cfg.min_separation,
            &mut rng,
        )
    };
    run_with_gradient(cfg, start.view(), ledger, relax, grad, &mut rng)
}

/// The start [`crate::methods::cluster_search::search`] draws for `cfg`.
///
/// Rigid bodies get a rigid draw; a point cluster is drawn at liquid density,
/// see `Config::scaled_liquid_start`. Every entry that seeds its own start
/// for that search, the residual archive search included, draws it here so a
/// seed gives the same start on each.
pub fn search_start<R: Rng + ?Sized>(cfg: &Config, rng: &mut R) -> Array1<f64> {
    if cfg.move_library.is_rigid_body() {
        random_rigid_cluster(cfg.n_points, cfg.min_separation, rng)
    } else {
        cfg.scaled_liquid_start(cfg.n_points, rng)
    }
}

/// As [`optimize_with_gradient`], with value and gradient together for
/// [`Config::hmc`].
pub fn optimize_with_energy_gradient<'g>(
    cfg: &Config,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    grad: Option<&mut GradFn<'g>>,
    energy_grad: Option<&mut EnergyGradFn<'g>>,
    seed: u64,
) -> Result<Outcome, SearchError> {
    let mut rng = StdRng::seed_from_u64(seed);
    let start = search_start(cfg, &mut rng);
    run_with_energy_gradient(
        cfg,
        start.view(),
        ledger,
        relax,
        grad,
        energy_grad,
        &mut rng,
    )
}

/// As [`optimize_with_energy_gradient`], polishing each new incumbent.
pub(crate) fn optimize_with_energy_gradient_polished<'g, 'p>(
    cfg: &Config,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    grad: Option<&mut GradFn<'g>>,
    energy_grad: Option<&mut EnergyGradFn<'g>>,
    improve: Option<&mut ImprovePolish<'p>>,
    seed: u64,
) -> Result<Outcome, SearchError> {
    let mut rng = StdRng::seed_from_u64(seed);
    let start = random_cluster(cfg.n_points, 0.7, cfg.min_separation, &mut rng);
    run_with_energy_gradient_polished(
        cfg,
        start.view(),
        ledger,
        relax,
        grad,
        energy_grad,
        improve,
        &mut rng,
    )
}

#[cfg(test)]
mod bond_matrix_tests {
    use super::*;

    /// One length cannot serve hydrogen and copper together; the radii-sum
    /// rule must bond H-H at 0.75, Cu-Cu at 2.5 and keep a 2.0 separation
    /// between two hydrogens unbonded, all under one tolerance.
    #[test]
    fn radii_sums_bond_what_a_single_length_cannot() {
        // H2 at 0.75, a Cu pair at 2.5, far apart; and a stray H at 2.0 from
        // the molecule.
        let x = Array1::from(vec![
            0.0, 0.0, 0.0, 0.75, 0.0, 0.0, 10.0, 0.0, 0.0, 12.5, 0.0, 0.0, 2.75, 0.0, 0.0,
        ]);
        let z = [1u32, 1, 29, 29, 1];
        let g = connectivity_groups_z(x.view(), &z, 1.25);
        assert_eq!(g, vec![vec![0, 1], vec![2, 3], vec![4]]);
        // A flat cutoff wide enough for the copper bond swallows the stray
        // hydrogen into the molecule: the failure the species rule removes.
        let flat = connectivity_groups(x.view(), 5, 2.6);
        assert_ne!(flat, g);
    }
}

#[cfg(test)]
mod connectivity_tests {
    use super::*;

    /// Two intact triatomics read as two groups; after an atom migrates to
    /// bond with the other molecule, the groups must follow the new bond
    /// graph. This is the defect that stranded a reacted walker: moves kept
    /// the declared molecules while the structure had different ones.
    #[test]
    fn groups_follow_the_bond_graph() {
        // O at origin with two H at 1.0; second molecule 4.0 away.
        let intact = Array1::from(vec![
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 4.0, 0.0, 0.0, 5.0, 0.0, 0.0, 3.2, 0.0,
            0.0,
        ]);
        let g = connectivity_groups(intact.view(), 6, 1.3);
        assert_eq!(g, vec![vec![0, 1, 2], vec![3, 4, 5]]);
        // Atom 1 migrates next to atom 3: the bond graph now joins it to the
        // second molecule, leaving the first as a diatomic.
        let mut reacted = intact.clone();
        reacted[3] = 3.6;
        let g2 = connectivity_groups(reacted.view(), 6, 1.3);
        assert_eq!(g2, vec![vec![0, 2], vec![1, 3, 4, 5]]);
    }
}

#[cfg(test)]
mod group_move_tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    /// Six rigid three-atom groups in a blob.
    fn waterish() -> (Array1<f64>, Vec<Vec<usize>>) {
        let mut x = Array1::zeros(3 * 18);
        let mut groups = Vec::new();
        for g in 0..6 {
            let base = [
                (g % 3) as f64 * 2.0,
                (g / 3) as f64 * 2.0,
                (g % 2) as f64 * 1.5,
            ];
            let local = [[0.0, 0.0, 0.0], [0.76, 0.59, 0.0], [-0.76, 0.59, 0.0]];
            let mut idx = Vec::new();
            for (a, l) in local.iter().enumerate() {
                let i = 3 * g + a;
                idx.push(i);
                for k in 0..3 {
                    x[3 * i + k] = base[k] + l[k];
                }
            }
            groups.push(idx);
        }
        (x, groups)
    }

    /// The move must preserve every intra-group distance exactly and move
    /// exactly one group.
    #[test]
    fn the_group_moves_rigidly_and_alone() {
        let (x, groups) = waterish();
        let mut rng = StdRng::seed_from_u64(3);
        let y = group_relocate(x.view(), &groups, 1.6, &mut rng);
        let d = |v: &Array1<f64>, a: usize, b: usize| -> f64 {
            (0..3)
                .map(|k| (v[3 * a + k] - v[3 * b + k]).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let mut moved_groups = 0;
        for atoms in &groups {
            let moved = atoms
                .iter()
                .any(|&a| (0..3).any(|k| (x[3 * a + k] - y[3 * a + k]).abs() > 1e-9));
            if moved {
                moved_groups += 1;
            }
            for i in 0..atoms.len() {
                for j in (i + 1)..atoms.len() {
                    assert!(
                        (d(&x, atoms[i], atoms[j]) - d(&y, atoms[i], atoms[j])).abs() < 1e-9,
                        "intra-group distance changed"
                    );
                }
            }
        }
        assert_eq!(moved_groups, 1, "moved {moved_groups} groups, wanted 1");
    }

    /// A majority-ungrouped frame is a slab: the adsorbate is placed
    /// above the substrate, not on a sphere about the all-atom centroid
    /// (which sits inside the metal).
    #[test]
    fn group_relocate_on_a_slab_stays_above_the_substrate() {
        let n_cu = 8usize;
        let n_h = 2usize;
        let n = n_cu + n_h;
        let mut x = Array1::zeros(3 * n);
        for i in 0..n_cu {
            x[3 * i] = (i % 4) as f64;
            x[3 * i + 1] = (i / 4) as f64;
            x[3 * i + 2] = 0.0;
        }
        x[3 * n_cu] = 0.5;
        x[3 * n_cu + 1] = 0.5;
        x[3 * n_cu + 2] = 2.3;
        x[3 * (n_cu + 1)] = 2.5;
        x[3 * (n_cu + 1) + 1] = 0.5;
        x[3 * (n_cu + 1) + 2] = 2.3;
        let groups = vec![vec![n_cu], vec![n_cu + 1]];
        let mut rng = StdRng::seed_from_u64(3);
        let y = group_relocate(x.view(), &groups, 1.6, &mut rng);
        for i in 0..n_cu {
            for k in 0..3 {
                assert_eq!(y[3 * i + k], x[3 * i + k], "substrate atom {i} moved");
            }
        }
        let z_top = (0..n_cu)
            .map(|i| x[3 * i + 2])
            .fold(f64::NEG_INFINITY, f64::max);
        let mut moved_h = 0;
        for i in n_cu..n {
            let dz = y[3 * i + 2] - z_top;
            assert!(
                dz >= 1.5,
                "hydrogen {i} at z={} is not above the substrate (z_top={z_top})",
                y[3 * i + 2]
            );
            if (0..3).any(|k| (y[3 * i + k] - x[3 * i + k]).abs() > 1e-9) {
                moved_h += 1;
            }
        }
        assert_eq!(moved_h, 1, "moved {moved_h} hydrogens, wanted 1");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn releasing_a_fork_tail_keeps_the_molecular_reserve() {
        let mut ledger = Ledger::new(100);
        let mut polish = ledger.hold_tail(8);
        assert_eq!(polish.calls(), 8);
        let mut fork = ledger.hold_tail(24);
        assert_eq!(fork.calls(), 24);
        assert_eq!(ledger.held_tail(), 32);
        assert_eq!(ledger.release_tail(&mut fork), 24);
        assert_eq!(ledger.held_tail(), 8, "the molecular reserve was released");
        assert_eq!(ledger.budget(), 92);
        assert_eq!(ledger.release_tail(&mut polish), 8);
        assert_eq!(ledger.held_tail(), 0);
        assert_eq!(ledger.budget(), 100);

        let mut short = Ledger::new(5);
        assert_eq!(
            short.hold_tail(9).calls(),
            5,
            "a reserve larger than the room was not cut"
        );
    }

    #[test]
    fn releasing_a_fork_tail_twice_keeps_the_molecular_reserve() {
        let mut ledger = Ledger::new(100);
        let polish = ledger.hold_tail(8);
        let mut fork = ledger.hold_tail(24);
        assert_eq!(ledger.release_tail(&mut fork), 24);
        assert_eq!(
            ledger.release_tail(&mut fork),
            0,
            "a second release restored calls"
        );
        assert_eq!(
            ledger.held_tail(),
            polish.calls(),
            "the second release took the molecular reserve"
        );
        assert_eq!(ledger.budget(), 92);
    }

    #[test]
    fn a_hold_from_another_ledger_restores_nothing() {
        let mut mine = Ledger::new(50);
        let mut yours = Ledger::new(50);
        let mut mine_held = mine.hold_tail(10);
        let mut yours_held = yours.hold_tail(10);
        assert_eq!(mine.release_tail(&mut yours_held), 0);
        assert_eq!(mine.held_tail(), 10);
        assert_eq!(yours_held.calls(), 10, "a foreign release emptied the hold");
        assert_eq!(yours.release_tail(&mut yours_held), 10);
        assert_eq!(mine.release_tail(&mut mine_held), 10);
        assert_eq!(mine.budget(), 50);
        assert_eq!(yours.budget(), 50);
    }

    #[test]
    fn dropping_an_unreleased_hold_restores_the_budget() {
        let mut ledger = Ledger::new(100);
        let hold = ledger.hold_tail(8);
        assert_eq!(hold.calls(), 8);
        assert_eq!(ledger.budget(), 92);
        assert_eq!(ledger.held_tail(), 8);
        drop(hold);
        assert_eq!(ledger.budget(), 100);
        assert_eq!(ledger.held_tail(), 0);

        let mut short = Ledger::new(5);
        {
            let cut = short.hold_tail(9);
            assert_eq!(cut.calls(), 5);
            assert_eq!(short.budget(), 0);
        }
        assert_eq!(short.budget(), 5, "dropping the cut reserve left it hidden");
        assert_eq!(short.held_tail(), 0);
    }

    #[test]
    fn an_early_return_drops_the_hold_and_restores_the_budget() {
        fn leave_early(ledger: &mut Ledger) -> usize {
            let hold = ledger.hold_tail(8);
            let hidden = ledger.budget();
            if hidden + hold.calls() == 100 {
                return hidden;
            }
            0
        }

        let mut ledger = Ledger::new(100);
        assert_eq!(leave_early(&mut ledger), 92);
        assert_eq!(ledger.budget(), 100);
        assert_eq!(ledger.held_tail(), 0);
        assert_eq!(ledger.spent(), 0);
    }

    #[test]
    fn an_error_return_drops_the_hold_and_restores_the_budget() {
        fn refuse_while_held(hidden: usize, kept: usize) -> Result<(), &'static str> {
            if hidden + kept == 100 {
                Err("closed")
            } else {
                Ok(())
            }
        }

        fn fail_closed(ledger: &mut Ledger) -> Result<usize, &'static str> {
            let hold = ledger.hold_tail(8);
            refuse_while_held(ledger.budget(), hold.calls())?;
            Ok(ledger.remaining())
        }

        let mut ledger = Ledger::new(100);
        assert!(ledger.charge());
        assert_eq!(fail_closed(&mut ledger), Err("closed"));
        assert_eq!(ledger.budget(), 100);
        assert_eq!(ledger.held_tail(), 0);
        assert_eq!(ledger.spent(), 1);
        assert_eq!(ledger.remaining(), 99);
    }

    #[test]
    fn releasing_a_hold_then_dropping_it_does_not_credit_twice() {
        let mut ledger = Ledger::new(100);
        let mut polish = ledger.hold_tail(8);
        let fork = ledger.hold_tail(24);
        assert_eq!(ledger.budget(), 68);
        assert_eq!(ledger.release_tail(&mut polish), 8);
        assert_eq!(polish.calls(), 0);
        drop(polish);
        assert_eq!(ledger.budget(), 76);
        assert_eq!(ledger.held_tail(), 24);
        assert_eq!(fork.calls(), 24);
        drop(fork);
        assert_eq!(ledger.budget(), 100);
        assert_eq!(ledger.held_tail(), 0);

        let mut again = Ledger::new(100);
        let mut hold = again.hold_tail(8);
        assert_eq!(again.release_tail(&mut hold), 8);
        assert_eq!(again.release_tail(&mut hold), 0);
        drop(hold);
        assert_eq!(again.budget(), 100);
        assert_eq!(again.held_tail(), 0);
    }

    #[test]
    fn dropping_a_fork_tail_keeps_the_molecular_reserve() {
        let mut ledger = Ledger::new(100);
        let polish = ledger.hold_tail(8);
        let fork = ledger.hold_tail(24);
        assert_eq!(ledger.budget(), 68);
        assert_eq!(ledger.held_tail(), 32);
        drop(fork);
        assert_eq!(polish.calls(), 8);
        assert_eq!(ledger.budget(), 92);
        assert_eq!(ledger.held_tail(), 8);
        drop(polish);
        assert_eq!(ledger.budget(), 100);
        assert_eq!(ledger.held_tail(), 0);
    }

    #[test]
    fn dropping_a_foreign_hold_restores_only_its_own_ledger() {
        let mut mine = Ledger::new(50);
        let mut yours = Ledger::new(50);
        let mine_held = mine.hold_tail(10);
        let mut yours_held = yours.hold_tail(10);
        assert_eq!(mine.release_tail(&mut yours_held), 0);
        assert_eq!(yours_held.calls(), 10, "a foreign release emptied the hold");
        drop(yours_held);
        assert_eq!(mine.budget(), 40);
        assert_eq!(mine.held_tail(), 10);
        assert_eq!(yours.budget(), 50);
        assert_eq!(yours.held_tail(), 0);
        drop(mine_held);
        assert_eq!(mine.budget(), 50);
        assert_eq!(mine.held_tail(), 0);
    }

    /// Rounds each concurrency test repeats. The unlocked account lost an
    /// update in most rounds of the first test. This count sits far past the
    /// one that failed.
    const RACE_ROUNDS: usize = 300;

    #[test]
    fn concurrent_drops_of_independent_holds_restore_every_call() {
        const THREADS: usize = 32;
        for round in 0..RACE_ROUNDS {
            let mut ledger = Ledger::new(THREADS);
            let holds: Vec<TailHold> = (0..THREADS).map(|_| ledger.hold_tail(1)).collect();
            assert_eq!(ledger.budget(), 0);
            assert_eq!(ledger.held_tail(), THREADS);
            let barrier = std::sync::Barrier::new(THREADS);
            std::thread::scope(|scope| {
                for hold in holds {
                    let barrier = &barrier;
                    scope.spawn(move || {
                        barrier.wait();
                        drop(hold);
                    });
                }
            });
            assert_eq!(ledger.budget(), THREADS, "round {round} lost a restore");
            assert_eq!(ledger.held_tail(), 0, "round {round} left calls hidden");
        }
    }

    #[test]
    fn many_holds_dropped_on_few_threads_restore_every_call() {
        const THREADS: usize = 4;
        const HOLDS: usize = 20_000;
        let mut ledger = Ledger::new(HOLDS);
        let mut lots: Vec<Vec<TailHold>> = (0..THREADS).map(|_| Vec::new()).collect();
        for index in 0..HOLDS {
            lots[index % THREADS].push(ledger.hold_tail(1));
        }
        assert_eq!(ledger.budget(), 0);
        assert_eq!(ledger.held_tail(), HOLDS);
        let barrier = std::sync::Barrier::new(THREADS);
        std::thread::scope(|scope| {
            for lot in lots {
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    drop(lot);
                });
            }
        });
        assert_eq!(ledger.budget(), HOLDS);
        assert_eq!(ledger.held_tail(), 0);
    }

    #[test]
    fn drops_racing_grant_and_hold_tail_keep_the_budget_consistent() {
        const THREADS: usize = 8;
        const PER_THREAD: usize = 8;
        const START: usize = THREADS * PER_THREAD;
        const GRANTS: usize = 64;
        for round in 0..RACE_ROUNDS {
            let mut ledger = Ledger::new(START);
            let mut lots: Vec<Vec<TailHold>> = (0..THREADS).map(|_| Vec::new()).collect();
            for index in 0..START {
                lots[index % THREADS].push(ledger.hold_tail(1));
            }
            assert_eq!(ledger.budget(), 0);
            let barrier = std::sync::Barrier::new(THREADS + 1);
            let mut taken = Vec::new();
            std::thread::scope(|scope| {
                for lot in lots {
                    let barrier = &barrier;
                    scope.spawn(move || {
                        barrier.wait();
                        for hold in lot {
                            drop(hold);
                        }
                    });
                }
                barrier.wait();
                for _ in 0..GRANTS {
                    ledger.grant(1);
                    taken.push(ledger.hold_tail(1));
                }
            });
            let still_hidden: usize = taken.iter().map(TailHold::calls).sum();
            assert_eq!(
                ledger.held_tail(),
                still_hidden,
                "round {round}: held and the live holds disagree"
            );
            assert_eq!(
                ledger.budget() + still_hidden,
                START + GRANTS,
                "round {round}: budget and held lost a call"
            );
            drop(taken);
            assert_eq!(ledger.budget(), START + GRANTS, "round {round}");
            assert_eq!(ledger.held_tail(), 0, "round {round}");
        }
    }

    #[test]
    fn a_reserve_larger_than_the_room_is_cut_and_never_underflows() {
        let mut ledger = Ledger::new(10);
        let first = ledger.hold_tail(25);
        assert_eq!(first.calls(), 10);
        assert_eq!(ledger.budget(), 0);
        let second = ledger.hold_tail(3);
        assert_eq!(second.calls(), 0, "a hold on an empty budget took calls");
        assert_eq!(ledger.budget(), 0);
        assert_eq!(ledger.held_tail(), 10);
        drop(second);
        assert_eq!(ledger.budget(), 0);
        drop(first);
        assert_eq!(ledger.budget(), 10);
        assert_eq!(ledger.held_tail(), 0);
    }

    #[test]
    fn concurrent_hold_drops_and_grants_preserve_the_budget() {
        const ROUNDS: usize = 8;
        const HOLDS: usize = 4_096;
        const GRANTS: usize = 200_000;
        const INITIAL: usize = 100_000;

        for round in 0..ROUNDS {
            let mut ledger = Ledger::new(INITIAL);
            let holds = (0..HOLDS).map(|_| ledger.hold_tail(1)).collect::<Vec<_>>();
            let start = Arc::new(std::sync::Barrier::new(2));

            std::thread::scope(|scope| {
                let drop_start = Arc::clone(&start);
                scope.spawn(move || {
                    drop_start.wait();
                    drop(holds);
                });
                start.wait();
                for _ in 0..GRANTS {
                    ledger.grant(1);
                }
            });

            assert_eq!(
                ledger.budget(),
                INITIAL + GRANTS,
                "round {round} lost a concurrent budget update"
            );
            assert_eq!(ledger.held_tail(), 0);
        }
    }

    #[test]
    fn parked_move_arms_are_closed_in_every_selection_mode() {
        let mut cfg = Config::for_cluster(3);
        let context = Array1::from(vec![1.0, 0.5, -0.5]);
        let open = |arm| arm == 0;

        for mode in 0..4 {
            cfg.contextual_moves = mode == 0;
            cfg.arm_selection = if mode == 1 {
                ArmSelection::Uniform
            } else {
                ArmSelection::Posterior
            };
            cfg.allocate_moves = mode == 2;
            cfg.depth_reward = false;
            let mut contextual = ContextualAllocator::new(3, 3, 0.5);
            let depth = crate::allocate::DepthAllocator::new(3);
            let mut thompson = FlooredThompson::new(3);
            let mut rng = StdRng::seed_from_u64(70 + mode);
            for _ in 0..32 {
                let selected = choose_arm(
                    &cfg,
                    cfg.contextual_moves.then_some(context.view()),
                    &mut contextual,
                    &depth,
                    &mut thompson,
                    3,
                    &mut rng,
                    open,
                );
                assert_eq!(selected, 0, "selection mode {mode} used a parked arm");
            }
        }
    }

    #[test]
    fn an_open_library_draws_an_arm_without_allocating() {
        let mut cfg = Config::for_cluster(1);
        cfg.allocate_moves = false;
        let mut rng = StdRng::seed_from_u64(11);
        let mut contextual = ContextualAllocator::new(4, 3, 0.0);
        let depth = crate::allocate::DepthAllocator::new(4);
        let mut thompson = FlooredThompson::new(4);
        let allocated = crate::test_alloc::count_allocations(|| {
            for _ in 0..32 {
                choose_arm(
                    &cfg,
                    None,
                    &mut contextual,
                    &depth,
                    &mut thompson,
                    4,
                    &mut rng,
                    |_| true,
                );
            }
        });
        assert_eq!(allocated, 0, "a uniform open draw built a vector");

        cfg.allocate_moves = true;
        let allocated = crate::test_alloc::count_allocations(|| {
            for _ in 0..32 {
                choose_arm(
                    &cfg,
                    None,
                    &mut contextual,
                    &depth,
                    &mut thompson,
                    4,
                    &mut rng,
                    |_| true,
                );
            }
        });
        assert_eq!(allocated, 0, "an open Thompson draw built a vector");
    }

    #[test]
    fn a_reserved_fork_tail_is_released_when_the_start_fails() {
        let mut cfg = Config::for_cluster(1);
        cfg.adaptive_search = true;
        cfg.stream_hold = true;
        let budget = (1usize << 19) + 17;
        let mut ledger = Ledger::new(budget);
        ledger.set_start_attempts(1);
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
            assert!(led.charge());
            (f64::NAN, x.to_owned())
        };
        let mut rng = StdRng::seed_from_u64(71);
        let result = run(
            &cfg,
            Array1::zeros(3).view(),
            &mut ledger,
            &mut relax,
            &mut rng,
        );
        assert!(matches!(result, Err(SearchError::NoFiniteStart { .. })));
        assert_eq!(ledger.budget(), budget);
    }

    #[test]
    fn the_winning_fork_supplies_the_result_and_its_diagnostics() {
        let mut cfg = Config::for_cluster(1);
        cfg.adaptive_search = true;
        cfg.stream_hold = true;
        cfg.max_hops = Some(0);
        let mut ledger = Ledger::new((1usize << 19) + 4);
        let mut relax = |led: &mut Ledger, _x: ArrayView1<f64>, _steps: usize| {
            assert!(led.charge());
            let spent = led.spent() as f64;
            (-spent, Array1::from(vec![spent, 0.0, 0.0]))
        };
        let mut rng = StdRng::seed_from_u64(72);
        let outcome = run(
            &cfg,
            Array1::zeros(3).view(),
            &mut ledger,
            &mut relax,
            &mut rng,
        )
        .expect("both starts are finite");

        assert_eq!(outcome.best, -2.0);
        assert_eq!(outcome.final_energy, -2.0);
        assert_eq!(outcome.final_state.as_ref().expect("final state")[0], 2.0);
        assert_eq!(
            outcome.improvements.last().expect("fork improvement").3,
            -2.0
        );
    }

    #[test]
    fn the_fork_reuses_every_supplied_run_path() {
        struct CountingHistory {
            observations: usize,
        }
        impl HistoryHook for CountingHistory {
            fn observe(
                &mut self,
                _energy: f64,
                _state: ArrayView1<f64>,
                _gradient: ArrayView1<f64>,
            ) -> Option<HistoryReport> {
                self.observations += 1;
                None
            }

            fn mark_accepted(&mut self, _minimum: usize) {}

            fn cost(&self) -> (usize, usize, f64) {
                (self.observations, 0, 0.0)
            }
        }

        fn exercise(budget: usize) -> (usize, usize, usize) {
            let mut cfg = Config::for_cluster(2);
            cfg.adaptive_search = true;
            cfg.stream_hold = true;
            cfg.max_hops = Some(2);
            cfg.relax_steps = 1;
            cfg.screen_steps = 1;
            let mut bias = BasinBias::new(
                ClusterFingerprint::for_keying(2, false),
                cfg.merge_radius,
                cfg.bias_height,
                cfg.bias_gamma,
            );
            let mut history = CountingHistory { observations: 0 };
            let mut checkpoints = 0usize;
            let mut checkpoint = |_: ChainCheckpoint<'_>| {
                checkpoints += 1;
                CheckpointAction::Continue
            };
            let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
                assert!(led.charge());
                let mut state = x.to_owned();
                state[3] = 1.0 + led.spent() as f64;
                (-(led.spent() as f64), state)
            };
            let mut grad = |_led: &mut Ledger, x: ArrayView1<f64>| Some(Array1::zeros(x.len()));
            let mut ledger = Ledger::new(budget);
            let mut rng = StdRng::seed_from_u64(73);
            run_full(
                &cfg,
                Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]).view(),
                &mut ledger,
                &mut relax,
                Some(&mut grad),
                None,
                Some(&mut bias),
                None,
                Some(&mut history),
                Some(1),
                &mut checkpoint,
                &mut rng,
                None,
            )
            .expect("finite streams");
            (history.observations, checkpoints, bias.n_basins())
        }

        fn exercise_energy_gradient(budget: usize) -> usize {
            let mut cfg = Config::for_cluster(2);
            cfg.adaptive_search = true;
            cfg.stream_hold = true;
            cfg.max_hops = Some(2);
            cfg.relax_steps = 1;
            let mut hmc =
                crate::hmc::hop::HopConfig::new(2, crate::hmc::metric::MetricKind::Identity);
            hmc.max_depth = 1;
            cfg.hmc = Some(hmc);
            let mut energy_gradient_calls = 0usize;
            let mut energy_gradient =
                |led: &mut Ledger, x: ArrayView1<f64>| -> Option<(f64, Array1<f64>)> {
                    energy_gradient_calls += 1;
                    led.charge().then(|| {
                        let energy = x.iter().map(|value| value * value).sum();
                        (energy, x.mapv(|value| 2.0 * value))
                    })
                };
            let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
                assert!(led.charge());
                let energy = x.iter().map(|value| value * value).sum();
                (energy, x.to_owned())
            };
            let mut checkpoint = continue_without_checkpoint;
            let mut ledger = Ledger::new(budget);
            let mut rng = StdRng::seed_from_u64(74);
            run_full(
                &cfg,
                Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]).view(),
                &mut ledger,
                &mut relax,
                None,
                Some(&mut energy_gradient),
                None,
                None,
                None,
                None,
                &mut checkpoint,
                &mut rng,
                None,
            )
            .expect("finite HMC streams");
            energy_gradient_calls
        }

        fn exercise_settle(budget: usize) -> usize {
            let mut cfg = Config::for_cluster(16);
            cfg.adaptive_search = true;
            cfg.stream_hold = true;
            cfg.max_hops = Some(24);
            cfg.relax_steps = 1;
            cfg.screen_steps = 1;
            cfg.staged_quench = true;
            cfg.settle_iters = 1;
            cfg.move_library = MoveLibrary::Lean;
            cfg.arm_selection = ArmSelection::Uniform;
            cfg.allocate_moves = false;
            let mut settle_calls = 0usize;
            let mut settle =
                |_led: &mut Ledger, x: ArrayView1<f64>, _moved: &[usize], _steps: usize| {
                    settle_calls += 1;
                    x.to_owned()
                };
            let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
                assert!(led.charge());
                (x.iter().map(|value| value * value).sum(), x.to_owned())
            };
            let mut checkpoint = continue_without_checkpoint;
            let mut ledger = Ledger::new(budget);
            let mut rng = StdRng::seed_from_u64(75);
            let start = random_cluster(16, 0.7, cfg.min_separation, &mut rng);
            run_full(
                &cfg,
                start.view(),
                &mut ledger,
                &mut relax,
                None,
                None,
                None,
                Some(&mut settle),
                None,
                None,
                &mut checkpoint,
                &mut rng,
                None,
            )
            .expect("finite staged streams");
            settle_calls
        }

        let held = exercise(1usize << 19);
        let forked = exercise((1usize << 19) + 64);
        assert!(forked.0 > held.0, "history was not passed to the fork");
        assert!(forked.1 > held.1, "checkpoints were not passed to the fork");
        assert!(
            forked.2 > held.2,
            "external bias was not passed to the fork"
        );
        assert!(
            exercise_energy_gradient((1usize << 19) + 64) > exercise_energy_gradient(1usize << 19),
            "energy-gradient was not passed to the fork"
        );
        assert!(
            exercise_settle((1usize << 19) + 64) > exercise_settle(1usize << 19),
            "settle was not passed to the fork"
        );
    }

    #[test]
    fn pair_minimum_probes_and_packing_offers_are_charged() {
        let cfg = Config::for_cluster(12);
        let start = Array1::from_iter((0..36).map(|index| index as f64 / 7.0));
        let mut ledger = Ledger::new(1_000);
        let mut calls = 0usize;
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, _iterations: usize| {
            if !led.charge() {
                return (f64::NAN, x.to_owned());
            }
            calls += 1;
            let distance = (x[3] - x[0]).abs();
            ((distance - 2.3).powi(2), x.to_owned())
        };
        let measured = measured_pair_minimum(&mut ledger, &mut relax, 12, 53).expect("minimum");
        assert!((measured - 2.3).abs() < 1.0e-7, "{measured}");
        let before = ledger.spent();
        let (_, selected) =
            generic_packing_candidate(&cfg, &mut ledger, &mut relax).expect("candidate");
        assert_eq!(selected.len(), start.len());
        assert!(
            ledger.spent() >= before + 12,
            "the second pair search and eight packing offers spent only {} calls",
            ledger.spent() - before
        );
        assert_eq!(calls, ledger.spent());
    }

    /// One charge per step; the energy falls by one per step from `start`
    /// and stops at `floor`.
    fn stepped_relax(
        start: f64,
        floor: f64,
        calls: &std::cell::Cell<usize>,
    ) -> impl FnMut(&mut Ledger, ArrayView1<f64>, usize) -> (f64, Array1<f64>) + '_ {
        move |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            let mut energy = start;
            for _ in 0..steps.max(1) {
                if !led.charge() {
                    break;
                }
                calls.set(calls.get() + 1);
                energy = (energy - 1.0).max(floor);
            }
            (energy, x.to_owned())
        }
    }

    /// A packing screen whose descent credits `allowance`.
    fn packing_screen(steps: usize, bar: f64, allowance: f64) -> PackingScreen {
        let descent = ScreenDescent {
            allowance,
            ..ScreenDescent::default()
        };
        PackingScreen::new(steps, bar, descent)
    }

    /// Two atoms `1 + index` apart: a distinct placement per index.
    fn pair_placement(index: usize) -> Array1<f64> {
        let mut point = Array1::zeros(6);
        point[3] = 1.0 + index as f64;
        point
    }

    /// A relaxer whose descent from the placement of `pair_placement(i)`
    /// starts at `starts[i]`, falls by one per charged call and stops at
    /// `floor`. Every placement relaxed for more than `screen` steps is
    /// recorded in `finished`.
    fn placed_relax<'a>(
        starts: &'a [f64],
        floor: f64,
        screen: usize,
        calls: &'a std::cell::Cell<usize>,
        finished: &'a std::cell::RefCell<Vec<Array1<f64>>>,
    ) -> impl FnMut(&mut Ledger, ArrayView1<f64>, usize) -> (f64, Array1<f64>) + 'a {
        move |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            if steps > screen {
                finished.borrow_mut().push(x.to_owned());
            }
            let index = (x[3] - 1.0).round() as usize;
            let mut energy = starts[index];
            for _ in 0..steps.max(1) {
                if !led.charge() {
                    break;
                }
                calls.set(calls.get() + 1);
                energy = (energy - 1.0).max(floor);
            }
            (energy, x.to_owned())
        }
    }

    /// Twelve distinct candidates, every one refused: five steps from its
    /// start reach `start - 5`, `start - 7` with the credit of 2, all above
    /// the bar of -10, though each relaxes to -40. Each is deferred once, a
    /// repeated placement is not deferred twice, and the audit relaxes
    /// every one of the twelve in full from its placement, closest to the
    /// bar first, and keeps the first.
    #[test]
    fn every_distinct_refused_packing_candidate_is_audited() {
        let cfg = Config::recommended(2);
        let count = 12;
        let starts: Vec<f64> = (0..count).map(|i| ((i * 5) % count) as f64).collect();
        let calls = std::cell::Cell::new(0usize);
        let finished = std::cell::RefCell::new(Vec::new());
        let mut relax = placed_relax(&starts, -40.0, 5, &calls, &finished);
        let mut ledger = Ledger::new(10_000);
        let mut screen = packing_screen(5, -10.0, 2.0);
        let placements: Vec<Array1<f64>> = (0..count).map(pair_placement).collect();
        for point in placements.iter().chain([&placements[3], &placements[7]]) {
            let refused = screened_relax(
                &mut ledger,
                &mut relax,
                point.view(),
                50,
                &mut screen,
                f64::INFINITY,
            );
            assert!(refused.is_none(), "the screen finished a refused candidate");
        }
        assert_eq!(ledger.spent(), 5 * (count + 2));
        assert!(finished.borrow().is_empty(), "a refusal was finished");
        assert_eq!(
            screen.deferred.len(),
            count,
            "one deferral per distinct placement"
        );

        let before = ledger.spent();
        let (energy, kept, found_at) =
            audit_refused_packings(&cfg, &mut ledger, &mut relax, &mut screen, f64::INFINITY)
                .expect("an audited candidate below the bar is kept");
        assert_eq!(energy, -40.0, "the audit is the one-pass relaxation");
        assert_eq!(found_at, 50, "kept at the first audit");
        let mut closest_first: Vec<usize> = (0..count).collect();
        closest_first.sort_by(|&a, &b| starts[a].total_cmp(&starts[b]));
        assert_eq!(kept, placements[closest_first[0]]);
        assert_eq!(screen.audited, count);
        assert!(screen.deferred.is_empty());
        let order: Vec<Array1<f64>> = closest_first
            .iter()
            .map(|&i| placements[i].clone())
            .collect();
        assert_eq!(
            *finished.borrow(),
            order,
            "every distinct refusal is audited once, closest to the bar first"
        );
        assert_eq!(ledger.spent() - before, 50 * count);
        assert_eq!(calls.get(), ledger.spent(), "every call charged");
        assert_eq!(screen.descent.drops.len(), count);
    }

    /// An audit that runs out of budget ends there, charged, after the
    /// refusals closest to the bar. With room for one full relaxation and
    /// seven calls more, the closest is audited and the next closest is cut
    /// at seven calls. The cut one stays deferred in its place with the two
    /// farther ones, and its truncated descent is not fed to the window. A
    /// second audit relaxes the three in full from their placements, the
    /// cut one first.
    #[test]
    fn an_audit_out_of_budget_spends_it_on_the_closest_refusals() {
        let cfg = Config::recommended(2);
        let starts = [6.0, 0.0, 3.0, 9.0];
        let calls = std::cell::Cell::new(0usize);
        let finished = std::cell::RefCell::new(Vec::new());
        let mut relax = placed_relax(&starts, -6.0, 5, &calls, &finished);
        let mut ledger = Ledger::new(5 * starts.len() + 50 + 7);
        let mut screen = packing_screen(5, -10.0, 2.0);
        for index in 0..starts.len() {
            let point = pair_placement(index);
            assert!(
                screened_relax(
                    &mut ledger,
                    &mut relax,
                    point.view(),
                    50,
                    &mut screen,
                    f64::INFINITY,
                )
                .is_none()
            );
        }
        let kept =
            audit_refused_packings(&cfg, &mut ledger, &mut relax, &mut screen, f64::INFINITY);
        assert!(kept.is_none(), "a candidate above the bar was kept");
        assert_eq!(ledger.remaining(), 0);
        assert_eq!(calls.get(), ledger.spent());
        assert_eq!(screen.audited, 1, "only the closest relaxed in full");
        assert_eq!(screen.descent.drops.len(), 1, "a cut descent is not fed");
        assert_eq!(
            *finished.borrow(),
            vec![pair_placement(1), pair_placement(2)],
            "the start 0 finished, the start 3 was cut"
        );
        let waiting: Vec<f64> = screen.deferred.iter().map(|held| held.point[3]).collect();
        assert_eq!(
            waiting,
            vec![1.0, 3.0, 4.0],
            "the cut start 3 waits in its place with the starts 6 and 9"
        );

        let first = ledger.spent();
        let mut resumed = Ledger::new(50 * waiting.len());
        let kept =
            audit_refused_packings(&cfg, &mut resumed, &mut relax, &mut screen, f64::INFINITY);
        assert!(kept.is_none(), "a candidate above the bar was kept");
        assert!(screen.deferred.is_empty(), "the second audit finished all");
        assert_eq!(screen.audited, starts.len());
        assert_eq!(screen.descent.drops.len(), starts.len());
        assert_eq!(
            *finished.borrow(),
            [1, 2, 2, 0, 3].map(pair_placement).to_vec(),
            "the cut refusal is relaxed again from its placement, first"
        );
        assert_eq!(resumed.spent(), 50 * waiting.len());
        assert_eq!(calls.get(), first + resumed.spent(), "every call charged");
    }

    /// Warm L-BFGS can need more objective calls than its iteration limit.
    /// When the ledger has room for that full limit but closes first, the
    /// refused call still marks the descent as cut and hands the candidate
    /// back to the screen.
    #[test]
    fn warm_lbfgs_cut_with_full_step_room_hands_candidate_back() {
        use crate::methods::warm_lbfgs::WarmLbfgs;

        let cfg = Config::recommended(2);
        let steps = cfg.relax_steps;
        let point = Array1::zeros(6);
        let mut screen = packing_screen(cfg.screen_steps, -1.0, 0.0);
        screen.defer(point.view(), steps, 0.0, 1.0);
        let mut ledger = Ledger::new(steps);
        assert!(ledger.remaining() >= steps);

        let mut optimiser = WarmLbfgs::default();
        optimiser.curvature = 1.0;
        let mut calls = 0usize;
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, iterations: usize| {
            optimiser.forget();
            let (energy, relaxed, _) = optimiser.minimize(x, iterations, |v| {
                if !led.charge() {
                    return None;
                }
                calls += 1;
                Some((v.sum(), Array1::ones(v.len())))
            });
            (energy, relaxed)
        };

        let offered =
            audit_refused_packings(&cfg, &mut ledger, &mut relax, &mut screen, f64::INFINITY);
        assert!(offered.is_some(), "the paid point was not offered");
        assert_eq!(ledger.remaining(), 0, "the quench closes the ledger");
        assert_eq!(calls, steps, "every available evaluation was charged");
        assert_eq!(screen.audited, 0, "a cut quench was counted as audited");
        assert_eq!(
            screen.deferred.len(),
            1,
            "the candidate was not handed back"
        );
        assert_eq!(screen.deferred[0].point, point);
        assert_eq!(screen.deferred[0].cut_at, steps);
    }

    /// A refusal the budget cut at seven calls is not started again with
    /// seven calls, since from its placement it would be cut at the same
    /// call. The next closest goes in its place and is cut at seven too,
    /// then the farthest, untried. An audit with seven calls then makes
    /// none, and one with room for all three relaxes them in full, closest
    /// first.
    #[test]
    fn a_cut_refusal_waits_for_more_calls_than_its_cut_paid() {
        let cfg = Config::recommended(2);
        let starts = [6.0, 0.0, 3.0, 9.0];
        let calls = std::cell::Cell::new(0usize);
        let finished = std::cell::RefCell::new(Vec::new());
        let mut relax = placed_relax(&starts, -6.0, 5, &calls, &finished);
        let mut ledger = Ledger::new(5 * starts.len() + 50 + 7);
        let mut screen = packing_screen(5, -10.0, 2.0);
        for index in 0..starts.len() {
            let point = pair_placement(index);
            assert!(
                screened_relax(
                    &mut ledger,
                    &mut relax,
                    point.view(),
                    50,
                    &mut screen,
                    f64::INFINITY,
                )
                .is_none()
            );
        }
        audit_refused_packings(&cfg, &mut ledger, &mut relax, &mut screen, f64::INFINITY);
        let cut: Vec<(f64, usize)> = screen
            .deferred
            .iter()
            .map(|held| (held.point[3], held.cut_at))
            .collect();
        assert_eq!(cut, vec![(1.0, 0), (3.0, 7), (4.0, 0)]);

        let mut seven = Ledger::new(7);
        audit_refused_packings(&cfg, &mut seven, &mut relax, &mut screen, f64::INFINITY);
        assert_eq!(seven.spent(), 7, "the start 6 took the seven calls");
        let cut: Vec<(f64, usize)> = screen
            .deferred
            .iter()
            .map(|held| (held.point[3], held.cut_at))
            .collect();
        assert_eq!(cut, vec![(1.0, 7), (3.0, 7), (4.0, 0)]);

        let mut again = Ledger::new(7);
        audit_refused_packings(&cfg, &mut again, &mut relax, &mut screen, f64::INFINITY);
        assert_eq!(again.spent(), 7, "the untried start 9 took them");
        let mut idle = Ledger::new(7);
        let kept = audit_refused_packings(&cfg, &mut idle, &mut relax, &mut screen, f64::INFINITY);
        assert!(kept.is_none());
        assert_eq!(idle.spent(), 0, "no refusal can finish in seven calls");
        assert_eq!(screen.deferred.len(), 3);
        assert_eq!(screen.audited, 1);

        let mut room = Ledger::new(50 * 3);
        audit_refused_packings(&cfg, &mut room, &mut relax, &mut screen, f64::INFINITY);
        assert!(screen.deferred.is_empty());
        assert_eq!(screen.audited, starts.len());
        assert_eq!(
            *finished.borrow(),
            [1, 2, 0, 3, 2, 0, 3].map(pair_placement).to_vec(),
            "each cut refusal is relaxed again from its placement"
        );
        assert_eq!(
            calls.get(),
            ledger.spent() + seven.spent() + again.spent() + room.spent(),
            "every call charged"
        );
    }

    /// A candidate whose full relaxation stays above the bar is refused
    /// after its screening pass, and its audit is charged and keeps
    /// nothing.
    #[test]
    fn a_packing_candidate_that_cannot_beat_the_bar_stops_after_its_screen() {
        let point = Array1::zeros(6);

        // Five steps reach -5, -7 with the credit; the floor is -6.
        let calls = std::cell::Cell::new(0usize);
        let mut ledger = Ledger::new(1_000);
        let mut relax = stepped_relax(0.0, -6.0, &calls);
        let mut screen = packing_screen(5, -10.0, 2.0);
        let refused = screened_relax(
            &mut ledger,
            &mut relax,
            point.view(),
            50,
            &mut screen,
            f64::INFINITY,
        );
        assert!(refused.is_none(), "a candidate above the bar was finished");
        assert_eq!(ledger.spent(), 5, "only the screening pass is charged");
        assert_eq!(calls.get(), ledger.spent());

        assert_eq!(screen.deferred.len(), 1, "the refusal waits for its audit");
        let audited = audit_refused_packings(
            &Config::recommended(2),
            &mut ledger,
            &mut relax,
            &mut screen,
            f64::INFINITY,
        );
        assert!(audited.is_none(), "an audit kept a candidate above the bar");
        assert_eq!(screen.audited, 1);
        assert_eq!(ledger.spent(), 5 + 50, "the audit is charged");
        assert_eq!(calls.get(), ledger.spent());

        // A held candidate lowers the bar: -11 with the credit beats -10
        // but not a held -12.
        let calls = std::cell::Cell::new(0usize);
        let mut ledger = Ledger::new(1_000);
        let mut relax = stepped_relax(-4.0, -11.5, &calls);
        let mut screen = packing_screen(5, -10.0, 2.0);
        let refused = screened_relax(
            &mut ledger,
            &mut relax,
            point.view(),
            50,
            &mut screen,
            -12.0,
        );
        assert!(
            refused.is_none(),
            "a candidate above the held one was finished"
        );
        assert_eq!(ledger.spent(), 5);
        assert_eq!(calls.get(), ledger.spent());

        // From -4 the pass reaches -9, and -11 with the credit: finished.
        let calls = std::cell::Cell::new(0usize);
        let mut ledger = Ledger::new(1_000);
        let mut relax = stepped_relax(-4.0, -40.0, &calls);
        let mut screen = packing_screen(5, -10.0, 2.0);
        let (energy, _) = screened_relax(
            &mut ledger,
            &mut relax,
            point.view(),
            50,
            &mut screen,
            f64::INFINITY,
        )
        .expect("a candidate that may beat the bar is finished");
        assert_eq!(energy, -40.0, "the full relaxation is the one-pass one");
        assert_eq!(ledger.spent(), 5 + 50, "screen and full relaxation charged");
        assert_eq!(calls.get(), ledger.spent());

        // No incumbent, no screen: one pass, as before the screen existed.
        let calls = std::cell::Cell::new(0usize);
        let mut ledger = Ledger::new(1_000);
        let mut relax = stepped_relax(0.0, -40.0, &calls);
        let mut open = packing_screen(5, f64::INFINITY, 2.0);
        let (energy, _) = screened_relax(
            &mut ledger,
            &mut relax,
            point.view(),
            50,
            &mut open,
            f64::INFINITY,
        )
        .expect("an open screen relaxes");
        assert_eq!(energy, -40.0);
        assert_eq!(ledger.spent(), 50);
        assert_eq!(calls.get(), ledger.spent());
    }

    #[test]
    fn a_screening_pass_that_ends_the_budget_returns_its_point() {
        let point = Array1::zeros(6);
        let mut screen = packing_screen(5, -100.0, 0.0);
        let calls = std::cell::Cell::new(0usize);
        let mut ledger = Ledger::new(5);
        let mut relax = stepped_relax(0.0, -40.0, &calls);
        let (energy, _) = screened_relax(
            &mut ledger,
            &mut relax,
            point.view(),
            50,
            &mut screen,
            f64::INFINITY,
        )
        .expect("the paid point is returned");
        assert_eq!(energy, -5.0);
        assert_eq!(ledger.spent(), 5);
        assert_eq!(calls.get(), ledger.spent());
    }

    /// The packing catalogue on a pair potential under `Config::recommended`,
    /// relaxed with the benchmark drivers' warm L-BFGS. Returns the offer and
    /// the potential calls it made, counted at the potential, then the audit
    /// of its refusals on the same ledger with that audit's charge, and the
    /// calls of both counted at the potential.
    fn pair_catalogue(
        potential: &crate::potentials::PairPotential,
        n: usize,
        screen: &mut PackingScreen,
    ) -> (
        Option<(f64, Array1<f64>, usize)>,
        usize,
        usize,
        Option<(f64, Array1<f64>, usize)>,
        usize,
        usize,
    ) {
        use crate::methods::warm_lbfgs::WarmLbfgs;
        let cfg = Config::recommended(n);
        let mut ledger = Ledger::new(1_000_000);
        let mut calls = 0usize;
        let mut opt = WarmLbfgs::default();
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, iterations: usize| {
            opt.forget();
            let (value, relaxed, _) = opt.minimize(x, iterations, |v| {
                if !led.charge() {
                    return None;
                }
                calls += 1;
                Some(potential.value_and_gradient(v))
            });
            (value, relaxed)
        };
        let offer = generic_packing_candidate_with_encounter(&cfg, &mut ledger, &mut relax, screen);
        let spent = ledger.spent();
        let held = offer
            .as_ref()
            .map_or(f64::INFINITY, |(energy, _, _)| *energy);
        let audit = audit_refused_packings(&cfg, &mut ledger, &mut relax, screen, held);
        let audit_spent = ledger.spent() - spent;
        let catalogue_calls = calls - audit_spent;
        (offer, spent, catalogue_calls, audit, audit_spent, calls)
    }

    /// The screen keeps the packing that solves LJ38 and Morse M38 at rho 6
    /// in one offer, at the same energy and for fewer calls, and refuses
    /// every candidate when none can beat the bar, for fewer calls than the
    /// solving offer. The audit then relaxes each of the eight distinct
    /// refusals in full, and none beats the bar. The bar sits two wells
    /// above the global minimum, about where the walk stands at the offer;
    /// the credit is zero, the strictest the walk can pass.
    #[test]
    fn the_packing_screen_keeps_the_lj38_and_m38_solutions_and_skips_the_rest() {
        use crate::potentials::PairPotential;
        // The spends of the open, the solving and the fully refused
        // catalogues, and of the refused catalogue's audit, counted at the
        // potential. Morse calls the exponential of the host's math library,
        // which macOS and glibc round differently in the last bit, so its
        // quenches take a different number of steps on each. Lennard-Jones
        // has no such call and spends the same everywhere.
        let morse = if cfg!(target_os = "macos") {
            (1139, 446, 297, 1095)
        } else {
            (1014, 389, 297, 970)
        };
        for (label, potential, reference, pinned) in [
            (
                "lj38",
                PairPotential::lennard_jones(38),
                -173.928427,
                (1458, 308, 296, 1412),
            ),
            ("m38r6", PairPotential::morse(38, 6.0), -157.477108, morse),
        ] {
            let (open, open_spent, open_calls, _, open_audit, _) =
                pair_catalogue(&potential, 38, &mut PackingScreen::open());
            let (open_energy, _, _) = open.expect("the open catalogue offers a packing");
            assert!(
                crate::energy_hits(open_energy, reference, crate::DEFAULT_HIT_TOL),
                "{label}: the open catalogue offered {open_energy}"
            );
            assert_eq!(open_calls, open_spent, "{label}: every call charged");
            assert_eq!(open_audit, 0, "{label}: an open screen refuses nothing");

            let steps = Config::recommended(38).screen_steps;
            let mut screen = packing_screen(steps, reference + 2.0, 0.0);
            let (kept, kept_spent, kept_calls, _, _, _) =
                pair_catalogue(&potential, 38, &mut screen);
            let (kept_energy, _, _) = kept.expect("the solving packing passes the screen");
            assert_eq!(
                kept_energy.to_bits(),
                open_energy.to_bits(),
                "{label}: the screened catalogue lost the solution"
            );
            assert_eq!(kept_calls, kept_spent, "{label}: every call charged");
            assert!(
                kept_spent < open_spent,
                "{label}: the screen spent {kept_spent} against {open_spent}"
            );

            let mut beaten = packing_screen(steps, open_energy, 0.0);
            let (none, none_spent, none_calls, audit, audit_spent, calls) =
                pair_catalogue(&potential, 38, &mut beaten);
            assert!(
                none.is_none(),
                "{label}: a candidate that cannot beat the bar was finished"
            );
            assert_eq!(none_calls, none_spent, "{label}: every call charged");
            assert!(
                none_spent < kept_spent,
                "{label}: refusing every candidate spent {none_spent} against {kept_spent}"
            );
            assert!(
                audit.is_none(),
                "{label}: an audit kept a candidate above the bar"
            );
            assert_eq!(
                beaten.audited, PACKING_CANDIDATES,
                "{label}: every distinct refusal is audited"
            );
            assert!(beaten.deferred.is_empty());
            assert_eq!(
                calls,
                none_spent + audit_spent,
                "{label}: every call charged"
            );
            assert_eq!(
                (open_spent, kept_spent, none_spent, audit_spent),
                pinned,
                "{label}"
            );
        }
    }

    #[test]
    fn the_packing_offer_waits_four_hops_per_structure_and_never_past_the_last_hop() {
        let mut cfg = Config::recommended(26);
        assert_eq!(cfg.packing_deferral, 4);
        assert_eq!(packing_offer_hops(&cfg), 4 * (PACKING_CANDIDATES + 1));
        cfg.max_hops = Some(10);
        assert_eq!(packing_offer_hops(&cfg), 9, "the last hop at the latest");
        cfg.max_hops = Some(1);
        assert_eq!(packing_offer_hops(&cfg), 0);
        cfg.max_hops = Some(0);
        assert_eq!(packing_offer_hops(&cfg), 0);
        cfg.max_hops = None;
        cfg.packing_deferral = 0;
        assert_eq!(
            packing_offer_hops(&cfg),
            0,
            "zero offers before the first hop"
        );
    }

    #[test]
    fn a_non_finite_pair_probe_is_counted_and_charged() {
        const PROBE_LIMIT: usize = 7;
        let mut ledger = Ledger::new(1_000);
        let mut calls = 0usize;
        let mut non_finite = 0usize;
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, _iterations: usize| {
            if !led.charge() {
                return (f64::NAN, x.to_owned());
            }
            calls += 1;
            let distance = (x[3] - x[0]).abs();
            if (distance - 0.5).abs() < 1.0e-12 {
                non_finite += 1;
                return (f64::NAN, x.to_owned());
            }
            ((distance - 2.3).powi(2), x.to_owned())
        };
        let measured = measured_pair_minimum(&mut ledger, &mut relax, 12, PROBE_LIMIT);
        assert!(
            measured.is_some(),
            "the finite probes still bracket a minimum"
        );
        assert_eq!(
            non_finite, 1,
            "the potential returned non-finite on one pair"
        );
        assert_eq!(
            calls, PROBE_LIMIT,
            "the non-finite call must count toward the probe limit"
        );
        assert_eq!(ledger.spent(), calls, "every pair evaluation is charged");

        let mut ledger = Ledger::new(1_000);
        let mut calls = 0usize;
        let mut all_bad = |led: &mut Ledger, x: ArrayView1<f64>, _iterations: usize| {
            if !led.charge() {
                return (f64::NAN, x.to_owned());
            }
            calls += 1;
            (f64::NAN, x.to_owned())
        };
        assert!(measured_pair_minimum(&mut ledger, &mut all_bad, 12, PROBE_LIMIT).is_none());
        assert_eq!(calls, 1);
        assert_eq!(ledger.spent(), calls);
    }

    #[test]
    fn run_with_gradient_reaches_generic_packings_on_two_species_atomic_config() {
        let n = 23usize;
        let mut species = vec![29u32; 11];
        species.extend(std::iter::repeat_n(79u32, 12));
        let mut cfg = Config::recommended(n).with_species(species, None);
        cfg.max_hops = Some(3);
        let mut start_rng = StdRng::seed_from_u64(11);
        let start =
            random_cluster_in_radius(n, cfg.start_radius(), cfg.min_separation, &mut start_rng);
        let far_threshold = 0.5 * f64::EPSILON.sqrt().recip();
        let expected_packings = binary_geometry::packing_candidates(n, 2.0);
        let mut seen_pair_probes = 0usize;
        let mut seen_packing_counts = vec![0usize; expected_packings.len()];
        let mut seen_packing_screens = vec![0usize; expected_packings.len()];
        let mut catalogue_outside_scope = 0usize;
        let mut walk_inside_scope = 0usize;
        let mut walk_quenches = 0usize;
        let screen_steps = cfg.screen_steps;
        let total_evals = std::sync::atomic::AtomicUsize::new(0);
        let mut ledger = Ledger::new(2_000);
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            if !led.charge() {
                return (f64::NAN, x.to_owned());
            }
            total_evals.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let diagnostic = led.is_diagnostic_quench();
            let has_far_spectator = (2..n).any(|atom| x[3 * atom + 1].abs() > far_threshold);
            if steps == 0 && has_far_spectator {
                seen_pair_probes += 1;
                catalogue_outside_scope += usize::from(!diagnostic);
                let distance = (x[3] - x[0]).abs();
                return ((distance - 2.0).powi(2), x.to_owned());
            }
            for (index, packing) in expected_packings.iter().enumerate() {
                let max_diff = x
                    .iter()
                    .zip(packing.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                if max_diff < 1e-4 {
                    catalogue_outside_scope += usize::from(!diagnostic);
                    if steps == screen_steps {
                        seen_packing_screens[index] += 1;
                    } else {
                        seen_packing_counts[index] += 1;
                    }
                    return (-50.0 - index as f64, x.to_owned());
                }
            }
            walk_quenches += 1;
            walk_inside_scope += usize::from(diagnostic);
            (-1.0, x.to_owned())
        };
        let mut grad = |led: &mut Ledger, x: ArrayView1<f64>| {
            if !led.charge() {
                return None;
            }
            total_evals.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(Array1::zeros(x.len()))
        };
        let mut rng = StdRng::seed_from_u64(11);
        let outcome = run_with_gradient(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            Some(&mut grad),
            &mut rng,
        )
        .expect("finite start");
        assert!(
            seen_pair_probes >= 3,
            "expected pair-minimum probes through run_full, saw {seen_pair_probes}"
        );
        assert_eq!(
            seen_packing_counts,
            vec![1; expected_packings.len()],
            "expected each of the 8 generic packings to be offered once through run_full"
        );
        // Each packing here lands lower than the last, so each passes its
        // screening pass and is relaxed in full.
        assert_eq!(
            seen_packing_screens,
            vec![1; expected_packings.len()],
            "expected each of the 8 generic packings to be screened once"
        );
        // The catalogue's quenches are diagnostic and the walk's are not.
        assert_eq!(
            catalogue_outside_scope, 0,
            "catalogue quench outside the scope"
        );
        assert!(walk_quenches > 0);
        assert_eq!(walk_inside_scope, 0, "walk quench inside the scope");
        assert!(
            outcome.best <= -57.0 + 1e-9,
            "expected offered generic packing to beat the opening quench, got {}",
            outcome.best
        );
        let evals = total_evals.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(outcome.charged, evals);
        assert_eq!(ledger.spent(), evals);
        assert!(outcome.charged <= 2_000);
    }

    /// A packing found at the offer is adopted when the walk ends. Its row
    /// in `improvements` names the hop the probe ran on, not the hop the walk
    /// stopped on.
    #[test]
    fn an_adopted_packing_keeps_the_hop_it_was_found_on() {
        let n = 23usize;
        let mut species = vec![29u32; 11];
        species.extend(std::iter::repeat_n(79u32, 12));
        let mut cfg = Config::recommended(n).with_species(species, None);
        cfg.max_hops = Some(6);
        cfg.packing_deferral = 1;
        let offer = packing_offer_hops(&cfg);
        assert_eq!(offer, 5, "the offer is capped one hop below max_hops");
        let mut start_rng = StdRng::seed_from_u64(11);
        let start =
            random_cluster_in_radius(n, cfg.start_radius(), cfg.min_separation, &mut start_rng);
        let far_threshold = 0.5 * f64::EPSILON.sqrt().recip();
        let packings = binary_geometry::packing_candidates(n, 2.0);
        let mut ledger = Ledger::new(4_000);
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            if !led.charge() {
                return (f64::NAN, x.to_owned());
            }
            if steps == 0 && (2..n).any(|atom| x[3 * atom + 1].abs() > far_threshold) {
                let distance = (x[3] - x[0]).abs();
                return ((distance - 2.0).powi(2), x.to_owned());
            }
            for (index, packing) in packings.iter().enumerate() {
                let worst = x
                    .iter()
                    .zip(packing.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                if worst < 1e-4 {
                    return (-50.0 - index as f64, x.to_owned());
                }
            }
            (-1.0, x.to_owned())
        };
        let mut grad =
            |led: &mut Ledger, x: ArrayView1<f64>| led.charge().then(|| Array1::zeros(x.len()));
        let mut rng = StdRng::seed_from_u64(11);
        let outcome = run_with_gradient(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            Some(&mut grad),
            &mut rng,
        )
        .expect("finite start");
        assert_eq!(outcome.hops, 6, "the walk runs to its cap");
        assert!(outcome.best <= -57.0 + 1e-9, "best {}", outcome.best);
        let row = outcome
            .improvements
            .iter()
            .find(|(_, _, _, energy)| *energy == outcome.best)
            .expect("the adopted packing is listed");
        assert_eq!(row.0, offer, "the row carries the hop of the find");
        assert_ne!(row.0, outcome.hops);
        assert!(row.1 <= outcome.charged, "found within the charged work");
    }

    /// An audit the budget cuts short in the walk is resumed at a later hop.
    ///
    /// Every packing's screening pass ends at -1, above the walk's -10, so
    /// the screen refuses all eight. A full relaxation pays one call per
    /// step and lands at `-50 - index`; a relaxation given fewer steps than
    /// the walk's `relax_steps`, or cut by the budget, lands at -1. The
    /// audit runs on half the parent's remaining budget, which here holds
    /// about six full relaxations, so the first audit ends with candidates
    /// waiting. The walk then hops, and the next audit relaxes the rest from
    /// their placements. Every one of the eight is relaxed in full exactly
    /// once, the last refused one is the walk's best, and every call is
    /// charged.
    #[test]
    fn a_budget_cut_packing_audit_is_resumed_at_a_later_hop() {
        #[derive(Debug, Clone, Copy, PartialEq)]
        enum Event {
            Walk,
            Full(usize),
            Cut(usize),
        }
        let n = 23usize;
        let mut species = vec![29u32; 11];
        species.extend(std::iter::repeat_n(79u32, 12));
        let mut cfg = Config::recommended(n).with_species(species, None);
        cfg.packing_deferral = 0;
        cfg.max_hops = Some(40);
        let full = cfg.relax_steps;
        let screen_steps = cfg.screen_steps;
        assert!(screen_steps < full);
        let mut start_rng = StdRng::seed_from_u64(11);
        let start =
            random_cluster_in_radius(n, cfg.start_radius(), cfg.min_separation, &mut start_rng);
        let far_threshold = 0.5 * f64::EPSILON.sqrt().recip();
        let packings = binary_geometry::packing_candidates(n, 2.0);
        let mut events = Vec::new();
        let evals = std::sync::atomic::AtomicUsize::new(0);
        let mut ledger = Ledger::new(12 * full + 2 * f64::MANTISSA_DIGITS as usize);
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            let placed = packings.iter().position(|packing| {
                x.iter()
                    .zip(packing.iter())
                    .all(|(a, b)| (a - b).abs() < 1e-4)
            });
            let pays = match placed {
                Some(_) if steps > screen_steps => steps,
                _ => 1,
            };
            let mut paid = 0usize;
            while paid < pays && led.charge() {
                paid += 1;
            }
            evals.fetch_add(paid, std::sync::atomic::Ordering::Relaxed);
            if paid == 0 {
                return (f64::NAN, x.to_owned());
            }
            if steps == 0 && (2..n).any(|atom| x[3 * atom + 1].abs() > far_threshold) {
                let distance = (x[3] - x[0]).abs();
                return ((distance - 2.0).powi(2), x.to_owned());
            }
            match placed {
                Some(index) if steps > screen_steps => {
                    if steps == full && paid == steps {
                        events.push(Event::Full(index));
                        (-50.0 - index as f64, x.to_owned())
                    } else {
                        events.push(Event::Cut(index));
                        (-1.0, x.to_owned())
                    }
                }
                Some(_) => (-1.0, x.to_owned()),
                None => {
                    events.push(Event::Walk);
                    (-10.0, x.to_owned())
                }
            }
        };
        let mut grad = |led: &mut Ledger, x: ArrayView1<f64>| {
            if !led.charge() {
                return None;
            }
            evals.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(Array1::zeros(x.len()))
        };
        let mut rng = StdRng::seed_from_u64(11);
        let outcome = run_with_gradient(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            Some(&mut grad),
            &mut rng,
        )
        .expect("finite start");
        let evals = evals.load(std::sync::atomic::Ordering::Relaxed);
        let mut trace = events.clone();
        trace.dedup_by(|next, last| *next == Event::Walk && *last == Event::Walk);
        let mut finished = vec![0usize; packings.len()];
        for event in &events {
            if let Event::Full(index) = event {
                finished[*index] += 1;
            }
        }
        assert_eq!(
            finished,
            vec![1; packings.len()],
            "every refusal relaxed in full exactly once: {trace:?}"
        );
        let first_full = events
            .iter()
            .position(|event| matches!(event, Event::Full(_)))
            .expect("an audit ran");
        let first_audit = events[first_full..]
            .iter()
            .take_while(|event| !matches!(event, Event::Walk))
            .filter(|event| matches!(event, Event::Full(_)))
            .count();
        assert!(
            first_audit < packings.len(),
            "the first audit was not cut by the budget: {trace:?}"
        );
        assert!(
            events[first_full..]
                .iter()
                .skip_while(|event| !matches!(event, Event::Walk))
                .any(|event| matches!(event, Event::Full(_))),
            "no audit resumed after a hop: {trace:?}"
        );
        assert_eq!(
            outcome.best,
            -50.0 - (packings.len() - 1) as f64,
            "the last refused packing was audited"
        );
        assert_eq!(outcome.charged, evals, "every call charged");
        assert_eq!(ledger.spent(), evals);
    }

    #[test]
    fn run_with_gradient_skips_generic_packings_on_molecular_and_rigid_configs() {
        let far_threshold = 0.5 * f64::EPSILON.sqrt().recip();

        // Molecular configuration (even if energy_lattice is toggled on).
        let mut molecular = Config::recommended_molecular(
            vec![8, 1, 1, 8, 1, 1],
            vec![vec![0, 1, 2], vec![3, 4, 5]],
            1.0,
        );
        molecular.energy_lattice = true;
        molecular.max_hops = Some(2);
        let mol_start = Array1::from_vec(vec![
            0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0, 4.0, 0.0, 0.0, 4.96, 0.0, 0.0, 3.76,
            0.93, 0.0,
        ]);
        let mut mol_probes = 0usize;
        let mut mol_ledger = Ledger::new(400);
        let mut mol_relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            if !led.charge() {
                return (f64::NAN, x.to_owned());
            }
            if steps == 0 && (2..molecular.n_points).any(|a| x[3 * a + 1].abs() > far_threshold) {
                mol_probes += 1;
            }
            (0.0, x.to_owned())
        };
        let mut mol_grad =
            |led: &mut Ledger, x: ArrayView1<f64>| led.charge().then(|| Array1::zeros(x.len()));
        let mut mol_rng = StdRng::seed_from_u64(13);
        let mol_out = run_with_gradient(
            &molecular,
            mol_start.view(),
            &mut mol_ledger,
            &mut mol_relax,
            Some(&mut mol_grad),
            &mut mol_rng,
        )
        .expect("finite molecular start");
        assert_eq!(
            mol_probes, 0,
            "molecular config must never run packing probes"
        );
        assert_eq!(mol_out.charged, mol_ledger.spent());

        // Rigid-body configuration (even if energy_lattice is toggled on).
        let geometry = crate::potentials::gmin_water_geometry();
        let mut rigid = Config::recommended(3).with_rigid_bodies(geometry);
        rigid.energy_lattice = true;
        rigid.max_hops = Some(2);
        let rigid_start = Array1::from_vec(vec![
            -2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
        ]);
        let mut rigid_probes = 0usize;
        let mut rigid_ledger = Ledger::new(400);
        let mut rigid_relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            if !led.charge() {
                return (f64::NAN, x.to_owned());
            }
            if steps == 0 && x.iter().any(|v| v.abs() > far_threshold) {
                rigid_probes += 1;
            }
            (0.0, x.to_owned())
        };
        let mut rigid_grad =
            |led: &mut Ledger, x: ArrayView1<f64>| led.charge().then(|| Array1::zeros(x.len()));
        let mut rigid_rng = StdRng::seed_from_u64(17);
        let rigid_out = run_with_gradient(
            &rigid,
            rigid_start.view(),
            &mut rigid_ledger,
            &mut rigid_relax,
            Some(&mut rigid_grad),
            &mut rigid_rng,
        )
        .expect("finite rigid start");
        assert_eq!(
            rigid_probes, 0,
            "rigid config must never run packing probes"
        );
        assert_eq!(rigid_out.charged, rigid_ledger.spent());
    }

    #[test]
    fn run_with_gradient_reaches_sutton_chen_10_8_38_through_generic_packings() {
        use crate::methods::warm_lbfgs::WarmLbfgs;
        use crate::potentials::{SuttonChen, SuttonChenFamily};

        let n = 38usize;
        let reference = -10117.2454;
        let cfg = Config::recommended(n);
        assert!(cfg.species.is_none());
        let potential = SuttonChen::new(n, SuttonChenFamily::Sc10_8);
        let mut start_rng = StdRng::seed_from_u64(0);
        let start =
            random_cluster_in_radius(n, cfg.start_radius(), cfg.min_separation, &mut start_rng);
        let mut ledger = Ledger::new(20_000);
        ledger.stop_below(reference + crate::DEFAULT_HIT_TOL);
        let mut opt = WarmLbfgs::default();
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, iterations: usize| {
            opt.forget();
            let (value, relaxed, _) = opt.minimize(x, iterations, |v| {
                if !led.charge() {
                    return None;
                }
                Some(potential.value_and_gradient(v))
            });
            (value, relaxed)
        };
        let mut grad = |led: &mut Ledger, v: ArrayView1<f64>| {
            if !led.charge() {
                return None;
            }
            Some(potential.value_and_gradient(v).1)
        };
        let mut rng = StdRng::seed_from_u64(0);
        let outcome = run_with_gradient(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            Some(&mut grad),
            &mut rng,
        )
        .expect("finite start");
        assert!(
            crate::energy_hits(outcome.best, reference, crate::DEFAULT_HIT_TOL),
            "expected sc108-38 hit <= {reference}, got {} in {} evals",
            outcome.best,
            outcome.charged
        );
        assert_eq!(outcome.stop, Some(HopStop::Target));
        assert_eq!(outcome.charged, ledger.spent());
    }

    #[test]
    fn a_stopped_ledger_keeps_every_settled_evaluation() {
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut open = Ledger::with_stop(10, std::sync::Arc::clone(&stop));
        assert!(open.charge_many(2));
        assert_eq!(open.spent(), 2);
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(!open.charge_many(4), "a stop must refuse further work");
        assert_eq!(
            open.spent(),
            6,
            "a stop dropped completed evaluations, spent {}",
            open.spent()
        );
        assert!(
            open.charge_many(0),
            "settling nothing while stopped refused an empty charge"
        );
        assert_eq!(open.spent(), 6);
        assert_eq!(
            open.settled_beyond_cap(),
            0,
            "all of it fit under the budget"
        );

        // Invariant I1: spent never passes the budget. The two evaluations
        // that do not fit are recorded apart, so none goes uncharged.
        let mut dry = Ledger::new(3);
        assert!(dry.charge_many(3));
        assert!(!dry.charge_many(2), "a charge past the budget was accepted");
        assert_eq!(
            dry.spent(),
            3,
            "spent passed the budget, spent {}",
            dry.spent()
        );
        assert_eq!(
            dry.settled_beyond_cap(),
            2,
            "a spent budget dropped the overrun"
        );
        assert_eq!(dry.spent() + dry.settled_beyond_cap(), 5);
        assert!(!dry.charge_many(4));
        assert_eq!(dry.spent(), 3);
        assert_eq!(dry.settled_beyond_cap(), 6);
    }

    #[test]
    fn settling_a_child_carries_the_units_it_priced() {
        let mut parent = Ledger::new(100);
        let mut child = parent.slice(40);
        assert!(child.charge_frac(2.5));
        assert!(child.charge_many(5));
        assert_eq!((child.spent(), child.priced()), (7, 2));
        assert!(parent.settle_child(&child, 0));
        assert_eq!((parent.spent(), parent.priced()), (7, 2));
        assert_eq!(parent.charged(), 7);

        let mut inner = parent.slice(20);
        assert!(inner.charge_frac(3.0));
        let mut middle = parent.slice(30);
        assert!(middle.charge_frac(1.0));
        assert!(middle.settle_child(&inner, 0));
        assert_eq!(middle.priced(), 4, "a grandchild's units reach the middle");
        assert!(parent.settle_child(&middle, 0));
        assert_eq!(parent.priced(), 6, "and then the top");
        assert_eq!(parent.spent(), 11);

        let (probe, offset) = parent.side_probe(40);
        let mut probe = probe;
        assert!(probe.charge_frac(2.0));
        assert!(parent.settle_child(&probe, offset));
        assert_eq!(parent.priced(), 8, "a side probe prices from none");
        assert_eq!(parent.spent(), 13);
    }

    #[test]
    fn units_priced_in_a_child_stay_priced_when_the_parent_overruns() {
        let mut parent = Ledger::new(5);
        let mut child = parent.slice(10);
        assert!(child.charge_frac(4.0));
        assert!(child.charge_many(4));
        assert!(!parent.settle_child(&child, 0));
        assert_eq!(parent.spent(), 5);
        assert_eq!(parent.settled_beyond_cap(), 3);
        assert_eq!(parent.charged(), 8);
        assert_eq!(parent.priced(), 4);
    }

    #[test]
    fn the_walk_reports_an_overrun_that_the_ledger_already_carries() {
        let n = 6;
        let cfg = Config::for_cluster(n);
        let mut ledger = ledger_with_nested_overrun();
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
            let _ = led.charge();
            (x.iter().map(|v| v * v).sum(), x.to_owned())
        };
        let start = Array1::from_iter((0..3 * n).map(|index| 0.3 * index as f64));
        let mut rng = StdRng::seed_from_u64(3);
        let outcome =
            run_with_gradient(&cfg, start.view(), &mut ledger, &mut relax, None, &mut rng)
                .expect("start");
        assert_eq!(outcome.settled_beyond_cap, 20);
        assert_eq!(
            outcome.charged,
            ledger.spent() + ledger.settled_beyond_cap()
        );
        assert_eq!(outcome.charged, 50);
    }

    #[test]
    fn a_side_probe_overrun_is_settled_without_its_offset() {
        let mut parent = Ledger::new(100);
        let (mut probe, offset) = parent.side_probe(20);
        assert_eq!(offset, 80);
        assert!(probe.charge_many(20));
        assert!(!probe.charge_many(5));
        assert_eq!(probe.spent(), 100);
        assert_eq!(probe.settled_beyond_cap(), 5);
        assert!(parent.settle_child(&probe, offset));
        assert_eq!(parent.spent(), 25);
        assert_eq!(parent.settled_beyond_cap(), 0);
        let mut tight = Ledger::new(22);
        let (mut tight_probe, tight_offset) = tight.side_probe(20);
        assert!(!tight_probe.charge_many(25));
        assert!(!tight.settle_child(&tight_probe, tight_offset));
        assert_eq!(tight.spent(), 22);
        assert_eq!(tight.charged(), 25);
    }

    /// The generic packing probe and the observed-basis stall probe both
    /// run, and each one's calls are on the ledger.
    ///
    /// Lennard-Jones 26, seed 2000, a 2_000-call restart patience and a
    /// budget the run spends in full. The packing probe is recognised by
    /// its isolated-pair evaluations and by the packing geometries it
    /// quenches. The observed-basis probe is recognised by quenching the
    /// basis candidate of a minimum the walk had already returned. Every
    /// potential evaluation is counted outside the ledger, so the ledger
    /// has to agree with that count once both probes have settled their
    /// side calls.
    ///
    /// The walk uses displacement moves only. The energy-lattice arm
    /// charges its site scans to the ledger without a potential call, which
    /// would put the two counts apart for a reason that has nothing to do
    /// with either probe. `energy_lattice` stays on, because it is what
    /// admits the packing probe.
    ///
    /// The same walk is then run with a stop target. The target is reached
    /// with budget left, and the ledger still holds every potential call.
    #[test]
    fn a_basin_probe_and_a_packing_probe_in_one_run_are_both_charged() {
        use crate::methods::warm_lbfgs::WarmLbfgs;
        use crate::potentials::PairPotential;
        use std::sync::atomic::{AtomicUsize, Ordering};

        const ATOMS: usize = 26;
        const BUDGET: usize = 30_000;
        const SEED: u64 = 2000;
        const REFERENCE: f64 = -108.315616;

        #[derive(Debug, PartialEq)]
        struct Tally {
            evaluations: usize,
            ledger_spent: usize,
            charged: usize,
            hops: usize,
            best: u64,
            pair_probes: usize,
            packing_quenches: usize,
            packing_evaluations: usize,
            basin_quenches: usize,
            basin_evaluations: usize,
            accepted: Vec<AcceptedTransition>,
        }

        fn same(a: ArrayView1<f64>, b: &Array1<f64>) -> bool {
            a.len() == b.len() && a.iter().zip(b).all(|(p, q)| (p - q).abs() < 1.0e-9)
        }

        fn walk(stop_at_target: bool) -> Tally {
            let mut cfg = Config::recommended(ATOMS);
            cfg.restart_patience = 2_000;
            cfg.displacement_only = true;
            // Offered at hop 0 so both probes sit in the same short walk.
            cfg.packing_deferral = 0;
            let potential = PairPotential::lennard_jones(ATOMS);
            let evaluations = AtomicUsize::new(0);
            let far = 0.5 * f64::EPSILON.sqrt().recip();
            let nearest = {
                let mut opt = WarmLbfgs::default();
                let mut side = Ledger::new(1_000);
                let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
                    opt.forget();
                    let (value, relaxed, _) = opt.minimize(x, steps, |point| {
                        led.charge().then(|| potential.value_and_gradient(point))
                    });
                    (value, relaxed)
                };
                measured_pair_minimum(&mut side, &mut relax, ATOMS, f64::MANTISSA_DIGITS as usize)
                    .expect("the pair minimum")
            };
            let packings = binary_geometry::packing_candidates(ATOMS, nearest);
            let mut basis_candidates: Vec<Array1<f64>> = Vec::new();
            let mut tally = Tally {
                evaluations: 0,
                ledger_spent: 0,
                charged: 0,
                hops: 0,
                best: 0,
                pair_probes: 0,
                packing_quenches: 0,
                packing_evaluations: 0,
                basin_quenches: 0,
                basin_evaluations: 0,
                accepted: Vec::new(),
            };
            let mut start_rng = StdRng::seed_from_u64(SEED);
            let start = random_cluster_in_radius(
                ATOMS,
                cfg.start_radius(),
                cfg.min_separation,
                &mut start_rng,
            );
            let mut ledger = Ledger::new(BUDGET);
            if stop_at_target {
                ledger.stop_below(REFERENCE + crate::DEFAULT_HIT_TOL);
            }
            let mut opt = WarmLbfgs::default();
            let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
                opt.forget();
                let before = evaluations.load(Ordering::Relaxed);
                let (value, relaxed, _) = opt.minimize(x, steps, |point| {
                    if !led.charge() {
                        return None;
                    }
                    evaluations.fetch_add(1, Ordering::Relaxed);
                    Some(potential.value_and_gradient(point))
                });
                let spent = evaluations.load(Ordering::Relaxed) - before;
                if steps == 0 && (2..ATOMS).any(|atom| x[3 * atom + 1].abs() > far) {
                    tally.pair_probes += 1;
                    tally.packing_evaluations += spent;
                } else if packings.iter().any(|packing| same(x, packing)) {
                    tally.packing_quenches += 1;
                    tally.packing_evaluations += spent;
                } else if basis_candidates.iter().any(|basis| same(x, basis)) {
                    tally.basin_quenches += 1;
                    tally.basin_evaluations += spent;
                }
                if steps > 0
                    && value.is_finite()
                    && let Some(basis) =
                        crate::lattice::observed_basis_candidate(relaxed.view(), true)
                {
                    basis_candidates.push(basis);
                }
                (value, relaxed)
            };
            let mut grad = |led: &mut Ledger, point: ArrayView1<f64>| {
                if !led.charge() {
                    return None;
                }
                evaluations.fetch_add(1, Ordering::Relaxed);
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
            tally.evaluations = evaluations.load(Ordering::Relaxed);
            tally.ledger_spent = ledger.spent();
            tally.charged = outcome.charged;
            tally.hops = outcome.hops;
            tally.best = outcome.best.to_bits();
            tally.accepted = outcome.accepted_transitions;
            tally
        }

        let first = walk(false);
        assert!(
            first.pair_probes > 0 && first.packing_quenches > 0,
            "the packing probe never ran: {first:?}"
        );
        assert!(
            first.basin_quenches > 0 && first.basin_evaluations > 0,
            "the observed-basis probe never ran: {first:?}"
        );
        assert_eq!(first.ledger_spent, BUDGET, "the run spends its budget");
        assert_eq!(
            first.charged, first.ledger_spent,
            "outcome and ledger agree"
        );
        assert_eq!(
            first.evaluations, first.ledger_spent,
            "an evaluation made inside a probe is missing from the ledger"
        );
        assert!(
            first.packing_evaluations + first.basin_evaluations < first.evaluations,
            "the probes left the walk no calls of its own"
        );
        assert_eq!(first, walk(false), "the run is not deterministic");

        // Stopping at the target must not discount the probe. Displacement
        // moves make no site scan, so the offset between the potential
        // evaluation count and the ledger is exactly zero here.
        let stopped = walk(true);
        assert!(
            stopped.pair_probes > 0 && stopped.packing_quenches > 0,
            "the packing probe never ran before the stop: {stopped:?}"
        );
        assert!(
            crate::energy_hits(
                f64::from_bits(stopped.best),
                REFERENCE,
                crate::DEFAULT_HIT_TOL
            ),
            "the run did not reach the target: {stopped:?}"
        );
        assert!(
            stopped.ledger_spent < BUDGET,
            "the stop left budget unspent"
        );
        assert!(
            stopped.packing_evaluations > 0,
            "the packing probe made no potential calls"
        );
        assert_eq!(
            stopped.charged, stopped.ledger_spent,
            "outcome and ledger agree at the stop"
        );
        assert_eq!(
            stopped.evaluations, stopped.ledger_spent,
            "a stop at the target dropped potential calls from the ledger"
        );
        assert_eq!(stopped, walk(true), "the stopped run is not deterministic");
    }

    #[test]
    fn a_stop_during_the_packing_probe_charges_every_completed_evaluation() {
        let n = 6usize;
        let mut cfg = Config::for_cluster(n);
        cfg.energy_lattice = true;
        cfg.max_hops = Some(1);
        cfg.relax_steps = 1;
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut ledger = Ledger::with_stop(2_000, std::sync::Arc::clone(&stop));
        let mut calls = 0usize;
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
            if !led.charge() {
                return (f64::NAN, x.to_owned());
            }
            calls += 1;
            if calls >= 3 {
                stop.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            (-1.0, x.to_owned())
        };
        let start = Array1::zeros(3 * n);
        let mut rng = StdRng::seed_from_u64(2);
        let outcome = run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("start");
        assert!(calls >= 3, "the probe never charged, calls {calls}");
        assert_eq!(
            ledger.spent(),
            calls,
            "settlement dropped probe evaluations: spent {} of {calls}",
            ledger.spent()
        );
        assert_eq!(outcome.charged, calls);
        assert_eq!(outcome.stop, Some(HopStop::CallerStop));
    }

    #[test]
    fn a_packing_target_hit_is_kept_when_the_gradient_is_not_converged() {
        let n = 8usize;
        let mut cfg = Config::for_cluster(n);
        cfg.energy_lattice = true;
        cfg.packing_deferral = 0;
        cfg.max_hops = Some(2);
        cfg.relax_steps = 4;
        cfg.record_gradient = 1.0e-6;
        let far_threshold = 0.5 * f64::EPSILON.sqrt().recip();
        let start = Array1::from_iter((0..3 * n).map(|index| index as f64 * 0.17));
        let mut ledger = Ledger::new(4_000);
        ledger.stop_below(-10.0);
        // The opening quench stays above the target. Every later full
        // quench, including the packing offer, is at the target. A hop
        // that records the target increments the hop count; the packing
        // offer returns before any hop.
        let mut relax_calls = 0usize;
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            if !led.charge() {
                return (f64::NAN, x.to_owned());
            }
            relax_calls += 1;
            let far = (2..n).any(|atom| x[3 * atom + 1].abs() > far_threshold);
            if steps == 0 && far {
                let distance = (x[3] - x[0]).abs();
                return ((distance - 2.0).powi(2), x.to_owned());
            }
            if relax_calls == 1 {
                return (0.0, x.to_owned());
            }
            (-20.0, x.to_owned())
        };
        let mut grad = |led: &mut Ledger, x: ArrayView1<f64>| {
            if !led.charge() {
                return None;
            }
            Some(Array1::from_elem(x.len(), 1.0))
        };
        let mut rng = StdRng::seed_from_u64(5);
        let outcome = run_with_gradient(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            Some(&mut grad),
            &mut rng,
        )
        .expect("start");
        assert_eq!(outcome.best, -20.0);
        assert_eq!(outcome.stop, Some(HopStop::Target));
        assert_eq!(outcome.hops, 0);
        // The opening quench is not a target and its gradient is refused, so
        // the counter starts at one. The packing hit must not add another.
        assert_eq!(outcome.unconverged_records, 1);
        assert_eq!(outcome.charged, ledger.spent());
    }

    #[test]
    fn a_caller_stop_inside_the_packing_probe_keeps_the_lower_candidate() {
        let n = 8usize;
        let mut cfg = Config::for_cluster(n);
        cfg.energy_lattice = true;
        cfg.packing_deferral = 0;
        cfg.max_hops = Some(2);
        cfg.relax_steps = 4;
        cfg.record_gradient = 1.0e-6;
        let far_threshold = 0.5 * f64::EPSILON.sqrt().recip();
        let start = Array1::from_iter((0..3 * n).map(|index| index as f64 * 0.17));
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut ledger = Ledger::with_stop(4_000, std::sync::Arc::clone(&stop));
        // The opening quench is the first full relaxation and stays at zero,
        // with a gradient that has not converged, so it is not recorded. The
        // first packing quench is cut short by the caller's stop and returns
        // a lower point. The gradient that would certify it is refused.
        let mut full_quenches = 0usize;
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            if !led.charge() {
                return (f64::NAN, x.to_owned());
            }
            let far = (2..n).any(|atom| x[3 * atom + 1].abs() > far_threshold);
            if steps == 0 && far {
                let distance = (x[3] - x[0]).abs();
                return ((distance - 2.0).powi(2), x.to_owned());
            }
            full_quenches += 1;
            if full_quenches == 1 {
                return (0.0, x.to_owned());
            }
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            (-20.0, x.to_owned())
        };
        let mut grad = |led: &mut Ledger, x: ArrayView1<f64>| {
            if !led.charge() {
                return None;
            }
            Some(Array1::from_elem(x.len(), 1.0))
        };
        let mut rng = StdRng::seed_from_u64(5);
        let outcome = run_with_gradient(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            Some(&mut grad),
            &mut rng,
        )
        .expect("start");
        assert_eq!(outcome.stop, Some(HopStop::CallerStop));
        assert_eq!(
            outcome.best, -20.0,
            "a recordable lower candidate was dropped on a caller stop"
        );
        assert_eq!(outcome.hops, 0);
        // Only the opening quench is unresolved: its gradient is refused.
        // The candidate that the stop cut short must not add another.
        assert_eq!(outcome.unconverged_records, 1);
        assert_eq!(outcome.charged, ledger.spent());
        let (_, _, _, energy) = *outcome.improvements.last().expect("the record is listed");
        assert_eq!(energy, -20.0);
    }

    #[test]
    fn a_stall_branch_does_not_rerun_packings_and_charges_a_stop() {
        fn walk(branch: bool, stop_branch: bool) -> (usize, usize, usize, Vec<usize>, HopStop) {
            let n = 8usize;
            let mut cfg = Config::for_cluster(n);
            cfg.energy_lattice = true;
            // The parent probe is offered at hop 0 so that it runs before
            // the stall branch spends the walk's budget.
            cfg.packing_deferral = 0;
            // The lattice move charges outside the relaxation. Displacement
            // keeps every charge on the closure so the ledger can be matched
            // to it, and the packing probe still runs.
            cfg.displacement_only = true;
            cfg.branch_on_stall = branch;
            cfg.restart_patience = 1;
            cfg.relax_steps = 4;
            let parent_budget = 800usize;
            let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let mut ledger = Ledger::with_stop(parent_budget, std::sync::Arc::clone(&stop));
            let far_threshold = 0.5 * f64::EPSILON.sqrt().recip();
            let expected = binary_geometry::packing_candidates(n, 2.0);
            let mut calls = 0usize;
            let mut pair_probes = 0usize;
            let mut branch_calls = 0usize;
            let mut packing_counts = vec![0usize; expected.len()];
            let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
                if !led.charge() {
                    return (f64::NAN, x.to_owned());
                }
                calls += 1;
                if led.budget() != parent_budget {
                    branch_calls += 1;
                    if stop_branch && branch_calls == 2 {
                        stop.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                let far = (2..n).any(|atom| x[3 * atom + 1].abs() > far_threshold);
                if steps == 0 && far {
                    pair_probes += 1;
                    let distance = (x[3] - x[0]).abs();
                    return ((distance - 2.0).powi(2), x.to_owned());
                }
                for (index, packing) in expected.iter().enumerate() {
                    let max_diff = x
                        .iter()
                        .zip(packing.iter())
                        .map(|(left, right)| (left - right).abs())
                        .fold(0.0_f64, f64::max);
                    if max_diff < 1.0e-4 {
                        packing_counts[index] += 1;
                        return (-50.0 - index as f64, x.to_owned());
                    }
                }
                (-1.0, x.to_owned())
            };
            let start = Array1::from_iter((0..3 * n).map(|index| index as f64 * 0.13));
            let mut rng = StdRng::seed_from_u64(9);
            let outcome =
                run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("start");
            assert_eq!(
                ledger.spent(),
                calls,
                "branch {branch} stop {stop_branch} spent {} of {calls} (branch calls {branch_calls})",
                ledger.spent()
            );
            assert_eq!(outcome.charged, calls);
            (
                calls,
                outcome.hops,
                pair_probes,
                packing_counts,
                outcome.stop.expect("stop"),
            )
        }

        let (_off_calls, off_hops, off_probes, off_packings, _) = walk(false, false);
        let (_on_calls, on_hops, on_probes, on_packings, _) = walk(true, false);
        assert!(
            on_hops < off_hops,
            "the stall branch did not spend, {on_hops} hops against {off_hops}"
        );
        assert_eq!(
            on_probes, off_probes,
            "a stall branch repeated pair probes: {on_probes} against {off_probes}"
        );
        assert_eq!(
            on_packings, off_packings,
            "a stall branch repeated packings: {on_packings:?} against {off_packings:?}"
        );
        assert!(off_probes > 0, "the parent packing probe did not run");

        let (_stopped_calls, _stopped_hops, stopped_probes, stopped_packings, stopped) =
            walk(true, true);
        assert_eq!(stopped, HopStop::CallerStop);
        assert_eq!(stopped_probes, off_probes);
        assert_eq!(stopped_packings, off_packings);
    }

    #[test]
    fn an_ordinary_target_improvement_uses_the_completed_quench_clock() {
        let mut cfg = Config::for_cluster(1);
        cfg.max_hops = Some(3);
        cfg.replicas = 1;
        let start = Array1::zeros(3);
        let mut ledger = Ledger::new(4);
        ledger.stop_below(-1.0);
        let mut rng = StdRng::seed_from_u64(7);
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, _iterations: usize| {
            assert!(led.charge());
            let energy = if led.spent() == 1 { 0.0 } else { -2.0 };
            (energy, x.to_owned())
        };
        let outcome =
            run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("valid start");
        assert_eq!(outcome.best, -2.0);
        assert!(outcome.charged <= 4);
        let (_, at, _, energy) = *outcome.improvements.last().expect("an improvement");
        assert_eq!(energy, -2.0);
        assert_eq!(at, outcome.charged);
        assert!(ledger.below_target(-1.0));
        assert!(ledger.below_target(-5.0));
        assert!(!ledger.below_target((-1.0_f64).next_up()));
        assert!(!ledger.below_target(f64::NAN));
    }

    /// An identity-only detection is not a symmetry, so the search does
    /// not relax a copy of the coordinates.
    #[test]
    fn an_asymmetric_cloud_adds_no_relaxation() {
        let start = Array1::from_vec(vec![
            0.2, -0.5, 0.1, 1.1, 0.3, -0.4, -0.6, 0.8, 0.7, 0.4, -0.2, 1.3,
        ]);
        let mut plain = Config::for_cluster(4);
        plain.max_hops = Some(2);
        plain.replicas = 1;
        plain.continuous_symmetry = ContinuousSymmetry::Off;
        let mut measured = plain.clone();
        measured.continuous_symmetry = ContinuousSymmetry::Measure { interval: 1 };
        measured.detected_symmetry = true;
        let count = |cfg: &Config| {
            let mut calls = 0usize;
            let mut ledger = Ledger::new(12);
            let mut rng = StdRng::seed_from_u64(11);
            let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, _: usize| {
                calls += 1;
                let _ = led.charge();
                (x.iter().sum::<f64>(), x.to_owned())
            };
            run(cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("run");
            calls
        };
        let without = count(&plain);
        let with = count(&measured);
        assert!(without > 0, "the walk never relaxed");
        assert_eq!(with, without, "the identity projection was relaxed");
    }

    #[test]
    fn an_ordinary_walk_never_records_an_improvement_after_its_budget() {
        let mut cfg = Config::for_cluster(1);
        cfg.max_hops = Some(8);
        cfg.replicas = 1;
        let start = Array1::zeros(3);
        let mut ledger = Ledger::new(3);
        let mut rng = StdRng::seed_from_u64(8);
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, _iterations: usize| {
            if !led.charge() {
                return (f64::NAN, x.to_owned());
            }
            (-(led.spent() as f64), x.to_owned())
        };
        let outcome =
            run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("valid start");
        assert_eq!(outcome.charged, 3);
        assert!(
            outcome
                .improvements
                .iter()
                .all(|(_, at, _, _)| *at <= outcome.charged)
        );
    }

    #[test]
    fn a_molecular_water_search_is_not_a_binary_homotop() {
        let species = crate::catalog::molecular::water_species(4).expect("species");
        let groups = crate::catalog::molecular::water_groups(4).expect("groups");
        let mut water = Config::recommended_molecular(species, groups.clone(), 1.0);
        water.move_library = MoveLibrary::Molecular {
            groups,
            reactive: false,
            reverse_cycles: true,
        };
        assert!(!polishes_unlike_pairs(&water));
        assert!(!polishes_unlike_pairs(&Config::for_tip4p(4)));
        let binary = Config::recommended(6).with_species(vec![29, 29, 29, 79, 79, 79], None);
        assert!(polishes_unlike_pairs(&binary));
        assert!(!polishes_unlike_pairs(&Config::recommended(6)));
    }

    #[test]
    fn single_species_frozen_runs_ignore_plateau_population_returns() {
        fn run_once(seed_known_minimum: bool) -> (u64, Vec<(usize, String, u64, u64, u64)>) {
            for _ in crate::catalog::take_known_minima() {}
            let mut cfg = Config::recommended(6).with_species(vec![79; 6], None);
            cfg.frozen = Some(vec![true, false, false, false, false, false]);
            cfg.shared_visit_policy = SharedVisitPolicy::Recognition;
            cfg.escape_on_stall = true;
            cfg.restart_patience = 1;
            cfg.max_hops = Some(4);
            cfg.return_screen = false;
            cfg.bayes_screen = false;
            cfg.relax_steps = 2;
            cfg.screen_steps = 1;
            cfg.trail_on_stall = false;
            cfg.tabu_on_stall = false;
            cfg.symmetrise_on_stall = false;
            cfg.prior_soap = false;
            cfg.energy_lattice = false;
            cfg.orbit_complete_on_new = false;
            cfg.continuous_symmetry = ContinuousSymmetry::Off;
            cfg.soap_mode = SoapProposalMode::Off;
            if seed_known_minimum {
                let known = vec![50.0; 3 * cfg.n_points];
                crate::catalog::offer_known_minimum(-100.0, &known);
            }
            let mut ledger = Ledger::new(80);
            let mut rng = StdRng::seed_from_u64(1234);
            let start = random_cluster(
                cfg.n_points,
                cfg.start_radius(),
                cfg.min_separation,
                &mut rng,
            );
            let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
                let _ = led.charge();
                // The first quenches fall with the calls spent, so a hop is
                // accepted and the trace is not empty. The energy then floors.
                // The best stops moving, the call clock runs out, and the chain
                // takes the directed leave this test guards. A quench that
                // keeps falling never stalls, so the seeded minimum never
                // meets that gate.
                (-(led.spent().min(6) as f64), x.to_owned())
            };
            let mut run_rng = StdRng::seed_from_u64(1234);
            let out =
                run(&cfg, start.view(), &mut ledger, &mut relax, &mut run_rng).expect("search");
            let trace: Vec<(usize, String, u64, u64, u64)> = out
                .accepted_transitions
                .iter()
                .map(|step| {
                    (
                        step.hop,
                        step.action.clone(),
                        step.from_energy.to_bits(),
                        step.to_energy.to_bits(),
                        step.to_state
                            .iter()
                            .fold(0_u64, |acc, value| acc ^ value.to_bits()),
                    )
                })
                .collect();
            (out.final_energy.to_bits(), trace)
        }

        let (baseline_energy, baseline_trace) = run_once(false);
        let (seeded_energy, seeded_trace) = run_once(true);
        assert!(
            !baseline_trace.is_empty(),
            "the hop trace has to record an accepted move"
        );
        assert_eq!(seeded_trace, baseline_trace);
        assert_eq!(seeded_energy, baseline_energy);
    }

    #[test]
    fn a_noop_leave_does_not_consume_the_plateau_clock() {
        fn activation_calls(retry_noop: bool) -> usize {
            let mut cfg = Config::recommended(6);
            cfg.escape_on_stall = true;
            cfg.retry_noop_stall_leave = retry_noop;
            cfg.trail_on_stall = false;
            cfg.restart_on_stall = false;
            cfg.symmetrise_on_stall = false;
            cfg.tabu_on_stall = false;
            cfg.return_screen = false;
            cfg.bayes_screen = false;
            cfg.energy_lattice = false;
            cfg.orbit_complete_on_new = false;
            cfg.continuous_symmetry = ContinuousSymmetry::Off;
            cfg.soap_mode = SoapProposalMode::Off;
            cfg.prior_soap = false;
            cfg.restart_patience = 20;
            cfg.max_hops = Some(80);
            cfg.relax_steps = 1;
            cfg.screen_steps = 1;
            cfg.escape_max_climb = 8;
            cfg.escape_lanczos_steps = 8;
            cfg.surfaces.clear();

            let mut rng = StdRng::seed_from_u64(9);
            let start = random_cluster(
                cfg.n_points,
                cfg.start_radius(),
                cfg.min_separation,
                &mut rng,
            );
            let mut ledger = Ledger::new(55);
            let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
                if !led.charge() {
                    return (f64::NAN, x.to_owned());
                }
                (0.0, Array1::zeros(x.len()))
            };
            let mut activate_calls = 0usize;
            let mut grad = |led: &mut Ledger, x: ArrayView1<f64>| {
                if !led.charge() {
                    return None;
                }
                let norm2 = x.iter().map(|v| v * v).sum::<f64>();
                if norm2 > 1.0e-12 {
                    activate_calls += 1;
                    None
                } else {
                    Some(Array1::from_elem(x.len(), 1.0))
                }
            };
            let mut run_rng = StdRng::seed_from_u64(9);
            run_with_gradient(
                &cfg,
                start.view(),
                &mut ledger,
                &mut relax,
                Some(&mut grad),
                &mut run_rng,
            )
            .expect("search");
            activate_calls
        }

        let original_calls = activation_calls(false);
        let retry_calls = activation_calls(true);
        assert_eq!(
            original_calls, 2,
            "the default must retain the original one-attempt-per-window clock"
        );
        assert!(
            retry_calls >= 4,
            "the opt-in clock must retry no-op leaves (activate_calls={retry_calls})"
        );
    }

    #[test]
    fn directed_leave_source_alignment_is_opt_in() {
        let best = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        assert_eq!(
            directed_stall_source(true, true, Some(&best)).as_ref(),
            Some(&best)
        );
        assert!(directed_stall_source(false, true, Some(&best)).is_none());
        assert!(directed_stall_source(true, false, Some(&best)).is_none());
        assert!(directed_stall_source(true, true, None).is_none());
    }

    /// The call clock is armed by the recorded minimum, while the walker
    /// may already stand on a higher basin. With alignment on, a leave
    /// that climbs the record consumes the plateau, and a leave whose
    /// curvature pass refuses that record does not.
    #[test]
    fn aligned_stall_leave_consumes_the_clock_only_when_a_response_runs() {
        #[derive(Clone, Copy, Debug)]
        struct Clock {
            attempts: usize,
            escapes: usize,
            best: f64,
        }

        fn place(shift: f64, n: usize) -> Array1<f64> {
            let mut coordinates = Array1::zeros(3 * n);
            for atom in 0..n {
                coordinates[3 * atom] = shift + 1.2 * atom as f64;
                coordinates[3 * atom + 1] = 0.1 * (atom % 2) as f64;
            }
            coordinates
        }

        fn separation(x: ArrayView1<f64>, origin: &Array1<f64>) -> f64 {
            x.iter()
                .zip(origin.iter())
                .map(|(value, at)| {
                    let delta = value - at;
                    delta * delta
                })
                .sum()
        }

        fn clock(align: bool, respond: bool) -> Clock {
            let n = 6;
            let mut cfg = Config::for_cluster(n);
            cfg.escape_on_stall = true;
            cfg.retry_noop_stall_leave = true;
            cfg.align_directed_stall_source = align;
            cfg.trail_on_stall = false;
            cfg.restart_on_stall = false;
            cfg.symmetrise_on_stall = false;
            cfg.tabu_on_stall = false;
            cfg.return_screen = false;
            cfg.bayes_screen = false;
            cfg.energy_lattice = false;
            cfg.orbit_complete_on_new = false;
            cfg.continuous_symmetry = ContinuousSymmetry::Off;
            cfg.soap_mode = SoapProposalMode::Off;
            cfg.prior_soap = false;
            cfg.jump_on_stall = false;
            cfg.path_on_stall = false;
            cfg.general_collective = false;
            cfg.minima_hopping = false;
            cfg.surfaces.clear();
            cfg.temperature = 1.0e3;
            cfg.screen_margin = f64::INFINITY;
            cfg.restart_patience = 40;
            cfg.max_hops = Some(48);
            cfg.relax_steps = 1;
            cfg.screen_steps = 1;
            cfg.escape_max_climb = 2;
            cfg.escape_lanczos_steps = 4;

            let best = place(0.0, n);
            let walker = place(30.0, n);
            let mut rng = StdRng::seed_from_u64(9);
            let start = random_cluster(n, cfg.start_radius(), cfg.min_separation, &mut rng);
            let mut ledger = Ledger::new(4_000);
            let mut opened = false;
            let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
                if !led.charge() {
                    return (f64::NAN, x.to_owned());
                }
                if !opened {
                    opened = true;
                    (-2.0, best.clone())
                } else {
                    (-1.0, walker.clone())
                }
            };
            let mut attempts = 0usize;
            let mut in_attempt = false;
            let mut grad = |led: &mut Ledger, x: ArrayView1<f64>| {
                if !led.charge() {
                    return None;
                }
                let dist2 = separation(x, &best);
                if dist2 <= 1.0e-18 {
                    in_attempt = false;
                    return Some(Array1::zeros(x.len()));
                }
                // Curvature samples sit an epsilon off the record. The
                // uphill walker is thirty lengths away and is refused, so
                // a climb runs only when the leave starts on the record.
                if dist2 < 25.0 {
                    if !in_attempt {
                        attempts += 1;
                    }
                    in_attempt = respond;
                    if respond {
                        let mut force = Array1::zeros(x.len());
                        for (slot, (value, origin)) in
                            force.iter_mut().zip(x.iter().zip(best.iter()))
                        {
                            *slot = 2.0 * (value - origin);
                        }
                        return Some(force);
                    }
                    return None;
                }
                in_attempt = false;
                None
            };
            let mut run_rng = StdRng::seed_from_u64(9);
            let out = run_with_gradient(
                &cfg,
                start.view(),
                &mut ledger,
                &mut relax,
                Some(&mut grad),
                &mut run_rng,
            )
            .expect("search");
            let recorded = out
                .best_state
                .as_ref()
                .expect("the opening minimum is the record");
            assert!(
                separation(recorded.view(), &best) <= 1.0e-18,
                "the opening quench is the recorded minimum"
            );
            assert!(
                out.final_energy > out.best,
                "the walker ends above the record"
            );
            Clock {
                attempts,
                escapes: out.stall_escapes,
                best: out.best,
            }
        }

        let aligned = clock(true, true);
        let silent = clock(true, false);
        let live = clock(false, true);
        assert_eq!(aligned.best, -2.0);
        assert!(
            aligned.escapes >= 1,
            "an aligned leave climbs the record ({aligned:?})"
        );
        assert!(
            aligned.attempts >= 1 && aligned.attempts <= 6,
            "a climb that runs consumes the plateau ({aligned:?})"
        );
        assert_eq!(
            live.escapes, 0,
            "the live walker is not the record, so an unaligned leave does not run ({live:?})"
        );
        assert_eq!(
            silent.escapes, 0,
            "a refused record produces no stall response"
        );
        assert!(
            silent.attempts > aligned.attempts * 2,
            "a leave that does not run stays due ({silent:?} against {aligned:?})"
        );
    }

    #[test]
    fn an_observed_basis_is_probed_once_per_basin() {
        let cfg = Config::recommended(6);
        let ledger = Ledger::new(20);
        let mut seen = std::collections::HashSet::new();
        assert!(claim_observed_basis_probe(
            &cfg,
            &ledger,
            10,
            || 7,
            &mut seen
        ));
        assert!(!claim_observed_basis_probe(
            &cfg,
            &ledger,
            10,
            || 7,
            &mut seen
        ));
        assert!(claim_observed_basis_probe(
            &cfg,
            &ledger,
            10,
            || 8,
            &mut seen
        ));
    }

    #[test]
    fn an_observed_basis_probe_needs_remaining_budget() {
        let cfg = Config::recommended(6);
        let mut ledger = Ledger::new(20);
        assert!(ledger.charge_many(11));
        let mut seen = std::collections::HashSet::new();
        let basin_calls = std::cell::Cell::new(0);
        assert!(!claim_observed_basis_probe(
            &cfg,
            &ledger,
            10,
            || {
                basin_calls.set(basin_calls.get() + 1);
                7
            },
            &mut seen
        ));
        assert_eq!(
            basin_calls.get(),
            0,
            "a rejected probe must skip basin identity"
        );
        assert!(seen.is_empty(), "a deferred basin must remain eligible");
    }

    #[test]
    fn absorb_paid_clips_the_extra_from_unnamed_through_screen() {
        let side = ChargeSplit {
            unnamed: 2,
            probe: 3,
            reoccupy: 4,
            lattice: 5,
            settle: 6,
            quench: 7,
            closure: 8,
            check: 9,
            full: 10,
            screen: 11,
        };
        assert_eq!(side.total(), 65);
        let mut host = ChargeSplit {
            screen: 1,
            ..ChargeSplit::default()
        };
        host.absorb_paid(side, 50);
        assert_eq!(host.unnamed, 0);
        assert_eq!(host.probe, 0);
        assert_eq!(host.reoccupy, 0);
        assert_eq!(host.lattice, 0);
        assert_eq!(host.settle, 5);
        assert_eq!(host.quench, 7);
        assert_eq!(host.closure, 8);
        assert_eq!(host.check, 9);
        assert_eq!(host.full, 10);
        assert_eq!(host.screen, 12);
        assert_eq!(host.total(), 51);
    }

    #[test]
    fn absorb_paid_files_a_shortfall_as_unnamed() {
        let mut host = ChargeSplit::default();
        let side = ChargeSplit {
            full: 2,
            screen: 1,
            ..ChargeSplit::default()
        };
        host.absorb_paid(side, 7);
        assert_eq!(host.full, 2);
        assert_eq!(host.screen, 1);
        assert_eq!(host.unnamed, 4);
        assert_eq!(host.total(), 7);
    }

    #[test]
    fn with_charge_name_restores_the_outer_name() {
        let mut ledger = Ledger::new(10);
        assert!(ledger.with_charge_name(ChargeName::Screen, |ledger| ledger.charge()));
        assert!(ledger.charge());
        assert_eq!(ledger.charges().screen, 1);
        assert_eq!(ledger.charges().unnamed, 1);
        ledger.with_charge_name(ChargeName::Full, |ledger| {
            assert!(ledger.charge());
            ledger.with_charge_name(ChargeName::Check, |ledger| {
                assert!(ledger.charge());
            });
            assert!(ledger.charge());
        });
        assert_eq!(ledger.charges().full, 2);
        assert_eq!(ledger.charges().check, 1);
        assert!(ledger.charge());
        assert_eq!(ledger.charges().unnamed, 2);
    }

    #[test]
    fn charge_many_pays_only_what_the_budget_has_left() {
        let mut ledger = Ledger::new(5);
        assert!(ledger.with_charge_name(ChargeName::Closure, |ledger| ledger.charge_many(3)));
        assert_eq!(ledger.spent(), 3);
        assert_eq!(ledger.charges().closure, 3);
        assert!(!ledger.with_charge_name(ChargeName::Probe, |ledger| ledger.charge_many(4)));
        assert_eq!(ledger.spent(), 5);
        assert_eq!(ledger.charges().probe, 2);
        assert_eq!(ledger.charges().closure, 3);
        assert!(!ledger.charge_many(1));
        assert_eq!(ledger.spent(), 5);
        assert_eq!(ledger.charges().unnamed, 0);
    }

    #[test]
    fn rigid_and_constrained_configs_skip_observed_basis_probes() {
        let ledger = Ledger::new(20);
        let mut seen = std::collections::HashSet::new();
        let rigid =
            Config::recommended(6).with_rigid_bodies(crate::potentials::gmin_water_geometry());
        assert!(!claim_observed_basis_probe(
            &rigid,
            &ledger,
            10,
            || 1,
            &mut seen
        ));

        let mut frozen = Config::recommended(6);
        frozen.frozen = Some(vec![false; 6]);
        assert!(!claim_observed_basis_probe(
            &frozen,
            &ledger,
            10,
            || 2,
            &mut seen
        ));

        let mut active = Config::recommended(6);
        active.active_region = Some((vec![0], 0));
        assert!(!claim_observed_basis_probe(
            &active,
            &ledger,
            10,
            || 3,
            &mut seen
        ));

        let molecular = Config::recommended_molecular(
            vec![8, 1, 1, 8, 1, 1],
            vec![vec![0, 1, 2], vec![3, 4, 5]],
            1.0,
        );
        assert!(!claim_observed_basis_probe(
            &molecular,
            &ledger,
            10,
            || 4,
            &mut seen
        ));

        let mut reactive = Config::recommended(6);
        reactive.move_library = MoveLibrary::Molecular {
            groups: Vec::new(),
            reactive: true,
            reverse_cycles: false,
        };
        assert!(!claim_observed_basis_probe(
            &reactive,
            &ledger,
            10,
            || 5,
            &mut seen
        ));
        assert!(seen.is_empty());
    }

    fn observed_basis_side_calls(cfg: &Config) -> usize {
        let body = observed_basis_body();
        let mut ledger = Ledger::new(200);
        let mut seen_parent = false;
        let mut side_calls = 0usize;
        let mut relax = |led: &mut Ledger, _x: ArrayView1<f64>, steps: usize| {
            let side = led.spent() == 0 && seen_parent;
            if side {
                side_calls += 1;
            } else {
                seen_parent = true;
            }
            for _ in 0..steps {
                if !led.charge() {
                    break;
                }
            }
            (0.0, body.clone())
        };
        let mut rng = StdRng::seed_from_u64(11);
        run(cfg, body.view(), &mut ledger, &mut relax, &mut rng).expect("search");
        side_calls
    }

    #[test]
    fn molecular_search_skips_observed_basis_probes() {
        // The 2x2x2 cell has an observed basis. The same body with the
        // molecular gate off does call the probe, so a zero count below is
        // the gate and not an empty candidate.
        let open_calls = observed_basis_side_calls(&quiet_basis_search(8));
        assert!(
            open_calls > 0,
            "the non-molecular 2x2x2 search made no side calls"
        );

        let mut molecular = quiet_basis_search(8);
        molecular.species = Some(vec![6, 1, 1, 1, 6, 1, 1, 1]);
        molecular.move_library = MoveLibrary::Molecular {
            groups: vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]],
            reactive: false,
            reverse_cycles: false,
        };
        assert_eq!(observed_basis_side_calls(&molecular), 0);
    }

    #[test]
    fn an_observed_basis_probe_waits_while_the_target_is_reached() {
        let cfg = Config::recommended(6);
        let mut ledger = Ledger::new(20);
        ledger.stop_below(0.0);
        ledger.record(-1.0, Array1::zeros(3).view());
        assert!(ledger.target_reached());
        let mut seen = std::collections::HashSet::new();
        let basin_calls = std::cell::Cell::new(0);
        assert!(!claim_observed_basis_probe(
            &cfg,
            &ledger,
            10,
            || {
                basin_calls.set(basin_calls.get() + 1);
                7
            },
            &mut seen
        ));
        assert_eq!(
            basin_calls.get(),
            0,
            "a closed run must skip basin identity"
        );
        assert!(seen.is_empty(), "a closed run must not consume the basin");
    }

    fn quiet_basis_search(n: usize) -> Config {
        let mut cfg = Config::recommended(n);
        cfg.escape_on_stall = true;
        cfg.restart_on_stall = false;
        cfg.trail_on_stall = false;
        cfg.tabu_on_stall = false;
        cfg.symmetrise_on_stall = false;
        cfg.jump_on_stall = false;
        cfg.path_on_stall = false;
        cfg.return_screen = false;
        cfg.bayes_screen = false;
        cfg.energy_lattice = false;
        cfg.orbit_complete_on_new = false;
        cfg.point_symmetrise_on_new = false;
        cfg.continuous_symmetry = ContinuousSymmetry::Off;
        cfg.soap_mode = SoapProposalMode::Off;
        cfg.prior_soap = false;
        cfg.branch_on_stall = false;
        cfg.superbasin_escape = false;
        cfg.polish_records = 0;
        cfg.restart_patience = 1;
        cfg.relax_steps = 4;
        cfg.screen_steps = 1;
        cfg.max_hops = Some(40);
        cfg.replicas = 1;
        cfg.surfaces.clear();
        cfg.angular_moves = false;
        cfg.soft_perturb = false;
        cfg.hmc = None;
        cfg
    }

    fn regular_tetrahedron() -> Array1<f64> {
        Array1::from_vec(vec![
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.5,
            3.0_f64.sqrt() / 2.0,
            0.0,
            0.5,
            3.0_f64.sqrt() / 6.0,
            (2.0_f64 / 3.0).sqrt(),
        ])
    }

    fn observed_basis_body() -> Array1<f64> {
        let basis = [
            [1.0, 0.0, 0.0],
            [0.5, 3.0_f64.sqrt() / 2.0, 0.0],
            [0.5, 3.0_f64.sqrt() / 6.0, (2.0_f64 / 3.0).sqrt()],
        ];
        Array1::from_iter((0..2).flat_map(|i| {
            (0..2).flat_map(move |j| {
                (0..2).flat_map(move |k| {
                    [0, 1, 2].map(move |axis| {
                        f64::from(i) * basis[0][axis]
                            + f64::from(j) * basis[1][axis]
                            + f64::from(k) * basis[2][axis]
                    })
                })
            })
        }))
    }

    #[test]
    fn a_stop_set_mid_probe_charges_nothing_further() {
        let cfg = quiet_basis_search(8);
        let budget = 400;
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut ledger = Ledger::with_stop(budget, stop.clone());
        let body = observed_basis_body();
        let mut seen_parent = false;
        let mut side_charges = 0usize;
        let charges_after = std::sync::atomic::AtomicUsize::new(0);
        let gradient_after = std::sync::atomic::AtomicUsize::new(0);
        let performed = std::sync::atomic::AtomicUsize::new(0);
        let mut relax = |led: &mut Ledger, _x: ArrayView1<f64>, steps: usize| {
            let side = led.spent() == 0 && seen_parent;
            if !side {
                seen_parent = true;
            }
            for _ in 0..steps {
                if stop.load(std::sync::atomic::Ordering::Relaxed) {
                    if led.charge() {
                        charges_after.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    continue;
                }
                if !led.charge() {
                    break;
                }
                performed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if side {
                    side_charges += 1;
                    if side_charges == 2 {
                        stop.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
            (0.0, body.clone())
        };
        let mut grad = |led: &mut Ledger, x: ArrayView1<f64>| {
            if stop.load(std::sync::atomic::Ordering::Relaxed) {
                gradient_after.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if led.charge() {
                    charges_after.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                return None;
            }
            let out = led.charge().then(|| Array1::zeros(x.len()));
            if out.is_some() {
                performed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            out
        };
        let mut rng = StdRng::seed_from_u64(11);
        let outcome = run_with_gradient(
            &cfg,
            body.view(),
            &mut ledger,
            &mut relax,
            Some(&mut grad),
            &mut rng,
        )
        .expect("search");
        let performed = performed.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            outcome.charged, performed,
            "the run reports {} charged calls but the potential ran {performed}",
            outcome.charged
        );
        assert!(
            side_charges >= 2,
            "the stall must enter the observed-basis probe"
        );
        assert_eq!(
            charges_after.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "a stop raised inside the probe charged further calls"
        );
        assert_eq!(
            gradient_after.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "the follow-up gradient ran after the probe had stopped"
        );
    }

    #[test]
    fn a_missed_basis_probe_is_counted_before_later_records() {
        let mut cfg = quiet_basis_search(8);
        cfg.calibrated_screen = false;
        cfg.screen_margin = f64::INFINITY;
        cfg.finish_improving = false;
        let budget = 400;
        let mut ledger = Ledger::new(budget);
        ledger.stop_below(-10.0);
        let body = observed_basis_body();
        let mut probed = false;
        let mut seen_parent = false;
        let mut real_charges = 0usize;
        let mut side_charges = 0usize;
        let mut post_probe_full = 0usize;
        let mut walk_improvement_at = 0usize;
        let mut target_hit_at = 0usize;
        let mut relax = |led: &mut Ledger, _x: ArrayView1<f64>, steps: usize| {
            let opening = !seen_parent;
            let side = led.spent() == 0 && seen_parent;
            if !side {
                seen_parent = true;
            }
            for _ in 0..steps {
                if !led.charge() {
                    break;
                }
                real_charges += 1;
                if side {
                    side_charges += 1;
                }
            }
            let energy = if opening {
                -1.0
            } else if side {
                probed = true;
                -2.0
            } else if probed && steps == cfg.relax_steps {
                post_probe_full += 1;
                if post_probe_full == 1 {
                    walk_improvement_at = real_charges;
                    -5.0
                } else {
                    target_hit_at = real_charges;
                    -12.0
                }
            } else {
                -1.0
            };
            (energy, body.clone())
        };
        let mut rng = StdRng::seed_from_u64(11);
        let outcome = run(&cfg, body.view(), &mut ledger, &mut relax, &mut rng).expect("search");
        assert!(probed, "the stall must probe a basis before the hit");
        assert_eq!(side_charges, cfg.relax_steps);
        assert!(
            walk_improvement_at > side_charges && target_hit_at > walk_improvement_at,
            "the walk must record an intermediate minimum and a later target hit after the probe"
        );
        let (_, mid_at, _, _) = outcome
            .improvements
            .iter()
            .find(|(_, _, _, energy)| *energy == -5.0)
            .copied()
            .expect("the walk records an intermediate improvement after the missed probe");
        assert_eq!(
            mid_at, walk_improvement_at,
            "intermediate improvement at {mid_at} dropped the missed probe's {side_charges} calls"
        );
        let (_, hit_at, _, _) = outcome
            .improvements
            .iter()
            .find(|(_, _, _, energy)| *energy <= -10.0)
            .copied()
            .expect("the walk reaches the target");
        assert_eq!(
            hit_at, target_hit_at,
            "target hit row at {hit_at} did not match real evaluations {target_hit_at}"
        );
        assert_eq!(outcome.charged, real_charges);
        assert_eq!(ledger.spent(), real_charges);
        assert_eq!(ledger.budget(), budget);
        assert_eq!(hit_at, outcome.charged);
    }

    /// Runs the quiet basis search with a potential that raises the caller
    /// stop when it returns an energy at or below the target, as a harness
    /// does. Every evaluation the potential performs is counted here, apart
    /// from the ledger, so the ledger's clocks are checked against work done.
    /// `side_energy` is what the first reconstruction after the opening
    /// quench returns; `walk_hit` makes the walk's own quench reach the
    /// target after that probe instead.
    fn run_counting_potential_calls(
        side_energy: f64,
        walk_hit: bool,
    ) -> (Outcome, Ledger, usize, usize) {
        let cfg = quiet_basis_search(8);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut ledger = Ledger::with_stop(400, stop.clone());
        ledger.stop_below(-10.0);
        let body = observed_basis_body();
        let mut seen_parent = false;
        let mut probed = false;
        let mut potential_calls = 0usize;
        let mut side_calls = 0usize;
        let mut relax = |led: &mut Ledger, _x: ArrayView1<f64>, steps: usize| {
            let side = led.spent() == 0 && seen_parent;
            if !side {
                seen_parent = true;
            }
            for _ in 0..steps {
                if !led.charge() {
                    break;
                }
                potential_calls += 1;
                if side {
                    side_calls += 1;
                }
            }
            let energy = if side {
                probed = true;
                side_energy
            } else if walk_hit && probed && steps == cfg.relax_steps {
                -100.0
            } else {
                0.0
            };
            if energy <= -10.0 {
                stop.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            (energy, body.clone())
        };
        let mut rng = StdRng::seed_from_u64(11);
        let outcome = run(&cfg, body.view(), &mut ledger, &mut relax, &mut rng).expect("search");
        assert!(probed, "the stall must probe a basis");
        (outcome, ledger, potential_calls, side_calls)
    }

    #[test]
    fn a_basis_probe_that_reaches_the_target_keeps_its_calls_on_the_hit_clock() {
        let (outcome, ledger, potential_calls, side_calls) =
            run_counting_potential_calls(-100.0, false);
        assert!(side_calls > 0, "the stall must charge the probe");
        assert_eq!(outcome.stop, Some(HopStop::Target));
        assert_eq!(
            outcome.charged, potential_calls,
            "the run reports {} charged calls but the potential ran {potential_calls}",
            outcome.charged
        );
        assert_eq!(ledger.spent(), potential_calls);
        let (_, at, _, energy) = outcome
            .improvements
            .iter()
            .find(|(_, _, _, energy)| *energy <= -10.0)
            .copied()
            .expect("the probe reaches the target");
        assert_eq!(energy, -100.0);
        assert_eq!(
            at, potential_calls,
            "the hit row at {at} dropped part of the {potential_calls} potential calls"
        );
    }

    #[test]
    fn a_missed_probe_stays_charged_when_a_later_walk_target_closes_the_run() {
        let (outcome, ledger, potential_calls, side_calls) =
            run_counting_potential_calls(-2.0, true);
        assert!(side_calls > 0, "the stall must charge the probe");
        assert_eq!(outcome.stop, Some(HopStop::Target));
        assert_eq!(outcome.best, -100.0);
        assert_eq!(
            outcome.charged, potential_calls,
            "the run reports {} charged calls but the potential ran {potential_calls}",
            outcome.charged
        );
        assert_eq!(ledger.spent(), potential_calls);
        let (_, at, _, _) = outcome
            .improvements
            .iter()
            .find(|(_, _, _, energy)| *energy <= -10.0)
            .copied()
            .expect("the walk reaches the target");
        assert_eq!(at, potential_calls);
    }

    /// The quiet basis search under a potential that tracks the lowest energy
    /// it ever returned with the geometry, and raises the caller stop when
    /// that reaches the target. Gradients are zero, so every point the walk
    /// asks about is a converged minimum except the closed run's last one.
    fn run_tracking_the_potential_minimum(
        hit_energy: f64,
    ) -> (Outcome, (f64, Array1<f64>), Array1<f64>) {
        let cfg = quiet_basis_search(8);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut ledger = Ledger::with_stop(400, stop.clone());
        ledger.stop_below(-10.0);
        let body = observed_basis_body();
        let probed_state = body.mapv(|value| 1.25 * value);
        let mut seen_parent = false;
        let mut lowest: (f64, Array1<f64>) = (f64::INFINITY, body.clone());
        let mut relax = |led: &mut Ledger, _x: ArrayView1<f64>, steps: usize| {
            let side = led.spent() == 0 && seen_parent;
            if !side {
                seen_parent = true;
            }
            for _ in 0..steps {
                if !led.charge() {
                    break;
                }
            }
            let (energy, state) = if side {
                (hit_energy, probed_state.clone())
            } else {
                (0.0, body.clone())
            };
            if energy < lowest.0 {
                lowest = (energy, state.clone());
            }
            if energy <= -10.0 {
                stop.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            (energy, state)
        };
        let mut grad =
            |led: &mut Ledger, x: ArrayView1<f64>| led.charge().then(|| Array1::zeros(x.len()));
        let mut rng = StdRng::seed_from_u64(11);
        let outcome = run_with_gradient(
            &cfg,
            body.view(),
            &mut ledger,
            &mut relax,
            Some(&mut grad),
            &mut rng,
        )
        .expect("search");
        (outcome, lowest, probed_state)
    }

    #[test]
    fn a_probe_that_closes_the_run_reports_the_lowest_energy_the_potential_returned() {
        let (outcome, (lowest, at), probed_state) = run_tracking_the_potential_minimum(-100.0);
        assert_eq!(lowest, -100.0, "the stall must probe a basis");
        assert_eq!(at, probed_state);
        assert_eq!(outcome.stop, Some(HopStop::Target));
        assert_eq!(
            outcome.best, lowest,
            "the run closed on {lowest} and reported {}",
            outcome.best
        );
        assert_eq!(outcome.best_state.as_ref(), Some(&at));
    }

    #[test]
    fn a_closed_run_keeps_a_hit_that_has_no_converged_gradient() {
        let cfg = quiet_basis_search(4);
        let state = regular_tetrahedron();
        let hit = -100.0;
        for (name, refuses) in [("steep", false), ("refused", true)] {
            let mut ledger = Ledger::new(100);
            ledger.stop_below(-10.0);
            let mut grad = |led: &mut Ledger, x: ArrayView1<f64>| {
                if refuses {
                    return None;
                }
                led.charge().then(|| Array1::from_elem(x.len(), 1.0))
            };
            let mut unresolved = 0usize;
            let mut evaluate: Option<&mut GradFn<'_>> = Some(&mut grad);
            record_quenched_answer(
                &cfg,
                &mut ledger,
                &mut evaluate,
                hit,
                state.view(),
                &mut unresolved,
            );
            assert_eq!(ledger.best, hit, "{name}: a target hit was dropped");
            assert_eq!(ledger.best_state.as_ref(), Some(&state), "{name}");
        }
    }

    #[test]
    fn a_quench_cut_by_a_caller_stop_is_recorded_without_a_converged_gradient() {
        let cfg = quiet_basis_search(4);
        let state = regular_tetrahedron();
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let mut ledger = Ledger::with_stop(100, stop);
        let mut grad = |led: &mut Ledger, _: ArrayView1<f64>| {
            led.charge();
            None
        };
        let mut unresolved = 0usize;
        let mut evaluate: Option<&mut GradFn<'_>> = Some(&mut grad);
        record_quenched_answer(
            &cfg,
            &mut ledger,
            &mut evaluate,
            -3.0,
            state.view(),
            &mut unresolved,
        );
        assert_eq!(ledger.best, -3.0);
        assert_eq!(ledger.best_state.as_ref(), Some(&state));
    }

    #[test]
    fn an_open_run_still_needs_a_converged_gradient_to_record() {
        let cfg = quiet_basis_search(4);
        let state = regular_tetrahedron();
        let mut ledger = Ledger::new(100);
        ledger.stop_below(-10.0);
        let mut grad = |led: &mut Ledger, x: ArrayView1<f64>| {
            led.charge().then(|| Array1::from_elem(x.len(), 1.0))
        };
        let mut unresolved = 0usize;
        let mut evaluate: Option<&mut GradFn<'_>> = Some(&mut grad);
        record_quenched_answer(
            &cfg,
            &mut ledger,
            &mut evaluate,
            -3.0,
            state.view(),
            &mut unresolved,
        );
        assert!(
            ledger.best.is_infinite(),
            "an unconverged quench was recorded"
        );
        assert_eq!(unresolved, 1);
    }

    #[test]
    fn a_target_hit_in_basis_probe_stops_before_tail_stages() {
        let mut cfg = quiet_basis_search(8);
        cfg.polish_records = 7;
        cfg.superbasin_escape = true;
        cfg.superbasin_period = 1;
        cfg.replicas = 2;
        cfg.swap_period = 2;
        cfg.ladder_pilot = 2;
        cfg.path_on_stall = true;
        cfg.max_hops = Some(4);
        let mut ledger = Ledger::new(400);
        ledger.stop_below(-10.0);
        let body = observed_basis_body();
        let mut seen_parent = false;
        let mut polish_calls = 0usize;
        let mut climb_grad_calls = 0usize;
        let mut hit_probe_done = false;
        let mut relax = |led: &mut Ledger, _x: ArrayView1<f64>, steps: usize| {
            if steps == cfg.polish_records {
                polish_calls += 1;
            }
            let side = led.spent() == 0 && seen_parent;
            if !side {
                seen_parent = true;
            }
            for _ in 0..steps {
                if !led.charge() {
                    break;
                }
            }
            let energy = if side { -100.0 } else { 0.0 };
            (energy, body.clone())
        };
        let mut grad = |led: &mut Ledger, x: ArrayView1<f64>| {
            if hit_probe_done {
                climb_grad_calls += 1;
            }
            let side = led.budget() < 400;
            let out = led.charge().then(|| Array1::zeros(x.len()));
            if side {
                hit_probe_done = true;
            }
            out
        };
        let mut rng = StdRng::seed_from_u64(11);
        let outcome = run_with_gradient(
            &cfg,
            body.view(),
            &mut ledger,
            &mut relax,
            Some(&mut grad),
            &mut rng,
        )
        .expect("search");
        assert!(hit_probe_done, "the observed-basis probe must hit target");
        assert_eq!(outcome.stop, Some(HopStop::Target));
        assert_eq!(polish_calls, 0, "polish_records ran after probe target hit");
        assert_eq!(
            climb_grad_calls, 0,
            "stall-climb or tail gradient ran after probe target hit"
        );
        assert_eq!(
            outcome.swaps_tried, 0,
            "replica swaps ran after target was reached"
        );
    }

    #[test]
    fn a_post_hop_target_hit_skips_polish_swaps_and_tail_stages() {
        let mut cfg = quiet_basis_search(4);
        cfg.escape_on_stall = false;
        cfg.restart_on_stall = true;
        cfg.stall_patience = 1;
        cfg.polish_records = 7;
        cfg.superbasin_escape = true;
        cfg.superbasin_period = 1;
        cfg.replicas = 2;
        cfg.swap_period = 1;
        cfg.ladder_pilot = 1;
        cfg.path_on_stall = true;
        cfg.max_hops = Some(2);
        let mut ledger = Ledger::new(400);
        ledger.stop_below(-10.0);
        let tetra = regular_tetrahedron();
        let mut calls = 0usize;
        let mut polish_calls = 0usize;
        let mut post_target_calls = 0usize;
        let mut relax = |led: &mut Ledger, _x: ArrayView1<f64>, steps: usize| {
            if led.target_reached() {
                post_target_calls += 1;
            }
            if steps == cfg.polish_records {
                polish_calls += 1;
            }
            calls += 1;
            for _ in 0..steps {
                if !led.charge() {
                    break;
                }
            }
            // Opening quench (1), rung-1 opening quench (2), hop 1 (3), then
            // stall-restart (4) hits the target on the final allowed hop.
            let energy = if calls >= 4 { -20.0 } else { 0.0 };
            (energy, tetra.clone())
        };
        let mut rng = StdRng::seed_from_u64(11);
        let outcome = run(&cfg, tetra.view(), &mut ledger, &mut relax, &mut rng).expect("search");
        assert_eq!(outcome.stop, Some(HopStop::Target));
        assert_eq!(outcome.best, -20.0);
        assert_eq!(polish_calls, 0, "polish_records ran after target hit");
        assert_eq!(post_target_calls, 0, "relax ran after target was reached");
        assert_eq!(
            outcome.swaps_tried, 0,
            "replica swaps ran after target was reached"
        );
    }

    fn armed_post_hop_config() -> Config {
        let mut cfg = quiet_basis_search(4);
        cfg.escape_on_stall = false;
        cfg.restart_on_stall = true;
        cfg.stall_patience = 1;
        cfg.polish_records = 7;
        cfg.superbasin_escape = true;
        cfg.superbasin_period = 1;
        cfg.replicas = 2;
        cfg.swap_period = 1;
        cfg.ladder_pilot = 1;
        cfg.path_on_stall = true;
        cfg.max_hops = Some(2);
        cfg
    }

    /// The option is off on this configuration, and the charged sequence is
    /// the one measured on develop ade36267.
    #[test]
    fn polish_off_keeps_the_develop_charged_sequence() {
        let mut cfg = armed_post_hop_config();
        cfg.polish_on_improve = false;
        let mut ledger = Ledger::new(400);
        ledger.stop_below(-10.0);
        let tetra = regular_tetrahedron();
        let mut calls = 0usize;
        let mut relax = |led: &mut Ledger, _x: ArrayView1<f64>, steps: usize| {
            calls += 1;
            for _ in 0..steps {
                if !led.charge() {
                    break;
                }
            }
            let energy = if calls >= 4 { -5.0 } else { 0.0 };
            (energy, tetra.clone())
        };
        let mut rng = StdRng::seed_from_u64(11);
        let outcome = run(&cfg, tetra.view(), &mut ledger, &mut relax, &mut rng).expect("search");
        assert_eq!(ledger.spent(), 29);
        assert_eq!(outcome.stop, Some(HopStop::MaxHops));
        assert_eq!(outcome.best, -5.0);
        assert_eq!(ledger.encounters(), &[(4, 0.0), (17, -5.0)]);
        assert_eq!(calls, 8);
        assert_eq!(outcome.swaps_tried, 2);
    }

    /// The first polish charge that crosses the target is the encounter, the
    /// stop is Target, and the stages that follow a hop do not run.
    #[test]
    fn a_polish_on_improvement_target_hit_is_the_encounter() {
        let mut cfg = armed_post_hop_config();
        cfg.polish_on_improve = true;
        let mut ledger = Ledger::new(400);
        ledger.stop_below(-10.0);
        let tetra = regular_tetrahedron();
        let mut calls = 0usize;
        let mut polish_calls = 0usize;
        let mut post_target_calls = 0usize;
        let mut relax = |led: &mut Ledger, _x: ArrayView1<f64>, steps: usize| {
            if led.target_reached() {
                post_target_calls += 1;
            }
            if steps == cfg.polish_records {
                polish_calls += 1;
            }
            calls += 1;
            for _ in 0..steps {
                if !led.charge() {
                    break;
                }
            }
            (0.0, tetra.clone())
        };
        let mut polish_charges = Vec::new();
        let mut polish = |led: &mut Ledger, state: ArrayView1<f64>| {
            if !led.charge() {
                return None;
            }
            polish_charges.push(led.spent());
            Some((-20.0, state.to_owned()))
        };
        let mut rng = StdRng::seed_from_u64(11);
        let outcome = run_polished(
            &cfg,
            tetra.view(),
            &mut ledger,
            &mut relax,
            Some(&mut polish),
            &mut rng,
        )
        .expect("search");
        assert_eq!(outcome.stop, Some(HopStop::Target));
        assert_eq!(outcome.best, -20.0);
        assert_eq!(polish_calls, 0, "polish_records ran after target hit");
        assert_eq!(post_target_calls, 0, "relax ran after target was reached");
        assert_eq!(
            outcome.swaps_tried, 0,
            "replica swaps ran after target was reached"
        );
        let hit = *ledger
            .encounters()
            .last()
            .expect("the polished point is an encounter");
        assert_eq!(hit.1, -20.0);
        assert_eq!(polish_charges, vec![hit.0]);
        assert_eq!(ledger.spent(), hit.0, "a charge landed after the crossing");
        assert!(calls >= 1);
        assert!(ledger.encounters()[0].1 > -10.0);
    }

    #[test]
    fn exchange_scans_read_raw_energies_only_for_two_labels() {
        // A zero-step call is not charged, so it does not move the budget.
        // Sum of squares is unchanged by a permutation, so a scan that only
        // reads does not move the chain. The extra reads are the scan.
        fn count_raw_reads(cfg: &Config) -> usize {
            let mut rng = StdRng::seed_from_u64(11);
            let start = random_cluster(
                cfg.n_points,
                cfg.start_radius(),
                cfg.min_separation,
                &mut rng,
            );
            let mut ledger = Ledger::new(240);
            let mut raw = 0usize;
            let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
                if steps == 0 {
                    raw += 1;
                } else {
                    for _ in 0..steps {
                        if !led.charge() {
                            break;
                        }
                    }
                }
                (
                    x.iter().map(|value| value * value).sum::<f64>(),
                    x.to_owned(),
                )
            };
            let mut rng = StdRng::seed_from_u64(11);
            run(cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("search");
            raw
        }

        let mut binary = Config::recommended(6).with_species(vec![29, 29, 29, 79, 79, 79], None);
        binary.homotop_ranked = false;
        binary.return_screen = false;
        binary.bayes_screen = false;
        binary.screen_margin = 1.0e9;
        binary.screen_steps = 2;
        binary.relax_steps = 4;
        binary.escape_on_stall = false;
        binary.trail_on_stall = false;
        binary.tabu_on_stall = false;
        binary.symmetrise_on_stall = false;
        binary.prior_soap = false;
        binary.energy_lattice = false;
        binary.orbit_complete_on_new = false;
        binary.continuous_symmetry = ContinuousSymmetry::Off;
        binary.soap_mode = SoapProposalMode::Off;
        let with_descent = count_raw_reads(&binary);
        binary.homotop_descent = false;
        let without_descent = count_raw_reads(&binary);
        assert!(
            with_descent > without_descent,
            "a two-label quench scores unlike exchanges at the raw energy ({with_descent} against {without_descent})"
        );

        binary.homotop_ranked = true;
        let with_ranked = count_raw_reads(&binary);
        binary.homotop_ranked = false;
        assert!(
            with_ranked > count_raw_reads(&binary),
            "a new best ranks unlike exchanges by the raw energy ({with_ranked})"
        );

        let mut plain = Config::recommended(6);
        plain.homotop_ranked = false;
        plain.return_screen = false;
        plain.bayes_screen = false;
        plain.screen_margin = 1.0e9;
        plain.screen_steps = 2;
        plain.relax_steps = 4;
        plain.escape_on_stall = false;
        plain.trail_on_stall = false;
        plain.continuous_symmetry = ContinuousSymmetry::Off;
        plain.energy_lattice = false;
        plain.soap_mode = SoapProposalMode::Off;
        let plain_on = count_raw_reads(&plain);
        plain.homotop_descent = false;
        assert_eq!(
            count_raw_reads(&plain),
            plain_on,
            "one label has nothing to exchange"
        );
    }

    #[test]
    fn a_physical_quench_widens_the_sphere_and_a_reduced_one_does_not() {
        let cfg = Config::recommended(8);
        let mut reduced = Array1::zeros(24);
        for i in 0..8 {
            reduced[3 * i] = i as f64;
        }
        assert!(lengths_of_quenched_cluster(&cfg, reduced.view()).is_none());
        let mut physical = Array1::zeros(24);
        for i in 0..8 {
            physical[3 * i] = 2.8 * i as f64;
        }
        let scaled = lengths_of_quenched_cluster(&cfg, physical.view()).expect("angstrom cluster");
        assert!(scaled.container > cfg.container * 2.0);
        assert!(scaled.neighbour_cutoff > cfg.neighbour_cutoff * 2.0);
        assert_eq!(scaled.length_scale, cfg.length_scale);
        assert!(
            lengths_of_quenched_cluster(&Config::recommended_tip4p(4), physical.view()).is_none()
        );
    }

    #[test]
    fn an_arm_count_separates_proposals_from_accepts_and_improvements() {
        let mut arms = Vec::new();
        begin_arm(&mut arms, "gshake");
        finish_arm(&mut arms, "gshake", false, false);
        begin_arm(&mut arms, "gburst");
        finish_arm(&mut arms, "gburst", true, true);
        begin_arm(&mut arms, "gshake");
        finish_arm(&mut arms, "gshake", true, false);
        assert_eq!(arms[0].move_type, "gshake");
        assert_eq!(arms[0].proposed, 2);
        assert_eq!(arms[0].accepted, 1);
        assert_eq!(arms[0].improved, 0);
        assert_eq!(arms[1].proposed, 1);
        assert_eq!(arms[1].accepted, 1);
        assert_eq!(arms[1].improved, 1);
    }

    /// Uniform selection is one `random_range` over the preset's arms, and
    /// the untouched preset still draws from the depth posterior.
    #[test]
    fn uniform_arm_selection_matches_a_uniform_draw() {
        let preset = Config::recommended(38);
        assert_eq!(preset.arm_selection, ArmSelection::Posterior);
        assert!(preset.depth_reward && preset.allocate_moves);
        let n_arms = search_kernels(&preset).len();
        assert!(n_arms >= 2, "the paper preset needs more than one arm");
        let mut depth = crate::allocate::DepthAllocator::new(n_arms);
        for _ in 0..40 {
            depth.update(0, 8.0);
            for arm in 1..n_arms {
                depth.update(arm, -8.0);
            }
        }
        let mut thompson = FlooredThompson::new(n_arms);
        let mut contextual = ContextualAllocator::new(n_arms, 3, preset.contextual_floor);
        let mut uniform_cfg = preset.clone();
        uniform_cfg.arm_selection = ArmSelection::Uniform;
        assert!(uniform_cfg.depth_reward && uniform_cfg.allocate_moves);
        let mut rng = StdRng::seed_from_u64(20261111);
        let mut twin = StdRng::seed_from_u64(20261111);
        let mut counts = vec![0usize; n_arms];
        for _ in 0..4_000 {
            let got = choose_arm(
                &uniform_cfg,
                None,
                &mut contextual,
                &depth,
                &mut thompson,
                n_arms,
                &mut rng,
                |_| true,
            );
            let expect = twin.random_range(0..n_arms);
            assert_eq!(got, expect);
            counts[got] += 1;
        }
        let low = 4_000 / n_arms / 2;
        let high = 4_000 / n_arms + 4_000 / n_arms / 2;
        for count in &counts {
            assert!(
                *count > low && *count < high,
                "uniform draws were {counts:?}, expected each arm near {}",
                4_000 / n_arms
            );
        }
        let mut posterior_rng = StdRng::seed_from_u64(7);
        let mut direct_rng = posterior_rng.clone();
        let mut posterior_counts = vec![0usize; n_arms];
        for _ in 0..400 {
            let via_preset = choose_arm(
                &preset,
                None,
                &mut contextual,
                &depth,
                &mut thompson,
                n_arms,
                &mut posterior_rng,
                |_| true,
            );
            let via_posterior = depth.select(&mut direct_rng);
            assert_eq!(via_preset, via_posterior);
            posterior_counts[via_preset] += 1;
        }
        assert!(
            posterior_counts[0] > 300,
            "the depth posterior did not keep the deep arm: {posterior_counts:?}"
        );
        let mut uniform_seq = Vec::new();
        let mut posterior_seq = Vec::new();
        let mut left = StdRng::seed_from_u64(99);
        let mut right = StdRng::seed_from_u64(99);
        for _ in 0..64 {
            uniform_seq.push(choose_arm(
                &uniform_cfg,
                None,
                &mut contextual,
                &depth,
                &mut thompson,
                n_arms,
                &mut left,
                |_| true,
            ));
            posterior_seq.push(depth.select(&mut right));
        }
        assert_ne!(uniform_seq, posterior_seq);
    }

    #[test]
    fn recommended_offers_the_energy_lattice_and_the_baseline_does_not() {
        let rec = search_kernels(&Config::recommended(104));
        assert!(
            rec.iter().any(|kernel| kernel.name() == "dls-kernel"),
            "recommended kernels miss the DLS-style exchange kernel: {:?}",
            rec.iter().map(|kernel| kernel.name()).collect::<Vec<_>>()
        );
        let base = search_kernels(&Config::for_cluster(104));
        assert!(base.iter().all(|kernel| kernel.name() != "dls-kernel"));
        let pure = search_kernels(&Config::recommended(8).with_species(vec![79; 8], None));
        assert!(
            pure.iter().any(|kernel| kernel.name() == "dls-kernel"),
            "one repeated label lost the unlabeled lattice exchange"
        );
        let mixed = search_kernels(
            &Config::recommended(8).with_species(vec![29, 29, 29, 29, 79, 79, 79, 79], None),
        );
        assert!(mixed.iter().all(|kernel| kernel.name() != "dls-kernel"));
    }

    #[test]
    fn repack_rigid_groups_keeps_internal_distances() {
        let mut rng = StdRng::seed_from_u64(7);
        let mut x = Array1::zeros(9);
        x[0] = 0.0;
        x[1] = 0.0;
        x[2] = 0.0;
        x[3] = 0.96;
        x[4] = 0.0;
        x[5] = 0.0;
        x[6] = -0.24;
        x[7] = 0.93;
        x[8] = 0.0;
        let groups = vec![vec![0, 1, 2]];
        let y = repack_rigid_groups(x.view(), &groups, 1.0, &mut rng);
        let d = |a: &Array1<f64>, i: usize, j: usize| {
            let mut s = 0.0;
            for k in 0..3 {
                let t = a[3 * i + k] - a[3 * j + k];
                s += t * t;
            }
            s.sqrt()
        };
        assert!((d(&x, 0, 1) - d(&y, 0, 1)).abs() < 1e-12);
        assert!((d(&x, 0, 2) - d(&y, 0, 2)).abs() < 1e-12);
        assert!((d(&x, 1, 2) - d(&y, 1, 2)).abs() < 1e-12);
        let moved = (0..3).any(|k| (y[k] - x[k]).abs() > 1e-9);
        assert!(moved, "repack left the group on its original centre");
    }

    #[test]
    fn derived_replaces_the_two_hand_set_scalars() {
        let rec = Config::recommended(13);
        let der = Config::derived(13);
        assert!(matches!(der.move_library, MoveLibrary::LeanBurst));
        assert!(der.allocate_moves && der.depth_reward && der.tabu_on_stall);
        assert!(der.escape_on_stall && der.trail_on_stall && !der.restart_on_stall);
        assert!(rec.escape_on_stall && rec.trail_on_stall && !rec.restart_on_stall);
        assert!(rec.prior_soap && !rec.general_collective);
        assert!(der.budget_window);
        assert!(der.bayes_screen);
        assert!(!rec.budget_window);
        assert!(rec.bayes_screen);
        assert!(matches!(
            Config::recommended(38).move_library,
            MoveLibrary::LeanBurst
        ));
        assert!(matches!(
            Config::recommended(75).move_library,
            MoveLibrary::LeanBurst
        ));
        let want = crate::screen::cost_asymmetric_threshold(der.screen_steps, der.relax_steps);
        assert!((der.bayes_threshold - want).abs() < 1e-12);
        assert!((der.bayes_threshold - 39.0 / 79.0).abs() < 1e-12);
        assert!((rec.bayes_threshold - 7.0 / 15.0).abs() < 1e-12);
    }

    #[test]
    fn recommended_is_its_scaled_form_at_reduced_units() {
        for n in [13, 38, 55, 75, 98] {
            assert_eq!(
                Config::recommended(n).resolved_json().unwrap(),
                Config::recommended_with_scales(n, 1.0, 1.0)
                    .resolved_json()
                    .unwrap(),
                "n = {n}"
            );
        }
        let lj = crate::potentials::PairKind::LennardJones.length_scale();
        assert_eq!(lj, 1.0);
        let s = crate::potentials::PairKind::Morse { rho: 6.0 }.length_scale();
        let (plain, morse) = (
            Config::recommended(43),
            Config::recommended_with_scales(43, s, 1.0),
        );
        for (reduced, scaled) in [
            (plain.neighbour_cutoff, morse.neighbour_cutoff),
            (plain.merge_radius, morse.merge_radius),
            (plain.container, morse.container),
            (plain.min_separation, morse.min_separation),
        ] {
            assert!(
                (scaled - s * reduced).abs() < 1e-12,
                "{scaled} against {reduced}"
            );
        }
        assert_eq!(morse.length_scale, s);
        assert_eq!(morse.temperature, plain.temperature);
        assert_eq!(
            morse.surfaces,
            vec![crate::methods::two_phase::TwoPhase::relative(
                0.7,
                1.0 / s.powi(4)
            )]
        );
        assert!(matches!(morse.move_library, MoveLibrary::LeanBurst));
        assert!(morse.return_screen && morse.orbit_complete_on_new && morse.bayes_screen);
    }

    #[test]
    fn communicating_is_orbit_without_depth_reward() {
        let rec = Config::recommended(75);
        let comm = Config::communicating(75);
        assert!(rec.depth_reward);
        assert!(rec.orbit_complete_on_new);
        assert_eq!(rec.shared_visit_policy, SharedVisitPolicy::Tabu);
        assert!(!comm.depth_reward);
        assert!(comm.orbit_complete_on_new);
        assert_eq!(comm.shared_deposits, 0);
        assert_eq!(comm.shared_visit_policy, SharedVisitPolicy::Recognition);
        assert!(comm.allocate_moves && comm.return_screen);
        assert!(!comm.jump_on_stall);
        assert!(!comm.tabu_on_stall);
        assert!(!matches!(comm.move_library, MoveLibrary::LeanBurst));
        assert!(matches!(rec.move_library, MoveLibrary::LeanBurst));
        assert_eq!(comm.surfaces.len(), 1);
        assert!(comm.surfaces[0].is_active());
        assert_eq!(rec.surfaces, comm.surfaces);
        assert!(Config::communicating(98).surfaces.is_empty());
        assert!(matches!(
            rec.continuous_symmetry,
            ContinuousSymmetry::Measure { interval: 10 }
        ));
        assert_eq!(rec.continuous_symmetry, comm.continuous_symmetry);
        assert!(matches!(
            Config::for_cluster(75).continuous_symmetry,
            ContinuousSymmetry::Off
        ));
        let rigid =
            Config::recommended(4).with_rigid_bodies(crate::potentials::gmin_water_geometry());
        assert!(matches!(rigid.continuous_symmetry, ContinuousSymmetry::Off));
    }

    #[test]
    fn a_rigid_chain_has_no_restart_among_its_stall_arms() {
        let mut atomic = Config::recommended(6);
        assert!(!atomic.restart_on_stall);
        atomic.restart_on_stall = true;
        assert_eq!(stall_arms(&atomic), ["trail", "climb", "restart"]);
        let rigid = atomic.with_rigid_bodies(crate::potentials::gmin_water_geometry());
        assert!(rigid.restart_on_stall);
        assert!(!stall_arms(&rigid).contains(&"restart"));
    }

    /// A drawn trail with no entry is not the stall. The draw is replaced
    /// from the arms not yet tried, and a trail that does have an entry
    /// keeps the draw.
    #[test]
    fn a_trail_without_an_entry_is_not_the_stall_arm() {
        let arms = ["trail", "restart"];
        let allocator = crate::allocate::DepthAllocator::new(arms.len());
        for seed in 0..64u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            let served = redraw_idle_stall_arm(&allocator, &arms, Some(0), false, true, &mut rng);
            assert_eq!(
                arms[served.expect("the restart can act")],
                "restart",
                "seed {seed}"
            );
            let kept = redraw_idle_stall_arm(&allocator, &arms, Some(0), true, true, &mut rng);
            assert_eq!(arms[kept.expect("the trail can act")], "trail");
        }
        let mut rng = StdRng::seed_from_u64(1);
        let single = redraw_idle_stall_arm(&allocator, &arms, Some(0), false, false, &mut rng);
        assert_eq!(single, Some(0), "a directed leave is not redrawn");
        let none = redraw_idle_stall_arm(&allocator, &["trail"], Some(0), false, true, &mut rng);
        assert_eq!(none, None, "an idle trail with no other arm does not act");
    }

    /// The reward written for a trail that acts is the energy that trail
    /// reached, one number per escape, in the order the escapes happened.
    #[test]
    fn an_applicable_trail_is_scored_on_the_energy_it_reached() {
        let _ = take_stall_scores();
        let mut cfg = Config::for_cluster(6);
        cfg.trail_on_stall = true;
        cfg.escape_on_stall = false;
        cfg.restart_on_stall = false;
        cfg.return_screen = false;
        cfg.bayes_screen = false;
        cfg.calibrated_screen = false;
        cfg.symmetrise_on_stall = false;
        cfg.tabu_on_stall = false;
        cfg.orbit_complete_on_new = false;
        cfg.energy_lattice = false;
        cfg.prior_soap = false;
        cfg.escape_stall_patience = 1;
        cfg.escape_stall_factor = 0.0;
        cfg.screen_steps = 1;
        cfg.relax_steps = 1;
        cfg.continuous_symmetry = ContinuousSymmetry::Off;
        cfg.surfaces.clear();
        let mut rng = StdRng::seed_from_u64(0x7a11);
        let start = random_cluster(cfg.n_points, 0.7, cfg.min_separation, &mut rng);
        let mut ledger = Ledger::new(800);
        let mut bias = BasinBias::new(
            ClusterFingerprint::for_keying(cfg.n_points, cfg.shape_keyed),
            cfg.merge_radius,
            cfg.bias_height,
            cfg.bias_gamma,
        );
        let mut relax = |ledger: &mut Ledger, state: ArrayView1<f64>, steps: usize| {
            for _ in 0..steps {
                if !ledger.charge() {
                    break;
                }
            }
            let energy = state.iter().map(|value| value * value).sum();
            (energy, state.to_owned())
        };
        let outcome = run_with_bias(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            None,
            &mut bias,
            &mut rng,
        )
        .expect("finite start");
        let scores = take_stall_scores();
        let trails: Vec<_> = outcome
            .accepted_transitions
            .iter()
            .filter(|edge| edge.action == "stall-trail")
            .collect();
        let trail_scores: Vec<f64> = scores
            .iter()
            .filter(|(name, _)| *name == "trail")
            .map(|(_, reward)| *reward)
            .collect();
        assert_eq!(outcome.trail_escapes, trails.len());
        assert_eq!(trail_scores.len(), trails.len());
        assert!(
            !trails.is_empty(),
            "the trail never acted, so its score was not observed"
        );
        assert!(
            scores.iter().all(|(name, _)| *name == "trail"),
            "an arm other than the trail was scored: {scores:?}"
        );
        let mut moved = false;
        for (edge, reward) in trails.iter().zip(trail_scores) {
            let real = edge.from_energy - edge.to_energy;
            assert!(real.is_finite());
            assert_eq!(reward, real);
            moved |= edge.from_energy != edge.to_energy;
        }
        assert!(
            moved,
            "every trail score was zero, so a stand-in reward would pass"
        );
    }

    #[test]
    fn a_rejected_trail_quench_keeps_basin_entry_and_records_failure() {
        let _ = take_stall_scores();
        let mut cfg = Config::for_cluster(6);
        cfg.trail_on_stall = true;
        cfg.escape_on_stall = false;
        cfg.restart_on_stall = false;
        cfg.return_screen = false;
        cfg.bayes_screen = false;
        cfg.calibrated_screen = false;
        cfg.symmetrise_on_stall = false;
        cfg.tabu_on_stall = false;
        cfg.orbit_complete_on_new = false;
        cfg.energy_lattice = false;
        cfg.prior_soap = false;
        cfg.escape_stall_patience = 1;
        cfg.escape_stall_factor = 0.0;
        cfg.temperature = 1e-6;
        cfg.merge_radius = 1e-12;
        cfg.screen_steps = 1;
        cfg.relax_steps = 1;
        cfg.continuous_symmetry = ContinuousSymmetry::Off;
        cfg.surfaces.clear();
        let mut rng = StdRng::seed_from_u64(0x7a11);
        let start = random_cluster(cfg.n_points, 0.7, cfg.min_separation, &mut rng);
        let mut ledger = Ledger::new(80);
        let mut bias = BasinBias::new(
            ClusterFingerprint::for_keying(cfg.n_points, cfg.shape_keyed),
            cfg.merge_radius,
            cfg.bias_height,
            cfg.bias_gamma,
        );
        let mut quenches = 0usize;
        let mut relax = |ledger: &mut Ledger, state: ArrayView1<f64>, steps: usize| {
            quenches += 1;
            for _ in 0..steps {
                if !ledger.charge() {
                    break;
                }
            }
            match quenches {
                1 => (10.0, Array1::zeros(state.len())),
                2 | 3 => (5.0, state.to_owned()),
                6 => (f64::INFINITY, state.to_owned()),
                _ if quenches.is_multiple_of(3) => (6.0, state.to_owned()),
                _ => (100.0, state.to_owned()),
            }
        };
        let outcome = run_with_bias(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            None,
            &mut bias,
            &mut rng,
        )
        .expect("finite start");
        let scores = take_stall_scores();
        let trail_row = outcome
            .proposal_counts
            .iter()
            .find(|row| row.move_type == "stall-trail")
            .expect("stall-trail proposal accounting");
        assert!(
            trail_row.proposed > trail_row.accepted,
            "rejected trail quench must count as failed proposal: {trail_row:?}"
        );
        assert_eq!(trail_row.accepted, outcome.trail_escapes);
        assert!(outcome.trail_escapes >= 1);
        assert_eq!(scores.len(), outcome.trail_escapes);
        assert!(outcome.final_energy.is_finite());
    }

    #[test]
    fn a_gradient_free_climb_draw_resets_stall_quiet_clock() {
        let distinct_state = |tag: usize, dim: usize| {
            let mut v = Array1::zeros(dim);
            v[0] = (tag as f64) * 10.0;
            v
        };
        let run_case = |restart_on_stall: bool, max_hops: usize| {
            let mut cfg = Config::for_cluster(6);
            cfg.escape_on_stall = true;
            cfg.trail_on_stall = false;
            cfg.restart_on_stall = restart_on_stall;
            cfg.symmetrise_on_stall = false;
            cfg.tabu_on_stall = true;
            cfg.tabu_capacity = 1000;
            cfg.return_screen = false;
            cfg.bayes_screen = false;
            cfg.calibrated_screen = false;
            cfg.orbit_complete_on_new = false;
            cfg.energy_lattice = false;
            cfg.prior_soap = false;
            cfg.escape_stall_patience = 5;
            cfg.escape_stall_factor = 0.0;
            cfg.temperature = 1.0;
            cfg.merge_radius = 1e-12;
            cfg.screen_steps = 1;
            cfg.relax_steps = 2;
            cfg.max_hops = Some(max_hops);
            cfg.continuous_symmetry = ContinuousSymmetry::Off;
            cfg.surfaces.clear();
            let mut rng = StdRng::seed_from_u64(0x6f72);
            let start = random_cluster(cfg.n_points, 0.7, cfg.min_separation, &mut rng);
            let mut ledger = Ledger::new(max_hops * 4 + 10);
            let mut bias = BasinBias::new(
                ClusterFingerprint::for_keying(cfg.n_points, cfg.shape_keyed),
                cfg.merge_radius,
                cfg.bias_height,
                cfg.bias_gamma,
            );
            let mut quenches = 0usize;
            let mut relax = |ledger: &mut Ledger, state: ArrayView1<f64>, steps: usize| {
                quenches += 1;
                for _ in 0..steps {
                    if !ledger.charge() {
                        break;
                    }
                }
                (10.0, distinct_state(quenches, state.len()))
            };
            run_with_bias(
                &cfg,
                start.view(),
                &mut ledger,
                &mut relax,
                None,
                &mut bias,
                &mut rng,
            )
            .expect("finite start")
        };

        let climb_only = run_case(false, 30);
        assert_eq!(climb_only.hops, 30);
        assert_eq!(climb_only.restarts, 0);
        assert_eq!(
            climb_only.tabu.0, 6,
            "gradient-free climb must reset quiet so stalls space by patience=5: {:?}",
            climb_only.tabu
        );

        let mixed = run_case(true, 60);
        let main_hops = mixed.hops - mixed.restarts;
        assert!(mixed.restarts >= 1);
        assert!(mixed.restarts < mixed.tabu.0);
        assert_eq!(
            mixed.tabu.0,
            main_hops / 5,
            "mixed restart/climb stalls must stay spaced by patience=5: hops={}, restarts={}, tabu={:?}",
            mixed.hops,
            mixed.restarts,
            mixed.tabu
        );
    }

    #[test]
    fn a_climb_seat_move_resets_stall_quiet_clock() {
        let mut cfg = Config::for_cluster(6).with_species(vec![1, 2, 2, 2, 2, 2], None);
        cfg.escape_on_stall = true;
        cfg.trail_on_stall = false;
        cfg.restart_on_stall = false;
        cfg.symmetrise_on_stall = false;
        cfg.tabu_on_stall = true;
        cfg.tabu_capacity = 1000;
        cfg.return_screen = false;
        cfg.bayes_screen = false;
        cfg.calibrated_screen = false;
        cfg.orbit_complete_on_new = false;
        cfg.energy_lattice = false;
        cfg.prior_soap = false;
        cfg.escape_stall_patience = 4;
        cfg.escape_stall_factor = 0.0;
        cfg.restart_patience = 19;
        cfg.general_collective = false;
        cfg.homotop_ranked = false;
        cfg.homotop_descent = false;
        cfg.finish_improving = false;
        cfg.soap_mode = SoapProposalMode::Off;
        cfg.screen_margin = f64::INFINITY;
        cfg.temperature = 100.0;
        cfg.merge_radius = 1e-12;
        cfg.screen_steps = 1;
        cfg.relax_steps = 2;
        cfg.max_hops = Some(9);
        cfg.continuous_symmetry = ContinuousSymmetry::Off;
        cfg.surfaces.clear();
        let mut rng = StdRng::seed_from_u64(0x5ea7);
        let start = random_cluster(cfg.n_points, 0.7, cfg.min_separation, &mut rng);
        let distinct_state = |tag: usize| {
            let mut v = start.clone();
            v[0] += (tag as f64) * 10.0;
            v
        };
        let seat_state = distinct_state(2);
        let mut ledger = Ledger::new(200);
        let mut bias = BasinBias::new(
            ClusterFingerprint::for_keying(cfg.n_points, cfg.shape_keyed),
            cfg.merge_radius,
            cfg.bias_height,
            cfg.bias_gamma,
        );
        let mut screen_calls = 0usize;
        let mut relax = |ledger: &mut Ledger, state: ArrayView1<f64>, steps: usize| {
            for _ in 0..steps {
                if !ledger.charge() {
                    break;
                }
            }
            if steps == 1 {
                screen_calls += 1;
                return (5.5, state.to_owned());
            }
            match screen_calls {
                0 => (5.0, distinct_state(1)),
                1 => (5.5, distinct_state(2)),
                hop => (7.0, distinct_state(hop + 1)),
            }
        };
        let mut grad_seen: Vec<Array1<f64>> = Vec::new();
        let mut grad = |_ledger: &mut Ledger, state: ArrayView1<f64>| {
            grad_seen.push(state.to_owned());
            Some(Array1::zeros(state.len()))
        };
        let outcome = run_with_bias(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            Some(&mut grad),
            &mut bias,
            &mut rng,
        )
        .expect("finite start");
        assert!(
            grad_seen.iter().filter(|s| **s == seat_state).count() >= 2,
            "multi-species climb seat move did not fire"
        );
        assert_eq!(outcome.hops, 9);
        assert_eq!(
            outcome.tabu.0, 2,
            "seat move must reset quiet so stalls space by patience=4: {:?}",
            outcome.tabu
        );
    }

    #[test]
    fn the_cap_turn_is_a_stall_arm_only_when_asked_for_and_only_for_atoms() {
        let mut atomic = Config::recommended(6);
        assert!(!atomic.cap_twist);
        assert!(!stall_arms(&atomic).contains(&"cap"));
        atomic.cap_twist = true;
        assert_eq!(stall_arms(&atomic).last(), Some(&"cap"));
        let rigid = atomic.with_rigid_bodies(crate::potentials::gmin_water_geometry());
        assert!(rigid.cap_twist);
        assert!(!stall_arms(&rigid).contains(&"cap"));
    }

    #[test]
    fn a_bounded_chain_has_no_cap_turn_among_its_stall_arms() {
        let mut atomic = Config::recommended(6);
        atomic.cap_twist = true;
        let mut active = atomic.clone();
        active.active_region = Some((vec![0], 1));
        assert!(!stall_arms(&active).contains(&"cap"));
        atomic.frozen = Some(vec![false; atomic.n_points]);
        assert!(!stall_arms(&atomic).contains(&"cap"));
    }

    #[test]
    fn flexible_declared_groups_have_no_cap_turn_stall_arm() {
        let mut flexible =
            Config::recommended_molecular(vec![6; 6], vec![vec![0, 1, 2], vec![3, 4, 5]], 1.0);
        flexible.cap_twist = true;
        assert!(flexible.move_library.declared_groups().is_some());
        assert!(!stall_arms(&flexible).contains(&"cap"));
    }

    #[test]
    fn a_species_labelled_chain_has_no_cap_turn_stall_arm() {
        let mut binary = Config::recommended(6).with_species(vec![1, 1, 1, 2, 2, 2], None);
        binary.cap_twist = true;
        assert!(binary.species.is_some());
        assert!(!stall_arms(&binary).contains(&"cap"));
    }

    #[test]
    fn a_no_op_stall_arm_is_redrawn_and_the_serving_arm_is_scored() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(41);
        let mut allocator = crate::allocate::DepthAllocator::new(2);
        let (mut no_ops, mut served) = (0usize, [0usize; 2]);
        for _ in 0..400 {
            let arm = draw_stall_arm(&allocator, &mut rng, |arm, _| {
                no_ops += usize::from(arm == 1);
                arm != 1
            })
            .expect("the climb always acts");
            served[arm] += 1;
            allocator.update(arm, -1.0);
        }
        assert!(no_ops > 0, "the no-op arm was never drawn");
        assert_eq!(served, [400, 0]);
        let means = allocator.means();
        assert!((means[0] + 1.0).abs() < 1e-6, "means {means:?}");
        assert_eq!(means[1], 0.0, "a no-op must not be scored");
        assert_eq!(
            draw_stall_arm(&allocator, &mut rng, |_, _| false),
            None,
            "no arm acts"
        );
    }

    #[test]
    fn a_cap_arm_is_scored_when_it_acts_and_retired_when_it_loses() {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(43);
        let mut allocator = crate::allocate::DepthAllocator::new(2);
        let (mut cap_served, mut late_cap) = (0usize, 0usize);
        for stall in 0..800 {
            let cap_applies = stall % 2 == 1;
            let arm = draw_stall_arm(&allocator, &mut rng, |arm, _| arm != 1 || cap_applies)
                .expect("the climb always acts");
            assert!(arm != 1 || cap_applies, "a no-op cap served a stall");
            allocator.update(arm, if arm == 1 { -5.0 } else { -1.0 });
            cap_served += usize::from(arm == 1);
            if stall >= 600 {
                late_cap += usize::from(arm == 1);
            }
        }
        assert!(cap_served > 0, "the applicable cap was never scored");
        let means = allocator.means();
        assert!(
            (means[1] + 5.0).abs() < 1e-5,
            "the cap posterior must hold its real outcomes: {means:?}"
        );
        assert!(
            late_cap < 20,
            "the losing cap still served {late_cap} of 200"
        );
    }

    #[test]
    fn all_nan_arm_scores_terminate_stall_draw() {
        let mut rng = StdRng::seed_from_u64(47);
        for n_arms in [3usize, 65] {
            let mut allocator = crate::allocate::DepthAllocator::new(n_arms);
            allocator.set_nan_scores();
            let mut seen = Vec::new();
            let none = draw_stall_arm(&allocator, &mut rng, |arm, _| {
                seen.push(arm);
                false
            });
            assert_eq!(none, None);
            assert_eq!(seen.len(), n_arms);
            let mut unique = seen.clone();
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(unique.len(), n_arms);

            let mut seen_until_last = Vec::new();
            let last = draw_stall_arm(&allocator, &mut rng, |arm, _| {
                seen_until_last.push(arm);
                arm == n_arms - 1
            });
            assert_eq!(last, Some(n_arms - 1));
            assert_eq!(seen_until_last.len(), n_arms);
        }

        let arms = ["trail", "trail", "climb"];
        let mut allocator = crate::allocate::DepthAllocator::new(arms.len());
        allocator.set_nan_scores();
        let served = redraw_idle_stall_arm(&allocator, &arms, Some(0), false, true, &mut rng);
        assert_eq!(served, Some(2));
        let none = redraw_idle_stall_arm(
            &allocator,
            &["trail", "trail", "trail"],
            Some(0),
            false,
            true,
            &mut rng,
        );
        assert_eq!(none, None);
    }

    #[test]
    fn packing_surface_names_twin_and_orbit_together() {
        let mut cfg = Config::for_cluster(13);
        assert!(!cfg.packing_surface().orbit_on_new);
        assert!(!cfg.packing_surface().twin_as_move);
        cfg.orbit_complete_on_new = true;
        cfg.move_library = MoveLibrary::Twin;
        let surface = cfg.packing_surface();
        assert!(surface.orbit_on_new);
        assert!(surface.twin_as_move);
    }

    #[test]
    fn the_dual_orbit_core_is_opt_in() {
        let plain = Config::for_cluster(13);
        assert!(
            matches!(plain.orbit_core, OrbitCore::Both(_)),
            "for_cluster offers both cores: {:?}",
            plain.orbit_core
        );
        assert!(!plain.orbit_complete_on_new);
        assert!(plain.resolved_json().unwrap().contains("orbit_core"));
        let recommended = Config::recommended(13);
        assert_eq!(recommended.orbit_core, OrbitCore::Fraction);
        assert!(!recommended.resolved_json().unwrap().contains("orbit_core"));
        let dual = Config::for_cluster_dual_core(13);
        assert!(dual.packing_surface().orbit_on_new);
        assert_eq!(
            dual.orbit_core,
            OrbitCore::Both(crate::symmetrise::ShellCore::scaled(dual.length_scale))
        );
        assert!(dual.restart_on_stall);
        assert!(!dual.escape_on_stall);
        assert_eq!(dual.restart_patience, 4_000);
        assert!(
            dual.resolved_json()
                .unwrap()
                .contains(r#""orbit_core":{"both":"#)
        );
        assert_eq!(
            dual.resolved_json().unwrap(),
            Config::for_cluster(13)
                .with_dual_orbit_core()
                .resolved_json()
                .unwrap()
        );
        let rigid = dual.with_rigid_bodies(crate::potentials::gmin_water_geometry());
        assert!(!rigid.orbit_complete_on_new);
        assert_eq!(rigid.orbit_core, OrbitCore::Fraction);
    }

    /// The claim the bank rests on: a bias handed to one chain and then to the
    /// next carries what the first one learned. Without this each chain starts
    /// from an empty bias, and at 75 points the crossing takes on the order of
    /// a hundred thousand hops of accumulation to reach.
    #[test]
    fn a_supplied_bias_survives_the_run_that_used_it() {
        let cfg = Config::for_cluster(8);
        let mut bias = BasinBias::new(
            ClusterFingerprint::for_keying(8, false),
            cfg.merge_radius,
            cfg.bias_height,
            cfg.bias_gamma,
        );
        let mut rng = StdRng::seed_from_u64(4);
        let start = random_cluster(8, 0.7, cfg.min_separation, &mut rng);

        let mut l1 = Ledger::new(3_000);
        let mut r1 = |led: &mut Ledger, x: ArrayView1<f64>, n: usize| toy_relax(led, x, n);
        run_with_bias(
            &cfg,
            start.view(),
            &mut l1,
            &mut r1,
            None,
            &mut bias,
            &mut rng,
        )
        .expect("finite start");
        let after_first = bias.n_basins();
        assert!(after_first > 0, "the first chain deposited nothing");

        let mut l2 = Ledger::new(3_000);
        let mut r2 = |led: &mut Ledger, x: ArrayView1<f64>, n: usize| toy_relax(led, x, n);
        let out = run_with_bias(
            &cfg,
            start.view(),
            &mut l2,
            &mut r2,
            None,
            &mut bias,
            &mut rng,
        )
        .expect("finite start");
        assert!(
            out.basins >= after_first,
            "the second chain saw {} basins where the first left {after_first}",
            out.basins
        );
        assert!(
            bias.n_basins() >= after_first,
            "the bias came back smaller than it went in"
        );
    }

    /// The angular move has to actually be taken, and the criterion has to
    /// fire on a cluster that has a loose point. Both were wrong once: the
    /// proposal branch was absent so the flag was computed and discarded, and
    /// the attempt counter was never incremented so the acceptance rate read as
    /// `accepted / 1` and drove the ratio to its floor.
    #[test]
    fn the_angular_move_relocates_the_worst_bound_point() {
        // Twelve points on an icosahedron and one thrown far out.
        //
        // The geometry has to be relaxed, not merely spread out. Pair energy is
        // highest for an overlapping point, not a distant one, so a fixture
        // with two points on top of each other makes the criterion pick the
        // overlap, which is the right answer to the wrong question.
        let phi = (1.0 + 5.0_f64.sqrt()) / 2.0;
        // Edge length 2 before scaling; 0.56 puts neighbours near the
        // Lennard-Jones minimum.
        let sc = 0.56;
        let verts: [[f64; 3]; 12] = [
            [0.0, 1.0, phi],
            [0.0, 1.0, -phi],
            [0.0, -1.0, phi],
            [0.0, -1.0, -phi],
            [1.0, phi, 0.0],
            [1.0, -phi, 0.0],
            [-1.0, phi, 0.0],
            [-1.0, -phi, 0.0],
            [phi, 0.0, 1.0],
            [-phi, 0.0, 1.0],
            [phi, 0.0, -1.0],
            [-phi, 0.0, -1.0],
        ];
        let n = 13;
        let mut x = Array1::<f64>::zeros(3 * n);
        for (i, v) in verts.iter().enumerate() {
            for k in 0..3 {
                x[3 * i + k] = sc * v[k];
            }
        }
        let last = n - 1;
        x[3 * last] = 9.0;

        let e = pair_energies(x.view(), n);
        let hi = (0..n)
            .max_by(|a, b| e[*a].partial_cmp(&e[*b]).unwrap())
            .unwrap();
        assert_eq!(hi, last, "the distant point should be the worst bound");
        assert_eq!(
            worst_bound(x.view(), n, 0.42),
            Some(last),
            "the criterion should fire on a point this loose"
        );

        let mut rng = StdRng::seed_from_u64(9);
        let y = ClusterMove::Angular {
            n_points: n,
            length_scale: LennardJonesPreset::REDUCED_SCALE,
            energy_scale: LennardJonesPreset::REDUCED_SCALE,
        }
        .propose(x.view(), 0.8, &mut rng);
        // Every other point is untouched: "with all other atoms fixed".
        for i in 0..last {
            for k in 0..3 {
                assert!(
                    (y[3 * i + k] - x[3 * i + k]).abs() < 1e-12,
                    "point {i} moved"
                );
            }
        }
        assert!(
            (0..3).any(|k| (y[3 * last + k] - x[3 * last + k]).abs() > 1e-9),
            "the worst-bound point did not move"
        );
        // It lands at the largest radius in the cluster, about the centre of
        // mass of the structure it was given.
        let mut c = [0.0_f64; 3];
        for i in 0..n {
            for k in 0..3 {
                c[k] += x[3 * i + k];
            }
        }
        for v in c.iter_mut() {
            *v /= n as f64;
        }
        let rmax = (0..n)
            .map(|i| {
                ((x[3 * i] - c[0]).powi(2)
                    + (x[3 * i + 1] - c[1]).powi(2)
                    + (x[3 * i + 2] - c[2]).powi(2))
                .sqrt()
            })
            .fold(0.0_f64, f64::max);
        let rnew = ((y[3 * last] - c[0]).powi(2)
            + (y[3 * last + 1] - c[1]).powi(2)
            + (y[3 * last + 2] - c[2]).powi(2))
        .sqrt();
        assert!(
            (rnew - rmax).abs() < 1e-9,
            "landed at radius {rnew} where the cluster's largest is {rmax}"
        );
    }

    /// The ratio has to settle where the acceptance target is met, not run to
    /// a bound. Driven by a process whose acceptance falls as the ratio rises,
    /// which is the coupling the real criterion has.
    #[test]
    fn the_angular_ratio_settles_rather_than_running_away() {
        let target = 0.5_f64;
        let mut ratio = 0.42_f64;
        let mut tried = 0usize;
        // Acceptance probability 1 - r, so the fixed point is r = 0.5.
        let mut seed = 12345u64;
        for _ in 0..20_000 {
            tried += 1;
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 33) as f64) / ((1u64 << 31) as f64);
            let accept = u < (1.0 - ratio);
            let hit = if accept { 1.0 } else { 0.0 };
            let step = 0.02 / (1.0 + tried as f64 / 500.0).sqrt();
            ratio = (ratio + step * (hit - target)).clamp(0.05, 0.95);
        }
        assert!(
            (0.35..0.65).contains(&ratio),
            "the ratio settled at {ratio}, not near the fixed point of 0.5"
        );
    }

    /// A compact cluster has no loose point, so the criterion must stay quiet.
    #[test]
    fn the_criterion_does_not_fire_on_an_even_cluster() {
        let n = 13;
        let mut x = Array1::<f64>::zeros(3 * n);
        for i in 0..n {
            let a = i as f64 * 0.48;
            x[3 * i] = 1.1 * a.cos();
            x[3 * i + 1] = 1.1 * a.sin();
            x[3 * i + 2] = 0.2 * (i % 4) as f64;
        }
        assert_eq!(worst_bound(x.view(), n, 0.05), None);
    }

    /// A positive `return_polish` finishes a returning trial for the whole hop,
    /// including while more than half of that hop's ledger remains. The first
    /// hop of a two-phase search opts out by setting the field to zero; the
    /// gate is that assignment, not a spent-versus-remaining test inside the
    /// driver.
    #[test]
    fn return_polish_fires_while_first_half_of_ledger_remains() {
        let mut cfg = Config::recommended(7);
        cfg.return_screen = true;
        cfg.return_polish = 8;
        cfg.screen_steps = 6;
        cfg.relax_steps = 16;
        // Dummy does not walk a trial home, so the return screen sees the
        // move where the kernel left it. A wide radius makes those trials
        // returning, which is the case this gate is about.
        cfg.merge_radius = 1.0e3;

        let mut rng = StdRng::seed_from_u64(1);
        let start = random_cluster(7, 0.7, cfg.min_separation, &mut rng);
        let mut ledger = Ledger::new(400);
        let polish = cfg.return_polish;
        let mut first_half_polish = 0usize;
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            if steps == polish && led.spent() < led.remaining() {
                first_half_polish += 1;
            }
            for _ in 0..steps {
                if !led.charge() {
                    break;
                }
            }
            let e = x.iter().map(|v| v * v).sum::<f64>();
            (e, x.to_owned())
        };
        let out = run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("finite start");
        assert!(
            out.returned >= 1,
            "expected returning trials, got {}",
            out.returned
        );
        assert!(
            first_half_polish >= 1,
            "return_polish={polish} never fired while spent < remaining; returned {}",
            out.returned
        );
    }

    /// A positive `return_polish_after` keeps the early hop as skip-return.
    #[test]
    fn return_polish_after_skips_until_the_threshold() {
        let mut cfg = Config::recommended(7);
        cfg.return_screen = true;
        cfg.return_polish = 8;
        cfg.return_polish_after = 200;
        cfg.screen_steps = 6;
        cfg.relax_steps = 16;
        cfg.merge_radius = 1.0e3;

        let mut rng = StdRng::seed_from_u64(1);
        let start = random_cluster(7, 0.7, cfg.min_separation, &mut rng);
        let mut ledger = Ledger::new(400);
        let polish = cfg.return_polish;
        let after = cfg.return_polish_after;
        let mut before = 0usize;
        let mut after_n = 0usize;
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            if steps == polish {
                if led.spent() < after {
                    before += 1;
                } else {
                    after_n += 1;
                }
            }
            for _ in 0..steps {
                if !led.charge() {
                    break;
                }
            }
            let e = x.iter().map(|v| v * v).sum::<f64>();
            (e, x.to_owned())
        };
        let out = run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("finite start");
        assert!(
            out.returned >= 1,
            "expected returning trials, got {}",
            out.returned
        );
        assert_eq!(before, 0, "polished {before} times before {after}");
        assert!(
            after_n >= 1,
            "return_polish never fired after {after}; returned {}",
            out.returned
        );
    }

    /// A separable quadratic in the point coordinates: its minimum is every
    /// point at the origin, so a relaxation is a step toward zero. Enough to
    /// exercise the driver's accounting and control flow without a potential.
    fn toy_relax(ledger: &mut Ledger, x: ArrayView1<f64>, steps: usize) -> (f64, Array1<f64>) {
        let mut cur = x.to_owned();
        for _ in 0..steps {
            if !ledger.charge() {
                break;
            }
            cur.mapv_inplace(|v| v * 0.85);
        }
        let e = cur.iter().map(|v| v * v).sum::<f64>();
        (e, cur)
    }

    /// One well at a fixed tetrahedron; every relaxation converges onto it
    /// and certifies the result with the analytic gradient.
    fn well_relax(
        target: &Array1<f64>,
        ledger: &mut Ledger,
        x: ArrayView1<f64>,
        steps: usize,
    ) -> (f64, Array1<f64>) {
        let before = ledger.spent();
        let mut cur = x.to_owned();
        for _ in 0..steps {
            if !ledger.charge() {
                break;
            }
            cur = target + &((&cur - target) * 0.85);
        }
        let d = &cur - target;
        let e = d.iter().map(|v| v * v).sum::<f64>();
        if steps > 1 {
            ledger.record_quench_boundary(before, e, cur.clone(), Some(2.0 * d));
        }
        (e, cur)
    }

    fn assert_decay_site_is_wired(site: ShelfDecaySite) {
        let n = 4;
        let target = Array1::from(vec![
            0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.6, 1.0, 0.0, 0.6, 0.4, 0.9,
        ]);
        let mut cfg = Config::recommended(n);
        cfg.max_hops = Some(2);
        cfg.continuous_symmetry = ContinuousSymmetry::Off;
        cfg.orbit_complete_on_new = false;
        cfg.energy_lattice = false;
        cfg.surfaces.clear();
        cfg.symmetrise_on_stall = false;
        cfg.trail_on_stall = false;
        cfg.return_screen = false;
        reset_visited_shelf_decay_sites();
        let mut rng = StdRng::seed_from_u64(2000);
        let mut ledger = Ledger::new(8_000);
        let mut relax =
            |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| well_relax(&target, led, x, steps);
        run_with_gradient(&cfg, target.view(), &mut ledger, &mut relax, None, &mut rng)
            .expect("finite start");
        assert!(
            visited_shelf_decay_site(site),
            "shelf decay site {site:?} was not reached"
        );
    }

    #[test]
    fn shelves_decay_at_the_loop_head() {
        assert_decay_site_is_wired(ShelfDecaySite::LoopHead);
    }

    #[test]
    fn shelves_decay_before_a_proposal() {
        assert_decay_site_is_wired(ShelfDecaySite::BeforeProposal);
    }

    #[test]
    fn shelves_decay_before_a_tabu_veto() {
        assert_decay_site_is_wired(ShelfDecaySite::BeforeVeto);
    }

    #[test]
    fn shelves_decay_before_a_stall_response() {
        assert_decay_site_is_wired(ShelfDecaySite::BeforeStall);
    }

    /// The hop stall that used to fill the fingerprint tabu does not fall
    /// inside this run: its patience stays past the last hop. Every quench
    /// falls back onto one well. The call plateau is what names that well,
    /// and a later proposal of the same geometry is refused.
    #[test]
    fn a_call_plateau_quarantines_a_repeated_shelf() {
        let n = 4;
        let mut cfg = Config::recommended(n);
        cfg.restart_patience = 40;
        cfg.escape_stall_patience = 1_000_000;
        cfg.relax_steps = 80;
        cfg.screen_steps = 1;
        cfg.max_hops = Some(30);
        cfg.continuous_symmetry = ContinuousSymmetry::Off;
        cfg.orbit_complete_on_new = false;
        cfg.energy_lattice = false;
        cfg.surfaces.clear();
        cfg.symmetrise_on_stall = false;
        cfg.trail_on_stall = false;
        cfg.return_screen = false;
        let target = Array1::from(vec![
            0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.6, 1.0, 0.0, 0.6, 0.4, 0.9,
        ]);
        let mut rng = StdRng::seed_from_u64(2000);
        let mut ledger = Ledger::new(8_000);
        let mut relax =
            |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| well_relax(&target, led, x, steps);
        let out = run_with_gradient(&cfg, target.view(), &mut ledger, &mut relax, None, &mut rng)
            .expect("finite start");
        assert!(
            out.tabu.0 >= 1,
            "the call plateau never quarantined the occupied well: {:?}",
            out.tabu
        );
        assert!(
            out.tabu.1 >= 1,
            "a return to the quarantined well was never refused: {:?}",
            out.tabu
        );
        assert!(
            out.accepted_transitions
                .iter()
                .all(|step| step.action != "restart" || !step.adopted),
            "a restart onto the quarantined well was adopted"
        );
        let shelf_accepts = out
            .accepted_transitions
            .iter()
            .filter(|step| step.to_energy < 1e-8)
            .count();
        assert!(
            shelf_accepts < out.hops,
            "the well was accepted on {shelf_accepts} of {} hops",
            out.hops
        );
    }

    #[test]
    fn a_restart_home_cannot_be_adopted() {
        assert!(gate_restart_adoption(true, true, false));
        assert!(!gate_restart_adoption(true, true, true));
        assert!(!gate_restart_adoption(false, true, false));
        assert!(!gate_restart_adoption(true, false, false));
    }

    /// Capacity is a bound, including zero. A new lowest minimum drops
    /// plateaus that sit above it, which is what stops the list from
    /// keeping every basin of a long run.
    #[test]
    fn a_shelf_never_grows_past_its_capacity() {
        let length = 1.0e-4;
        let mut shelf = Vec::new();
        for i in 0..20 {
            quarantine_geometry(
                &mut shelf,
                Array1::from(vec![i as f64, 0.0]),
                -10.0 - i as f64,
                length,
                4,
            );
        }
        assert_eq!(shelf.len(), 4, "shelf grew to {}", shelf.len());
        for evicted in 0..16 {
            let candidate = Array1::from(vec![evicted as f64, 0.0]);
            assert!(
                !shelf_holds(&shelf, candidate.view(), -10.0 - evicted as f64, length),
                "oldest entry {evicted} stayed in a full shelf: {shelf:?}"
            );
        }
        for retained in 16..20 {
            let candidate = Array1::from(vec![retained as f64, 0.0]);
            assert!(
                shelf_holds(&shelf, candidate.view(), -10.0 - retained as f64, length),
                "recent entry {retained} was evicted instead of oldest: {shelf:?}"
            );
        }
        // Non-finite inputs or non-positive steps must neither insert nor evict.
        quarantine_geometry(
            &mut shelf,
            Array1::from(vec![f64::NAN, 0.0]),
            -50.0,
            length,
            4,
        );
        quarantine_geometry(
            &mut shelf,
            Array1::from(vec![99.0, 0.0]),
            f64::NAN,
            length,
            4,
        );
        quarantine_geometry(&mut shelf, Array1::from(vec![99.0, 0.0]), -50.0, 0.0, 4);
        assert!(
            shelf_holds(&shelf, Array1::from(vec![16.0, 0.0]).view(), -26.0, length),
            "invalid quarantine input evicted a valid shelf entry: {shelf:?}"
        );
        let mut held_none = Vec::new();
        quarantine_geometry(
            &mut held_none,
            Array1::from(vec![1.0, 0.0]),
            -1.0,
            length,
            0,
        );
        assert!(
            held_none.is_empty(),
            "a capacity of zero stored {}",
            held_none.len()
        );
        let mut funnels = Vec::new();
        quarantine_fingerprint(&mut funnels, Array1::from(vec![1.0, 0.0]), 0.1, 0);
        assert!(
            !tabu_covers(&funnels, Array1::from(vec![1.0, 0.0]).view(), 0.1),
            "zero funnel capacity stored an entry"
        );
        for i in 0..5 {
            quarantine_fingerprint(&mut funnels, Array1::from(vec![i as f64, 0.0]), 0.1, 2);
        }
        assert!(!tabu_covers(
            &funnels,
            Array1::from(vec![2.0, 0.0]).view(),
            0.1
        ));
        assert!(tabu_covers(
            &funnels,
            Array1::from(vec![3.0, 0.0]).view(),
            0.1
        ));
        assert!(tabu_covers(
            &funnels,
            Array1::from(vec![4.0, 0.0]).view(),
            0.1
        ));
        decay_shelves_above(&mut shelf, -28.0, -28.0);
        assert!(
            !shelf_holds(&shelf, Array1::from(vec![16.0, 0.0]).view(), -26.0, length)
                && !shelf_holds(&shelf, Array1::from(vec![17.0, 0.0]).view(), -27.0, length),
            "beaten higher plateaus stayed in place: {shelf:?}"
        );
        assert!(
            shelf_holds(&shelf, Array1::from(vec![18.0, 0.0]).view(), -28.0, length)
                && shelf_holds(&shelf, Array1::from(vec![19.0, 0.0]).view(), -29.0, length),
            "minima at or below the new best were dropped: {shelf:?}"
        );
        // The chain is still on a plateau above the new best. That one
        // stays; a different plateau above the best does not.
        let mut occupied = Vec::new();
        quarantine_geometry(
            &mut occupied,
            Array1::from(vec![0.0, 1.0]),
            -10.0,
            length,
            4,
        );
        quarantine_geometry(
            &mut occupied,
            Array1::from(vec![3.0, 1.0]),
            -12.0,
            length,
            4,
        );
        quarantine_geometry(
            &mut occupied,
            Array1::from(vec![6.0, 1.0]),
            -40.0,
            length,
            4,
        );
        decay_shelves_above(&mut occupied, -30.0, -10.0);
        assert!(
            occupied.iter().any(|(_, energy)| *energy == -10.0),
            "the occupied plateau was dropped: {occupied:?}"
        );
        assert!(
            occupied.iter().all(|(_, energy)| *energy != -12.0),
            "a beaten plateau stayed: {occupied:?}"
        );
        assert!(
            occupied.iter().any(|(_, energy)| *energy == -40.0),
            "a minimum below the new best was dropped: {occupied:?}"
        );
    }

    #[test]
    fn overflow_length_neither_evicts_nor_duplicates_a_shelf() {
        let length = 1.0e-4;
        let mut shelf = Vec::new();
        for i in 16..20 {
            quarantine_geometry(
                &mut shelf,
                Array1::from(vec![i as f64, 0.0]),
                -10.0 - i as f64,
                length,
                4,
            );
        }
        quarantine_geometry(
            &mut shelf,
            Array1::from(vec![19.0, 0.0]),
            -29.0,
            f64::MAX,
            4,
        );
        assert!(
            shelf_holds(&shelf, Array1::from(vec![16.0, 0.0]).view(), -26.0, length),
            "overflowing length evicted the oldest valid entry: {shelf:?}"
        );
        assert_eq!(
            shelf.len(),
            4,
            "overflowing length changed the shelf: {shelf:?}"
        );
        assert_eq!(
            shelf.iter().filter(|(held, _)| held[0] == 19.0).count(),
            1,
            "overflowing length duplicated a held geometry: {shelf:?}"
        );
    }

    #[test]
    fn tabu_covers_rejects_non_finite_or_negative_radius() {
        let tabu = vec![Array1::from(vec![1.0, 2.0])];
        let mismatched = Array1::from(vec![1.0]);
        assert!(!tabu_covers(&tabu, mismatched.view(), f64::INFINITY));
        assert!(!tabu_covers(&tabu, mismatched.view(), f64::NAN));
        assert!(!tabu_covers(&tabu, mismatched.view(), -1.0));
    }

    /// The same distance geometry at a resolved energy gap is a neighbour.
    /// Only arithmetic roundoff belongs to the occupied minimum.
    #[test]
    fn a_matching_fingerprint_does_not_refuse_a_different_energy() {
        let geometry = Array1::from(vec![1.0, 1.2, 1.4, 1.7]);
        let epsilon = 1.0e-4;
        let occupied = -0.3000;
        let neighbour = occupied + 4.2e-3;
        assert!(
            !same_shelf(
                geometry.view(),
                occupied,
                geometry.view(),
                neighbour,
                epsilon
            ),
            "a 4.2 meV neighbour was treated as the occupied shelf"
        );
        assert!(same_shelf(
            geometry.view(),
            occupied,
            geometry.view(),
            occupied + f64::EPSILON,
            epsilon
        ));
        let edge = Array1::from(vec![1.0 + 2.0 * epsilon, 1.2, 1.4, 1.7]);
        let outside = Array1::from(vec![1.0 + 2.01 * epsilon, 1.2, 1.4, 1.7]);
        assert!(same_shelf(
            geometry.view(),
            occupied,
            edge.view(),
            occupied,
            epsilon
        ));
        assert!(!same_shelf(
            geometry.view(),
            occupied,
            outside.view(),
            occupied,
            epsilon
        ));
        assert!(
            !same_shelf(geometry.view(), -1.0e-9, geometry.view(), -3.0e-9, epsilon),
            "near-zero minima wider than STRICT_IMPROVEMENT were conflated"
        );
        assert!(!same_shelf(
            geometry.view(),
            f64::NAN,
            geometry.view(),
            f64::NAN,
            epsilon
        ));
        assert!(!same_shelf(
            geometry.view(),
            occupied,
            geometry.view(),
            occupied,
            f64::MAX
        ));
    }

    /// Distinct quenched minima of a dense pair potential stay outside the
    /// shelf rule. Morse at rho 14, and the six-atom Lennard-Jones hexamer.
    #[test]
    fn a_dense_neighbour_is_not_the_quarantined_shelf() {
        fn distinct_pairs(n: usize, morse_rho: Option<f64>) -> usize {
            let potential = match morse_rho {
                Some(rho) => crate::potentials::PairPotential::morse(n, rho),
                None => crate::potentials::PairPotential::lennard_jones(n),
            };
            let cfg = Config::recommended(n);
            let mut rng = StdRng::seed_from_u64(2000);
            let mut minima = Vec::new();
            for _ in 0..16 {
                let start =
                    random_cluster_in_radius(n, cfg.start_radius(), cfg.min_separation, &mut rng);
                let (_, minimum, _) = crate::methods::warm_lbfgs::WarmLbfgs::default().minimize(
                    start.view(),
                    500,
                    |point| Some(potential.value_and_gradient(point)),
                );
                let energy = potential.value_and_gradient(minimum.view()).0;
                if energy.is_finite() {
                    minima.push((energy, minimum));
                }
            }
            let fingerprint = crate::bias::SortedPairs { n_points: n };
            let epsilon = cfg.escape_epsilon;
            let mut compared = 0usize;
            for i in 0..minima.len() {
                for j in (i + 1)..minima.len() {
                    let (ei, ref xi) = minima[i];
                    let (ej, ref xj) = minima[j];
                    if (ei - ej).abs() <= 1.0e-3 {
                        continue;
                    }
                    compared += 1;
                    let left = fingerprint.describe(xi.view());
                    let right = fingerprint.describe(xj.view());
                    assert!(
                        !same_shelf(left.view(), ei, right.view(), ej, epsilon),
                        "n={n} rho={morse_rho:?} energies {ei} and {ej} were one shelf"
                    );
                }
            }
            // A perturbed copy of the first minimum quenches back onto it.
            if let Some((energy, state)) = minima.first() {
                let mut nudged = state.clone();
                if let Some(coord) = nudged.first_mut() {
                    *coord += 1.0e-4;
                }
                let (_, again, _) = crate::methods::warm_lbfgs::WarmLbfgs::default().minimize(
                    nudged.view(),
                    500,
                    |point| Some(potential.value_and_gradient(point)),
                );
                let again_energy = potential.value_and_gradient(again.view()).0;
                let left = fingerprint.describe(state.view());
                let right = fingerprint.describe(again.view());
                assert!(
                    same_shelf(left.view(), *energy, right.view(), again_energy, epsilon),
                    "a re-quench left the shelf rule: {energy} vs {again_energy}"
                );
            }
            compared
        }
        let morse = distinct_pairs(7, Some(14.0));
        let hexamer = distinct_pairs(6, None);
        assert!(
            morse >= 1 && hexamer >= 1,
            "Morse rho=14 compared {morse} pairs, hexamer {hexamer}"
        );
    }

    /// The stall redraw that lands on the quarantined well is not a leave.
    /// Counting it would clear the stall and take the same redraw again.
    #[test]
    fn a_restart_onto_the_shelf_is_not_a_leave() {
        let n = 4;
        let mut cfg = Config::recommended(n);
        cfg.restart_patience = 1_000_000;
        cfg.escape_stall_patience = 2;
        cfg.escape_stall_factor = 0.0;
        cfg.escape_on_stall = false;
        cfg.restart_on_stall = true;
        cfg.relax_steps = 80;
        cfg.screen_steps = 1;
        cfg.max_hops = Some(8);
        cfg.continuous_symmetry = ContinuousSymmetry::Off;
        cfg.orbit_complete_on_new = false;
        cfg.energy_lattice = false;
        cfg.surfaces.clear();
        cfg.symmetrise_on_stall = false;
        cfg.trail_on_stall = false;
        cfg.return_screen = false;
        let target = Array1::from(vec![
            0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.6, 1.0, 0.0, 0.6, 0.4, 0.9,
        ]);
        let mut rng = StdRng::seed_from_u64(2000);
        let mut ledger = Ledger::new(8_000);
        let mut relax =
            |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| well_relax(&target, led, x, steps);
        let out = run_with_gradient(&cfg, target.view(), &mut ledger, &mut relax, None, &mut rng)
            .expect("finite start");
        assert!(
            out.tabu.0 >= 1,
            "the stall never quarantined the well: {:?}",
            out.tabu
        );
        assert_eq!(
            out.restarts, 0,
            "landing back on the shelf was counted as a restart"
        );
        assert!(
            out.tabu.1 >= 1,
            "the redraw onto the shelf was adopted: {:?}",
            out.tabu
        );
    }

    #[test]
    fn a_stall_jump_does_not_reuse_the_pre_jump_stuck_flag() {
        let n = 4;
        let target = Array1::from(vec![
            0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.6, 1.0, 0.0, 0.6, 0.4, 0.9,
        ]);
        let mut cfg = Config::recommended(n);
        cfg.restart_patience = 1_000_000;
        cfg.escape_stall_patience = 2;
        cfg.escape_stall_factor = 0.0;
        cfg.escape_on_stall = false;
        cfg.restart_on_stall = false;
        cfg.jump_on_stall = true;
        cfg.jump_patience = cfg.escape_stall_patience;
        cfg.jump_steps = 1;
        cfg.relax_steps = 80;
        cfg.screen_steps = 1;
        cfg.max_hops = Some(8);
        cfg.continuous_symmetry = ContinuousSymmetry::Off;
        cfg.orbit_complete_on_new = false;
        cfg.energy_lattice = false;
        cfg.surfaces.clear();
        cfg.symmetrise_on_stall = false;
        cfg.trail_on_stall = false;
        cfg.return_screen = false;
        let mut rng = StdRng::seed_from_u64(2000);
        let mut ledger = Ledger::new(20_000);
        let mut relax =
            |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| well_relax(&target, led, x, steps);
        STUCK_AFTER_JUMP.with(|value| value.set(None));
        let out = run_with_gradient(&cfg, target.view(), &mut ledger, &mut relax, None, &mut rng)
            .expect("finite start");
        assert!(out.jumps > 0, "the stall jump did not run");
        assert_eq!(
            STUCK_AFTER_JUMP.with(std::cell::Cell::get),
            Some(false),
            "the jump left the pre-jump stuck flag set"
        );
    }

    #[test]
    fn probe_trail_arm_bouncing_onto_shelf_scores_zero_and_adopts() {
        let n = 4;
        let start = Array1::from(vec![
            0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.6, 1.0, 0.0, 0.6, 0.4, 0.9,
        ]);
        let target = Array1::from(vec![
            0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.6, 1.0, 0.0, 0.6, 0.4, 0.9,
        ]);
        let mut cfg = Config::recommended(n);
        cfg.restart_patience = 1_000_000;
        cfg.escape_stall_patience = 2;
        cfg.escape_stall_factor = 0.0;
        cfg.escape_on_stall = true;
        cfg.trail_on_stall = true;
        cfg.restart_on_stall = false;
        cfg.relax_steps = 80;
        cfg.screen_steps = 1;
        cfg.max_hops = Some(10);
        cfg.continuous_symmetry = ContinuousSymmetry::Off;
        cfg.orbit_complete_on_new = false;
        cfg.energy_lattice = false;
        cfg.surfaces.clear();
        cfg.symmetrise_on_stall = false;
        cfg.return_screen = false;

        let mut call = 0usize;
        let mut rng = StdRng::seed_from_u64(2000);
        let mut ledger = Ledger::new(20_000);
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            let before = led.spent();
            if steps > 1 {
                call += 1;
            }
            let (well, offset) = if call == 1 && steps > 1 {
                (&start, -0.5)
            } else {
                (&target, -1.0)
            };
            let mut cur = x.to_owned();
            for _ in 0..steps {
                if !led.charge() {
                    break;
                }
                cur = well + &((&cur - well) * 0.85);
            }
            let d = &cur - well;
            let e = offset + d.iter().map(|v| v * v).sum::<f64>();
            if steps > 1 {
                led.record_quench_boundary(before, e, cur.clone(), Some(2.0 * d));
            }
            (e, cur)
        };
        HOME_STALL_CLOCKS.with(|values| values.borrow_mut().clear());
        let out = run_with_gradient(&cfg, start.view(), &mut ledger, &mut relax, None, &mut rng)
            .expect("finite start");
        let trail_adoptions: Vec<_> = out
            .accepted_transitions
            .iter()
            .filter(|transition| transition.action == "stall-trail" && transition.adopted)
            .collect();
        assert!(
            trail_adoptions.is_empty(),
            "stall-trail bounced onto the quarantined shelf and was adopted: {trail_adoptions:?}"
        );
        assert_eq!(
            (out.stall_escapes, out.trail_escapes, out.stall_escape_gain),
            (0, 0, 0.0),
            "a shelf return polluted stall escape statistics"
        );
        assert!(
            out.tabu.1 >= 1,
            "the trail shelf return was not recorded as a tabu hit: {:?}",
            out.tabu
        );
        assert!(
            HOME_STALL_CLOCKS.with(|values| {
                let values = values.borrow();
                values.iter().any(|(arm, landed_home, before, after)| {
                    *arm == "trail" && *landed_home && *before > 0 && before == after
                })
            }),
            "the trail shelf return did not preserve the stall clock"
        );
    }

    #[test]
    fn a_failed_climb_is_accounted_as_a_non_leave() {
        let n = 4;
        let shelf = Array1::from(vec![
            5.0, 0.0, 0.0, 6.2, 0.0, 0.0, 5.6, 1.0, 0.0, 5.6, 0.4, 0.9,
        ]);
        let restart = Array1::from(vec![
            0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.6, 1.0, 0.0, 0.6, 0.4, 0.9,
        ]);
        let mut cfg = Config::recommended(n);
        cfg.restart_patience = 1_000_000;
        cfg.escape_stall_patience = 2;
        cfg.escape_stall_factor = 0.0;
        cfg.escape_on_stall = true;
        cfg.trail_on_stall = false;
        cfg.restart_on_stall = true;
        cfg.relax_steps = 80;
        cfg.screen_steps = 1;
        cfg.max_hops = Some(8);
        cfg.continuous_symmetry = ContinuousSymmetry::Off;
        cfg.orbit_complete_on_new = false;
        cfg.energy_lattice = false;
        cfg.surfaces.clear();
        cfg.symmetrise_on_stall = false;
        cfg.return_screen = false;

        let mut rng = StdRng::seed_from_u64(2000);
        let mut ledger = Ledger::new(20_000);
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            let before = led.spent();
            let (well, offset) = if steps > 1 && x[0] < 2.0 {
                (&restart, -9.0)
            } else {
                (&shelf, -10.0)
            };
            let mut cur = x.to_owned();
            for _ in 0..steps {
                if !led.charge() {
                    break;
                }
                cur = well + &((&cur - well) * 0.85);
            }
            let d = &cur - well;
            let e = offset + d.iter().map(|value| value * value).sum::<f64>();
            if steps > 1 {
                led.record_quench_boundary(before, e, cur.clone(), Some(2.0 * d));
            }
            (e, cur)
        };
        let mut grad = |led: &mut Ledger, point: ArrayView1<f64>| {
            if !led.charge() {
                return None;
            }
            let near_minimum = [&shelf, &restart].iter().any(|minimum| {
                point
                    .iter()
                    .zip(minimum.iter())
                    .map(|(left, right)| (left - right) * (left - right))
                    .sum::<f64>()
                    .sqrt()
                    < 1.0e-5
            });
            near_minimum.then(|| Array1::zeros(point.len()))
        };
        let out = run_with_gradient(
            &cfg,
            shelf.view(),
            &mut ledger,
            &mut relax,
            Some(&mut grad),
            &mut rng,
        )
        .expect("finite start");
        assert!(out.stall_non_leaves >= 1);
    }

    #[test]
    fn a_climb_onto_the_shelf_uses_the_already_cleared_clock() {
        let n = 4;
        let shelf = Array1::from(vec![
            0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.6, 1.0, 0.0, 0.6, 0.4, 0.9,
        ]);
        let mut cfg = Config::recommended(n);
        cfg.restart_patience = 1_000_000;
        cfg.escape_stall_patience = 2;
        cfg.escape_stall_factor = 0.0;
        cfg.escape_on_stall = true;
        cfg.restart_on_stall = false;
        cfg.trail_on_stall = false;
        cfg.relax_steps = 80;
        cfg.screen_steps = 1;
        cfg.max_hops = Some(8);
        cfg.continuous_symmetry = ContinuousSymmetry::Off;
        cfg.orbit_complete_on_new = false;
        cfg.energy_lattice = false;
        cfg.surfaces.clear();
        cfg.symmetrise_on_stall = false;
        cfg.return_screen = false;
        let mut relax = |led: &mut Ledger, _x: ArrayView1<f64>, steps: usize| {
            let before = led.spent();
            for _ in 0..steps {
                if !led.charge() {
                    break;
                }
            }
            let energy = -1.0;
            if steps > 1 {
                led.record_quench_boundary(
                    before,
                    energy,
                    shelf.clone(),
                    Some(Array1::zeros(shelf.len())),
                );
            }
            (energy, shelf.clone())
        };
        let mut gradient = |led: &mut Ledger, point: ArrayView1<f64>| {
            if !led.charge() {
                return None;
            }
            let mut values = &point - &shelf;
            values[0] = -values[0];
            Some(values)
        };
        let mut rng = StdRng::seed_from_u64(2000);
        let mut ledger = Ledger::new(20_000);
        HOME_STALL_CLOCKS.with(|values| values.borrow_mut().clear());
        let out = run_with_gradient(
            &cfg,
            shelf.view(),
            &mut ledger,
            &mut relax,
            Some(&mut gradient),
            &mut rng,
        )
        .expect("finite start");
        assert!(out.soft_escapes > 0, "the saddle climb did not run");
        assert!(
            HOME_STALL_CLOCKS.with(|values| {
                let values = values.borrow();
                values.iter().any(|(arm, landed_home, before, after)| {
                    *arm == "climb" && *landed_home && *before == 0 && *after == 0
                })
            }),
            "a climb onto the shelf changed the already cleared stall clock"
        );
    }

    #[test]
    fn stall_draw_uses_non_leave_evidence() {
        let arms = ["trail", "climb", "restart"];
        let mut allocator = crate::allocate::DepthAllocator::new(arms.len());
        allocator.update(0, -1.0);
        allocator.update(2, -2.0);
        let non_leaves = [0, arms.len(), 0];
        let runnable = [true; 3];
        let mut actual_rng = StdRng::seed_from_u64(41);
        let mut expected_rng = actual_rng.clone();
        for _ in &arms {
            let actual =
                select_stall_arm(&arms, &allocator, &non_leaves, true, true, &mut actual_rng);
            let expected = allocator.select_leaving(&non_leaves, &runnable, &mut expected_rng);
            assert_eq!(actual, Some(expected));
        }
    }

    #[test]
    fn stall_draw_excludes_arms_without_prerequisites() {
        let arms = ["trail", "climb", "restart"];
        let allocator = crate::allocate::DepthAllocator::new(arms.len());
        let non_leaves = [0; 3];
        for seed in 0..arms.len() as u64 {
            let mut rng = StdRng::seed_from_u64(seed);
            assert_eq!(
                select_stall_arm(&arms, &allocator, &non_leaves, false, false, &mut rng,),
                Some(2)
            );
        }
    }

    /// Replica exchange parks the shelf with the rung that filled it.
    /// The rung that has not stalled there can still accept that geometry.
    /// The hop stall stays past the run, so the wide funnel tabu is empty
    /// and only the per-rung shelf can refuse the well.
    #[test]
    fn a_rung_does_not_inherit_another_rungs_shelf() {
        let n = 4;
        let mut cfg = Config::recommended(n);
        cfg.replicas = 2;
        cfg.swap_period = 4;
        cfg.ladder_pilot = 4;
        cfg.restart_patience = 50;
        cfg.escape_stall_patience = 1_000_000;
        cfg.escape_on_stall = true;
        cfg.restart_on_stall = false;
        cfg.relax_steps = 80;
        cfg.screen_steps = 1;
        cfg.max_hops = Some(16);
        cfg.continuous_symmetry = ContinuousSymmetry::Off;
        cfg.orbit_complete_on_new = false;
        cfg.energy_lattice = false;
        cfg.surfaces.clear();
        cfg.symmetrise_on_stall = false;
        cfg.trail_on_stall = false;
        cfg.return_screen = false;
        let target = Array1::from(vec![
            0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.6, 1.0, 0.0, 0.6, 0.4, 0.9,
        ]);
        let mut rng = StdRng::seed_from_u64(2000);
        let mut ledger = Ledger::new(20_000);
        let mut relax =
            |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| well_relax(&target, led, x, steps);
        RUNG_SHELF_HANDOFF.with(|record| *record.borrow_mut() = None);
        let out = run_with_gradient(&cfg, target.view(), &mut ledger, &mut relax, None, &mut rng)
            .expect("finite start");
        assert!(
            out.tabu.0 >= 1,
            "no rung quarantined the well: {:?}",
            out.tabu
        );
        let late = out
            .accepted_transitions
            .iter()
            .filter(|step| step.hop >= 4 && step.to_energy < 1e-6 && step.adopted)
            .count();
        assert!(
            late >= 1,
            "the second rung never accepted the well after a shelf was recorded: \
             {} accepts, swaps {}, tabu {:?}",
            out.accepted_transitions.len(),
            out.swaps_tried,
            out.tabu
        );
    }

    #[test]
    fn a_second_rung_can_land_on_the_first_rungs_shelf_geometry() {
        let n = 4;
        let target = Array1::from(vec![
            0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.6, 1.0, 0.0, 0.6, 0.4, 0.9,
        ]);
        let mut cfg = Config::recommended(n);
        cfg.replicas = 2;
        cfg.swap_period = 4;
        cfg.ladder_pilot = 4;
        cfg.restart_patience = 50;
        cfg.escape_stall_patience = 1_000_000;
        cfg.escape_on_stall = true;
        cfg.restart_on_stall = false;
        cfg.relax_steps = 80;
        cfg.screen_steps = 1;
        cfg.max_hops = Some(6);
        cfg.continuous_symmetry = ContinuousSymmetry::Off;
        cfg.orbit_complete_on_new = false;
        cfg.energy_lattice = false;
        cfg.surfaces.clear();
        cfg.symmetrise_on_stall = false;
        cfg.trail_on_stall = false;
        cfg.return_screen = false;
        let mut rng = StdRng::seed_from_u64(2000);
        let mut ledger = Ledger::new(20_000);
        let mut relax =
            |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| well_relax(&target, led, x, steps);
        RUNG_SHELF_HANDOFF.with(|record| *record.borrow_mut() = None);
        let out = run_with_gradient(&cfg, target.view(), &mut ledger, &mut relax, None, &mut rng)
            .expect("finite start");
        assert!(
            out.tabu.0 > 0,
            "the first rung did not create the shelf under test"
        );
        assert_eq!(
            RUNG_SHELF_HANDOFF.with(|record| {
                record
                    .borrow()
                    .as_ref()
                    .map(|(_, source_was_emptied, landing_matches)| {
                        (*source_was_emptied, *landing_matches)
                    })
            }),
            Some((true, true)),
            "the shelf was not moved before the second rung landed on its geometry"
        );
        assert!(
            out.accepted_transitions
                .iter()
                .any(|step| step.hop >= cfg.swap_period && step.adopted),
            "the second rung inherited the first rung's shelf"
        );
    }

    /// A zero tabu capacity stores nothing and vetoes nothing across both
    /// the call-plateau redraw and the hop-stall responses.
    #[test]
    fn zero_tabu_capacity_stores_and_refuses_nothing() {
        let n = 4;
        let target = Array1::from(vec![
            0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.6, 1.0, 0.0, 0.6, 0.4, 0.9,
        ]);
        for call_plateau in [true, false] {
            let mut cfg = Config::recommended(n);
            cfg.tabu_on_stall = true;
            cfg.tabu_capacity = 0;
            cfg.escape_on_stall = false;
            cfg.restart_on_stall = true;
            cfg.restart_patience = if call_plateau { 30 } else { 1_000_000 };
            cfg.escape_stall_patience = if call_plateau { 1_000_000 } else { 2 };
            cfg.escape_stall_factor = 0.0;
            cfg.relax_steps = 80;
            cfg.screen_steps = 1;
            cfg.max_hops = Some(10);
            cfg.continuous_symmetry = ContinuousSymmetry::Off;
            cfg.orbit_complete_on_new = false;
            cfg.energy_lattice = false;
            cfg.surfaces.clear();
            cfg.symmetrise_on_stall = false;
            cfg.trail_on_stall = false;
            cfg.return_screen = false;
            let mut rng = StdRng::seed_from_u64(2000);
            let mut ledger = Ledger::new(8_000);
            let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
                well_relax(&target, led, x, steps)
            };
            let out =
                run_with_gradient(&cfg, target.view(), &mut ledger, &mut relax, None, &mut rng)
                    .expect("finite start");
            assert_eq!(
                out.tabu,
                (0, 0),
                "call_plateau={call_plateau} recorded {:?}",
                out.tabu
            );
        }
    }

    /// Ending while a clean rung is active still reports a parked rung's
    /// quarantined shelf, and a lower global minimum found on the active
    /// rung drops beaten higher shelves on parked rungs before reporting.
    #[test]
    fn a_parked_rungs_shelf_is_counted_and_decays_below_a_new_best() {
        let n = 4;
        let target = Array1::from(vec![
            0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.6, 1.0, 0.0, 0.6, 0.4, 0.9,
        ]);
        let mut cfg = Config::recommended(n);
        cfg.replicas = 2;
        cfg.swap_period = 4;
        cfg.ladder_pilot = 4;
        cfg.restart_patience = 50;
        cfg.escape_stall_patience = 1_000_000;
        cfg.escape_on_stall = true;
        cfg.restart_on_stall = false;
        cfg.relax_steps = 80;
        cfg.screen_steps = 1;
        // Stops at hop 6 while rung 0 (which stalled in hops 1..4) is parked
        // and rung 1 (empty shelf) is active.
        cfg.max_hops = Some(6);
        cfg.continuous_symmetry = ContinuousSymmetry::Off;
        cfg.orbit_complete_on_new = false;
        cfg.energy_lattice = false;
        cfg.surfaces.clear();
        cfg.symmetrise_on_stall = false;
        cfg.trail_on_stall = false;
        cfg.return_screen = false;
        let mut rng = StdRng::seed_from_u64(2000);
        let mut ledger = Ledger::new(20_000);
        let mut relax =
            |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| well_relax(&target, led, x, steps);
        let out = run_with_gradient(&cfg, target.view(), &mut ledger, &mut relax, None, &mut rng)
            .expect("finite start");
        assert!(
            out.tabu.0 >= 1,
            "parked rung's shelf was omitted from Outcome::tabu: {:?}",
            out.tabu
        );

        // Rung 0 quarantines `target` (-1.0), hops uphill onto `mid` (-0.5)
        // without lowering `ledger.best`, and parks with `-1.0` still on its
        // shelf; rung 1 then reaches `deep` (-5.0) before the run stops with
        // rung 0 still parked on `-0.5`. Rung 0's beaten `-1.0` shelf must
        // decay while parked.
        let mut mid = target.clone();
        mid[0] += 0.35;
        let mut deep = target.clone();
        deep[0] += 0.75;
        let run_staged = |max_hops: usize| {
            let mut stage_cfg = cfg.clone();
            stage_cfg.max_hops = Some(max_hops);
            stage_cfg.restart_patience = 120;
            stage_cfg.temperature = 100.0;
            stage_cfg.bayes_screen = false;
            stage_cfg.screen_margin = f64::INFINITY;
            let mut quench_calls = 0usize;
            let mut rng = StdRng::seed_from_u64(2000);
            let mut ledger = Ledger::new(20_000);
            let mut staged_relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
                let before = led.spent();
                if steps > 1 {
                    quench_calls += 1;
                }
                let (well, offset) = if steps <= 1 {
                    (&target, -1.0)
                } else {
                    match quench_calls {
                        1 | 3..=5 => (&target, -1.0),
                        2 | 6 => (&mid, -0.5),
                        _ => (&deep, -5.0),
                    }
                };
                let mut cur = x.to_owned();
                for _ in 0..steps {
                    if !led.charge() {
                        break;
                    }
                    cur = well + &((&cur - well) * 0.85);
                }
                let d = &cur - well;
                let e = offset + d.iter().map(|v| v * v).sum::<f64>();
                if steps > 1 {
                    led.record_quench_boundary(before, e, cur.clone(), Some(2.0 * d));
                }
                (e, cur)
            };
            run_with_gradient(
                &stage_cfg,
                target.view(),
                &mut ledger,
                &mut staged_relax,
                None,
                &mut rng,
            )
            .expect("finite start")
        };
        let before_deep = run_staged(4);
        assert_eq!(
            before_deep.tabu.0, 1,
            "rung 0 did not carry its -1.0 shelf into parked_shelves at hop 4: {:?}",
            before_deep.tabu
        );
        let after_deep = run_staged(6);
        assert!(
            after_deep.best < -4.9,
            "deep minimum was not recorded: {}",
            after_deep.best
        );
        // The leave still runs after this new lowest, so the active rung
        // quarantines the minimum it is standing on. The parked rung's
        // beaten shelf has to be gone. A count of zero would hide that
        // quarantine, and a beaten shelf left beside the new minimum would
        // be a second entry above the best.
        let (active, parked) = last_shelf_energies();
        assert!(
            parked.iter().all(|shelf| shelf.is_empty()),
            "beaten shelf on a parked rung survived a new lowest minimum: {parked:?}"
        );
        assert!(
            !active.is_empty()
                && active
                    .iter()
                    .all(|energy| *energy <= after_deep.best + 1e-8),
            "the shelf above the new lowest was not the minimum the chain is standing on: {active:?}"
        );
        assert_eq!(
            after_deep.tabu.0,
            active.len() + parked.iter().map(Vec::len).sum::<usize>(),
            "Outcome::tabu dropped a shelf the decay report still holds: {:?}",
            after_deep.tabu
        );
    }

    /// When both climb and restart are active stall arms, a restart that
    /// quenches back onto the quarantined shelf scores no leave depth and
    /// does not starve a climb that leaves uphill.
    #[test]
    fn a_shelf_returning_restart_does_not_outscore_an_uphill_climb() {
        let n = 4;
        // Shift the ladder far from the origin so recentred random restarts
        // (`x[0] ≈ 0`, `u < -2.0`) always fall back into the `u = 0` shelf,
        // while saddle climbs step along uphill minima at `u = 0.4 * k`.
        let shelf_min = Array1::from(vec![
            5.0, 0.0, 0.0, 6.2, 0.0, 0.0, 5.6, 1.0, 0.0, 5.6, 0.4, 0.9,
        ]);
        let period = 0.4_f64;
        let omega = std::f64::consts::TAU / period;
        let eval = |point: ArrayView1<f64>| -> (f64, Array1<f64>) {
            let u = point[0] - shelf_min[0];
            let f = 0.05 * u * u + 0.15 * (1.0 - (omega * u).cos());
            let df = 0.10 * u + 0.15 * omega * (omega * u).sin();
            let mut grad = Array1::zeros(point.len());
            grad[0] = df;
            let mut perp = 0.0;
            for i in 1..point.len() {
                let d = point[i] - shelf_min[i];
                perp += 50.0 * d * d;
                grad[i] = 100.0 * d;
            }
            (-10.0 + f + perp, grad)
        };
        let mut cfg = Config::recommended(n);
        cfg.merge_radius = 0.05;
        cfg.restart_patience = 1_000_000;
        cfg.escape_stall_patience = 2;
        cfg.escape_stall_factor = 0.0;
        cfg.escape_on_stall = true;
        cfg.restart_on_stall = true;
        cfg.trail_on_stall = false;
        cfg.symmetrise_on_stall = false;
        cfg.continuous_symmetry = ContinuousSymmetry::Off;
        cfg.orbit_complete_on_new = false;
        cfg.energy_lattice = false;
        cfg.surfaces.clear();
        cfg.return_screen = false;
        cfg.relax_steps = 80;
        cfg.screen_steps = 1;
        cfg.max_hops = Some(45);
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            let before = led.spent();
            let u = x[0] - shelf_min[0];
            let mut well = shelf_min.clone();
            // Random restarts sit near the origin (`u < -2.0`) and fall into
            // the `u = 0` shelf; local hops stay in the current cell; climbs
            // across `u = (k + 0.5) * 0.4` settle into the next uphill cell.
            if steps > 1 && u > -2.0 {
                let cell = (u / period).round();
                well[0] += cell * period;
            }
            let mut cur = x.to_owned();
            for _ in 0..steps {
                if !led.charge() {
                    break;
                }
                cur = &well + &((&cur - &well) * 0.85);
            }
            let (e, g) = eval(cur.view());
            if steps > 1 {
                led.record_quench_boundary(before, e, cur.clone(), Some(g));
            }
            (e, cur)
        };
        let mut grad = |led: &mut Ledger, point: ArrayView1<f64>| {
            if !led.charge() {
                return None;
            }
            Some(eval(point).1)
        };
        let mut rng = StdRng::seed_from_u64(2000);
        let mut ledger = Ledger::new(40_000);
        let out = run_with_gradient(
            &cfg,
            shelf_min.view(),
            &mut ledger,
            &mut relax,
            Some(&mut grad),
            &mut rng,
        )
        .expect("finite start");
        assert_eq!(
            out.restarts, 0,
            "restarts onto the shelf were adopted: {:?}",
            out.tabu
        );
        assert!(
            out.stall_escapes >= 4,
            "shelf-returning restarts starved uphill climbs: escapes {}, tabu {:?}",
            out.stall_escapes,
            out.tabu
        );
    }

    /// Two chains over one history: the second pays deposits for the visits
    /// the first made, and both report their observations. A chain alone
    /// pays nothing on anyone's behalf, and one well is one identity.
    #[test]
    fn a_shared_history_pays_deposits_for_the_other_chains_visits() {
        use crate::descriptor_space::{DescriptorGeometry, universal_descriptor_space};
        use crate::methods::minima_hopping::{
            HistoryHook, HistoryMembership, MinimumHistory, SerializedWitness, SharedMinimumHistory,
        };
        use crate::pes_exploration::StructureContext;
        use std::sync::Mutex;

        let n = 4;
        let mut cfg = Config::for_cluster(n);
        cfg.max_hops = Some(40);
        cfg.screen_steps = 1;
        // Enough contraction that the certified gradient meets the record
        // tolerance, which is what makes a quench observable.
        cfg.relax_steps = 120;
        cfg.screen_margin = f64::INFINITY;
        cfg.return_screen = false;
        cfg.shared_deposits = 8;
        let target = Array1::from(vec![
            1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0,
        ]);
        let descriptor = universal_descriptor_space(DescriptorGeometry::finite(1.0).unwrap());
        let context = StructureContext::new(Some(vec![18; n]), None, Some("well".into()));
        let witness = SerializedWitness(Mutex::new(|l: ArrayView1<f64>, r: ArrayView1<f64>| {
            l.iter()
                .zip(r.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt()
                < 0.5
        }));
        let history = Mutex::new(MinimumHistory::new(10.0).unwrap());
        let mut rng = StdRng::seed_from_u64(7);
        let start = random_cluster(n, 0.7, cfg.min_separation, &mut rng);
        let run = |seed: u64, hook: &mut dyn HistoryHook| {
            let mut ledger = Ledger::new(12_000);
            let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
                well_relax(&target, led, x, steps)
            };
            let mut grad = |led: &mut Ledger, x: ArrayView1<f64>| -> Option<Array1<f64>> {
                led.charge().then(|| 2.0 * (&x - &target))
            };
            let mut rng = StdRng::seed_from_u64(seed);
            let mut checkpoint = |_: ChainCheckpoint<'_>| CheckpointAction::Continue;
            run_with_history_at_checkpoints(
                &cfg,
                start.view(),
                &mut ledger,
                &mut relax,
                Some(&mut grad),
                None,
                Some(hook),
                &mut rng,
                500,
                &mut checkpoint,
            )
        };
        let mut first = SharedMinimumHistory::new(
            &history,
            &descriptor,
            context.clone(),
            &witness,
            HistoryMembership::Accepted,
        );
        let out1 = run(1, &mut first).expect("finite start");
        assert!(
            out1.history_visits.0 > 0,
            "the first chain reported nothing"
        );
        assert_eq!(
            out1.shared_deposits, 0,
            "alone, nothing is paid on another chain's behalf"
        );
        let prior = history.lock().unwrap().total_visits();
        let mut second = SharedMinimumHistory::new(
            &history,
            &descriptor,
            context,
            &witness,
            HistoryMembership::Accepted,
        );
        let out2 = run(2, &mut second).expect("finite start");
        assert!(
            out2.history_visits.0 > 0,
            "the second chain reported nothing"
        );
        assert!(
            out2.shared_deposits > 0,
            "the second chain paid nothing for {prior} prior visits"
        );
        assert_eq!(
            history.lock().unwrap().minimum_count(),
            1,
            "one well is one identity"
        );
    }

    #[test]
    fn separated_groups_clear_the_overlap_rule_without_stretching_a_bond() {
        let mut x = Array1::from(vec![
            0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0, 0.10, 0.0, 0.0, 1.06, 0.0, 0.0, -0.14,
            0.93, 0.0,
        ]);
        let groups = vec![vec![0, 1, 2], vec![3, 4, 5]];
        let bond = |state: &Array1<f64>| {
            let dx = state[3] - state[0];
            let dy = state[4] - state[1];
            let dz = state[5] - state[2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        };
        let before = bond(&x);
        assert!(min_pair_distance(x.view()) < OVERLAP_SEPARATION);
        assert!(separate_to_overlap_rule(
            &mut x,
            Some(&groups),
            OVERLAP_SEPARATION,
            None
        ));
        assert!(min_pair_distance(x.view()) >= OVERLAP_SEPARATION);
        assert!((bond(&x) - before).abs() < 1.0e-9);
    }

    #[test]
    fn recognition_does_not_count_a_peer_well_as_known_escape() {
        use crate::descriptor_space::{DescriptorGeometry, universal_descriptor_space};
        use crate::methods::minima_hopping::{
            HistoryHook, HistoryMembership, MinimumHistory, SerializedWitness, SharedMinimumHistory,
        };
        use crate::pes_exploration::StructureContext;
        use std::sync::Mutex;

        let n = 4;
        let mut cfg = Config::for_cluster(n);
        cfg.max_hops = Some(20);
        cfg.screen_steps = 1;
        cfg.relax_steps = 120;
        cfg.screen_margin = f64::INFINITY;
        cfg.return_screen = false;
        cfg.minima_hopping = true;
        cfg.shared_deposits = 0;
        cfg.shared_visit_policy = SharedVisitPolicy::Recognition;
        let target = Array1::from(vec![
            1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0,
        ]);
        let descriptor = universal_descriptor_space(DescriptorGeometry::finite(1.0).unwrap());
        let context = StructureContext::new(Some(vec![18; n]), None, Some("well".into()));
        let witness = SerializedWitness(Mutex::new(|l: ArrayView1<f64>, r: ArrayView1<f64>| {
            l.iter()
                .zip(r.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt()
                < 0.5
        }));
        let history = Mutex::new(MinimumHistory::new(10.0).unwrap());
        let mut rng = StdRng::seed_from_u64(7);
        let start = random_cluster(n, 0.7, cfg.min_separation, &mut rng);
        let run = |seed: u64, hook: &mut dyn HistoryHook| {
            let mut ledger = Ledger::new(12_000);
            let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
                well_relax(&target, led, x, steps)
            };
            let mut grad = |led: &mut Ledger, x: ArrayView1<f64>| -> Option<Array1<f64>> {
                led.charge().then(|| 2.0 * (&x - &target))
            };
            let mut rng = StdRng::seed_from_u64(seed);
            let mut checkpoint = |_: ChainCheckpoint<'_>| CheckpointAction::Continue;
            run_with_history_at_checkpoints(
                &cfg,
                start.view(),
                &mut ledger,
                &mut relax,
                Some(&mut grad),
                None,
                Some(hook),
                &mut rng,
                500,
                &mut checkpoint,
            )
        };
        let mut first = SharedMinimumHistory::new(
            &history,
            &descriptor,
            context.clone(),
            &witness,
            HistoryMembership::Accepted,
        );
        let _ = run(1, &mut first).expect("finite start");
        let mut second = SharedMinimumHistory::new(
            &history,
            &descriptor,
            context,
            &witness,
            HistoryMembership::Accepted,
        );
        let out2 = run(2, &mut second).expect("finite start");
        assert_eq!(
            out2.visit_counts.1, 0,
            "recognition must not inherit the peer well as known: {:?}",
            out2.visit_counts
        );
        assert_eq!(out2.shared_deposits, 0);
        assert_eq!(second.cost().1, 0, "no certified quench was refused");
    }

    #[test]
    fn recognition_refunds_a_second_descent_into_the_same_well() {
        let n = 4;
        let mut cfg = Config::for_cluster(n);
        cfg.max_hops = Some(6);
        cfg.screen_steps = 1;
        cfg.relax_steps = 80;
        cfg.screen_margin = f64::INFINITY;
        cfg.return_screen = false;
        cfg.merge_radius = 1.0e3;
        cfg.shared_visit_policy = SharedVisitPolicy::Recognition;
        let target = Array1::from(vec![
            1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0,
        ]);
        let mut full = 0usize;
        let mut screen = 0usize;
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            if steps >= 80 {
                full += 1;
            } else {
                screen += 1;
            }
            well_relax(&target, led, x, steps)
        };
        let mut rng = StdRng::seed_from_u64(7);
        let start = random_cluster(n, 0.7, cfg.min_separation, &mut rng);
        let mut ledger = Ledger::new(8_000);
        let _ = run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("finite start");
        assert!(full >= 1, "the first descent must certify the well");
        assert!(
            full < 6,
            "later descents into the same well must stand in: full={full} screen={screen}"
        );
    }

    #[test]
    fn overlapping_quench_is_not_recorded_or_reported_as_an_improvement() {
        let mut cfg = Config::for_cluster(2);
        cfg.species = Some(vec![29, 1]);
        cfg.max_hops = Some(1);
        cfg.screen_steps = 1;
        cfg.relax_steps = 1;
        cfg.screen_margin = f64::INFINITY;
        cfg.return_screen = false;

        let start = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let overlap = Array1::zeros(6);
        let mut calls = 0usize;
        let mut relax = |ledger: &mut Ledger, _x: ArrayView1<f64>, _steps: usize| {
            assert!(ledger.charge());
            calls += 1;
            if calls == 1 {
                (0.0, start.clone())
            } else {
                (-298_303.448_809, overlap.clone())
            }
        };
        let mut ledger = Ledger::new(16);
        let mut rng = StdRng::seed_from_u64(41);
        let out = run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("finite start");

        assert_eq!(ledger.best, 0.0);
        assert_eq!(out.best, 0.0);
        assert!(
            out.improvements
                .iter()
                .all(|(_, _, _, energy)| *energy > -1_000.0),
            "overlap catastrophe entered the trace: {:?}",
            out.improvements
        );
    }

    #[test]
    fn unconverged_initial_quench_is_not_a_reported_minimum() {
        let mut cfg = Config::for_cluster(2);
        cfg.max_hops = Some(1);
        let start = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let mut relax = |ledger: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
            assert!(ledger.charge());
            (-10.0, x.to_owned())
        };
        let mut grad = |_ledger: &mut Ledger, x: ArrayView1<f64>| Some(Array1::ones(x.len()));
        let mut ledger = Ledger::new(1);
        let mut rng = StdRng::seed_from_u64(43);

        let out = run_with_gradient(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            Some(&mut grad),
            &mut rng,
        )
        .expect("finite start");

        assert!(out.best.is_infinite());
        assert!(out.best_state.is_none());
        assert!(out.improvements.is_empty());
    }

    #[test]
    fn unavailable_initial_gradient_is_not_validation() {
        let mut cfg = Config::for_cluster(2);
        cfg.max_hops = Some(1);
        let start = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let mut relax = |ledger: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
            assert!(ledger.charge());
            (-10.0, x.to_owned())
        };
        let mut grad = |_ledger: &mut Ledger, _x: ArrayView1<f64>| None;
        let mut ledger = Ledger::new(1);
        let mut rng = StdRng::seed_from_u64(45);

        let out = run_with_gradient(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            Some(&mut grad),
            &mut rng,
        )
        .expect("finite start");

        assert!(out.best.is_infinite());
        assert!(out.best_state.is_none());
        assert!(out.improvements.is_empty());
    }

    #[test]
    fn a_refused_start_redraws_until_a_finite_quench() {
        let mut cfg = Config::for_cluster(4);
        cfg.max_hops = Some(0);
        let start = Array1::from_vec(vec![
            0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 1.2,
        ]);
        {
            let mut calls = 0usize;
            let mut relax = |ledger: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
                assert!(ledger.charge());
                calls += 1;
                if calls <= 3 {
                    (f64::NAN, x.to_owned())
                } else {
                    (-1.0, x.to_owned())
                }
            };
            let mut ledger = Ledger::new(32);
            ledger.set_start_attempts(4);
            let mut rng = StdRng::seed_from_u64(9);
            let out = run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng)
                .expect("the fourth quench is finite");
            assert_eq!(out.best, -1.0);
            assert_eq!(ledger.start_redraws().len(), 3);
            assert!(ledger.best.is_finite());
        }
        {
            let mut calls = 0usize;
            let mut relax = |ledger: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
                assert!(ledger.charge());
                calls += 1;
                if calls <= 3 {
                    (f64::NAN, x.to_owned())
                } else {
                    (-1.0, x.to_owned())
                }
            };
            let mut ledger = Ledger::new(32);
            ledger.set_start_attempts(3);
            let mut rng = StdRng::seed_from_u64(9);
            let err = run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng)
                .expect_err("three refusals exhaust the attempts");
            assert_eq!(err, SearchError::NoFiniteStart { attempts: 3 });
            assert_eq!(ledger.start_redraws().len(), 2);
            assert!(ledger.best.is_infinite());
        }
    }

    #[test]
    fn a_caller_stop_during_a_refused_start_returns_the_outcome() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let mut cfg = Config::for_cluster(4);
        cfg.max_hops = Some(0);
        let start = Array1::from_vec(vec![
            0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 1.2,
        ]);
        let stop = Arc::new(AtomicBool::new(false));
        let mut calls = 0usize;
        let mut relax = |ledger: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
            assert!(ledger.charge());
            calls += 1;
            stop.store(true, Ordering::Relaxed);
            (f64::NAN, x.to_owned())
        };
        let mut ledger = Ledger::with_stop(32, Arc::clone(&stop));
        ledger.set_start_attempts(4);
        let mut rng = StdRng::seed_from_u64(9);
        let out = run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng)
            .expect("a caller stop is not a refused start");
        assert_eq!(calls, 1);
        assert!(ledger.start_redraws().is_empty());
        assert!(out.best.is_infinite());
        assert_eq!(out.charged, 1);

        let raised = Arc::new(AtomicBool::new(true));
        let mut calls = 0usize;
        let mut relax = |ledger: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
            let _ = ledger.charge();
            calls += 1;
            (-1.0, x.to_owned())
        };
        let mut ledger = Ledger::with_stop(32, raised);
        let mut rng = StdRng::seed_from_u64(9);
        let out = run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng)
            .expect("a raised stop returns before the first quench");
        assert_eq!(calls, 0);
        assert_eq!(out.charged, 0);
        assert!(out.best.is_infinite());
    }

    #[test]
    fn unconverged_trial_is_not_an_improvement_or_first_encounter() {
        let mut cfg = Config::for_cluster(2);
        cfg.max_hops = Some(1);
        cfg.screen_steps = 1;
        cfg.relax_steps = 1;
        cfg.screen_margin = f64::INFINITY;
        cfg.return_screen = false;

        let start = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let trial = Array1::from(vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0]);
        let mut calls = 0usize;
        let mut relax = |ledger: &mut Ledger, _x: ArrayView1<f64>, _steps: usize| {
            assert!(ledger.charge());
            calls += 1;
            if calls == 1 {
                (0.0, start.clone())
            } else {
                (-10.0, trial.clone())
            }
        };
        let mut grad = |_ledger: &mut Ledger, x: ArrayView1<f64>| {
            if x[3] < 1.5 {
                Some(Array1::zeros(x.len()))
            } else {
                Some(Array1::ones(x.len()))
            }
        };
        let mut ledger = Ledger::new(16);
        let mut rng = StdRng::seed_from_u64(47);

        let out = run_with_gradient(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            Some(&mut grad),
            &mut rng,
        )
        .expect("finite start");

        assert_eq!(out.best, 0.0);
        assert!(
            out.improvements
                .iter()
                .all(|(_, _, _, energy)| *energy >= 0.0),
            "unconverged trial entered the encounter trace: {:?}",
            out.improvements
        );
    }

    /// Each rung adapts its own step size and metric, and a swap moves
    /// configurations without moving the adaptation.
    #[test]
    fn every_rung_adapts_its_own_sampler() {
        let mut cfg = Config::for_cluster(6);
        cfg.replicas = 3;
        cfg.swap_period = 5;
        let mut h = crate::hmc::hop::HopConfig::new(6, crate::hmc::metric::MetricKind::Identity);
        h.warmup_hops = 20;
        h.max_depth = 2;
        cfg.hmc = Some(h);
        let mut ledger = Ledger::new(40_000);
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, n: usize| toy_relax(led, x, n);
        let mut eg = |led: &mut Ledger, x: ArrayView1<f64>| -> Option<(f64, Array1<f64>)> {
            if !led.charge() {
                return None;
            }
            let e = x.iter().map(|v| v * v).sum::<f64>();
            Some((e, x.mapv(|v| 2.0 * v)))
        };
        let mut rng = StdRng::seed_from_u64(11);
        let start = random_cluster(6, 0.7, cfg.min_separation, &mut rng);
        let out = run_with_energy_gradient(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            None,
            Some(&mut eg),
            &mut rng,
        )
        .expect("finite start");
        assert_eq!(
            out.hmc.len(),
            3,
            "a three-rung ladder reported {} samplers",
            out.hmc.len()
        );
        for (k, d) in out.hmc.iter().enumerate() {
            assert!(d.proposals > 0, "rung {k} made no proposals");
            assert!(
                d.epsilon_final > 0.0 && d.epsilon_final.is_finite(),
                "rung {k} froze at a step size of {}",
                d.epsilon_final
            );
        }
        let eps: Vec<f64> = out.hmc.iter().map(|d| d.epsilon_final).collect();
        assert!(
            eps.iter().any(|v| (v - eps[0]).abs() > 0.0),
            "all three rungs froze at exactly {}",
            eps[0]
        );
    }

    #[test]
    fn respects_the_ledger() {
        let cfg = Config::for_cluster(6);
        let mut ledger = Ledger::new(500);
        let mut relax = toy_relax;
        let out = optimize(&cfg, &mut ledger, &mut relax, 0).expect("finite start");
        assert!(out.charged <= 500, "spent {} of 500", out.charged);
        assert_eq!(ledger.remaining(), 0, "a run should spend its budget");
    }

    #[test]
    fn an_atomic_search_does_not_keep_a_second_incumbent() {
        let cfg = Config::for_cluster(6);
        assert!(
            !cfg.move_library.is_rigid_body(),
            "the atomic preset is the one this path is for"
        );
        let mut ledger = Ledger::new(80);
        let mut relax = toy_relax;
        let out = optimize(&cfg, &mut ledger, &mut relax, 1).expect("finite start");
        assert!(out.best.is_finite());
        assert!(ledger.best_state.is_some());
        assert!(
            ledger.walker_state().is_none(),
            "an atomic search stored a chain copy of its incumbent"
        );
        assert_eq!(ledger.walker_best(), f64::INFINITY);
    }

    #[test]
    fn a_rigid_search_restores_the_separate_chain_incumbent() {
        let n = 4;
        let mut cfg = Config::recommended_tip4p(n);
        cfg.restart_patience = 1;
        cfg.relax_steps = 1;
        let start = Array1::from_iter(
            (0..6 * n).map(|k| if k < 3 * n { 3.0 * (k / 3) as f64 } else { 0.0 }),
        );
        let mut ledger = Ledger::new(40);
        ledger.set_chain_is_separate(false);
        ledger.record(-1.0, start.view());
        assert!(
            ledger.walker_state().is_none(),
            "a ledger on one incumbent kept a chain copy"
        );
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, _steps: usize| {
            let _ = led.charge();
            (-2.0, x.to_owned())
        };
        let mut rng = StdRng::seed_from_u64(5);
        let out = run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("valid");
        assert!(out.rigid_path.is_some());
        assert_eq!(ledger.walker_best(), -2.0);
        assert!(
            ledger.walker_state().is_some(),
            "the rigid search left the chain incumbent unrecorded"
        );
        assert_eq!(ledger.best, -2.0);
    }

    #[test]
    fn a_raised_stop_closes_the_ledger() {
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut ledger = Ledger::with_stop(500, std::sync::Arc::clone(&stop));
        assert!(ledger.charge());
        assert_eq!(ledger.remaining(), 499);
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(!ledger.charge(), "a stopped ledger charged");
        assert_eq!(ledger.remaining(), 0);
        assert_eq!(ledger.spent(), 1);
        let cfg = Config::for_cluster(6);
        let mut relax = toy_relax;
        let out = optimize(&cfg, &mut ledger, &mut relax, 0).expect("finite start");
        assert_eq!(out.charged, 1, "a stopped run spent its budget");
    }

    #[test]
    fn a_slice_closes_with_the_parent_stop() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let stop = Arc::new(AtomicBool::new(false));
        let parent = Ledger::with_stop(100, Arc::clone(&stop));
        let mut child = parent.slice(40);
        let mut plain = Ledger::new(40);
        assert!(child.charge());
        assert!(plain.charge());
        assert!(child.charge_frac(1.5));
        assert!(plain.charge_frac(1.5));
        assert_eq!(child.spent(), plain.spent());
        stop.store(true, Ordering::Relaxed);
        assert!(child.stopped());
        assert!(!child.charge());
        assert!(!child.charge_frac(0.5));
        assert_eq!(child.remaining(), 0);
        assert_eq!(child.spent(), plain.spent());
    }

    #[test]
    fn outcome_keeps_live_energy_and_accepted_trajectory_edges() {
        let cfg = Config::for_cluster(6);
        let mut ledger = Ledger::new(4000);
        let mut relax = toy_relax;
        let out = optimize(&cfg, &mut ledger, &mut relax, 19).expect("finite start");

        assert!(out.final_energy.is_finite());
        let final_state = out
            .final_state
            .as_ref()
            .expect("a completed hopping run must retain its live state");
        let last = out
            .accepted_transitions
            .last()
            .expect("the accepted trajectory must not be reduced to its best minimum");
        assert_eq!(last.to_energy, out.final_energy);
        assert_eq!(&last.to_state, final_state);
        assert!(!last.action.is_empty());
        assert!(last.validated);

        for pair in out.accepted_transitions.windows(2) {
            assert_eq!(pair[0].to_energy, pair[1].from_energy);
            assert_eq!(pair[0].to_state, pair[1].from_state);
        }
    }

    #[test]
    fn validated_accepted_transitions_retain_their_fresh_gradient() {
        let cfg = Config::for_cluster(6);
        let mut ledger = Ledger::new(4000);
        let mut relax = toy_relax;
        let mut grad = |ledger: &mut Ledger, x: ArrayView1<f64>| {
            ledger.charge().then(|| Array1::zeros(x.len()))
        };
        let mut rng = StdRng::seed_from_u64(19);

        let out = run_with_gradient(
            &cfg,
            random_cluster(6, 0.7, cfg.min_separation, &mut rng).view(),
            &mut ledger,
            &mut relax,
            Some(&mut grad),
            &mut rng,
        )
        .expect("finite start");

        let validated = out
            .accepted_transitions
            .iter()
            .filter(|transition| transition.validated)
            .collect::<Vec<_>>();
        assert!(!validated.is_empty());
        assert!(validated.iter().all(|transition| {
            transition
                .from_gradient
                .as_ref()
                .is_some_and(|gradient| gradient.len() == transition.from_state.len())
                && transition
                    .to_gradient
                    .as_ref()
                    .is_some_and(|gradient| gradient.len() == transition.to_state.len())
        }));
    }

    #[test]
    fn spectral_funnel_bias_runs_under_the_ledger() {
        // track_funnels must not change the charge contract: SpectralBias is an
        // extra term on the Metropolis delta and a graph update on hop identity,
        // not a second force evaluation.
        let mut cfg = Config::for_cluster(6);
        cfg.track_funnels = true;
        cfg.funnel_period = 8;
        let mut ledger = Ledger::new(1500);
        let mut relax = toy_relax;
        let out = optimize(&cfg, &mut ledger, &mut relax, 11).expect("finite start");
        assert!(out.charged <= 1500, "spent {} of 1500", out.charged);
        assert_eq!(
            ledger.remaining(),
            0,
            "a funnel-biased run must still empty the ledger"
        );
        assert!(out.hops > 0, "no hop completed under spectral bias");
        assert!(
            out.accepted <= out.hops,
            "accepted {} > hops {}",
            out.accepted,
            out.hops
        );
    }

    #[test]
    fn screen_descent_credits_the_upper_decile_after_warmup() {
        let mut descent = ScreenDescent::default();
        for drop in 1..ScreenDescent::WARMUP {
            descent.observe(drop as f64);
            assert_eq!(descent.allowance(), 0.0, "credited before the warmup");
        }
        descent.observe(f64::NAN);
        assert_eq!(descent.allowance(), 0.0, "a non-finite drop was counted");
        for drop in ScreenDescent::WARMUP..=100 {
            descent.observe(drop as f64);
        }
        assert_eq!(descent.allowance(), 90.0);
        descent.observe(-5.0);
        assert_eq!(descent.drops.back(), Some(&0.0), "a rise is no descent");
        for _ in 0..ScreenDescent::WINDOW {
            descent.observe(2.0);
        }
        assert_eq!(descent.drops.len(), ScreenDescent::WINDOW);
        assert_eq!(descent.allowance(), 2.0, "the window forgets old drops");
        assert!(Config::for_cluster(13).calibrated_screen);
        assert!(Config::for_cluster(13).finish_improving);
        assert!(Config::for_tip4p(4).calibrated_screen);
    }

    #[test]
    fn screening_skips_full_relaxation_but_completes_the_hop() {
        let mut cfg = Config::for_cluster(6);
        // The audit below is the margin screen. `for_cluster` now starts
        // with the Bayes screen, which would decide instead.
        cfg.bayes_screen = false;
        cfg.screen_margin = -1.0e12;
        let mut ledger = Ledger::new(4000);
        let mut relax = toy_relax;
        let out = optimize(&cfg, &mut ledger, &mut relax, 1).expect("finite start");
        assert!(out.hops > 0, "no hop completed");
        assert_eq!(
            out.screened_out,
            out.hops - out.hops / ScreenDescent::AUDIT,
            "the calibrated screen must audit every eighth refusal"
        );

        cfg.calibrated_screen = false;
        let mut ledger = Ledger::new(4000);
        let mut relaxation_steps = Vec::new();
        let mut relax = |ledger: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            relaxation_steps.push(steps);
            toy_relax(ledger, x, steps)
        };
        let out = optimize(&cfg, &mut ledger, &mut relax, 1).expect("finite start");
        assert!(out.hops > 0, "no hop completed");
        assert_eq!(out.screened_out, out.hops);
        assert!(
            relaxation_steps.contains(&cfg.screen_steps),
            "the short screen never ran"
        );
        assert_eq!(
            relaxation_steps
                .iter()
                .filter(|&&steps| steps == cfg.relax_steps)
                .count(),
            1,
            "a screened hop paid for a full relaxation"
        );
    }

    #[test]
    fn registers_basins_and_reports_them() {
        let cfg = Config::for_cluster(6);
        let mut ledger = Ledger::new(4000);
        let mut relax = toy_relax;
        let out = optimize(&cfg, &mut ledger, &mut relax, 2).expect("finite start");
        assert!(out.basins >= 1, "at least the starting basin must register");
    }

    /// A single chain has no ladder, so there is nothing to report about
    /// transport and the field says so rather than reporting a zero that reads
    /// like a ladder that failed.
    #[test]
    fn a_single_chain_reports_no_transport() {
        let cfg = Config::for_cluster(6);
        let mut ledger = Ledger::new(4000);
        let mut relax = toy_relax;
        let out = optimize(&cfg, &mut ledger, &mut relax, 3).expect("finite start");
        assert!(out.transport.is_none());
    }

    /// The instrument that says whether the ladder does its job. A swap count
    /// cannot: a ladder that shuffles one pair for the whole run and a ladder
    /// that carries configurations from the hottest rung to the coldest report
    /// the same swaps and the same solve count.
    #[test]
    fn the_ladder_reports_what_it_transported() {
        let mut cfg = Config::for_cluster(6);
        cfg.replicas = 4;
        cfg.ladder_mode = LadderMode::NonReversible;
        cfg.swap_period = 2;
        cfg.ladder_pilot = 20;
        let mut ledger = Ledger::new(60_000);
        let mut relax = toy_relax;
        let out = optimize(&cfg, &mut ledger, &mut relax, 5).expect("finite start");
        let (trips, sweeps, barrier) = out.transport.expect("a ladder reports transport");
        assert!(sweeps > 20, "only {sweeps} sweeps; the ladder never ran");
        assert!(trips > 0, "no round trip in {sweeps} sweeps");
        assert!(
            (0.0..=3.0).contains(&barrier),
            "barrier {barrier} outside [0, rungs - 1]"
        );
        assert_eq!(out.rungs.len(), 4);
    }

    /// The adapted ladder is placed by the run and not by the schedule, so its
    /// rungs have to differ from the geometric ones it started at.
    #[test]
    fn the_adapted_ladder_leaves_the_geometric_schedule() {
        let mut base = Config::for_cluster(6);
        base.replicas = 4;
        base.swap_period = 2;
        base.ladder_pilot = 20;
        let run = |mode: LadderMode| {
            let mut c = base.clone();
            c.ladder_mode = mode;
            let mut ledger = Ledger::new(60_000);
            let mut relax = toy_relax;
            let out = optimize(&c, &mut ledger, &mut relax, 5).expect("finite start");
            out.rungs.iter().map(|(t, _, _)| *t).collect::<Vec<f64>>()
        };
        let geometric = run(LadderMode::Reversible);
        let adapted = run(LadderMode::NonReversible);
        assert!(
            (geometric[0] - base.temperature).abs() < 1e-12
                && (adapted[0] - base.temperature).abs() < 1e-12,
            "the cold rung is the configured temperature under both"
        );
        let moved = geometric
            .iter()
            .zip(&adapted)
            .any(|(g, a)| (g - a).abs() > 1e-6 * g.abs().max(1.0));
        assert!(
            moved,
            "adapted ladder {adapted:?} is the geometric one {geometric:?}; \
             nothing was derived from the run"
        );
        assert!(
            adapted.windows(2).all(|w| w[1] > w[0]),
            "adapted ladder {adapted:?} is not ordered by temperature"
        );
    }

    #[test]
    fn seeds_are_reproducible() {
        let cfg = Config::for_cluster(6);
        let run_once = |seed| {
            let mut ledger = Ledger::new(2000);
            let mut relax = toy_relax;
            optimize(&cfg, &mut ledger, &mut relax, seed)
                .expect("finite start")
                .best
        };
        assert_eq!(run_once(7), run_once(7), "same seed must give same result");
    }

    #[test]
    fn rung_ratios_run_geometrically_from_one_to_the_top() {
        assert_eq!(rung_ratios(1, 4.0), vec![1.0]);
        assert_eq!(rung_ratios(0, 4.0), vec![1.0]);
        let ratios = rung_ratios(4, 4.0);
        assert_eq!(ratios.len(), 4);
        assert_eq!(ratios[0], 1.0);
        assert_eq!(ratios[3], 4.0);
        for pair in ratios.windows(2) {
            assert!((pair[1] / pair[0] - 4.0_f64.cbrt()).abs() < 1e-12);
        }
    }

    /// Whatever a single chain would hop at, the coldest rung hops at it and
    /// the others at their ratio times it. The statistical estimate is clamped
    /// to its band before the ratio, so the band moves up the ladder with the
    /// rung rather than cutting the hot end off.
    #[test]
    fn each_rung_hops_at_its_ratio_times_the_single_chain_temperature() {
        let mut cfg = Config::for_cluster(13);
        let ratios = rung_ratios(4, 4.0);
        for held in [cfg.temperature, 0.037] {
            for &r in &ratios {
                assert_eq!(rung_temperature(&cfg, r, held, None, -40.0), held * r);
            }
        }

        // An entropy rising half a nat per unit energy, so the estimate is
        // finite and positive.
        let mut dos = crate::dos::DensityOfStates::new(-45.0, -30.0, 30);
        for k in 0..30 {
            let visits = (2000.0 * (0.5 * (dos.centre(k) + 30.0)).exp()).round() as usize;
            for _ in 0..visits.max(1) {
                dos.observe(dos.centre(k));
            }
        }
        let e = -36.0;
        cfg.statistical_temperature = true;
        assert_eq!(
            rung_temperature(&cfg, 2.0, 0.037, Some(&dos), e),
            0.037 * 2.0
        );
        assert!(dos.refresh());
        let (estimate, _) = dos.temperature(e);
        assert!(
            estimate.is_finite() && estimate > 0.0,
            "estimate {estimate}"
        );

        for (temperature, single) in [
            (estimate, estimate),
            (estimate / 50.0, 5.0 * estimate / 50.0),
            (estimate * 50.0, 0.2 * estimate * 50.0),
        ] {
            cfg.temperature = temperature;
            for &r in &ratios {
                let t = rung_temperature(&cfg, r, cfg.temperature, Some(&dos), e);
                assert!(
                    (t - single * r).abs() <= 1e-12 * single * r,
                    "rung at {r} hopped at {t}, wanted {}",
                    single * r
                );
            }
        }
        cfg.statistical_temperature = false;
        assert_eq!(
            rung_temperature(&cfg, 2.0, 0.037, Some(&dos), e),
            0.037 * 2.0
        );
    }

    /// Scaled by rung, a deposit weighs the same against the temperature each
    /// rung hops at, and the hottest carries the configured height.
    #[test]
    fn rung_heights_follow_the_rung_temperatures() {
        let mut cfg = Config::for_cluster(13);
        let ratios = rung_ratios(4, cfg.ladder_top);
        assert!(
            ratios
                .iter()
                .all(|&r| rung_height(&cfg, 4, r) == cfg.bias_height)
        );
        cfg.bias_by_rung = true;
        assert_eq!(rung_height(&cfg, 1, 1.0), cfg.bias_height);
        let weight = |r: f64| {
            rung_height(&cfg, 4, r) / rung_temperature(&cfg, r, cfg.temperature, None, 0.0)
        };
        for &r in &ratios {
            assert!((weight(r) / weight(1.0) - 1.0).abs() < 1e-12);
        }
        assert!((rung_height(&cfg, 4, ratios[3]) - cfg.bias_height).abs() < 1e-12);
        assert!(rung_height(&cfg, 4, ratios[0]) < cfg.bias_height);
    }

    /// With one bias on both rungs and nothing shared the swap is the
    /// Metropolis exchange. What every rung shares drops out of a flat ladder
    /// and otherwise weighs as if it were part of each rung's own bias.
    #[test]
    fn the_swap_weighs_shared_biases_by_the_temperature_difference() {
        use crate::exchange::{Exchange, MetropolisExchange};
        let (t_k, t_j) = (0.8, 2.0);
        let (u_k, u_j) = (-40.0, -38.5);
        let log_a = swap_log_acceptance([u_k, u_j], [u_j, u_k], [0.0, 0.0], t_k, t_j);
        let metropolis: f64 = MetropolisExchange.swap_accept_prob(u_k, t_k, u_j, t_j);
        assert!(metropolis < 1.0);
        assert!((log_a.exp() - metropolis).abs() < 1e-12);

        let own_k = [-40.0, -38.0];
        let own_j = [-37.5, -39.0];
        let shared = [3.0, -2.0];
        assert_eq!(
            swap_log_acceptance(own_k, own_j, shared, 1.3, 1.3),
            swap_log_acceptance(own_k, own_j, [0.0, 0.0], 1.3, 1.3)
        );
        let folded = swap_log_acceptance(
            [own_k[0] + shared[0], own_k[1] + shared[1]],
            [own_j[0] + shared[1], own_j[1] + shared[0]],
            [0.0, 0.0],
            t_k,
            t_j,
        );
        let split = swap_log_acceptance(own_k, own_j, shared, t_k, t_j);
        assert!((folded - split).abs() < 1e-12 * folded.abs().max(1.0));
        assert!(
            (split - swap_log_acceptance(own_k, own_j, [0.0, 0.0], t_k, t_j)).abs() > 1.0,
            "the shared terms should matter between two temperatures"
        );
    }

    /// The swap is the ratio of the weights the rungs' acceptance applies, at
    /// the states exchanged and at the states held. Under the flat-histogram
    /// cost the energies leave it, so states whose biases agree swap freely
    /// between two temperatures however far apart their energies are.
    #[test]
    fn the_swap_exchanges_the_weight_each_rung_hops_by() {
        let mut cfg = Config::recommended(13);
        assert_eq!(RungWeight::of(&cfg, true), RungWeight::Boltzmann);
        cfg.flat_histogram = true;
        assert_eq!(RungWeight::of(&cfg, false), RungWeight::FirstSweep);
        assert_eq!(RungWeight::of(&cfg, true), RungWeight::Flat);
        cfg.minima_hopping = true;
        assert_eq!(RungWeight::of(&cfg, true), RungWeight::Boltzmann);

        let mut dos = crate::dos::DensityOfStates::new(-45.0, -30.0, 30);
        for k in 0..30 {
            let visits = (2000.0 * (0.5 * (dos.centre(k) + 30.0)).exp()).round() as usize;
            for _ in 0..visits.max(1) {
                dos.observe(dos.centre(k));
            }
        }
        assert!(dos.refresh());
        let flat = crate::dos::CutWeight {
            weight: dos.mean_weight(),
            cut: -38.0,
            width: 0.7,
        };
        let mut rng = StdRng::seed_from_u64(11);
        let draw = |rng: &mut StdRng| HopTerms {
            energy: rng.random_range(-44.0..-31.0),
            funnel: rng.random_range(0.0..2.0),
            pile: rng.random_range(0.0..3.0),
            energy_bias: rng.random_range(0.0..1.5),
        };
        for _ in 0..200 {
            let (at_k, at_j) = (draw(&mut rng), draw(&mut rng));
            let own_k = [rng.random_range(0.0..2.0), rng.random_range(0.0..2.0)];
            let own_j = [rng.random_range(0.0..2.0), rng.random_range(0.0..2.0)];
            let (t_k, t_j) = (rng.random_range(0.1..1.0), rng.random_range(1.0..4.0));
            for weight in [
                RungWeight::Boltzmann,
                RungWeight::FirstSweep,
                RungWeight::Flat,
            ] {
                // Minus the log of the weight a rung at temperature `t` with
                // its own bias `v` applies at a state.
                let cost = |at: HopTerms, v: f64, t: f64| match weight {
                    RungWeight::Boltzmann => {
                        (at.energy + v + at.funnel + at.pile + at.energy_bias) / t
                    }
                    RungWeight::FirstSweep => (at.energy + v + at.funnel + at.pile) / t,
                    RungWeight::Flat => flat.cost(at.energy) + (v + at.funnel) / t,
                };
                let expected = cost(at_k, own_k[0], t_k) + cost(at_j, own_j[0], t_j)
                    - cost(at_j, own_k[1], t_k)
                    - cost(at_k, own_j[1], t_j);
                let log_a = exchange_log_acceptance(weight, at_k, at_j, own_k, own_j, t_k, t_j);
                assert!(
                    (log_a - expected).abs() <= 1e-9 * expected.abs().max(1.0),
                    "{weight:?}: {log_a} against {expected}"
                );
            }
        }

        let low = HopTerms {
            energy: -44.0,
            funnel: 0.5,
            pile: 1.0,
            energy_bias: 0.2,
        };
        let high = HopTerms {
            energy: -32.0,
            ..low
        };
        let swap =
            |weight| exchange_log_acceptance(weight, low, high, [0.3; 2], [0.6; 2], 0.2, 2.0);
        assert_eq!(swap(RungWeight::Flat), 0.0);
        assert!(swap(RungWeight::Boltzmann) < -40.0);
    }

    #[test]
    fn seeded_cluster_has_no_overlapping_points() {
        let mut rng = StdRng::seed_from_u64(3);
        let n = 38;
        let x = random_cluster(n, 0.7, 0.85, &mut rng);
        assert_eq!(x.len(), 3 * n, "seeding fell short of the requested size");
        for a in 0..n {
            for b in (a + 1)..n {
                let d = ((x[3 * a] - x[3 * b]).powi(2)
                    + (x[3 * a + 1] - x[3 * b + 1]).powi(2)
                    + (x[3 * a + 2] - x[3 * b + 2]).powi(2))
                .sqrt();
                assert!(d >= 0.85 - 1e-9, "points {a} and {b} overlap at {d}");
            }
        }
    }

    #[test]
    fn containment_pulls_strays_back() {
        let n = 3;
        let mut x = Array1::from(vec![10.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, -0.3]);
        contain(&mut x, n, 1.0);
        for i in 0..n {
            let r = (0..3).map(|k| x[3 * i + k].powi(2)).sum::<f64>().sqrt();
            assert!(r <= 1.0 + 1e-9, "point {i} left the container at {r}");
        }
    }

    fn pair_distance(x: &Array1<f64>, i: usize, j: usize) -> f64 {
        (0..3)
            .map(|k| (x[3 * i + k] - x[3 * j + k]).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    /// A six-carbon chain spans 7.5 Å, more than a 2 Å container. Scaling
    /// atoms onto the sphere shortens its bonds; containing the fragment
    /// leaves every bond where it was.
    #[test]
    fn fragment_containment_keeps_a_long_chain_intact() {
        let n = 6usize;
        let mut x = Array1::zeros(3 * n);
        for i in 0..n {
            x[3 * i] = 1.5 * i as f64;
        }
        recentre(&mut x, n);
        let mut crushed = x.clone();
        contain(&mut crushed, n, 2.0);
        let crushed_bond = pair_distance(&crushed, 0, 1);
        assert!(
            (crushed_bond - 1.5).abs() > 0.2,
            "per-atom containment left the end bond at {crushed_bond}"
        );
        let species = vec![6u32; n];
        let mut kept = x.clone();
        contain_fragments(&mut kept, &species, 1.25, 2.0);
        assert_eq!(kept, x, "a centred molecule was moved");
    }

    /// A fragment that drifted off comes back as a rigid body with its
    /// centroid on the sphere; the fragment at the centre is untouched.
    #[test]
    fn fragment_containment_returns_a_stray_fragment_rigidly() {
        let species = vec![6u32, 6, 6, 6];
        let mut x = Array1::from(vec![
            -0.75, 0.0, 0.0, 0.75, 0.0, 0.0, 20.0, 0.0, 0.0, 21.5, 0.0, 0.0,
        ]);
        let stray_bond = pair_distance(&x, 2, 3);
        contain_fragments(&mut x, &species, 1.25, 5.0);
        assert!((pair_distance(&x, 2, 3) - stray_bond).abs() < 1e-12);
        let centroid = (x[6] + x[9]) / 2.0;
        assert!(
            (centroid - 5.0).abs() < 1e-12,
            "stray centroid at {centroid}"
        );
        assert_eq!((x[0], x[3]), (-0.75, 0.75));
    }

    #[test]
    fn an_atom_past_the_cutoff_with_no_force_is_shed() {
        let cfg = Config::recommended(3);
        let cut = cfg.neighbour_cutoff;
        let bonded = Array1::from(vec![0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 1.1, 0.0]);
        assert!(!sheds_free_atom(&cfg, bonded.view(), None));
        let apart = Array1::from(vec![0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 1.1 + cut, 0.0]);
        assert!(sheds_free_atom(&cfg, apart.view(), None));
        let mut gradient = Array1::from(vec![0.1, 0.0, 0.0, -0.1, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert!(sheds_free_atom(&cfg, apart.view(), Some(gradient.view())));
        gradient[7] = 1.0e-300;
        assert!(!sheds_free_atom(&cfg, apart.view(), Some(gradient.view())));
        let mut labeled = cfg.clone();
        labeled.species = Some(vec![29, 29, 79]);
        assert!(!sheds_free_atom(&labeled, apart.view(), None));
    }

    #[test]
    fn orbit_arm_is_offered_only_without_completion_on_new_basins() {
        let names = |cfg: &Config| -> Vec<String> {
            search_kernels(cfg)
                .iter()
                .map(|kernel| kernel.name())
                .collect()
        };
        let recommended = Config::recommended(13);
        let mut armed = recommended.clone();
        armed.orbit_arm = true;
        assert_eq!(names(&recommended), names(&armed));
        assert!(
            armed
                .resolved_json()
                .unwrap()
                .contains("\"orbit_arm\":true")
        );
        assert!(!recommended.resolved_json().unwrap().contains("orbit_arm"));
        armed.orbit_complete_on_new = false;
        let offered = names(&armed);
        assert_eq!(offered.iter().filter(|name| *name == "orbit").count(), 1);
        armed.orbit_arm = false;
        assert!(!names(&armed).iter().any(|name| name == "orbit"));
    }

    #[test]
    fn detected_symmetry_reaches_point_group_arms() {
        let mut cfg = Config::for_cluster(7);
        cfg.orbit_complete_on_new = false;
        cfg.orbit_arm = true;
        cfg.point_symmetrise = true;
        cfg.detected_symmetry = true;
        let kernels = search_kernels(&cfg);
        assert!(kernels.iter().any(|kernel| matches!(
            kernel,
            ClusterMove::OrbitComplete {
                detected_symmetry: true,
                ..
            }
        )));
        assert!(kernels.iter().any(|kernel| matches!(
            kernel,
            ClusterMove::PointSymmetrise {
                detected_symmetry: true,
                ..
            }
        )));
    }

    #[test]
    fn the_orbit_arm_steps_one_point_when_no_group_moves_anyone() {
        let cfg = Config::for_cluster(3);
        let kernel = ClusterMove::OrbitComplete {
            n_points: 3,
            tolerance: cfg.symmetry_tolerance,
            merge_radius: cfg.symmetry_merge_radius,
            core_fraction: cfg.symmetrise_core_fraction,
            min_separation: cfg.min_separation,
            fallback_step: 0.1,
            detected_symmetry: false,
        };
        let x = Array1::from(vec![0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 1.1, 0.0]);
        let mut rng = StdRng::seed_from_u64(7);
        let y = kernel.propose(x.view(), cfg.temperature, &mut rng);
        let moved: Vec<usize> = (0..3)
            .filter(|&i| (0..3).any(|k| y[3 * i + k] != x[3 * i + k]))
            .collect();
        assert_eq!(moved.len(), 1);
    }

    #[test]
    fn a_part_out_of_reach_comes_back_to_one_bond() {
        let start = Array1::from(vec![
            0.0, 0.0, 0.0, 1.4, 0.0, 0.0, 0.0, 1.4, 0.0, 9.0, 0.0, 0.0, 9.0, 1.4, 0.0,
        ]);
        let mut x = start.clone();
        gather_into_reach(&mut x, 5, 2.1, 1.45);
        assert_eq!(connectivity_groups(x.view(), 5, 2.1).len(), 1);
        let d = |a: usize, b: usize| {
            (0..3)
                .map(|k| (x[3 * a + k] - x[3 * b + k]).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        assert!((d(1, 3) - 1.45).abs() < 1e-12, "moved to {}", d(1, 3));
        assert!((d(3, 4) - 1.4).abs() < 1e-12);
        assert_eq!(x.slice(ndarray::s![0..9]), start.slice(ndarray::s![0..9]));
    }

    #[test]
    fn a_measured_reach_replaces_the_sphere_at_any_length() {
        let mut cfg = Config::recommended(3);
        cfg.container = 1.5;
        let start = Array1::from(vec![0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 6.0, 0.0, 0.0]);
        let mut sphere = start.clone();
        contain(&mut sphere, 3, cfg.container);
        let mut plain = start.clone();
        contain_trial(&cfg, &mut plain, 3);
        assert_eq!(plain, sphere);
        for reach in [2.0, 4.0 * cfg.container] {
            cfg.pair_range = Some(PairRange { reach, bond: 1.1 });
            let mut gathered = start.clone();
            contain_trial(&cfg, &mut gathered, 3);
            assert_ne!(gathered, sphere);
            assert_eq!(connectivity_groups(gathered.view(), 3, reach).len(), 1);
        }
        assert!(cfg.resolved_json().unwrap().contains("\"pair_range\""));
    }

    #[test]
    fn a_cutoff_has_a_reach_and_a_tail_does_not() {
        let range = PairRange::measure(1.45, 1.0e3, |r| Some(r >= 2.1)).expect("a reach");
        assert!((range.reach - 2.1).abs() < 1e-5);
        assert_eq!(range.bond, 1.45);
        assert!(PairRange::measure(1.12, 1.0e3, |_| Some(false)).is_none());
        let mut left = 3;
        let starved = PairRange::measure(1.45, 1.0e3, |r| {
            if left == 0 {
                return None;
            }
            left -= 1;
            Some(r >= 2.1)
        });
        assert!(starved.is_none());
    }

    #[test]
    fn repair_enforces_the_separation() {
        let n = 2;
        let mut x = Array1::from(vec![0.0, 0.0, 0.0, 0.01, 0.0, 0.0]);
        repair(&mut x, n, 0.85);
        let d = ((x[0] - x[3]).powi(2) + (x[1] - x[4]).powi(2) + (x[2] - x[5]).powi(2)).sqrt();
        assert!(d >= 0.85 - 1e-6, "overlap survived repair at {d}");
    }

    /// Orbit completion is the only quench that stores the target. Scoring
    /// reads the encounter list the way `paper_controls` does: the first row
    /// at or below the reference plus the hit tolerance, and the charged
    /// count on that row. The count is the ledger's spent when the row was
    /// recorded, which is earlier than the run's final spent.
    #[test]
    fn orbit_completion_improvement_is_scored_at_its_record() {
        let n = 6;
        let mut shelf_state = Array1::from(vec![
            1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            -1.0,
        ]);
        for (i, value) in shelf_state.iter_mut().enumerate() {
            *value += 0.08 * (((i * 37 + 11) % 17) as f64 / 8.0 - 1.0);
        }
        let mut cfg = Config::for_cluster(n);
        // The cap is read after the proposal hop has been counted, and
        // again before orbit completion. One leaves no room for the orbit.
        // `for_cluster` offers both cores; this census scores one completion.
        cfg.orbit_core = OrbitCore::Fraction;
        cfg.max_hops = Some(2);
        cfg.bayes_screen = false;
        cfg.calibrated_screen = false;
        cfg.finish_improving = false;
        cfg.return_screen = false;
        cfg.screen_margin = f64::INFINITY;
        cfg.screen_steps = 1;
        cfg.relax_steps = 1;
        cfg.polish_records = 3;
        cfg.orbit_complete_on_new = true;
        cfg.point_symmetrise_on_new = false;
        let orbit_state = crate::packing::on_new_basin(
            shelf_state.view(),
            n,
            cfg.symmetry_tolerance,
            cfg.symmetry_merge_radius,
            cfg.symmetrise_core_fraction,
            cfg.min_separation,
        )
        .expect("jittered octahedron completes an orbit");
        let moved = orbit_state
            .iter()
            .zip(shelf_state.iter())
            .any(|(a, b)| (a - b).abs() > 1e-8);
        assert!(moved, "orbit completion returned the input");

        const SHELF: f64 = -1.0;
        const TARGET: f64 = -10.0;
        let hit_tol = crate::DEFAULT_HIT_TOL;
        let same = |left: ArrayView1<f64>, right: ArrayView1<f64>| {
            left.len() == right.len()
                && left
                    .iter()
                    .zip(right.iter())
                    .all(|(a, b)| (a - b).abs() <= 1e-8)
        };
        let found_at = std::sync::atomic::AtomicUsize::new(usize::MAX);
        let mut relax = |ledger: &mut Ledger, state: ArrayView1<f64>, steps: usize| {
            assert!(ledger.charge());
            if steps == cfg.polish_records {
                (TARGET, orbit_state.clone())
            } else if same(state, orbit_state.view()) {
                found_at.store(ledger.spent(), std::sync::atomic::Ordering::Relaxed);
                (TARGET, orbit_state.clone())
            } else {
                (SHELF, shelf_state.clone())
            }
        };
        let mut gradient = |ledger: &mut Ledger, state: ArrayView1<f64>| {
            assert!(ledger.charge());
            let marked = found_at.load(std::sync::atomic::Ordering::Relaxed);
            if same(state, orbit_state.view())
                && marked != usize::MAX
                && ledger
                    .encounters()
                    .iter()
                    .all(|(_, energy)| *energy != TARGET)
            {
                // The validating gradient is charged before the record.
                // Later calls on this geometry are not the discovery.
                found_at.store(ledger.spent(), std::sync::atomic::Ordering::Relaxed);
            }
            Some(Array1::zeros(state.len()))
        };
        let mut ledger = Ledger::new(10_000);
        let mut rng = StdRng::seed_from_u64(11);
        let out = run_with_gradient(
            &cfg,
            shelf_state.view(),
            &mut ledger,
            &mut relax,
            Some(&mut gradient),
            &mut rng,
        )
        .expect("finite start");

        let spent = found_at.load(std::sync::atomic::Ordering::Relaxed);
        assert_ne!(spent, usize::MAX, "orbit quench ran");
        assert_eq!(out.orbits.0, 1, "orbit completion did not run once");
        assert_eq!(out.best, TARGET);
        assert!(
            ledger
                .encounters()
                .iter()
                .any(|(at, energy)| *at == spent && *energy == TARGET),
            "ledger encounters {:?}, record at {spent}",
            ledger.encounters()
        );
        let force_to_hit = out
            .improvements
            .iter()
            .find(|(_, _, _, energy)| crate::energy_hits(*energy, TARGET, hit_tol))
            .map(|(_, charged, _, _)| *charged);
        assert_eq!(force_to_hit, Some(spent));
        assert!(
            out.charged > spent,
            "final spent {} is not after the record at {spent}",
            out.charged
        );
        assert!(
            out.improvements
                .iter()
                .filter(|(_, _, _, energy)| crate::energy_hits(*energy, TARGET, hit_tol))
                .count()
                == 1
        );
        let shelf_energy = out
            .improvements
            .iter()
            .find(|(_, _, _, energy)| (*energy - SHELF).abs() <= 1e-12)
            .map(|(_, _, _, energy)| *energy)
            .expect("shelf row");
        assert!(!crate::energy_hits(shelf_energy, TARGET, hit_tol));
    }
}

/// Descriptor for basin keying, matched to the metric that will compare it.
///
/// A sorted distance spectrum is permutation and rotation invariant already, so
/// Euclidean distance on it is a usable if scale-broken notion of sameness.
/// A shape metric quotients out those symmetries itself and needs the
/// coordinates, so the two cannot be mixed.
pub enum ClusterFingerprint {
    /// Actual rigid-body site distances, separated by chemical species.
    RigidBodies {
        /// Number of centers and rotation vectors in the state.
        molecules: usize,
        /// Body-frame geometry used by the objective.
        geometry: crate::rigid_body::RigidBodyGeometry,
    },
    /// Sorted pairwise distances, compared by Euclidean distance.
    Spectrum(SortedPairs),
    /// Coordinates, for a metric that does its own matching.
    Coordinates,
    /// Sorted per-point pair energies, keying on how well each point is bound
    /// rather than on how far apart the points are.
    Sites(SiteEnergies),
    /// Sorted distances with the two-body and three-body kernel spectra
    /// appended, compared by Euclidean distance.
    Triplet(Box<crate::tensor_id::TripletSpectrum>),
    /// Per-site coordination numbers, smoothed into a kernel density estimate.
    Coordination(Box<crate::morphology::CoordinationKde>),
    /// Steinhardt bond-order parameters of the whole cluster.
    #[cfg(feature = "featomic")]
    Steinhardt(Box<crate::morphology::SteinhardtQ>),
    /// Leading principal component of the SOAP power spectrum, fitted online.
    #[cfg(feature = "featomic")]
    SoapProjection(Box<crate::morphology::SoapProjection>),
    /// Coordinates put in a canonical order against a fixed reference, so
    /// Euclidean distance between two of them is a shape distance.
    #[cfg(feature = "ira")]
    Canonical(Box<crate::shape::CanonicalOrder>),
    /// Coloured core ring-graph key: one point per superbasin, spread over
    /// four coordinates at least one apart, so any merge radius below one
    /// keys exactly on the superbasin.
    Core {
        /// Optional atomic numbers, one per point.
        species: Option<Vec<u32>>,
    },
    /// Unit high-`l` mean SOAP. Packing superbasin, not an isomer.
    #[cfg(feature = "featomic")]
    SoapMean {
        /// SOAP neighbour cutoff in the coordinate units.
        rcut: f64,
        /// Optional atomic numbers, one per point.
        species: Option<Vec<u32>>,
    },
}

/// The keying a config asks for, honouring the older boolean.
fn effective_keying(cfg: &Config) -> Keying {
    if cfg.shape_keyed && cfg.keying == Keying::Distances {
        Keying::Shape
    } else {
        cfg.keying
    }
}

impl ClusterFingerprint {
    /// The descriptor a given keying requires.
    pub fn for_keying(n_points: usize, shape_keyed: bool) -> Self {
        Self::of(
            n_points,
            if shape_keyed {
                Keying::Shape
            } else {
                Keying::Distances
            },
        )
    }

    /// The descriptor for a named keying, without a reference.
    ///
    /// [`Keying::Canonical`] needs one and falls back to the distance spectrum
    /// here; callers that want it should use [`ClusterFingerprint::of_with`].
    pub fn of(n_points: usize, keying: Keying) -> Self {
        Self::of_with(n_points, keying, &Array1::zeros(0))
    }

    /// The descriptor for a named keying, against `reference`, with the
    /// [`Keying::Triplet`] kernel width at its Lennard-Jones default.
    pub fn of_with(n_points: usize, keying: Keying, reference: &Array1<f64>) -> Self {
        Self::of_tuned(n_points, keying, reference, 2.5)
    }

    /// The descriptor for a named keying, against `reference`, with the kernel
    /// width `sigma` for [`Keying::Triplet`]. `sigma` carries the length units
    /// of the coordinates.
    pub fn of_tuned(n_points: usize, keying: Keying, reference: &Array1<f64>, sigma: f64) -> Self {
        Self::of_full(n_points, keying, reference, sigma, 1.0)
    }

    /// The descriptor for a named keying at a length scale of `scale`, the
    /// potential's `r_min` over `2^(1/6)`, which moves the neighbour shells
    /// the morphology descriptors cut between.
    pub fn of_scaled(n_points: usize, keying: Keying, reference: &Array1<f64>, scale: f64) -> Self {
        Self::of_full(n_points, keying, reference, 2.5, scale)
    }

    /// Every named keying, with the triplet kernel width and the length scale.
    pub fn of_full(
        n_points: usize,
        keying: Keying,
        reference: &Array1<f64>,
        sigma: f64,
        scale: f64,
    ) -> Self {
        #[cfg(not(feature = "ira"))]
        let _ = reference;
        #[cfg(not(feature = "featomic"))]
        let _ = scale;
        match keying {
            Keying::Coordination => {
                let mut kde = crate::morphology::CoordinationKde::for_lj(n_points, scale);
                // The bin centres are a measurement; COORD_BINS and
                // COORD_SIGMA override them without a rebuild.
                if let Ok(v) = std::env::var("COORD_BINS") {
                    let bins: Vec<f64> = v
                        .split(',')
                        .filter_map(|t| t.trim().parse::<f64>().ok())
                        .collect();
                    if !bins.is_empty() {
                        kde.bins = bins;
                    }
                }
                if let Ok(v) = std::env::var("COORD_SIGMA")
                    && let Ok(sg) = v.parse::<f64>()
                    && sg > 0.0
                {
                    kde.sigma = sg;
                }
                ClusterFingerprint::Coordination(Box::new(kde))
            }
            #[cfg(feature = "featomic")]
            Keying::Q4 => ClusterFingerprint::Steinhardt(Box::new(
                crate::morphology::SteinhardtQ::q4(n_points, scale),
            )),
            #[cfg(feature = "featomic")]
            Keying::Q4Q6 => ClusterFingerprint::Steinhardt(Box::new(
                crate::morphology::SteinhardtQ::q4q6(n_points, scale),
            )),
            #[cfg(feature = "featomic")]
            Keying::Soap => ClusterFingerprint::SoapProjection(Box::new(
                crate::morphology::SoapProjection::new(n_points, scale),
            )),
            // Without featomic there is no spherical expansion; falling back
            // to the distance spectrum would run an arm that reports itself as
            // a Q4 bias and is not one.
            #[cfg(not(feature = "featomic"))]
            Keying::Q4 | Keying::Q4Q6 | Keying::Soap => {
                panic!("keying {keying:?} needs the `featomic` feature")
            }
            Keying::Shape => ClusterFingerprint::Coordinates,
            Keying::Core => ClusterFingerprint::Core { species: None },
            Keying::Distances => ClusterFingerprint::Spectrum(SortedPairs { n_points }),
            Keying::Sites => ClusterFingerprint::Sites(SiteEnergies { n_points }),
            Keying::Triplet => ClusterFingerprint::Triplet(Box::new(
                crate::tensor_id::TripletSpectrum::new(n_points).with_sigma(sigma),
            )),
            Keying::SoapPacking => ClusterFingerprint::Spectrum(SortedPairs { n_points }),
            #[cfg(feature = "ira")]
            Keying::Canonical => {
                if reference.len() == 3 * n_points {
                    ClusterFingerprint::Canonical(Box::new(crate::shape::CanonicalOrder::new(
                        reference.clone(),
                        1.8,
                    )))
                } else {
                    ClusterFingerprint::Spectrum(SortedPairs { n_points })
                }
            }
            #[cfg(not(feature = "ira"))]
            Keying::Canonical => ClusterFingerprint::Spectrum(SortedPairs { n_points }),
        }
    }

    /// Descriptor from the live config, so SOAP packing carries cutoff
    /// and species.
    pub fn of_config(cfg: &Config, reference: &Array1<f64>) -> Self {
        if cfg.move_library.is_rigid_body()
            && effective_keying(cfg) == Keying::Distances
            && let Some(geometry) = cfg.rigid_body_geometry.as_ref()
        {
            return Self::RigidBodies {
                molecules: cfg.n_points,
                geometry: geometry.clone(),
            };
        }
        match effective_keying(cfg) {
            Keying::Core => ClusterFingerprint::Core {
                species: cfg.species.clone(),
            },
            Keying::SoapPacking => {
                #[cfg(feature = "featomic")]
                {
                    ClusterFingerprint::SoapMean {
                        rcut: 3.5 * cfg.length_scale,
                        species: cfg.species.clone(),
                    }
                }
                #[cfg(not(feature = "featomic"))]
                {
                    ClusterFingerprint::Spectrum(SortedPairs {
                        n_points: cfg.n_points,
                    })
                }
            }
            other => Self::of_full(
                cfg.n_points,
                other,
                reference,
                cfg.keying_sigma,
                cfg.morphology_scale,
            ),
        }
    }
}

impl Fingerprint for ClusterFingerprint {
    fn describe(&self, x: ArrayView1<f64>) -> Array1<f64> {
        match self {
            ClusterFingerprint::RigidBodies {
                molecules,
                geometry,
            } => geometry.describe(*molecules, x),
            ClusterFingerprint::Spectrum(s) => s.describe(x),
            ClusterFingerprint::Coordinates => x.to_owned(),
            ClusterFingerprint::Core { species } => {
                let key = crate::corekey::core_key_nn(
                    x,
                    species.as_deref().unwrap_or(&[]),
                    crate::corekey::CoreRule::default(),
                );
                Array1::from(key.coordinates().to_vec())
            }
            ClusterFingerprint::Sites(s) => s.describe(x),
            ClusterFingerprint::Triplet(t) => t.describe(x),
            ClusterFingerprint::Coordination(c) => c.describe(x),
            #[cfg(feature = "featomic")]
            ClusterFingerprint::Steinhardt(s) => s.describe(x),
            #[cfg(feature = "featomic")]
            ClusterFingerprint::SoapProjection(s) => s.describe(x),
            #[cfg(feature = "ira")]
            ClusterFingerprint::Canonical(c) => c.describe(x),
            #[cfg(feature = "featomic")]
            ClusterFingerprint::SoapMean { rcut, species } => {
                crate::featomic_hop::soap_cloud_mean(x, *rcut, species.as_deref(), None)
            }
        }
    }
}

#[cfg(test)]
mod descriptor_reuse_tests {
    use super::*;
    use crate::methods::warm_lbfgs::WarmLbfgs;
    use crate::potentials::{PairPotential, random_tip4p_cluster};

    const POINTS: usize = 13;
    const WATERS: usize = 10;

    /// Three quenched Lennard-Jones minima and one unquenched start, the
    /// kinds of state a hop describes.
    fn lennard_jones_states() -> Vec<Array1<f64>> {
        let cfg = Config::for_cluster(POINTS);
        let potential = PairPotential::lennard_jones(POINTS);
        let mut rng = StdRng::seed_from_u64(29);
        [true, true, true, false]
            .into_iter()
            .map(|quench| {
                let start = random_cluster_in_radius(
                    POINTS,
                    cfg.start_radius(),
                    cfg.min_separation,
                    &mut rng,
                );
                if quench {
                    let (_, minimum, _) = WarmLbfgs::default()
                        .minimize(start.view(), 500, |x| Some(potential.value_and_gradient(x)));
                    minimum
                } else {
                    start
                }
            })
            .collect()
    }

    fn assert_same_bits(label: &str, observed: &Array1<f64>, expected: &Array1<f64>) {
        assert_eq!(observed.len(), expected.len(), "{label}: length changed");
        for (component, (a, b)) in observed.iter().zip(expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label}: component {component} changed"
            );
        }
    }

    /// The hop computes `bias.cv(x)` for the incumbent before the quench and
    /// carries that descriptor to the acceptance test and the deposit. This
    /// is exact only if a later call on the same coordinates returns the same
    /// bits, after calls on other states and after deposits, and if a bias
    /// built the same way returns them too.
    fn assert_repeat_calls_bit_identical(cfg: &Config, states: &[Array1<f64>]) {
        let keying = effective_keying(cfg);
        assert_ne!(keying, Keying::Soap, "the hop recomputes SOAP descriptors");
        let build = || {
            BasinBias::new(
                ClusterFingerprint::of_config(cfg, &states[0]),
                cfg.merge_radius,
                cfg.bias_height,
                cfg.bias_gamma,
            )
        };
        let mut bias = build();
        let first: Vec<Array1<f64>> = states.iter().map(|x| bias.cv(x.view())).collect();
        assert!(
            first.iter().all(|descriptor| !descriptor.is_empty()),
            "{keying:?}: an empty descriptor checks nothing"
        );
        for descriptor in &first {
            bias.deposit(descriptor.view(), cfg.temperature);
        }
        for (x, expected) in states.iter().zip(&first).rev() {
            assert_same_bits(&format!("{keying:?} repeat"), &bias.cv(x.view()), expected);
        }
        let fresh = build();
        for (x, expected) in states.iter().zip(&first) {
            assert_same_bits(&format!("{keying:?} fresh"), &fresh.cv(x.view()), expected);
        }
    }

    fn assert_keying_repeats(keying: Keying, builds: fn(&ClusterFingerprint) -> bool) {
        let mut cfg = Config::for_cluster(POINTS);
        cfg.keying = keying;
        let states = lennard_jones_states();
        assert!(
            builds(&ClusterFingerprint::of_config(&cfg, &states[0])),
            "{keying:?} built another descriptor"
        );
        assert_repeat_calls_bit_identical(&cfg, &states);
    }

    #[test]
    fn distances_descriptor_repeats_bit_for_bit() {
        assert_keying_repeats(Keying::Distances, |fingerprint| {
            matches!(fingerprint, ClusterFingerprint::Spectrum(_))
        });
    }

    #[test]
    fn sites_descriptor_repeats_bit_for_bit() {
        assert_keying_repeats(Keying::Sites, |fingerprint| {
            matches!(fingerprint, ClusterFingerprint::Sites(_))
        });
    }

    #[test]
    fn triplet_descriptor_repeats_bit_for_bit() {
        assert_keying_repeats(Keying::Triplet, |fingerprint| {
            matches!(fingerprint, ClusterFingerprint::Triplet(_))
        });
    }

    #[test]
    fn core_descriptor_repeats_bit_for_bit() {
        assert_keying_repeats(Keying::Core, |fingerprint| {
            matches!(fingerprint, ClusterFingerprint::Core { .. })
        });
    }

    #[test]
    fn coordination_descriptor_repeats_bit_for_bit() {
        assert_keying_repeats(Keying::Coordination, |fingerprint| {
            matches!(fingerprint, ClusterFingerprint::Coordination(_))
        });
    }

    #[test]
    fn shape_descriptor_repeats_bit_for_bit() {
        assert_keying_repeats(Keying::Shape, |fingerprint| {
            matches!(fingerprint, ClusterFingerprint::Coordinates)
        });
    }

    /// With `featomic`, SOAP packing keys on the mean SOAP descriptor.
    #[cfg(feature = "featomic")]
    #[test]
    fn soap_packing_descriptor_repeats_bit_for_bit() {
        assert_keying_repeats(Keying::SoapPacking, |fingerprint| {
            matches!(fingerprint, ClusterFingerprint::SoapMean { .. })
        });
    }

    /// Without `featomic`, SOAP packing keys on the distance spectrum.
    #[cfg(not(feature = "featomic"))]
    #[test]
    fn soap_packing_descriptor_repeats_bit_for_bit() {
        assert_keying_repeats(Keying::SoapPacking, |fingerprint| {
            matches!(fingerprint, ClusterFingerprint::Spectrum(_))
        });
    }

    /// With `ira`, the canonical keying orders and aligns each structure
    /// against the reference.
    #[cfg(feature = "ira")]
    #[test]
    fn canonical_descriptor_repeats_bit_for_bit() {
        assert_keying_repeats(Keying::Canonical, |fingerprint| {
            matches!(fingerprint, ClusterFingerprint::Canonical(_))
        });
    }

    /// Without `ira`, the canonical keying falls back to the distance spectrum.
    #[cfg(not(feature = "ira"))]
    #[test]
    fn canonical_descriptor_repeats_bit_for_bit() {
        assert_keying_repeats(Keying::Canonical, |fingerprint| {
            matches!(fingerprint, ClusterFingerprint::Spectrum(_))
        });
    }

    #[cfg(feature = "featomic")]
    #[test]
    fn q4_descriptor_repeats_bit_for_bit() {
        assert_keying_repeats(Keying::Q4, |fingerprint| {
            matches!(fingerprint, ClusterFingerprint::Steinhardt(_))
        });
    }

    #[cfg(feature = "featomic")]
    #[test]
    fn q4q6_descriptor_repeats_bit_for_bit() {
        assert_keying_repeats(Keying::Q4Q6, |fingerprint| {
            matches!(fingerprint, ClusterFingerprint::Steinhardt(_))
        });
    }

    #[test]
    fn rigid_body_descriptor_repeats_bit_for_bit() {
        let cfg = Config::for_tip4p(WATERS);
        let mut rng = StdRng::seed_from_u64(31);
        let states: Vec<Array1<f64>> = (0..4)
            .map(|_| random_tip4p_cluster(WATERS, &mut rng))
            .collect();
        assert!(matches!(
            ClusterFingerprint::of_config(&cfg, &states[0]),
            ClusterFingerprint::RigidBodies { .. }
        ));
        assert_repeat_calls_bit_identical(&cfg, &states);
    }
}

#[cfg(test)]
mod geometry_guards {
    use super::{
        contain, min_pair_distance, recentre, separate_to_overlap_rule, structure_is_sane,
    };
    use ndarray::Array1;

    #[test]
    fn recentre_puts_the_centre_of_mass_at_the_origin() {
        let mut x = Array1::from_vec(vec![1.0, 2.0, 3.0, 3.0, 4.0, 5.0]);
        recentre(&mut x, 2);
        for axis in 0..3 {
            let centre = 0.5 * (x[axis] + x[3 + axis]);
            assert!(centre.abs() < 1e-12, "{centre}");
        }
    }

    #[test]
    fn contain_pulls_an_outside_point_onto_the_sphere() {
        let mut x = Array1::from_vec(vec![3.0, 0.0, 0.0, 0.2, 0.0, 0.0]);
        contain(&mut x, 2, 1.0);
        let radius = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
        assert!((radius - 1.0).abs() < 1e-12);
        assert!((x[3] - 0.2).abs() < 1e-12);
    }

    #[test]
    fn one_atom_has_no_pair_and_a_non_finite_state_is_not_sane() {
        assert!(min_pair_distance(Array1::from_vec(vec![1.0, 0.0, 0.0]).view()).is_infinite());
        let pair = Array1::from_vec(vec![0.0, 0.0, 0.0, 3.0, 0.0, 0.0]);
        assert!((min_pair_distance(pair.view()) - 3.0).abs() < 1e-12);
        assert!(structure_is_sane(pair.view(), 1.0));
        assert!(!structure_is_sane(pair.view(), 4.0));
        let mut broken = pair.clone();
        broken[0] = f64::NAN;
        assert!(!structure_is_sane(broken.view(), 1.0));
    }

    #[test]
    fn overlap_repair_refuses_a_bad_rule_and_separates_a_clash() {
        let mut x = Array1::from_vec(vec![0.0, 0.0, 0.0, 0.1, 0.0, 0.0]);
        let before = x.clone();
        assert!(!separate_to_overlap_rule(&mut x, None, 0.0, None));
        assert!(!separate_to_overlap_rule(&mut x, None, f64::NAN, None));
        assert_eq!(x, before);
        assert!(separate_to_overlap_rule(&mut x, None, 0.5, None));
        assert!(min_pair_distance(x.view()) >= 0.5);
        let mut one = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        assert!(separate_to_overlap_rule(&mut one, None, 0.5, None));
        let groups = vec![vec![0], vec![1]];
        let mut grouped = Array1::from_vec(vec![0.0, 0.0, 0.0, 0.05, 0.0, 0.0]);
        assert!(separate_to_overlap_rule(
            &mut grouped,
            Some(&groups),
            0.4,
            None
        ));
        assert!(min_pair_distance(grouped.view()) >= 0.4);
    }
}

#[cfg(test)]
mod call_floor_tests {
    use super::*;
    use crate::methods::warm_lbfgs::WarmLbfgs;
    use crate::potentials::PairPotential;
    use rand::RngCore;

    /// Every `random::<f64>()` is the same value, so a rejection draw can
    /// place the first point and no other.
    struct ConstantBits(u64);

    impl RngCore for ConstantBits {
        fn next_u32(&mut self) -> u32 {
            self.next_u64() as u32
        }

        fn next_u64(&mut self) -> u64 {
            self.0
        }

        fn fill_bytes(&mut self, dest: &mut [u8]) {
            let mut offset = 0;
            while offset < dest.len() {
                let bytes = self.next_u64().to_le_bytes();
                let n = (dest.len() - offset).min(8);
                dest[offset..offset + n].copy_from_slice(&bytes[..n]);
                offset += n;
            }
        }
    }

    const POINTS: usize = 13;
    const FLOOR: f64 = 0.9;

    fn distance(x: &Array1<f64>, a: usize, b: usize) -> f64 {
        (0..3)
            .map(|axis| (x[3 * a + axis] - x[3 * b + axis]).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    /// Relaxations started inside [`FLOOR`], and the charged calls.
    fn starts_inside_the_floor(floor: Option<f64>) -> (usize, usize) {
        let mut cfg = Config::for_cluster(POINTS);
        cfg.call_floor = floor;
        let potential = PairPotential::lennard_jones(POINTS);
        let mut inside = 0usize;
        let mut optimiser = WarmLbfgs::default();
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            if min_pair_distance(x) <= FLOOR {
                inside += 1;
            }
            optimiser.forget();
            let (value, relaxed, _) = optimiser.minimize(x, steps, |v| {
                led.charge().then(|| potential.value_and_gradient(v))
            });
            (value, relaxed)
        };
        let mut rng = StdRng::seed_from_u64(11);
        let start =
            random_cluster_in_radius(POINTS, cfg.start_radius(), cfg.min_separation, &mut rng);
        let mut ledger = Ledger::new(20_000);
        let outcome =
            run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("finite start");
        (inside, outcome.charged)
    }

    #[test]
    fn a_declared_floor_keeps_every_relaxation_off_it() {
        let (bare, _) = starts_inside_the_floor(None);
        assert!(
            bare > 0,
            "the moves never reach the floor, so nothing is tested"
        );
        let (floored, charged) = starts_inside_the_floor(Some(FLOOR));
        assert_eq!(floored, 0, "{floored} relaxations started inside the floor");
        assert!(charged > 0);
    }

    #[test]
    fn a_result_that_arrives_after_the_stop_is_recorded_only_when_it_is_sane() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        const ATOMS: usize = 4;
        const COLLAPSED_ENERGY: f64 = -1000.0;
        let tetrahedron = |edge: f64| {
            let a = edge / (2.0 * 2.0_f64.sqrt());
            Array1::from(vec![a, a, a, a, -a, -a, -a, a, -a, -a, -a, a])
        };
        let sane = tetrahedron(1.6);
        assert!(min_pair_distance(sane.view()) > 1.064);
        let mut collapsed = sane.clone();
        for axis in 0..3 {
            collapsed[3 + axis] = collapsed[axis] + if axis == 0 { 0.1 } else { 0.0 };
        }

        let mut stopped_runs = 0;
        for stop_call in 2..=6usize {
            let mut cfg = Config::for_cluster(ATOMS);
            cfg.call_floor = Some(FLOOR);
            cfg.call_floor_elements = Some(vec![6; ATOMS]);
            assert!(quench_is_sane(&cfg, -1.0, sane.view()));
            assert!(!quench_is_sane(&cfg, COLLAPSED_ENERGY, collapsed.view()));

            let flag = Arc::new(AtomicBool::new(false));
            let calls = AtomicUsize::new(0);
            let stopper = flag.clone();
            let mut relax = |_: &mut Ledger, _: ArrayView1<f64>, _: usize| {
                let call = calls.fetch_add(1, Ordering::Relaxed) + 1;
                if call == stop_call {
                    stopper.store(true, Ordering::Relaxed);
                    (COLLAPSED_ENERGY, collapsed.clone())
                } else {
                    (-1.0 - 0.01 * call as f64, sane.clone())
                }
            };
            let mut ledger = Ledger::with_stop(1_000_000, flag.clone());
            let mut rng = StdRng::seed_from_u64(5);
            let outcome =
                run(&cfg, sane.view(), &mut ledger, &mut relax, &mut rng).expect("finite start");
            if !flag.load(Ordering::Relaxed) {
                continue;
            }
            stopped_runs += 1;
            assert!(
                ledger.best > COLLAPSED_ENERGY / 2.0,
                "stop at call {stop_call} recorded the collapsed geometry: {}",
                ledger.best
            );
            assert!(
                outcome.unconverged_records >= 1,
                "stop at call {stop_call} barred nothing"
            );
        }
        assert!(
            stopped_runs >= 2,
            "the stop was reached on {stopped_runs} runs"
        );
    }

    #[test]
    fn a_zero_step_read_inside_the_floor_is_refused_where_it_stands() {
        let mut cfg = Config::for_cluster(2);
        cfg.call_floor = Some(FLOOR);
        let inside = Array1::from(vec![0.0, 0.0, 0.0, 0.5, 0.0, 0.0]);
        let seen = std::sync::Mutex::new(Vec::new());
        let mut relax = |_: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            seen.lock().unwrap().push((steps, x.to_owned()));
            (-1.0, x.to_owned())
        };
        let mut ledger = Ledger::new(10);
        let (energy, state) = relax_off_call_floor(&cfg, &mut relax, &mut ledger, inside.view(), 0);
        assert!(energy.is_nan());
        assert_eq!(state, inside);
        assert!(seen.lock().unwrap().is_empty());
        let (energy, state) = relax_off_call_floor(&cfg, &mut relax, &mut ledger, inside.view(), 5);
        assert_eq!(energy, -1.0);
        assert!(clears_call_floor(state.view(), FLOOR));
        cfg.call_floor = None;
        let (energy, state) = relax_off_call_floor(&cfg, &mut relax, &mut ledger, inside.view(), 0);
        assert_eq!((energy, state), (-1.0, inside.clone()));
        let seen = seen.into_inner().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].0, 5);
        assert!(clears_call_floor(seen[0].1.view(), FLOOR));
        assert_eq!(seen[1], (0, inside));
    }

    #[test]
    fn a_floor_that_is_not_a_positive_distance_is_refused() {
        let mut cfg = Config::for_cluster(POINTS);
        cfg.call_floor = Some(f64::NAN);
        let err = cfg.validate().expect_err("a NaN call floor is refused");
        assert!(err.0.contains("call floor"), "{err}");
    }

    #[test]
    fn call_floor_elements_must_name_every_point() {
        let mut cfg = Config::for_cluster(POINTS);
        cfg.call_floor = Some(FLOOR);
        cfg.call_floor_elements = Some(vec![14; POINTS - 1]);
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, _: usize| {
            let _ = led.charge();
            (0.0, x.to_owned())
        };
        let mut rng = StdRng::seed_from_u64(3);
        let start =
            random_cluster_in_radius(POINTS, cfg.start_radius(), cfg.min_separation, &mut rng);
        let err = run(
            &cfg,
            start.view(),
            &mut Ledger::new(10),
            &mut relax,
            &mut rng,
        )
        .expect_err("call-floor elements must name every point");
        assert!(matches!(err, SearchError::InvalidConfig(_)), "{err}");
    }

    #[test]
    fn opening_moves_only_the_pairs_on_the_floor() {
        let mut x = Array1::from(vec![
            0.0, 0.0, 0.0, 1.3, 0.0, 0.0, 0.0, 5.0, 0.0, 0.2, 5.0, 0.0,
        ]);
        let before = x.clone();
        let frozen = [false, false, true, false];
        assert!(open_call_floor(&mut x, FLOOR, 1.1, Some(&frozen)));
        assert_eq!(
            distance(&x, 0, 1).to_bits(),
            distance(&before, 0, 1).to_bits()
        );
        assert!((distance(&x, 2, 3) - 1.1).abs() < 1.0e-12);
        assert_eq!(
            &x.as_slice().unwrap()[6..9],
            &before.as_slice().unwrap()[6..9]
        );
        assert!(clears_call_floor(x.view(), FLOOR));
    }

    #[test]
    fn coincident_atoms_are_opened_and_two_frozen_ones_are_refused() {
        let mut x = Array1::from(vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
        assert!(open_call_floor(&mut x, FLOOR, 1.0, None));
        assert!((distance(&x, 0, 1) - 1.0).abs() < 1.0e-12);
        let mut held = Array1::from(vec![0.0, 0.0, 0.0, 0.5, 0.0, 0.0]);
        assert!(!open_call_floor(&mut held, FLOOR, 1.0, Some(&[true, true])));
    }

    #[test]
    fn an_element_floor_is_the_scaled_covalent_radii() {
        assert!((element_call_floor(14, 14, FLOOR) - 0.70 * 2.22).abs() < 1.0e-12);
        assert!((element_call_floor(6, 6, FLOOR) - 0.70 * 1.52).abs() < 1.0e-12);
        assert!((element_call_floor(1, 1, FLOOR) - 0.70 * 0.62).abs() < 1.0e-12);
        assert!((element_call_floor(6, 1, FLOOR) - 0.70 * (0.76 + 0.31)).abs() < 1.0e-12);
        for za in 0..=96 {
            for zb in za..=96 {
                let floor = element_call_floor(za, zb, FLOOR);
                let radius_a = super::moves::covalent_radius(za);
                let radius_b = super::moves::covalent_radius(zb);
                if radius_a > 0.0 && radius_b > 0.0 {
                    let from_radii = COVALENT_CALL_FRACTION * (radius_a + radius_b);
                    assert!(
                        (floor - from_radii).abs() < 1.0e-12,
                        "{za}-{zb} floor {floor} was raised above {from_radii}"
                    );
                } else {
                    assert_eq!(floor, FLOOR, "{za}-{zb}");
                }
                let shortest = shortest_bond_length(za, zb);
                if shortest > floor {
                    assert!(floor < shortest, "{za}-{zb}");
                }
            }
        }
    }

    #[test]
    fn a_physical_h2_clears_the_radius_floor_and_a_collapsed_pair_does_not() {
        let absolute = OVERLAP_CALL_LIMIT;
        let floor = element_call_floor(1, 1, absolute);
        assert!((floor - 0.70 * 0.62).abs() < 1.0e-12);
        assert!(floor < 0.741);
        let elements = [1u32, 1];
        let call = CallFloor {
            absolute,
            elements: Some(&elements),
        };
        let physical = Array1::from(vec![0.0, 0.0, 0.0, 0.741, 0.0, 0.0]);
        let collapsed = Array1::from(vec![0.0, 0.0, 0.0, 0.20, 0.0, 0.0]);
        assert!(call.clears(physical.view()));
        assert!(clears_species_sanity(physical.view(), &elements, absolute));
        assert!(!call.clears(collapsed.view()));
        assert!(!clears_species_sanity(
            collapsed.view(),
            &elements,
            absolute
        ));
        assert!(0.20 <= element_call_floor(1, 1, 0.0));
    }

    #[test]
    fn species_sanity_rejects_compression_but_keeps_multiple_bonds() {
        let silicon = [14, 14];
        let compressed = Array1::from(vec![0.0, 0.0, 0.0, 1.40, 0.0, 0.0]);
        let at_floor = Array1::from(vec![0.0, 0.0, 0.0, 1.60, 0.0, 0.0]);
        let physical = Array1::from(vec![0.0, 0.0, 0.0, 2.20, 0.0, 0.0]);
        assert!(!clears_species_sanity(compressed.view(), &silicon, FLOOR));
        assert!(clears_species_sanity(at_floor.view(), &silicon, FLOOR));
        assert!(clears_species_sanity(physical.view(), &silicon, FLOOR));

        let carbon = [6, 6];
        let triple = Array1::from(vec![0.0, 0.0, 0.0, 1.20, 0.0, 0.0]);
        assert!(clears_species_sanity(triple.view(), &carbon, FLOOR));
    }

    #[test]
    fn a_detached_covalent_atom_is_not_a_recordable_minimum() {
        let mut cfg = Config::for_cluster(3);
        cfg.call_floor = Some(FLOOR);
        cfg.call_floor_elements = Some(vec![14; 3]);
        let connected = Array1::from(vec![0.0, 0.0, 0.0, 2.3, 0.0, 0.0, 4.6, 0.0, 0.0]);
        let detached = Array1::from(vec![0.0, 0.0, 0.0, 2.3, 0.0, 0.0, 6.8, 0.0, 0.0]);

        assert!(quench_is_sane(&cfg, -1.0, connected.view()));
        assert!(clears_species_sanity(
            detached.view(),
            cfg.call_floor_elements.as_deref().unwrap(),
            FLOOR
        ));
        assert!(!quench_is_sane(&cfg, -2.0, detached.view()));
    }

    #[test]
    fn species_sanity_accepts_a_physical_water_bond_and_refuses_a_collapsed_pair() {
        let water = [8, 1, 1];
        let at = |oh: f64| Array1::from(vec![0.0, 0.0, 0.0, oh, 0.0, 0.0, -0.24, 0.93, 0.0]);
        assert!(clears_species_sanity(at(0.957).view(), &water, FLOOR));
        assert!(clears_species_sanity(at(0.97).view(), &water, FLOOR));
        assert!(clears_species_sanity(at(0.85).view(), &water, FLOOR));
        assert!(!clears_species_sanity(at(0.60).view(), &water, FLOOR));

        let mut cfg = Config::for_cluster(3);
        cfg.call_floor = Some(FLOOR);
        cfg.call_floor_elements = Some(water.to_vec());
        assert!(quench_is_sane(&cfg, -1.0, at(0.957).view()));
        assert!(!quench_is_sane(&cfg, -1.0, at(0.60).view()));
    }

    #[test]
    fn no_pair_is_floored_above_a_physical_bond_for_its_elements() {
        for (za, zb, length) in [
            (8u32, 1u32, 0.957),
            (1, 1, 0.741),
            (7, 1, 1.012),
            (9, 1, 0.917),
            (6, 6, 1.20),
            (14, 14, 2.20),
        ] {
            assert!(element_call_floor(za, zb, 0.0) < length, "{za}-{zb}");
            assert!(
                element_call_floor(za, zb, OVERLAP_CALL_LIMIT) < length,
                "{za}-{zb} at the 0.90 A absolute"
            );
        }
        assert!(element_call_floor(8, 1, FLOOR) < 0.957);
    }

    #[test]
    fn a_geometry_the_call_floor_opened_is_sane_for_the_species_check() {
        for elements in [vec![14u32; 3], vec![6; 3], vec![8, 1, 1]] {
            let floor = CallFloor {
                absolute: FLOOR,
                elements: Some(&elements),
            };
            let mut x = Array1::from(vec![0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.1, 0.15, 0.0]);
            assert!(!floor.clears(x.view()));
            assert!(!clears_species_sanity(x.view(), &elements, FLOOR));
            assert!(floor.open(&mut x, None));
            assert!(
                clears_species_sanity(x.view(), &elements, FLOOR),
                "{elements:?}"
            );
            let mut cfg = Config::for_cluster(3);
            cfg.call_floor = Some(FLOOR);
            cfg.call_floor_elements = Some(elements.clone());
            assert!(quench_is_sane(&cfg, -1.0, x.view()), "{elements:?}");
        }
    }

    #[test]
    fn a_floor_without_elements_is_the_single_floor() {
        let mut rng = StdRng::seed_from_u64(7);
        let floor = CallFloor {
            absolute: FLOOR,
            elements: None,
        };
        for _ in 0..200 {
            let x: Array1<f64> = (0..3 * 6).map(|_| rng.random_range(0.0..2.0)).collect();
            assert_eq!(floor.clears(x.view()), clears_call_floor(x.view(), FLOOR));
            let mut single = x.clone();
            let mut paired = x.clone();
            let opened = open_call_floor(&mut single, FLOOR, CALL_FLOOR_OPENING * FLOOR, None);
            assert_eq!(floor.open(&mut paired, None), opened);
            assert!(
                single
                    .iter()
                    .zip(paired.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }

    #[test]
    fn a_silicon_pair_is_opened_past_its_element_floor() {
        let elements = [14u32; 3];
        let floor = CallFloor {
            absolute: FLOOR,
            elements: Some(&elements),
        };
        let mut x = Array1::from(vec![0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.6, 2.3, 0.0]);
        assert!(clears_call_floor(x.view(), FLOOR));
        assert!(!floor.clears(x.view()));
        assert!(floor.open(&mut x, None));
        let target = CALL_FLOOR_OPENING * element_call_floor(14, 14, FLOOR);
        assert!((distance(&x, 0, 1) - target).abs() < 1.0e-12);
        assert!(floor.clears(x.view()));
        assert!(distance(&x, 0, 2) > floor.pair(0, 2));
    }

    #[test]
    fn random_cluster_in_radius_never_returns_short_vector() {
        let mut rng = StdRng::seed_from_u64(29);
        let x = random_cluster(4, 0.7, 1.4, &mut rng);
        assert_eq!(x.len(), 12);
        for i in 0..4 {
            for j in (i + 1)..4 {
                assert!(distance(&x, i, j) + 1.0e-12 >= 1.4);
            }
        }
    }

    fn points_of(x: &Array1<f64>) -> Vec<[f64; 3]> {
        (0..x.len() / 3)
            .map(|i| [x[3 * i], x[3 * i + 1], x[3 * i + 2]])
            .collect()
    }

    /// The requested sphere cannot hold the points, so the draw has to grow
    /// it. The grown points are not the collinear fallback.
    #[test]
    fn random_cluster_in_radius_expands_a_sphere_that_cannot_hold_the_points() {
        let n = 5;
        let radius = 0.05;
        let sep = 1.2;
        let mut rng = StdRng::seed_from_u64(11);
        let x = random_cluster_in_radius(n, radius, sep, &mut rng);
        assert_eq!(x.len(), 3 * n);
        for i in 0..n {
            for j in (i + 1)..n {
                assert!(
                    distance(&x, i, j) + 1.0e-12 >= sep,
                    "points {i} and {j} overlap"
                );
            }
        }
        let pts = points_of(&x);
        assert!(
            pts.iter()
                .any(|p| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() > radius + 1.0e-8),
            "every point still lies in the original sphere"
        );
        let off_axis = pts
            .iter()
            .filter(|p| p[1].abs() > 1.0e-8 || p[2].abs() > 1.0e-8)
            .count();
        assert!(
            off_axis >= 3,
            "expansion collapsed onto the fallback line ({off_axis} points off axis)"
        );
    }

    /// A generator that repeats one sample accepts the first point and then
    /// nothing. The remaining points are the line fallback.
    #[test]
    fn random_cluster_in_radius_falls_back_to_a_separated_line() {
        let n = 4;
        let sep = 1.5;
        let mut rng = ConstantBits(0);
        let x = random_cluster_in_radius(n, 2.0, sep, &mut rng);
        assert_eq!(x.len(), 3 * n);
        let pts = points_of(&x);
        for i in 1..n {
            assert!(
                pts[i][1].abs() < 1.0e-12 && pts[i][2].abs() < 1.0e-12,
                "point {i} is not on the fallback line: {:?}",
                pts[i]
            );
            let step = pts[i][0] - pts[i - 1][0];
            assert!(
                (step - sep).abs() < 1.0e-9,
                "fallback step {step} is not {sep}"
            );
        }
        for i in 0..n {
            for j in (i + 1)..n {
                assert!(distance(&x, i, j) + 1.0e-12 >= sep);
            }
        }
    }

    #[test]
    fn scaled_liquid_start_matches_unit_and_scales_covariantly() {
        for seed in [0_u64, 7, 29] {
            let cfg_unit = Config::recommended(38);
            let mut rng_a = StdRng::seed_from_u64(seed);
            let mut rng_b = StdRng::seed_from_u64(seed);
            let a = cfg_unit.scaled_liquid_start(38, &mut rng_a);
            let b = random_cluster(38, 0.7, cfg_unit.min_separation, &mut rng_b);
            assert!(
                a.iter()
                    .zip(b.iter())
                    .all(|(u, v)| u.to_bits() == v.to_bits())
            );

            let cfg4 = Config::recommended(4);
            let cfg4_scaled = Config::recommended_with_scales(4, 2.0, 3.0);
            let mut rng_u = StdRng::seed_from_u64(seed);
            let mut rng_s = StdRng::seed_from_u64(seed);
            let u = cfg4.scaled_liquid_start(4, &mut rng_u);
            let s = cfg4_scaled.scaled_liquid_start(4, &mut rng_s);
            assert_eq!(s.len(), 12);
            for (ui, si) in u.iter().zip(s.iter()) {
                assert!((si - 2.0 * ui).abs() < 1.0e-12);
            }
        }
    }

    #[test]
    fn search_start_is_the_liquid_start_the_search_relaxes_first() {
        let bits = |x: ArrayView1<f64>| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for n in [13_usize, 38, 75] {
            let cfg = Config::recommended(n);
            let radius = cfg.liquid_start_radius(n);
            for seed in [0_u64, 11] {
                let start = search_start(&cfg, &mut StdRng::seed_from_u64(seed));
                let liquid = cfg.scaled_liquid_start(n, &mut StdRng::seed_from_u64(seed));
                assert_eq!(bits(start.view()), bits(liquid.view()), "n = {n}");
                let reach = start
                    .exact_chunks(3)
                    .into_iter()
                    .map(|p| p.dot(&p).sqrt())
                    .fold(0.0_f64, f64::max);
                assert!(reach <= radius, "n = {n}, seed {seed}: {reach} > {radius}");

                let mut relaxed = Vec::new();
                let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, _: usize| {
                    let _ = led.charge();
                    relaxed.push(x.to_owned());
                    (x.dot(&x), x.to_owned())
                };
                let mut ledger = Ledger::new(4);
                let _ =
                    optimize_with_energy_gradient(&cfg, &mut ledger, &mut relax, None, None, seed);
                let first = relaxed.first().expect("the search relaxes its start");
                assert_eq!(bits(first.view()), bits(start.view()), "n = {n}");
            }
        }
    }

    #[test]
    fn scaled_four_point_lj_search_seed_29_preserves_dimension() {
        let pot = crate::potentials::PairPotential::lennard_jones(4);
        let cfg = Config::recommended_with_scales(4, 2.0, 3.0);
        let mut ledger = Ledger::new(120);
        let (out, _stats) =
            crate::methods::cluster_search::search(&pot, &cfg, &mut ledger, 29).unwrap();
        assert_eq!(out.best_state.as_ref().unwrap().len(), 12);
        // This seed reaches the four-point minimum. The hop count pins the
        // walk; a shape check stays green if the search takes another path.
        // `pytest/test_cluster_config_parity.py` holds the same record for
        // the Python entry point.
        assert!((out.best - -5.999999973829119).abs() < 1.0e-12);
        assert_eq!(out.hops, 2);
    }
}

#[cfg(test)]
mod nonfinite_proposal_regression_tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    /// A relaxation may hand back a finite energy with a coordinate it could
    /// not resolve. The chain adopts that state, so every move applied to it
    /// proposes a coordinate that is not finite. The temperature is left
    /// finite: `TsallisVisit` sanitises a NaN temperature, so a NaN
    /// temperature never reaches the boundary this test is about.
    #[test]
    fn nonfinite_proposals_are_refused_before_relaxation() {
        for library in [MoveLibrary::Visit, MoveLibrary::WalesDoye] {
            let mut cfg = Config::for_cluster(4);
            cfg.move_library = library;
            cfg.max_hops = None;
            let mut rng = StdRng::seed_from_u64(9);
            let start = random_cluster(cfg.n_points, 0.7, cfg.min_separation, &mut rng);
            assert!(start.iter().all(|value| value.is_finite()));
            let budget = 7;
            let mut ledger = Ledger::new(budget);
            let mut relax_calls = 0usize;
            let mut relax = |ledger: &mut Ledger, state: ArrayView1<f64>, _steps: usize| {
                assert!(ledger.charge());
                assert!(
                    state.iter().all(|value| value.is_finite()),
                    "relax saw a non-finite proposal on call {}",
                    relax_calls + 1
                );
                relax_calls += 1;
                let mut relaxed = state.to_owned();
                if relax_calls == 1 {
                    relaxed[0] = f64::NAN;
                }
                (0.0, relaxed)
            };

            let out = run(&cfg, start.view(), &mut ledger, &mut relax, &mut rng).expect("run");
            assert_eq!(out.stop, Some(HopStop::Budget));
            assert_eq!(relax_calls, 1, "only the initial quench may reach relax");
            assert!(
                out.hops > 4 * budget,
                "every refused proposal costs a hop: {} hops",
                out.hops
            );
        }
    }
}
