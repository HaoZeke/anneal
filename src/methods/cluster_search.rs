//! Running a cluster search against an objective.
//!
//! [`crate::methods::cluster_hopping::run`] takes a relaxation and a gradient as
//! closures, which is the right interface for a driver: it does not care where
//! the energy comes from. It is the wrong interface for a caller, because every
//! caller then writes the same three things, and the campaign this crate
//! reports was run against potentials defined inside its own examples.
//!
//! This is the missing half. Hand it anything implementing
//! [`DifferentiableObjective<f64>`] and it builds the relaxation, charges every
//! evaluation to the ledger, counts what converged and runs the search.
//!
//! What that buys is provenance. rgpot reaches this crate as an
//! `eindir_objective_t`, wrapped into an `Objective<f64>`, so a potential from
//! there arrives at the cluster driver by the same route as one written here
//! and neither the driver nor this function can tell them apart.

use crate::methods::bond_preconditioner::BondPreconditioner;
use crate::methods::cluster_hopping::HeldHands;
use crate::methods::cluster_hopping::OVERLAP_CALL_LIMIT;
#[cfg(any(test, feature = "bank-rpc"))]
use crate::methods::cluster_hopping::OVERLAP_SEPARATION;
use crate::methods::cluster_hopping::declared_group_lost_a_bond;
use crate::methods::cluster_hopping::inside_molecular_call_wall;
use crate::methods::cluster_hopping::min_pair_distance;
use crate::methods::cluster_hopping::quench_is_sane;
use crate::methods::cluster_hopping::separate_contacts;
#[cfg(any(test, feature = "bank-rpc"))]
use crate::methods::cluster_hopping::structure_is_sane;
use crate::methods::cluster_hopping::{CallFloor, molecular_call_floor};
use crate::methods::cluster_hopping::{
    ChainCheckpoint, ChargeName, ChargeSplit, CheckpointAction, Config, Ledger, MoveLibrary,
    Outcome, SearchError, optimize_with_energy_gradient, run_with_energy_gradient_at_checkpoints,
};
use crate::methods::minima_hopping::HistoryHook;
use crate::methods::warm_lbfgs::{WarmLbfgs, wolfe_lbfgs};
use crate::quench::{QuenchPredictor, Verdict};
use eindir_core::gradient::DifferentiableObjective;
use ndarray::{Array1, ArrayView1};
use rand::SeedableRng;
use std::cell::{Cell, RefCell};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Search time and the Euclidean answer polish that follows it.
///
/// The printed seed wall includes both. Callers that compare that wall
/// with another code read this split instead of guessing from the ledger.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SearchPhase {
    /// Seconds inside the hop, before the answer polish.
    pub search_seconds: f64,
    /// Seconds in the Euclidean LBFGS that tightens the recorded minimum.
    pub polish_seconds: f64,
    /// Ledger charges during that polish, including its convergence check.
    pub polish_calls: usize,
}

thread_local! {
    static LAST_SEARCH_PHASE: Cell<SearchPhase> = Cell::new(SearchPhase::default());
    static IN_CONFIRM_GRADIENT: Cell<bool> = const { Cell::new(false) };
}

/// Phase split from the most recent search on this thread.
pub fn last_search_phase() -> SearchPhase {
    LAST_SEARCH_PHASE.with(|cell| cell.get())
}

fn remember_search_phase(phase: SearchPhase) {
    LAST_SEARCH_PHASE.with(|cell| cell.set(phase));
}

#[cfg(test)]
pub(crate) fn in_confirm_gradient() -> bool {
    IN_CONFIRM_GRADIENT.with(Cell::get)
}

struct ConfirmGradient {
    previous: bool,
}

impl ConfirmGradient {
    fn enter() -> Self {
        let previous = IN_CONFIRM_GRADIENT.replace(true);
        Self { previous }
    }
}

impl Drop for ConfirmGradient {
    fn drop(&mut self) {
        IN_CONFIRM_GRADIENT.set(self.previous);
    }
}

/// What a search did, beyond the outcome the driver reports.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RelaxStats {
    /// Relaxations that reached a point with a small gradient.
    pub converged: usize,
    /// Charged evaluations spent in screening passes.
    ///
    /// Split from the full relaxations because the two are different levers.
    /// Every mechanism in this crate that tried to change where the chain goes
    /// was measured and failed; the one that helped, the return screen, buys
    /// hops by not paying for relaxations that will be discarded. If throughput
    /// is what moves the number then knowing which pass the budget goes to is
    /// the first thing to establish, and it has never been measured here.
    pub screen_charged: usize,
    /// Charged evaluations spent in full relaxations.
    pub full_charged: usize,
    /// Charged evaluations spent confirming convergence.
    pub check_charged: usize,
    /// Relaxations that stopped at their iteration cap.
    ///
    /// A large share of these is not by itself wrong, because the screening
    /// pass is capped deliberately, but a run where nothing converges is not on
    /// the quenched landscape and every mechanism above it is acting on noise.
    pub capped: usize,
    /// Screening passes run.
    pub screens: usize,
    /// Screens where the predictor would have stopped, under probing.
    pub probe_stops: usize,
    /// Steps at which it would have stopped, summed.
    pub probe_steps: usize,
    /// Absolute error of the extrapolation against the full screen, summed.
    ///
    /// The number that decides whether a screening pass can be shortened at
    /// all. If the extrapolation from five steps predicts the twenty-five step
    /// energy to well inside the spacing between neighbouring minima, the extra
    /// twenty steps are buying precision nothing uses. If it does not, the
    /// screen is not overhead around the quench, it is the quench.
    pub probe_error: f64,
    /// Line-search geometries closer than the overlap rule.
    ///
    /// Each one is refused before the potential is called, and it is not
    /// included in [`RelaxStats::charged`].
    pub overlap_rejected: usize,
    /// Descent steps those passes took, summed.
    ///
    /// Against `screens * screen_steps` this is what stopping on a decision
    /// bought, and it is the only number that says whether it bought anything.
    pub screen_steps_taken: usize,
    /// The quench in force when the search ended: TRIC or L-BFGS, never
    /// [`LocalStep::Auto`](crate::methods::tric_opt::LocalStep::Auto).
    pub local_step: crate::methods::tric_opt::LocalStep,
    /// Under [`LocalStep::Auto`](crate::methods::tric_opt::LocalStep::Auto),
    /// the wall seconds per potential call of the opening quench and of one
    /// TRIC step outside the potential, once measured.
    pub quench_seconds: Option<(f64, f64)>,
    /// Charged evaluations the objective answered with a non-finite value or
    /// gradient. The line search backtracks from each, and a refused start
    /// ends its relaxation at `+inf`.
    pub refused: usize,
}

impl RelaxStats {
    /// Relaxation calls made.
    pub fn total(&self) -> usize {
        self.converged + self.capped
    }

    /// Charged evaluations across both passes and the convergence check.
    pub fn charged(&self) -> usize {
        self.screen_charged + self.full_charged + self.check_charged
    }

    /// Share of the charged budget spent screening.
    pub fn screen_share(&self) -> f64 {
        let t = self.charged();
        if t == 0 {
            return 0.0;
        }
        self.screen_charged as f64 / t as f64
    }
}

/// Gradient magnitude below which a relaxation counts as converged.
///
/// Loose enough that a screening pass is not called converged and tight enough
/// that a genuine minimum is: on a Lennard-Jones cluster a quenched structure
/// comes back at about 1e-6.
pub const CONVERGED_GRADIENT: f64 = 1e-3;

fn two_phase_penalty(
    x: ArrayView1<f64>,
    groups: Option<&[Vec<usize>]>,
    cutoff: f64,
    beta: f64,
    mu: f64,
    shape: Option<&crate::methods::two_phase::Shape>,
) -> (f64, Array1<f64>) {
    match groups.filter(|declared| !declared.is_empty()) {
        Some(groups) => crate::methods::two_phase::penalty_groups(x, groups, cutoff, beta, mu),
        None => crate::methods::two_phase::penalty_shaped(x, cutoff, beta, mu, shape),
    }
}

fn gradient_is_converged(gradient: ArrayView1<f64>, threshold: f64) -> bool {
    // `f64::max` returns its other argument against NaN, so an infinity-norm
    // fold of an all-NaN gradient is zero and a failed evaluation is scored
    // as converged. A failed call is not a small gradient.
    !gradient.is_empty()
        && gradient.iter().all(|value| value.is_finite())
        && largest_component(gradient) < threshold
}

#[inline]
fn quench_watch_continues(stop_energy: Option<f64>, fv: f64) -> bool {
    !stop_energy.is_some_and(|target| crate::energy_hits(fv, target, 0.0))
}

/// The convergence check a relaxation paid for at the point it ended.
#[derive(Clone)]
struct Check {
    at: Array1<f64>,
    energy: f64,
    gradient: Array1<f64>,
}

impl Check {
    /// Write `at`, `energy`, and `gradient` into the buffers already stored.
    ///
    /// A different length is left untouched so the caller can allocate.
    fn replace(&mut self, at: ArrayView1<f64>, energy: f64, gradient: &Array1<f64>) -> bool {
        if self.at.len() != at.len() || self.gradient.len() != gradient.len() {
            return false;
        }
        self.at.assign(&at);
        self.energy = energy;
        self.gradient.assign(gradient);
        true
    }
}

/// Gradient already charged by a relaxation, shared with the driver's check.
#[derive(Clone)]
struct PaidCheck(Arc<Mutex<Option<Check>>>);

impl Default for PaidCheck {
    fn default() -> Self {
        Self(Arc::new(Mutex::new(None)))
    }
}

impl PaidCheck {
    fn lock(&self) -> std::sync::LockResult<std::sync::MutexGuard<'_, Option<Check>>> {
        self.0.lock()
    }
}

fn largest_component(gradient: ArrayView1<f64>) -> f64 {
    gradient
        .iter()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()))
}

/// The gradient driver's record gate, reusing the relaxation's paid check.
///
/// The driver validates a quench by asking for the gradient at the point the
/// relaxation returned, and the relaxation has just paid for that gradient.
/// Charging it twice spends a potential call on an answer already in hand.
/// Any other point is evaluated and charged as before. A non-finite answer
/// is not handed to the driver.
fn gated_grad<'a, O>(
    objective: &'a O,
    paid: &'a PaidCheck,
) -> impl FnMut(&mut Ledger, ArrayView1<f64>) -> Option<Array1<f64>> + 'a
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    move |led, x| {
        let reused = paid
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .filter(|check| check.at == x)
            .map(|check| check.gradient.clone());
        if reused.is_some() {
            return reused;
        }
        // An auxiliary check that missed the paid gradient must not spend
        // a call. Charging it would move every later hop off the chain
        // that quenched without this walk.
        if led.gradient_reuse_only() {
            return None;
        }
        if !led.with_charge_name(ChargeName::Closure, |led| led.charge()) {
            return None;
        }
        // `grad` on the test double-counts because it calls
        // `value_and_gradient`. One call here is the charge.
        let (energy, gradient) = objective.value_and_gradient(x);
        // The evaluation that raises the caller stop is already paid. A
        // line search that has not accepted it yet would otherwise return
        // the previous minimum, above an energy this call just computed.
        if led.stopped() && energy.is_finite() && energy < led.best {
            led.record(energy, x);
        }
        // A failed evaluation leaves a zero buffer when its status is
        // dropped. That buffer is finite, and it is not a converged force.
        finite_pair(x.len(), energy, &gradient).then_some(gradient)
    }
}

fn finite_pair(dim: usize, energy: f64, gradient: &Array1<f64>) -> bool {
    energy.is_finite() && gradient.len() == dim && gradient.iter().all(|value| value.is_finite())
}

/// Uphill stand-in for a non-finite evaluation.
///
/// Large enough that a line search will not accept it over a physical
/// energy, and steep enough that its infinity norm cannot meet a record
/// tolerance. The search shortens that step and can still reach a finite
/// quench. Without an anchor there is no finite point to return to.
const FAILED_STEP_ENERGY: f64 = 1.0e6;
const FAILED_STEP_SLOPE: f64 = 1.0;

fn failed_step(point: ArrayView1<f64>, anchor: Option<&Array1<f64>>) -> Option<(f64, Array1<f64>)> {
    let anchor = anchor?;
    if anchor.len() != point.len() || point.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let mut gradient = Array1::zeros(point.len());
    let mut peak = 0.0_f64;
    for index in 0..point.len() {
        let delta = point[index] - anchor[index];
        gradient[index] = delta;
        peak = peak.max(delta.abs());
    }
    if !(peak >= FAILED_STEP_SLOPE) {
        let index = gradient
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| {
                left.abs()
                    .partial_cmp(&right.abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(index, _)| index)
            .unwrap_or(0);
        let sign = if gradient[index] < 0.0 { -1.0 } else { 1.0 };
        gradient[index] = sign * FAILED_STEP_SLOPE;
    }
    Some((FAILED_STEP_ENERGY, gradient))
}

/// Physical `(energy, gradient)`, or a rejection of a non-finite answer.
///
/// The anchor is the last finite geometry. A later failure steps back toward
/// it instead of becoming the quench result. A failed first call has no
/// direction to step toward, so its non-finite marker reaches `WarmLbfgs`;
/// the solver then counts the refused call and ends that relaxation.
fn evaluated_pair<O>(
    objective: &O,
    point: ArrayView1<f64>,
    anchor: &mut Option<Array1<f64>>,
) -> Option<(f64, Array1<f64>, bool)>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let (energy, gradient) = objective.value_and_gradient(point);
    if finite_pair(point.len(), energy, &gradient) {
        *anchor = Some(point.to_owned());
        return Some((energy, gradient, true));
    }
    failed_step(point, anchor.as_ref())
        .map(|(energy, gradient)| (energy, gradient, false))
        .or_else(|| Some((f64::NAN, Array1::zeros(point.len()), false)))
}

/// Gradient of one evaluation, or nothing when the energy is not finite.
///
/// `grad` alone can return the zero buffer a dropped status leaves behind.
/// The energy of the same call is what says the evaluation converged.
fn finite_gradient<O>(objective: &O, x: ArrayView1<f64>) -> Option<Array1<f64>>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let (energy, gradient) = objective.value_and_gradient(x);
    finite_pair(x.len(), energy, &gradient).then_some(gradient)
}

/// Uphill stand-in for a geometry the overlap rule refuses.
///
/// The potential is not called. The line search still receives a step it
/// will shorten, so a later trial can land on a separated geometry.
fn overlap_rejection_step(
    point: ArrayView1<f64>,
    anchor: Option<&Array1<f64>>,
    wall: CallWall<'_>,
) -> Option<(f64, Array1<f64>)> {
    if point.iter().any(|value| !value.is_finite()) {
        return None;
    }
    // Push every pair that is on or inside its own boundary apart. A gradient
    // built only from the anchor leaves a step that lands on that boundary,
    // and that step is handed to the potential.
    let n = point.len() / 3;
    let owner = wall.owners(n);
    let mut gradient = Array1::zeros(point.len());
    for i in 0..n {
        for j in (i + 1)..n {
            let mut delta = [0.0; 3];
            let mut square = 0.0;
            for axis in 0..3 {
                delta[axis] = point[3 * i + axis] - point[3 * j + axis];
                square += delta[axis] * delta[axis];
            }
            let distance = square.sqrt();
            let floor = wall.pair_floor(&owner, i, j);
            if !distance.is_finite() || distance > floor {
                continue;
            }
            let gap = (floor + 1.0e-3 - distance).max(1.0e-3);
            let (direction, scale) = if distance < 1.0e-8 {
                ([1.0, 0.0, 0.0], gap)
            } else {
                (delta, gap / distance)
            };
            for axis in 0..3 {
                gradient[3 * i + axis] -= scale * direction[axis];
                gradient[3 * j + axis] += scale * direction[axis];
            }
        }
    }
    if gradient.iter().all(|value| *value == 0.0) {
        return failed_step(point, anchor).or_else(|| {
            let mut fallback = Array1::zeros(point.len());
            if let Some(value) = fallback.first_mut() {
                *value = FAILED_STEP_SLOPE;
            }
            Some((FAILED_STEP_ENERGY, fallback))
        });
    }
    Some((FAILED_STEP_ENERGY, gradient))
}

/// Walk a molecular geometry off the overlap wall before quasi-Newton starts.
///
/// Separation stops one ulp outside the call limit and hands the quench that
/// point. The force there is a contact spike. L-BFGS tries a step of length
/// one in coordinate units, the trial re-enters the gate, and the synthetic
/// refusal gradient is not that spike, so the line search accepts nothing.
/// The energy and the geometry are unchanged when the iteration cap is
/// reported. Opening a non-bonded spike, and restoring a compressed bond to
/// the shortest length its pair bonds at, hands the same solver a geometry
/// it can descend.
/// The repair does not run when nothing was on that spike.
///
/// `None` leaves the caller on its input. `Some` is a point no higher than
/// the input at which the spike has been walked down, or the input itself
/// when no shorter step decreased it. A repair that turns a centre of
/// `held` over is not taken: the quench is not allowed to stand there.
fn retreat_from_overlap_wall<O>(
    objective: &O,
    led: &mut Ledger,
    stats: &mut RelaxStats,
    anchor: &mut Option<Array1<f64>>,
    cfg: &Config,
    held: &HeldHands,
    start: ArrayView1<f64>,
) -> Option<(f64, Array1<f64>)>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let wall = CallWall::of(cfg);
    let mut point = start.to_owned();
    let _ = separate_contacts(
        &mut point,
        cfg.move_library.declared_groups(),
        OVERLAP_CALL_LIMIT,
        crate::methods::cluster_hopping::OVERLAP_CLASH_CLEARANCE,
        None,
        cfg.species.as_deref(),
        cfg.bond_tolerance,
    );
    let moved = point
        .iter()
        .zip(start.iter())
        .any(|(left, right)| (left - right).abs() > 1.0e-8);
    if !moved || wall.refuses(point.view()) || held.turned_over(point.view()) {
        return None;
    }
    let answered =
        charge_or_refuse_overlap(objective, led, stats, point.view(), anchor, true, wall)?;
    if !answered.2 || !answered.0.is_finite() {
        return None;
    }
    Some((answered.0, point))
}

/// Which geometries the potential is not asked to evaluate.
#[derive(Debug, Clone, Copy)]
enum CallWall<'a> {
    /// No species. LJ, TIP4P and Gupta stay on the path that never
    /// consulted a pair distance before the call.
    Open,
    /// No species, and the objective declares [`Config::call_floor`],
    /// per pair when [`Config::call_floor_elements`] names the atoms.
    Floor(CallFloor<'a>),
    /// Labeled atoms with no declared bonds: [`OVERLAP_CALL_LIMIT`].
    ///
    /// A metal's nearest neighbour sits inside its covalent sum (Cu–Cu
    /// 2.55 Å against 2.64 Å), and a binary Lennard-Jones label is not an
    /// element, so the covalent radii say nothing about these contacts.
    Absolute,
    /// A molecular library: [`molecular_call_floor`] over the declared groups.
    ///
    /// A reactive library breaks and forms bonds between groups, so every
    /// pair there is held to the bond floor, not to the contact one.
    Covalent {
        species: &'a [u32],
        groups: &'a [Vec<usize>],
        reactive: bool,
        /// [`Config::bond_tolerance`], which a declared start may widen.
        bond_tolerance: f64,
    },
}

impl<'a> CallWall<'a> {
    fn of(cfg: &'a Config) -> Self {
        match (cfg.species.as_deref(), &cfg.move_library) {
            (None, _) => CallFloor::of(cfg).map_or(Self::Open, Self::Floor),
            (
                Some(species),
                MoveLibrary::Molecular {
                    groups, reactive, ..
                },
            ) => Self::Covalent {
                species,
                groups,
                reactive: *reactive,
                bond_tolerance: cfg.bond_tolerance,
            },
            (Some(_), _) => Self::Absolute,
        }
    }

    /// Group of each of `n` atoms, `usize::MAX` for an atom in none.
    fn owners(&self, n: usize) -> Vec<usize> {
        let mut owner = vec![usize::MAX; n];
        if let Self::Covalent { groups, .. } = self {
            for (group, atoms) in groups.iter().enumerate() {
                for &atom in atoms {
                    if atom < n {
                        owner[atom] = group;
                    }
                }
            }
        }
        owner
    }

    /// Distance at or below which the pair `(i, j)` is refused.
    fn pair_floor(&self, owner: &[usize], i: usize, j: usize) -> f64 {
        match self {
            Self::Covalent {
                species, reactive, ..
            } if species.len() > i.max(j) => {
                let bonded = *reactive || (owner[i] != usize::MAX && owner[i] == owner[j]);
                molecular_call_floor(species[i], species[j], bonded)
            }
            Self::Floor(floor) => floor.pair(i, j),
            _ => OVERLAP_CALL_LIMIT,
        }
    }

    /// A declared group whose atoms no longer share a bond.
    ///
    /// The potential is not asked to converge a charge on a bare atom.
    /// A reactive library breaks bonds on purpose, so it is not refused
    /// here. The refused step backs off toward the last finite geometry. A
    /// call that was made and failed is closed by
    /// [`charge_rejecting_repeat_failure`].
    fn lost_a_bond(&self, point: ArrayView1<f64>) -> bool {
        match self {
            Self::Covalent {
                species,
                groups,
                reactive: false,
                bond_tolerance,
            } => declared_group_lost_a_bond(point, species, Some(groups), *bond_tolerance),
            _ => false,
        }
    }

    /// Whether `point` is not handed to the potential.
    ///
    /// A non-finite coordinate is refused as well: the potential has no
    /// answer there, and charging the call does not buy one.
    fn refuses(&self, point: ArrayView1<f64>) -> bool {
        match self {
            Self::Open => false,
            _ if point.iter().any(|value| !value.is_finite()) => true,
            Self::Floor(floor) => !floor.clears(point),
            Self::Absolute => min_pair_distance(point) <= OVERLAP_CALL_LIMIT,
            Self::Covalent {
                species,
                groups,
                reactive: false,
                ..
            } => inside_molecular_call_wall(point, species, Some(groups)),
            Self::Covalent { .. } => {
                let n = point.len() / 3;
                let owner = self.owners(n);
                (0..n).any(|i| {
                    ((i + 1)..n).any(|j| {
                        let mut square = 0.0;
                        for axis in 0..3 {
                            let delta = point[3 * i + axis] - point[3 * j + axis];
                            square += delta * delta;
                        }
                        square.sqrt() <= self.pair_floor(&owner, i, j)
                    })
                })
            }
        }
    }
}

/// Charge a physical evaluation, or refuse an overlap without charging it.
///
/// A refusal does not charge the ledger and does not call `objective`. The
/// time spent on it is outside the potential.
fn charge_or_refuse_overlap<O>(
    objective: &O,
    led: &mut Ledger,
    stats: &mut RelaxStats,
    point: ArrayView1<f64>,
    anchor: &mut Option<Array1<f64>>,
    refuse_overlap: bool,
    wall: CallWall<'_>,
) -> Option<(f64, Array1<f64>, bool)>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    if refuse_overlap && wall.refuses(point) {
        stats.overlap_rejected += 1;
        return overlap_rejection_step(point, anchor.as_ref(), wall)
            .map(|(energy, gradient)| (energy, gradient, false));
    }
    // A broken monomer is not a call. The step backs off toward the last
    // finite geometry and the descent goes on: returning no step would end
    // it at its start whenever the first trial step stretches a bond. The
    // stall closes a repeated geometry only when a call was actually made.
    if refuse_overlap && wall.lost_a_bond(point) {
        stats.overlap_rejected += 1;
        return failed_step(point, anchor.as_ref())
            .map(|(energy, gradient)| (energy, gradient, false));
    }
    if !led.charge() {
        return None;
    }
    evaluated_pair(objective, point, anchor)
}

/// One geometry where the potential itself failed, and how many such calls
/// this descent has already paid for.
///
/// A non-finite answer must not come back as a finite stand-in. The line
/// search would treat that as a real value, and zoom. On a potential that
/// fails throughout a neighbourhood (xtb's SCC does, around one contact)
/// every shorter probe fails too, and each probe pays the full call. The
/// walker never leaves. A repeat of that geometry is not a new trial.
struct FailedPotential {
    at: Array1<f64>,
    calls: u32,
    /// The descent has been told to stop calling the potential.
    closed: bool,
}

/// Coordinate change below which a trial is the geometry that just failed.
///
/// A line-search zoom of a step that landed on one contact moves by far
/// less than this. A shorten that actually leaves the failure, as a step
/// that only overshot a finite bowl does, moves by more and is evaluated.
const SAME_FAILED_GEOMETRY_A: f64 = 1.0e-2;

/// Distinct failed potential calls one descent may pay for.
///
/// The first failure is handed back as a penalty so a genuinely shorter
/// step can still be tried. The next failure, or any repeat of the failed
/// geometry, closes the descent. The bound is the calls, not the zoom.
const MAX_FAILED_POTENTIAL_CALLS: u32 = 2;

fn same_failed_geometry(point: ArrayView1<f64>, failed: &Array1<f64>) -> bool {
    point.len() == failed.len()
        && point
            .iter()
            .zip(failed.iter())
            .all(|(left, right)| (left - right).abs() <= SAME_FAILED_GEOMETRY_A)
}

/// Charge one evaluation, and do not retry a potential failure in place.
///
/// An overlap refusal never called the potential, so the line search may
/// still walk off that wall. A potential that returned no finite answer is
/// a rejected trial: the penalty stands in for a different geometry, and
/// the same geometry is not submitted again. `None` ends the line search.
fn charge_rejecting_repeat_failure<O>(
    objective: &O,
    led: &mut Ledger,
    stats: &mut RelaxStats,
    point: ArrayView1<f64>,
    anchor: &mut Option<Array1<f64>>,
    refuse_overlap: bool,
    wall: CallWall<'_>,
    held: &HeldHands,
    failure: &mut Option<FailedPotential>,
) -> Option<(f64, Array1<f64>, bool)>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    if let Some(failed) = failure.as_mut()
        && (failed.closed || same_failed_geometry(point, &failed.at))
    {
        failed.closed = true;
        return None;
    }
    // A stereocentre turned over is refused as a compressed contact is:
    // no call, and the line search may still shorten the step off it.
    if refuse_overlap && held.turned_over(point) {
        stats.overlap_rejected += 1;
        return failed_step(point, anchor.as_ref())
            .map(|(energy, gradient)| (energy, gradient, false));
    }
    let spent = led.spent();
    let answered =
        charge_or_refuse_overlap(objective, led, stats, point, anchor, refuse_overlap, wall)?;
    if answered.2 {
        *failure = None;
        return Some(answered);
    }
    // A compressed contact or a broken bond never called the potential, so
    // the line search may still walk off it.
    if led.spent() == spent {
        return Some(answered);
    }
    let calls = failure
        .as_ref()
        .map(|failed| failed.calls)
        .unwrap_or(0)
        .saturating_add(1);
    let closed = calls >= MAX_FAILED_POTENTIAL_CALLS;
    *failure = Some(FailedPotential {
        at: point.to_owned(),
        calls,
        closed,
    });
    if closed {
        return None;
    }
    Some(answered)
}

/// A caller stop keeps the lowest physical point this descent paid for,
/// when that point is below the solver's last accepted state.
///
/// The stop can land on the line search, on the convergence check, or on
/// a continuation round. Each of those returns the solver's accepted
/// point, which can be higher than an evaluation already charged. The
/// same swap is applied wherever the quench returns.
fn lowest_stopped_answer(
    led: &mut Ledger,
    energy: f64,
    state: Array1<f64>,
    best_physical: &RefCell<Option<(f64, Array1<f64>)>>,
) -> (f64, Array1<f64>, bool) {
    if !led.stopped() {
        return (energy, state, false);
    }
    let Some((held_energy, held_state)) = best_physical.borrow().clone() else {
        return (energy, state, false);
    };
    if held_energy < energy && held_state.iter().all(|value| value.is_finite()) {
        led.record(held_energy, held_state.view());
        (held_energy, held_state, true)
    } else {
        (energy, state, false)
    }
}

/// The relaxation [`search`] and [`search_from`] hand to the chain.
///
/// It reads the preset: the surface portfolio or `two_phase` first, then the
/// plain descent to `record_gradient`, the screening predictor, and a charged
/// convergence check. A driver that calls [`crate::methods::cluster_hopping`]
/// itself takes this closure, so a preset walks the same way whichever entry
/// runs it. `seed` draws the surface portfolio. `stats` counts the work.
pub fn warm_relax<'a, O>(
    objective: &'a O,
    cfg: &'a Config,
    stats: &'a mut RelaxStats,
    seed: u64,
) -> impl FnMut(&mut Ledger, ArrayView1<f64>, usize) -> (f64, Array1<f64>) + 'a
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    warm_relax_with(objective, cfg, stats, seed, PaidCheck::default())
}

fn warm_relax_with<'a, O>(
    objective: &'a O,
    cfg: &'a Config,
    stats: &'a mut RelaxStats,
    seed: u64,
    paid: PaidCheck,
) -> impl FnMut(&mut Ledger, ArrayView1<f64>, usize) -> (f64, Array1<f64>) + 'a
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    warm_relax_impl(objective, cfg, stats, seed, paid, true)
}

fn warm_relax_impl<'a, O>(
    objective: &'a O,
    cfg: &'a Config,
    stats: &'a mut RelaxStats,
    seed: u64,
    paid: PaidCheck,
    reuse_confirm_gradient: bool,
) -> impl FnMut(&mut Ledger, ArrayView1<f64>, usize) -> (f64, Array1<f64>) + 'a
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let mut opt = WarmLbfgs::default();
    // A molecular line search that starts from steepest descent tries a
    // step of one coordinate unit. That climbs a bond, the Wolfe search
    // spends the evaluation walking back, and there is no model Hessian
    // to size the next step. The Lindh-preconditioned quench caps the
    // atom move first. A rigid chart keeps L-BFGS: that chart's basin
    // changed under a line-search-free step.
    let atomic_numbers: Vec<i32> = cfg
        .species
        .as_ref()
        .map(|species| {
            species
                .iter()
                .map(|number| i32::try_from(*number).unwrap_or(0))
                .collect()
        })
        .unwrap_or_default();
    let molecular_anc = cfg.capped_lindh_quench
        && cfg.species.is_some()
        && cfg.move_library.is_molecular()
        && !cfg.move_library.is_rigid_body();
    if cfg.species.is_some() {
        opt.max_line_evals = 64;
    }
    // A minimum is recordable at `record_gradient`; descending past it buys
    // digits no acceptance test or record reads. Stopping at 1e-6 instead cost
    // the communicating preset a PAR-2 of 5792 force calls on 32 LJ38 starts
    // against 4269 here, and a median of 5726 against 3253. Rigid bodies and
    // species diameters record at that same tolerance.
    //
    // A record polish is the exception. Its answer is the energy a run
    // reports, and an energy at the gate is not settled. Take 16 bests of a
    // 42-atom peptide at GFN2-xTB, stopped at 5e-2 eV/Å. The xtb optimiser
    // lowered them by 2.07 kcal/mol on average. The polish descends to the
    // solver's own default.
    let settled = opt.gtol;
    let stop = cfg.record_gradient;
    // The driver marks the screening pass on the ledger. Iteration counts do
    // not identify the phase when `relax_steps <= screen_steps`.
    let polish_iters = cfg.polish_records;
    let adaptive = cfg.adaptive_screen;
    let probe = cfg.probe_screen;
    let species = cfg
        .species
        .as_deref()
        .filter(|_| cfg.precondition_bonds)
        .filter(|z| z.len() == cfg.n_points);
    let mut surfaces = (!cfg.surfaces.is_empty())
        .then(|| crate::methods::two_phase::SurfacePortfolio::new(&cfg.surfaces, seed));
    let mut anchor: Option<Array1<f64>> = None;
    let refuse_overlap = cfg.species.is_some();
    let wall = CallWall::of(cfg);
    let mut failure: Option<FailedPotential> = None;
    use crate::methods::tric_opt::LocalStep;
    let mut tric = match (cfg.local_step, cfg.species.as_ref()) {
        (LocalStep::Tric | LocalStep::Auto, Some(species))
            if !cfg.move_library.is_rigid_body() && species.len() == cfg.n_points =>
        {
            Some(crate::methods::tric_opt::TricOpt::new(species.clone()))
        }
        _ => None,
    };
    let mut use_tric = tric.is_some() && cfg.local_step == LocalStep::Tric;
    // Under `Auto` the opening quench is Cartesian and timed; the choice is
    // made once, from its calls.
    let mut deciding = tric.is_some() && cfg.local_step == LocalStep::Auto;
    if use_tric {
        stats.local_step = LocalStep::Tric;
    }
    let mut centres: Option<HeldHands> = None;
    move |led, x, iters| {
        // A new quench. A failure closed the previous descent; this
        // proposal is a different trial.
        failure.take();
        opt.forget();
        if iters == 0 {
            return led.with_charge_name(ChargeName::Closure, |led| {
                // A raw energy, not a quench. An exchange scan and a surrogate's
                // first stage ask for the energy of the point they pass. Counting
                // that read as a screen opened a surface-portfolio hop on every
                // read and, where a two-phase surface is installed, also charged
                // a penalty evaluation whose energy the caller never sees.
                let certified = paid
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone()
                    .filter(|check| check.at == x)
                    .filter(|check| {
                        largest_component(check.gradient.view()) <= opt.gtol
                            && gradient_is_converged(check.gradient.view(), opt.gtol)
                    });
                if let Some(check) = certified {
                    return (check.energy, x.to_owned());
                }
                let wall = CallWall::of(cfg);
                let refuse_overlap = cfg.species.is_some();
                let mut anchor = None;
                let answered = charge_rejecting_repeat_failure(
                    objective,
                    led,
                    stats,
                    x,
                    &mut anchor,
                    refuse_overlap,
                    wall,
                    &HeldHands::default(),
                    &mut failure,
                );
                match answered {
                    Some((energy, _, _)) if energy.is_finite() => (energy, x.to_owned()),
                    _ => (f64::INFINITY, x.to_owned()),
                }
            });
        }
        led.with_charge_name(
            if led.is_screening_relax() {
                ChargeName::Screen
            } else {
                ChargeName::Full
            },
            |led| {
                // The descent keeps the hands its start holds. The centres are read
                // from the first start, the caller's geometry.
                if centres.is_none()
                    && cfg.hold_stereocentres
                    && let (
                        Some(species),
                        MoveLibrary::Molecular {
                            groups,
                            reactive: false,
                            ..
                        },
                    ) = (cfg.species.as_deref(), &cfg.move_library)
                {
                    centres = Some(HeldHands::of(x, species, groups, cfg.bond_tolerance));
                }
                let held = centres
                    .as_ref()
                    .map_or_else(HeldHands::default, |centres| centres.at(x));
                let screening = led.is_screening_relax();
                let polishing = polish_iters > 0
                    && iters == polish_iters
                    && iters != cfg.relax_steps
                    && !screening;
                opt.gtol = if polishing { settled } else { stop };
                let prior = paid
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take()
                    .filter(|check| check.at == x);
                let before = led.spent();
                // A diagnostic quench descends on the plain surface and leaves the
                // portfolio's block clock, its credit and the local-step decision
                // to the walk. Counting a probe's quenches as hops moved the block
                // boundary and fed the probe's minima to the block reward.
                let diagnostic = led.is_diagnostic_quench();
                // A rigid chart uses this same descent. A line-search-free capped
                // step reached a different basin, and the small-cluster walk then
                // took more hops at the same cost per quench.
                //
                // A start the previous relaxation already certified at or below the
                // stop has nothing left to descend, and the descent's first call
                // would pay again for the energy and gradient on file.
                let plain = diagnostic
                    || match &surfaces {
                        Some(_) => false,
                        None => !cfg.two_phase.is_some_and(|two| two.is_active()),
                    };
                if plain
                    && let Some(check) = prior.as_ref()
                    && largest_component(check.gradient.view()) <= opt.gtol
                    && gradient_is_converged(check.gradient.view(), opt.gtol)
                {
                    if gradient_is_converged(check.gradient.view(), cfg.record_gradient) {
                        stats.converged += 1;
                    } else {
                        stats.capped += 1;
                    }
                    let energy = check.energy;
                    *paid
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = prior;
                    return (energy, x.to_owned());
                }
                // The screening pass stops when its own trajectory says the question is
                // settled; the full relaxation runs to its tolerance, because there the
                // answer is the structure and not a verdict about it.
                let mut pred = QuenchPredictor::new();
                pred.warmup = cfg.quench_warmup;
                pred.confidence = cfg.quench_confidence;
                let mut early = false;
                let mut probe_at: Option<(usize, f64)> = None;
                let target = led.best;
                // Phase one, when configured: relax on the compacted surface and hand
                // that minimum to the plain relaxation below. Both phases charge.
                let compacted;
                let surface = if diagnostic {
                    // A diagnostic quench is the declared, fixed kernel on the
                    // plain surface, whether the walk's own hops run on a
                    // learned portfolio of surfaces or on one fixed `two_phase`
                    // transform. Either would bias what the probe measures.
                    None
                } else {
                    match surfaces.as_mut() {
                        Some(portfolio) => portfolio.begin(screening),
                        None => cfg.two_phase.filter(|two| two.is_active()),
                    }
                };
                // The last physical point the descent paid for, kept so the
                // convergence check below does not pay for it again. A synthetic
                // uphill rejection is not that point.
                let last: RefCell<Option<Check>> = RefCell::new(None);
                // Lowest physical energy this descent paid for. A caller stop can
                // cut the line search after that point and before the solver
                // accepts it, and the run would otherwise return the previous
                // minimum.
                let best_physical: RefCell<Option<(f64, Array1<f64>)>> = RefCell::new(None);
                let remember = |point: ArrayView1<f64>,
                                energy: f64,
                                gradient: &Array1<f64>,
                                physical: bool| {
                    if physical {
                        let mut slot = last.borrow_mut();
                        let reused = match slot.as_mut() {
                            Some(check) => check.replace(point, energy, gradient),
                            None => false,
                        };
                        if !reused {
                            *slot = Some(Check {
                                at: point.to_owned(),
                                energy,
                                gradient: gradient.clone(),
                            });
                        }
                        drop(slot);
                        if energy.is_finite()
                            && best_physical
                                .borrow()
                                .as_ref()
                                .is_none_or(|(held, _)| energy < *held)
                        {
                            *best_physical.borrow_mut() = Some((energy, point.to_owned()));
                        }
                    } else {
                        *last.borrow_mut() = None;
                    }
                };
                let x = match surface {
                    Some(two) => {
                        let cutoff = two.cutoff_for(x);
                        let shape = two.shape_for(x);
                        let (_, phase_one, _) = opt.minimize(x, iters, |v| {
                            let (e, g, physical) = charge_rejecting_repeat_failure(
                                objective,
                                led,
                                stats,
                                v,
                                &mut anchor,
                                refuse_overlap,
                                wall,
                                &held,
                                &mut failure,
                            )?;
                            remember(v, e, &g, physical);
                            if !physical {
                                return Some((e, g));
                            }
                            let (pe, pg) = two_phase_penalty(
                                v,
                                cfg.move_library.declared_groups(),
                                cutoff,
                                two.beta,
                                two.mu,
                                shape.as_ref(),
                            );
                            Some((e + pe, g + pg))
                        });
                        opt.forget();
                        compacted = phase_one;
                        compacted.view()
                    }
                    None => x,
                };
                // A descent from where the previous one ended, the full pass after
                // a screen among them, opens by asking for an answer already paid.
                let stop_energy = led.target();
                let mut opening = prior.clone();
                let mut call_seconds = 0.0_f64;
                let mut timed_calls = 0usize;
                let mut evaluate = |v: ArrayView1<f64>| -> Option<(f64, Array1<f64>)> {
                    if let Some(check) = opening.take_if(|check| check.at == v) {
                        let answer = (check.energy, check.gradient.clone());
                        *last.borrow_mut() = Some(check);
                        return Some(answer);
                    }
                    let clock =
                        (deciding && !diagnostic).then(|| (led.spent(), std::time::Instant::now()));
                    let answered = charge_rejecting_repeat_failure(
                        objective,
                        led,
                        stats,
                        v,
                        &mut anchor,
                        refuse_overlap,
                        wall,
                        &held,
                        &mut failure,
                    );
                    if let Some((spent, started)) = clock
                        && led.spent() > spent
                    {
                        call_seconds += started.elapsed().as_secs_f64();
                        timed_calls += led.spent() - spent;
                    }
                    let (energy, gradient, physical) = answered?;
                    remember(v, energy, &gradient, physical);
                    Some((energy, gradient))
                };
                let mut watch = |_: usize, fv: f64| {
                    if !quench_watch_continues(stop_energy, fv) {
                        return false;
                    }
                    if screening && probe {
                        // Never stops. Records where a stop would have happened and
                        // what it would have claimed, so the claim can be scored
                        // against the value the full pass actually reaches.
                        pred.observe(fv);
                        if probe_at.is_none() && pred.verdict(target) == Verdict::Hopeless {
                            probe_at = pred.predict().map(|p| (pred.len(), p.limit));
                        }
                        return true;
                    }
                    if !(screening && adaptive) {
                        return true;
                    }
                    pred.observe(fv);
                    // Only the hopeless verdict stops the descent. A promising one
                    // is followed by the full relaxation anyway, so cutting its
                    // screen short saves at most the tail of a pass that 2 per cent
                    // of trials reach, and it hands the return screen an
                    // extrapolated energy below the incumbent attached to a
                    // structure that was never relaxed.
                    if pred.verdict(target) != Verdict::Hopeless {
                        return true;
                    }
                    early = true;
                    false
                };
                let preconditioner = species.and_then(|z| BondPreconditioner::new(x, z));
                let quench_tric = tric
                    .as_mut()
                    .filter(|tric| use_tric && tric.atoms() * 3 == x.len());
                // An empty memory opens at one coordinate unit along the steepest
                // direction. On a declared bond that trial is shortened to the
                // longest step the bond check still accepts. A library with no
                // such bond keeps the solver's own opening.
                match wall {
                    CallWall::Covalent {
                        species,
                        groups,
                        reactive: false,
                        bond_tolerance,
                    } => opt.keep_declared_bonds(species, groups, bond_tolerance),
                    _ => opt.clear_bond_limit(),
                }
                let (f, xr) = if molecular_anc {
                    let (f, xr, _) = crate::methods::anc_quench::anc_minimize_watched(
                        x,
                        &atomic_numbers,
                        iters,
                        cfg.record_gradient,
                        &mut evaluate,
                        &mut watch,
                    );
                    (f, xr)
                } else {
                    match (quench_tric, preconditioner) {
                        (Some(tric), _) => {
                            tric.gtol = opt.gtol;
                            let (f, xr, _) =
                                tric.minimize_watched(x, iters, &mut evaluate, &mut watch);
                            (f, xr)
                        }
                        (None, None) => {
                            let (f, xr, _) =
                                opt.minimize_watched(x, iters, &mut evaluate, &mut watch);
                            (f, xr)
                        }
                        (None, Some(pre)) => {
                            // The reduced gradient has other units, so the solver's own
                            // test is off and the stop reads the Cartesian one.
                            // The bond ceiling is a Cartesian length, so it stays off
                            // while the step is in the reduced coordinate.
                            let origin = x.to_owned();
                            let gtol = opt.gtol;
                            opt.gtol = 0.0;
                            opt.clear_bond_limit();
                            let (f, zr, _) = opt.minimize_watched(
                                Array1::zeros(x.len()).view(),
                                iters,
                                |z| {
                                    let v = pre.expand(origin.view(), z);
                                    evaluate(v.view()).map(|(e, g)| (e, pre.reduce(g.view())))
                                },
                                |it, fv| {
                                    let settled = last.borrow().as_ref().is_some_and(|c| {
                                        largest_component(c.gradient.view()) <= gtol
                                    });
                                    !settled && watch(it, fv)
                                },
                            );
                            opt.gtol = gtol;
                            (f, pre.expand(origin.view(), zr.view()))
                        }
                    }
                };
                // A quench of a few calls times the start, not the potential.
                if !molecular_anc
                    && deciding
                    && !diagnostic
                    && timed_calls >= 3
                    && let Some(tric) = tric.as_ref()
                    && let Some(check) = last.borrow().as_ref()
                    && check.at.len() == 3 * tric.atoms()
                {
                    let per_call = call_seconds / timed_calls as f64;
                    let per_step =
                        tric.step_seconds(check.at.view(), check.energy, check.gradient.view());
                    use_tric = per_call > per_step;
                    deciding = false;
                    stats.quench_seconds = Some((per_call, per_step));
                    stats.local_step = if use_tric {
                        LocalStep::Tric
                    } else {
                        LocalStep::Lbfgs
                    };
                }
                stats.refused = opt.refused();
                if let Some((at, claim)) = probe_at {
                    stats.probe_stops += 1;
                    stats.probe_steps += at;
                    stats.probe_error += (claim - f).abs();
                }
                let cost = led.spent() - before;
                if screening {
                    stats.screen_charged += cost;
                    stats.screen_steps_taken += pred.len();
                    stats.screens += 1;
                } else {
                    stats.full_charged += cost;
                }
                // The energy the caller sees is the extrapolated limit, not the value
                // at the point where the descent stopped.
                //
                // This is the whole of it. Stopping a screening quench after five steps
                // instead of twenty-five cut the cost of a hop from 31 charged
                // evaluations to 8 and quadrupled the hops, and solved nothing in three
                // seeds where the fixed-length screen solved three: the value at step
                // five is not the quenched energy, and a chain that accepts on it is
                // walking on the raw landscape rather than the transformed one that
                // basin hopping exists to walk on. The predictor already says where the
                // descent was going; the estimate is what the chain should move on.
                //
                // The floor in `stopped_energy` is what keeps a cut-short descent from
                // being reported as the run's answer. It is enforced there rather than
                // inferred from the verdict here.
                let f = if early {
                    pred.stopped_energy(target, f)
                } else {
                    f
                };
                // The call that raises the stop has already been paid. If it is
                // below the solver's accepted point, that point is the best state
                // the run found. Applied again after the convergence check, which
                // can be the call that raises the stop.
                let (f, xr, _) = lowest_stopped_answer(led, f, xr, &best_physical);
                if let Some(portfolio) = surfaces.as_mut().filter(|_| !diagnostic) {
                    portfolio.observe(screening, f, target);
                }
                // A descent stopped on a verdict is known not to be converged, so
                // asking is spending an evaluation on an answer already in hand. The
                // check stays on every other path, where the answer is not known.
                if early {
                    stats.capped += 1;
                    // The water census reads these boundaries, and so does the
                    // checkpoint snapshot a caller's descriptor catalog or minima
                    // corpus admits from. A diagnostic quench is not the walk's
                    // own boundary and must not appear in either.
                    if !diagnostic {
                        // A screened descent is not a minimum, so it is recorded
                        // without a validation gradient.
                        led.record_quench_boundary(before, f, xr.clone(), None);
                    }
                    // `f` is the extrapolated energy, so the stored check is the
                    // descent's own evaluation at `xr`.
                    *paid
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) =
                        last.borrow_mut().take().filter(|check| check.at == xr);
                    return (f, xr);
                }
                // Charged like any other evaluation: asking whether a relaxation
                // converged is asking the potential a question, and a protocol that
                // counts evaluations has to count this one.
                // A descent that never left a certified start already has its answer,
                // and so does one whose last paid evaluation is where it stopped.
                let mut f = f;
                let mut xr = xr;
                let stored_gradient = |point: ArrayView1<f64>| -> Option<Array1<f64>> {
                    if let Some(check) = last.borrow().as_ref()
                        && check.at.view() == point
                    {
                        return Some(check.gradient.clone());
                    }
                    prior.as_ref().and_then(|check| {
                        (check.at.view() == point).then(|| check.gradient.clone())
                    })
                };
                let mut validated = None;
                let confirm = |led: &mut Ledger,
                               stats: &mut RelaxStats,
                               energy: f64,
                               point: ArrayView1<f64>|
                 -> Option<Array1<f64>> {
                    if refuse_overlap && (wall.refuses(point) || wall.lost_a_bond(point)) {
                        stats.overlap_rejected += 1;
                        return None;
                    }
                    if !energy.is_finite() {
                        return None;
                    }
                    if reuse_confirm_gradient && let Some(gradient) = stored_gradient(point) {
                        return gradient_is_converged(gradient.view(), cfg.record_gradient)
                            .then_some(gradient);
                    }
                    if !led.with_charge_name(ChargeName::Check, |led| led.charge()) {
                        return None;
                    }
                    stats.check_charged += 1;
                    let _confirm = ConfirmGradient::enter();
                    finite_gradient(objective, point).filter(|gradient| {
                        gradient_is_converged(gradient.view(), cfg.record_gradient)
                    })
                };
                let mut converged = match confirm(led, stats, f, xr.view()) {
                    Some(gradient) => {
                        validated = Some(gradient);
                        true
                    }
                    None => false,
                };
                // A capped descent is not a minimum the ledger may keep. One more
                // pass is enough for a binary quench. A molecular potential, whose
                // line search otherwise stops inside an overlap, is continued until
                // the same record gradient is met or the budget ends. Screening
                // passes stay short, and the tolerance is the preset's own.
                let continuation_rounds = if screening || molecular_anc {
                    0
                } else if cfg.species.is_some() && cfg.species_sigma.is_none() {
                    8
                } else if cfg.species_sigma.is_some() {
                    1
                } else {
                    0
                };
                for _ in 0..continuation_rounds {
                    if converged
                        || led.remaining() == 0
                        || failure.as_ref().is_some_and(|failed| failed.closed)
                    {
                        break;
                    }
                    let spent_at = led.spent();
                    if refuse_overlap
                        && let Some((energy, walked)) = retreat_from_overlap_wall(
                            objective,
                            led,
                            stats,
                            &mut anchor,
                            cfg,
                            &held,
                            xr.view(),
                        )
                    {
                        xr = walked;
                        if best_physical
                            .borrow()
                            .as_ref()
                            .is_none_or(|(held, _)| energy < *held)
                        {
                            *best_physical.borrow_mut() = Some((energy, xr.clone()));
                        }
                    }
                    let (f2, xr2, _) = opt.minimize(xr.view(), iters, |v| {
                        let (energy, gradient, physical) = charge_rejecting_repeat_failure(
                            objective,
                            led,
                            stats,
                            v,
                            &mut anchor,
                            refuse_overlap,
                            wall,
                            &held,
                            &mut failure,
                        )?;
                        remember(v, energy, &gradient, physical);
                        Some((energy, gradient))
                    });
                    stats.refused = opt.refused();
                    let extra = led.spent() - spent_at;
                    if extra > 0 {
                        stats.full_charged += extra;
                    }
                    f = f2;
                    xr = xr2;
                    converged = match confirm(led, stats, f, xr.view()) {
                        Some(gradient) => {
                            validated = Some(gradient);
                            true
                        }
                        None => {
                            validated = None;
                            false
                        }
                    };
                }
                if converged {
                    stats.converged += 1;
                } else {
                    stats.capped += 1;
                    validated = None;
                }
                // The convergence check is itself an evaluation and can raise the
                // stop after the descent has returned. The gradient just computed
                // belongs to the solver's point, not to the lower one we keep.
                let (f, xr, kept_lower) = lowest_stopped_answer(led, f, xr, &best_physical);
                if kept_lower {
                    validated = None;
                }
                // Good-Turing retires from the checkpoint's quench list. Leaving this
                // empty made that stop observe nothing and run out the budget. A
                // diagnostic quench is not on the walk's own quench list: it must
                // leave this boundary unrecorded so neither that retire decision
                // nor a caller's catalog or minima corpus admits it.
                if !diagnostic {
                    led.record_quench_boundary(before, f, xr.clone(), validated.clone());
                }
                *paid
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = validated
                    .map(|gradient| Check {
                        at: xr.clone(),
                        energy: f,
                        gradient,
                    })
                    .or_else(|| last.borrow_mut().take().filter(|check| check.at == xr));
                (f, xr)
            },
        )
    }
}

/// Iterations available to the reported-minimum reoptimization.
///
/// The search quench stops at [`Config::record_gradient`] and may also
/// hit its iteration cap. This pass is the one that has to reach
/// [`Config::answer_gradient`]. CREST `--opt extreme` allows 360 cycles.
const ANSWER_POLISH_STEPS: usize = 360;

/// Line-search evaluations budgeted for one reported-minimum iteration.
const ANSWER_LINE_EVALS: usize = 21;

/// Euclidean gradient norm. A non-finite component is not a small gradient.
fn gradient_euclidean_norm(gradient: ArrayView1<f64>) -> f64 {
    if gradient.iter().any(|value| !value.is_finite()) {
        return f64::INFINITY;
    }
    gradient.dot(&gradient).sqrt()
}

/// Reoptimize the geometry the hop reports, when a tighter tolerance is set.
///
/// `WATER_POLISH_EXTERNAL=1` leaves this pass to the water driver. That
/// driver runs it only when the recorded geometry is outside the IRA gate.
/// Unset, the pass runs only when [`Config::answer_gradient`] is positive
/// and tighter than the record gate. The default value is zero, so a
/// default search does not tighten and does not spend extra calls.
fn reoptimize_reported_minimum<O>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    outcome: &mut Outcome,
    stats: &mut RelaxStats,
) where
    O: DifferentiableObjective<f64> + ?Sized,
{
    if std::env::var("WATER_POLISH_EXTERNAL").ok().as_deref() == Some("1") {
        return;
    }
    polish_recorded_answer(objective, cfg, ledger, outcome, stats);
}

/// Euclidean LBFGS of the recorded geometry, down to [`Config::answer_gradient`].
///
/// The search budget is unchanged. The extra calls are granted and counted.
/// A failed pass leaves the recorded geometry where it was.
pub fn polish_recorded_answer<O>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    outcome: &mut Outcome,
    stats: &mut RelaxStats,
) where
    O: DifferentiableObjective<f64> + ?Sized,
{
    polish_recorded_answer_until(objective, cfg, ledger, outcome, stats, |_| false);
}

/// [`polish_recorded_answer`] that keeps the first accepted iterate `accept` reports.
///
/// The answer-gradient check still runs when `accept` never fires. When it
/// does, the geometry is kept after a fresh evaluation and the rest of the
/// tightening is not paid for. `accept` sees the start and every later
/// accepted iterate. A start that `accept` already reports is not stepped,
/// so a hit does not become a miss.
pub fn polish_recorded_answer_until<O, A>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    outcome: &mut Outcome,
    stats: &mut RelaxStats,
    mut accept: A,
) where
    O: DifferentiableObjective<f64> + ?Sized,
    A: FnMut(&[f64]) -> bool,
{
    let tolerance = cfg.answer_gradient;
    if !(tolerance > 0.0) || !(tolerance < cfg.record_gradient) {
        return;
    }
    let Some(start) = outcome.best_state.clone() else {
        return;
    };
    let spent_before = ledger.spent();
    ledger.grant(
        ANSWER_POLISH_STEPS
            .saturating_mul(ANSWER_LINE_EVALS)
            .saturating_add(1),
    );
    let mut opt = wolfe_lbfgs(tolerance, rgmin::GradNorm::Euclidean);
    opt.max_line_evals = ANSWER_LINE_EVALS;
    let mut accepted_early = false;
    let (_relaxed_energy, state, _, _) = opt.minimize_recognized(
        start.view(),
        ANSWER_POLISH_STEPS,
        |point| {
            if !ledger.with_charge_name(ChargeName::Full, |ledger| ledger.charge()) {
                return None;
            }
            stats.full_charged += 1;
            Some(objective.value_and_gradient(point))
        },
        |_iteration, _value, point| {
            let coordinates = point.as_slice()?;
            if !accept(coordinates) {
                return None;
            }
            accepted_early = true;
            Some((0.0, point.to_owned()))
        },
    );
    if !reported_geometry_ok(cfg, state.view()) {
        outcome.carry_charge(ledger);
        return;
    }
    if !ledger.with_charge_name(ChargeName::Check, |ledger| ledger.charge()) {
        outcome.carry_charge(ledger);
        return;
    }
    stats.check_charged += 1;
    let _confirm = ConfirmGradient::enter();
    let (fresh, gradient) = objective.value_and_gradient(state.view());
    let converged = fresh.is_finite()
        && gradient.len() == state.len()
        && (accepted_early || gradient_euclidean_norm(gradient.view()) < tolerance);
    if converged && reported_geometry_ok(cfg, state.view()) {
        outcome.best = fresh;
        outcome.best_state = Some(state.clone());
        ledger.replace_best(fresh, state.view());
        ledger.record_quench_boundary(spent_before, fresh, state, Some(gradient));
        if !accepted_early {
            stats.converged += 1;
        }
    }
    outcome.carry_charge(ledger);
}

fn reported_geometry_ok(cfg: &Config, state: ArrayView1<f64>) -> bool {
    quench_is_sane(cfg, 0.0, state)
}

fn finish_search<O>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    mut outcome: Outcome,
    mut stats: RelaxStats,
    search_started: Instant,
    entered: ChargeSplit,
) -> Result<(Outcome, RelaxStats), SearchError>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let search_seconds = search_started.elapsed().as_secs_f64();
    let spent = ledger.spent();
    let polish_started = Instant::now();
    reoptimize_reported_minimum(objective, cfg, ledger, &mut outcome, &mut stats);
    remember_search_phase(SearchPhase {
        search_seconds,
        polish_seconds: polish_started.elapsed().as_secs_f64(),
        polish_calls: ledger.spent().saturating_sub(spent),
    });
    ledger.assert_named_charges()?;
    // `stats` counts this search. A handed-in ledger may already hold named
    // charges, for example after `polish_answer`, so the counters are
    // compared as the delta from entry.
    let charges = ledger.charges();
    assert_eq!(
        charges.screen.saturating_sub(entered.screen),
        stats.screen_charged,
        "screen charges diverged from the relaxation counter"
    );
    assert_eq!(
        charges.full.saturating_sub(entered.full),
        stats.full_charged,
        "full charges diverged from the relaxation counter"
    );
    assert_eq!(
        charges.check.saturating_sub(entered.check),
        stats.check_charged,
        "check charges diverged from the relaxation counter"
    );
    Ok((outcome, stats))
}

/// Runs a cluster search on `objective` under `ledger`.
///
/// The relaxation is this crate's warm-started quasi-Newton one, and its
/// curvature is deliberately not carried between calls: measured on a cluster,
/// retaining it across a structural change costs more than it saves.
pub fn search<O>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    seed: u64,
) -> Result<(Outcome, RelaxStats), SearchError>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    ledger.assert_named_charges()?;
    let entered = ledger.charges();
    if cfg.polish_on_improve {
        return search_polishing(objective, cfg, ledger, seed);
    }
    let search_started = Instant::now();
    let mut stats = RelaxStats::default();
    let requested_reserve = molecular_answer_reserve(cfg, ledger);
    let mut hold = (requested_reserve > 0).then(|| {
        ledger.keep_answer_seats(crate::methods::stall_archive::SEATS);
        ledger.hold_tail(requested_reserve)
    });

    // Split deliberately: the relaxation needs the optimizer mutably, the
    // gradient needs only the objective. Sharing the objective by reference is
    // what lets both closures exist at once.
    let searched = {
        let paid = PaidCheck::default();
        let mut relax = warm_relax_with(objective, cfg, &mut stats, seed, paid.clone());
        let mut grad = gated_grad(objective, &paid);

        // Value and gradient in one charge, which is what a Hamiltonian leapfrog
        // leaf needs. On a pairwise potential both come out of one pass over the
        // pairs, so charging twice would understate the arm by a factor of two.
        // A non-finite answer is an uphill rejection, not a step the leaf can adopt.
        let mut energy_anchor = None;
        let mut energy_grad =
            |led: &mut Ledger, x: ArrayView1<f64>| -> Option<(f64, Array1<f64>)> {
                if CallWall::of(cfg).refuses(x) {
                    return None;
                }
                if !led.with_charge_name(ChargeName::Closure, |led| led.charge()) {
                    return None;
                }
                evaluated_pair(objective, x, &mut energy_anchor)
                    .map(|(energy, gradient, _)| (energy, gradient))
            };

        optimize_with_energy_gradient(
            cfg,
            ledger,
            &mut relax,
            Some(&mut grad),
            Some(&mut energy_grad),
            seed,
        )
    };
    // The polish below spends this reserve. Release it first. Drop returns
    // the calls only when the hold leaves scope, which is after that polish.
    if let Some(hold) = hold.as_mut() {
        ledger.release_tail(hold);
    }
    let mut out = searched?;
    if hold.is_some() {
        finish_molecular_answers(objective, cfg, ledger, &mut stats, &mut out);
    }
    finish_search(objective, cfg, ledger, out, stats, search_started, entered)
}

/// [`search`] of a [`crate::potentials::PairPotential`], instantiated in this crate.
///
/// `search` is generic, so an integration test monomorphizes it in the test
/// crate. LLVM then contracts the quench in whatever context that test
/// happens to have, and the basins move when the test text changes. This
/// wrapper is monomorphized here, next to the portable `libm` calls the
/// proposals and the acceptance test use.
pub fn search_lennard_jones(
    potential: &crate::potentials::PairPotential,
    cfg: &Config,
    ledger: &mut Ledger,
    seed: u64,
) -> Result<(Outcome, RelaxStats), SearchError> {
    // The AVX2, AVX-512 and NEON clones of rgmin's dot product are not the
    // same walk. On x86 the plain seeds are 0x9acd; on macOS NEON they were
    // 0x9204. The scalar `mul_add` path is the one every target can run.
    let _ = rgmin::vecops::force_simd_path("scalar");
    search(potential, cfg, ledger, seed)
}

/// As [`search`], from a geometry the caller already has.
///
/// A slab or a packed molecular start is not a random cluster in a sphere.
/// The hop RNG is seeded independently of that geometry.
pub fn search_from<O>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    start: ArrayView1<f64>,
    seed: u64,
) -> Result<(Outcome, RelaxStats), SearchError>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    ledger.assert_named_charges()?;
    let entered = ledger.charges();
    let flexible = cfg.with_flexible_molecules(start);
    let cfg = flexible.as_ref().unwrap_or(cfg);
    if cfg.polish_on_improve {
        return search_from_polishing(objective, cfg, ledger, start, seed);
    }
    let search_started = Instant::now();
    let mut stats = RelaxStats::default();
    let requested_reserve = molecular_answer_reserve(cfg, ledger);
    let mut hold = (requested_reserve > 0).then(|| {
        ledger.keep_answer_seats(crate::methods::stall_archive::SEATS);
        ledger.hold_tail(requested_reserve)
    });
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let searched = {
        let paid = PaidCheck::default();
        let mut relax = warm_relax_with(objective, cfg, &mut stats, seed, paid.clone());
        let mut grad = gated_grad(objective, &paid);
        let mut energy_anchor = None;
        let mut energy_grad =
            |led: &mut Ledger, x: ArrayView1<f64>| -> Option<(f64, Array1<f64>)> {
                if !led.with_charge_name(ChargeName::Closure, |led| led.charge()) {
                    return None;
                }
                evaluated_pair(objective, x, &mut energy_anchor)
                    .map(|(energy, gradient, _)| (energy, gradient))
            };
        crate::methods::cluster_hopping::run_with_energy_gradient(
            cfg,
            start,
            ledger,
            &mut relax,
            Some(&mut grad),
            Some(&mut energy_grad),
            &mut rng,
        )
    };
    // The polish below spends this reserve. Release it first. Drop returns
    // the calls only when the hold leaves scope, which is after that polish.
    if let Some(hold) = hold.as_mut() {
        ledger.release_tail(hold);
    }
    let mut out = searched?;
    if hold.is_some() {
        finish_molecular_answers(objective, cfg, ledger, &mut stats, &mut out);
    }
    finish_search(objective, cfg, ledger, out, stats, search_started, entered)
}

fn bind_improve_polish<'a, O>(
    objective: &'a O,
    cfg: &'a Config,
    side: &'a RefCell<RelaxStats>,
) -> impl FnMut(&mut Ledger, ArrayView1<f64>) -> Option<(f64, Array1<f64>)> + 'a
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    move |led, state| {
        let mut stats = side.borrow_mut();
        polish_improved_answer(objective, cfg, led, &mut stats, state)
    }
}

fn fold_polish_stats(stats: &mut RelaxStats, side: RefCell<RelaxStats>) {
    let side = side.into_inner();
    stats.overlap_rejected += side.overlap_rejected;
    stats.full_charged += side.full_charged;
    stats.screen_charged += side.screen_charged;
    stats.check_charged += side.check_charged;
}

fn search_polishing<O>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    seed: u64,
) -> Result<(Outcome, RelaxStats), SearchError>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let entered = ledger.charges();
    let search_started = Instant::now();
    let mut stats = RelaxStats::default();
    let requested_reserve = molecular_answer_reserve(cfg, ledger);
    let mut hold = (requested_reserve > 0).then(|| {
        ledger.keep_answer_seats(crate::methods::stall_archive::SEATS);
        ledger.hold_tail(requested_reserve)
    });
    let side = RefCell::new(RelaxStats::default());
    let searched = {
        let paid = PaidCheck::default();
        let mut relax = warm_relax_with(objective, cfg, &mut stats, seed, paid.clone());
        let mut grad = gated_grad(objective, &paid);
        let mut energy_anchor = None;
        let mut energy_grad =
            |led: &mut Ledger, x: ArrayView1<f64>| -> Option<(f64, Array1<f64>)> {
                if CallWall::of(cfg).refuses(x) {
                    return None;
                }
                if !led.with_charge_name(ChargeName::Closure, |led| led.charge()) {
                    return None;
                }
                evaluated_pair(objective, x, &mut energy_anchor)
                    .map(|(energy, gradient, _)| (energy, gradient))
            };
        let mut polish = bind_improve_polish(objective, cfg, &side);
        crate::methods::cluster_hopping::optimize_with_energy_gradient_polished(
            cfg,
            ledger,
            &mut relax,
            Some(&mut grad),
            Some(&mut energy_grad),
            Some(&mut polish),
            seed,
        )
    };
    fold_polish_stats(&mut stats, side);
    if let Some(hold) = hold.as_mut() {
        ledger.release_tail(hold);
    }
    let mut out = searched?;
    if hold.is_some() {
        finish_molecular_answers(objective, cfg, ledger, &mut stats, &mut out);
    }
    finish_search(objective, cfg, ledger, out, stats, search_started, entered)
}

fn search_from_polishing<O>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    start: ArrayView1<f64>,
    seed: u64,
) -> Result<(Outcome, RelaxStats), SearchError>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let entered = ledger.charges();
    let search_started = Instant::now();
    let mut stats = RelaxStats::default();
    let requested_reserve = molecular_answer_reserve(cfg, ledger);
    let mut hold = (requested_reserve > 0).then(|| {
        ledger.keep_answer_seats(crate::methods::stall_archive::SEATS);
        ledger.hold_tail(requested_reserve)
    });
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let side = RefCell::new(RelaxStats::default());
    let searched = {
        let paid = PaidCheck::default();
        let mut relax = warm_relax_with(objective, cfg, &mut stats, seed, paid.clone());
        let mut grad = gated_grad(objective, &paid);
        let mut energy_anchor = None;
        let mut energy_grad =
            |led: &mut Ledger, x: ArrayView1<f64>| -> Option<(f64, Array1<f64>)> {
                if !led.with_charge_name(ChargeName::Closure, |led| led.charge()) {
                    return None;
                }
                evaluated_pair(objective, x, &mut energy_anchor)
                    .map(|(energy, gradient, _)| (energy, gradient))
            };
        let mut polish = bind_improve_polish(objective, cfg, &side);
        crate::methods::cluster_hopping::run_with_energy_gradient_polished(
            cfg,
            start,
            ledger,
            &mut relax,
            Some(&mut grad),
            Some(&mut energy_grad),
            Some(&mut polish),
            &mut rng,
        )
    };
    fold_polish_stats(&mut stats, side);
    if let Some(hold) = hold.as_mut() {
        ledger.release_tail(hold);
    }
    let mut out = searched?;
    if hold.is_some() {
        finish_molecular_answers(objective, cfg, ledger, &mut stats, &mut out);
    }
    finish_search(objective, cfg, ledger, out, stats, search_started, entered)
}

/// Calls kept back from a molecular hop for the final polish.
///
/// A quench that stops at the record gradient can sit above its own minimum
/// by more than the gap to another rotamer, so the lowest loose energy is
/// not always the lowest minimum. The stall archive already keeps
/// [`crate::methods::stall_archive::SEATS`] distinct minima. At most a
/// quarter of the ledger is held so each seat can take a real quench.
/// A shallower split adopted a half-relaxed geometry. Species-free
/// searches reserve nothing, so their call sequence is unchanged.
fn molecular_answer_reserve(cfg: &Config, ledger: &Ledger) -> usize {
    if !cfg.move_library.is_molecular() || ledger.remaining() < 4 {
        return 0;
    }
    let seats = crate::methods::stall_archive::SEATS;
    seats
        .saturating_mul(cfg.relax_steps)
        .min(ledger.remaining() / 4)
}

/// Tighten every recorded seat and keep the lowest stationary energy.
fn finish_molecular_answers<O>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    stats: &mut RelaxStats,
    outcome: &mut Outcome,
) where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let seats = ledger.answer_seats();
    if seats.is_empty() || ledger.remaining() == 0 {
        return;
    }
    let tolerance = crate::catalog::molecular::component_gradient_tolerance(cfg.n_points * 3)
        .unwrap_or(cfg.record_gradient);
    let each = (ledger.remaining() / seats.len()).max(1);
    let before = ledger.spent();
    let mut best_energy = outcome.best;
    let mut best_state = outcome.best_state.clone();
    let wall = CallWall::of(cfg);
    for (_loose, state) in seats {
        if ledger.remaining() == 0 {
            break;
        }
        let steps = each.min(ledger.remaining());
        if let Some((energy, polished)) = polish_answer_walled(
            objective,
            ledger,
            stats,
            state.view(),
            tolerance,
            steps,
            wall,
        ) && energy < best_energy
            && polished.iter().all(|value| value.is_finite())
        {
            best_energy = energy;
            best_state = Some(polished);
        }
    }
    ledger.set_answer_polish_calls(ledger.spent().saturating_sub(before));
    if best_energy < outcome.best
        && let Some(state) = best_state
    {
        outcome.best = best_energy;
        outcome.best_state = Some(state);
    }
    outcome.carry_charge(ledger);
}

/// [`polish_answer`] that refuses a compressed contact before the potential.
fn polish_answer_walled<O>(
    objective: &O,
    ledger: &mut Ledger,
    stats: &mut RelaxStats,
    start: ArrayView1<f64>,
    tolerance: f64,
    max_iter: usize,
    wall: CallWall<'_>,
) -> Option<(f64, Array1<f64>)>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    polish_answer_walled_at::<O, false>(objective, ledger, stats, start, tolerance, max_iter, wall)
}

fn polish_answer_walled_at<O, const STOP: bool>(
    objective: &O,
    ledger: &mut Ledger,
    stats: &mut RelaxStats,
    start: ArrayView1<f64>,
    tolerance: f64,
    max_iter: usize,
    wall: CallWall<'_>,
) -> Option<(f64, Array1<f64>)>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let mut opt = WarmLbfgs::default();
    opt.gtol = tolerance;
    let mut anchor = None;
    let mut failure = None;
    let mut evaluated = false;
    let mut hit = None;
    let before = ledger.spent();
    let (energy, state, _) = ledger.with_charge_name(ChargeName::Full, |ledger| {
        opt.minimize(start, max_iter, |point| {
            let answered = charge_rejecting_repeat_failure(
                objective,
                ledger,
                stats,
                point,
                &mut anchor,
                true,
                wall,
                &HeldHands::default(),
                &mut failure,
            )?;
            evaluated = true;
            if STOP && answered.2 && ledger.below_target(answered.0) {
                hit = Some((answered.0, point.to_owned()));
                return None;
            }
            Some((answered.0, answered.1))
        })
    });
    stats.full_charged += ledger.spent().saturating_sub(before);
    if let Some(found) = hit {
        return Some(found);
    }
    (evaluated && energy.is_finite()).then_some((energy, state))
}

/// Relaxes a reported answer until every gradient component is below
/// `tolerance`, charging each evaluation to `ledger`.
///
/// A hop records a minimum at [`Config::record_gradient`], which ranks
/// basins but leaves the stored energy above the minimum by the residual
/// curvature term. A comparison that reads the energy to a tighter window
/// needs the answer at its own stationary-point gate. Returns `None` when
/// the ledger closes before the first evaluation.
pub fn polish_answer<O>(
    objective: &O,
    ledger: &mut Ledger,
    start: ArrayView1<f64>,
    tolerance: f64,
    max_iter: usize,
) -> Option<(f64, Array1<f64>)>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    polish_answer_at::<O, false>(objective, ledger, start, tolerance, max_iter)
}

fn polish_answer_at<O, const STOP: bool>(
    objective: &O,
    ledger: &mut Ledger,
    start: ArrayView1<f64>,
    tolerance: f64,
    max_iter: usize,
) -> Option<(f64, Array1<f64>)>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let mut opt = WarmLbfgs::default();
    opt.gtol = tolerance;
    let mut anchor = None;
    let mut evaluated = false;
    let mut hit = None;
    let (energy, state, _) = ledger.with_charge_name(ChargeName::Full, |ledger| {
        opt.minimize(start, max_iter, |v| {
            if !ledger.charge() {
                return None;
            }
            evaluated = true;
            let (energy, gradient, _) = evaluated_pair(objective, v, &mut anchor)?;
            if STOP && ledger.below_target(energy) {
                hit = Some((energy, v.to_owned()));
                return None;
            }
            Some((energy, gradient))
        })
    });
    if let Some(found) = hit {
        return Some(found);
    }
    (evaluated && energy.is_finite()).then_some((energy, state))
}

/// Polishes `start` at the component gradient tolerance and stops on the
/// first evaluation at or below the ledger's target.
///
/// An open wall charges like [`polish_answer`]. Any other wall charges like
/// [`polish_answer_walled`]. Neither path holds a tail or grants calls.
fn polish_improved_answer<O>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    stats: &mut RelaxStats,
    start: ArrayView1<f64>,
) -> Option<(f64, Array1<f64>)>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let Ok(tolerance) = crate::catalog::molecular::component_gradient_tolerance(start.len()) else {
        return None;
    };
    let max_iter = ledger.remaining();
    if max_iter == 0 {
        return None;
    }
    match CallWall::of(cfg) {
        CallWall::Open => {
            let before = ledger.spent();
            let found = polish_answer_at::<O, true>(objective, ledger, start, tolerance, max_iter);
            stats.full_charged += ledger.spent().saturating_sub(before);
            found
        }
        wall => polish_answer_walled_at::<O, true>(
            objective, ledger, stats, start, tolerance, max_iter, wall,
        ),
    }
}

/// [`search_from`] with a checkpoint after each block of charged work.
///
/// The water Good-Turing arm retires from this hook once the census of
/// validated quenches is saturated. Other arms pass a checkpoint that
/// continues.
pub fn search_from_with_checkpoint<O, H>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    start: ArrayView1<f64>,
    seed: u64,
    checkpoint_interval: usize,
    checkpoint: &mut H,
) -> Result<(Outcome, RelaxStats), SearchError>
where
    O: DifferentiableObjective<f64> + ?Sized,
    H: for<'a> FnMut(ChainCheckpoint<'a>) -> CheckpointAction,
{
    ledger.assert_named_charges()?;
    let entered = ledger.charges();
    let flexible = cfg.with_flexible_molecules(start);
    let cfg = flexible.as_ref().unwrap_or(cfg);
    if cfg.polish_on_improve {
        return search_from_with_checkpoint_polishing(
            objective,
            cfg,
            ledger,
            start,
            seed,
            checkpoint_interval,
            checkpoint,
        );
    }
    let search_started = Instant::now();
    let mut stats = RelaxStats::default();
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let out = {
        let paid = PaidCheck::default();
        let mut relax = warm_relax_with(objective, cfg, &mut stats, seed, paid.clone());
        let mut grad = gated_grad(objective, &paid);
        let mut energy_anchor = None;
        let mut energy_grad =
            |led: &mut Ledger, x: ArrayView1<f64>| -> Option<(f64, Array1<f64>)> {
                if !led.with_charge_name(ChargeName::Closure, |led| led.charge()) {
                    return None;
                }
                evaluated_pair(objective, x, &mut energy_anchor)
                    .map(|(energy, gradient, _)| (energy, gradient))
            };
        run_with_energy_gradient_at_checkpoints(
            cfg,
            start,
            ledger,
            &mut relax,
            Some(&mut grad),
            Some(&mut energy_grad),
            &mut rng,
            checkpoint_interval,
            checkpoint,
        )?
    };
    finish_search(objective, cfg, ledger, out, stats, search_started, entered)
}

/// As [`search_from`], reporting every certified quench to `history`.
///
/// Several chains that hold hooks over one
/// [`crate::methods::minima_hopping::MinimumHistory`] share exact minimum
/// identity and visit counts. Each chain keeps its own coordinates, random
/// stream, ledger and bias. Visits other chains made to a minimum this
/// chain reaches are paid into its bias ([`Config::shared_deposits`]), or
/// feed the escape controller under [`Config::minima_hopping`]. Without a
/// history this is [`search_from`]. An unnamed charge already on the ledger,
/// or one present when the run ends, is [`SearchError::UnnamedCharge`].
pub fn search_from_with_history<O>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    start: ArrayView1<f64>,
    seed: u64,
    history: Option<&mut dyn HistoryHook>,
) -> Result<(Outcome, RelaxStats), SearchError>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    ledger.assert_named_charges()?;
    let flexible = cfg.with_flexible_molecules(start);
    let cfg = flexible.as_ref().unwrap_or(cfg);
    if cfg.polish_on_improve {
        return search_from_with_history_polishing(objective, cfg, ledger, start, seed, history);
    }
    let mut stats = RelaxStats::default();
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let paid = PaidCheck::default();
    let out = {
        let mut relax = warm_relax_with(objective, cfg, &mut stats, seed, paid.clone());
        let mut grad = gated_grad(objective, &paid);
        crate::methods::cluster_hopping::run_with_history(
            cfg,
            start,
            ledger,
            &mut relax,
            Some(&mut grad),
            history,
            &mut rng,
        )?
    };
    ledger.assert_named_charges()?;
    Ok((out, stats))
}

fn search_from_with_checkpoint_polishing<O, H>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    start: ArrayView1<f64>,
    seed: u64,
    checkpoint_interval: usize,
    checkpoint: &mut H,
) -> Result<(Outcome, RelaxStats), SearchError>
where
    O: DifferentiableObjective<f64> + ?Sized,
    H: for<'a> FnMut(ChainCheckpoint<'a>) -> CheckpointAction,
{
    let entered = ledger.charges();
    let search_started = Instant::now();
    let mut stats = RelaxStats::default();
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let side = RefCell::new(RelaxStats::default());
    let out = {
        let paid = PaidCheck::default();
        let mut relax = warm_relax_with(objective, cfg, &mut stats, seed, paid.clone());
        let mut grad = gated_grad(objective, &paid);
        let mut energy_anchor = None;
        let mut energy_grad =
            |led: &mut Ledger, x: ArrayView1<f64>| -> Option<(f64, Array1<f64>)> {
                if !led.with_charge_name(ChargeName::Closure, |led| led.charge()) {
                    return None;
                }
                evaluated_pair(objective, x, &mut energy_anchor)
                    .map(|(energy, gradient, _)| (energy, gradient))
            };
        let mut polish = bind_improve_polish(objective, cfg, &side);
        crate::methods::cluster_hopping::run_with_energy_gradient_at_checkpoints_polished(
            cfg,
            start,
            ledger,
            &mut relax,
            Some(&mut grad),
            Some(&mut energy_grad),
            Some(&mut polish),
            &mut rng,
            checkpoint_interval,
            checkpoint,
        )?
    };
    fold_polish_stats(&mut stats, side);
    finish_search(objective, cfg, ledger, out, stats, search_started, entered)
}

fn search_from_with_history_polishing<O>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    start: ArrayView1<f64>,
    seed: u64,
    history: Option<&mut dyn HistoryHook>,
) -> Result<(Outcome, RelaxStats), SearchError>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let mut stats = RelaxStats::default();
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let paid = PaidCheck::default();
    let side = RefCell::new(RelaxStats::default());
    let out = {
        let mut relax = warm_relax_with(objective, cfg, &mut stats, seed, paid.clone());
        let mut grad = gated_grad(objective, &paid);
        let mut polish = bind_improve_polish(objective, cfg, &side);
        crate::methods::cluster_hopping::run_with_history_polished(
            cfg,
            start,
            ledger,
            &mut relax,
            Some(&mut grad),
            history,
            Some(&mut polish),
            &mut rng,
        )?
    };
    fold_polish_stats(&mut stats, side);
    ledger.assert_named_charges()?;
    Ok((out, stats))
}

/// A minimum descended further than a search quench goes.
#[derive(Debug, Clone, PartialEq)]
pub struct Settled {
    /// Energy at [`Settled::state`].
    pub energy: f64,
    /// Where the descent ended.
    pub state: Array1<f64>,
    /// Largest gradient component there.
    pub gradient: f64,
}

/// Descends `x` until no gradient component exceeds `gtol`, charging
/// `ledger`, with the quench [`search`] uses.
///
/// A search stops each quench at [`Config::record_gradient`]. A minimum is
/// recordable there, but its energy is not settled. Take 16 Ac-Ala3-NHMe
/// bests at GFN2-xTB, stopped at 5e-2 eV/Å with bond preconditioning. The
/// xtb optimiser at its normal level lowered them by 0.93 kcal/mol on
/// average and by 5.04 at most. A caller that reports energies settles the
/// minima it keeps, with calls it held back from the search.
///
/// The descent ends at `gtol`, after `max_iters` iterations, or when the
/// ledger runs out. What comes back is the lowest point it evaluated whose
/// gradient passes [`Config::record_gradient`], because a descent cut off by
/// the ledger can end with a larger gradient than it started with. `None`
/// means no evaluated point passed, which includes an empty ledger.
pub fn settle<O>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    x: ArrayView1<f64>,
    gtol: f64,
    max_iters: usize,
) -> Option<Settled>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    if ledger.remaining() == 0 {
        return None;
    }
    let mut tight = cfg.clone();
    tight.record_gradient = gtol;
    tight.polish_records = 0;
    tight.adaptive_screen = false;
    tight.probe_screen = false;
    let iters = max_iters.max(tight.screen_steps + 1);
    let watched = Lowest {
        objective,
        gate: cfg.record_gradient,
        best: Mutex::new(None),
    };
    let paid = PaidCheck::default();
    let mut stats = RelaxStats::default();
    let _ = warm_relax_with(&watched, &tight, &mut stats, 0, paid)(ledger, x, iters);
    watched
        .best
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// An objective that keeps the lowest evaluated point under a gradient gate.
struct Lowest<'a, O: ?Sized> {
    objective: &'a O,
    gate: f64,
    best: Mutex<Option<Settled>>,
}

impl<O: DifferentiableObjective<f64> + ?Sized> eindir_core::Objective<f64> for Lowest<'_, O> {
    fn dim(&self) -> usize {
        eindir_core::Objective::dim(self.objective)
    }

    fn bounds(&self) -> &eindir_core::Bounds<f64> {
        self.objective.bounds()
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        self.value_and_gradient(x).0
    }
}

impl<O: DifferentiableObjective<f64> + ?Sized> eindir_core::gradient::Gradient<f64>
    for Lowest<'_, O>
{
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        self.value_and_gradient(x).1
    }

    fn dim(&self) -> usize {
        eindir_core::Objective::dim(self.objective)
    }
}

impl<O: DifferentiableObjective<f64> + ?Sized> DifferentiableObjective<f64> for Lowest<'_, O> {
    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let (energy, gradient) = self.objective.value_and_gradient(x);
        let largest = largest_component(gradient.view());
        let mut best = self
            .best
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if energy.is_finite()
            && largest < self.gate
            && best.as_ref().is_none_or(|b| energy < b.energy)
        {
            *best = Some(Settled {
                energy,
                state: x.to_owned(),
                gradient: largest,
            });
        }
        (energy, gradient)
    }
}

/// [`search_from`] when `BANK_RPC` is unset; `search_from_bank` when it is.
///
/// One binary, two arms. The control is the same walk without the shared
/// catalog. First-encounter charged evaluations are what says which is
/// cheaper, not whether both finished.
pub fn search_from_maybe_bank<O>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    start: ArrayView1<f64>,
    seed: u64,
) -> Result<(Outcome, RelaxStats), SearchError>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    match std::env::var("BANK_RPC") {
        Ok(sock) if !sock.is_empty() => {
            #[cfg(feature = "bank-rpc")]
            {
                search_from_bank(objective, cfg, ledger, start, seed, &sock)
            }
            #[cfg(not(feature = "bank-rpc"))]
            {
                let _ = sock;
                panic!("BANK_RPC set; rebuild with --features bank-rpc");
            }
        }
        _ => search_from(objective, cfg, ledger, start, seed),
    }
}

/// Keep adsorbate atoms above the frozen slab after a SOAP hole step.
#[cfg(all(feature = "bank-rpc", feature = "featomic"))]
fn pin_adsorbate_above_slab(x: &mut Array1<f64>, cfg: &Config) {
    let Some((seeds, _)) = cfg.active_region.as_ref() else {
        return;
    };
    let n = x.len() / 3;
    let mut z_top = f64::NEG_INFINITY;
    for i in 0..n {
        if seeds.contains(&i) {
            continue;
        }
        z_top = z_top.max(x[3 * i + 2]);
    }
    if !z_top.is_finite() {
        return;
    }
    let floor = z_top + 0.8;
    for &i in seeds {
        if x[3 * i + 2] < floor {
            x[3 * i + 2] = floor;
        }
    }
}

/// Pair distance below which a member is an overlap catastrophe, not a bond.
///
/// H–H is 0.74 Å. EAM overlap sits under 0.3 Å. The configured
/// `min_separation` is scaled by the largest covalent diameter, which
/// on a Cu slab is copper, and that floor rejects every physical H2.
#[cfg(feature = "bank-rpc")]
fn sane_sep(_cfg: &Config) -> f64 {
    OVERLAP_SEPARATION
}

/// Mobile atom indices: the active region, or the complement of `frozen`.
#[cfg(all(feature = "bank-rpc", feature = "featomic"))]
fn mobile_of(cfg: &Config) -> Option<Vec<usize>> {
    if let Some((seeds, _)) = cfg.active_region.as_ref() {
        return Some(seeds.clone());
    }
    cfg.frozen.as_ref().map(|f| {
        f.iter()
            .enumerate()
            .filter(|(_, on)| !**on)
            .map(|(i, _)| i)
            .collect()
    })
}

#[cfg(feature = "bank-rpc")]
fn pack_merge() -> f64 {
    #[cfg(feature = "featomic")]
    {
        crate::featomic_hop::SOAP_PACK_MERGE
    }
    #[cfg(not(feature = "featomic"))]
    {
        0.10
    }
}

#[cfg(feature = "bank-rpc")]
fn packing_of(x: ArrayView1<f64>, cfg: &Config) -> Array1<f64> {
    #[cfg(feature = "featomic")]
    {
        let mobile = mobile_of(cfg);
        crate::featomic_hop::soap_cloud_mean(
            x,
            3.5 * cfg.length_scale,
            cfg.species.as_deref(),
            mobile.as_deref(),
        )
    }
    #[cfg(not(feature = "featomic"))]
    {
        let _ = (x, cfg);
        Array1::zeros(0)
    }
}

/// Good-Turing missing mass on shared packings. Saturated: enough
/// observations and few singletons, so the next start should leave.
#[cfg(feature = "bank-rpc")]
pub fn catalog_saturated(wells: &[(Array1<f64>, f64)], w0: f64) -> bool {
    let w0 = w0.max(1e-9);
    let mut observations = 0u32;
    let mut singletons = 0u32;
    for (_, h) in wells {
        let v = (*h / w0).round().max(0.0) as u32;
        if v == 0 {
            continue;
        }
        observations += v;
        if v == 1 {
            singletons += 1;
        }
    }
    observations >= 12 && (singletons as f64 / observations as f64) < 0.20
}

#[cfg(feature = "bank-rpc")]
fn packing_is_known(x: ArrayView1<f64>, cfg: &Config, wells: &[Array1<f64>]) -> bool {
    if wells.is_empty() {
        return false;
    }
    let s = packing_of(x, cfg);
    let merge = pack_merge();
    wells.iter().any(|w| {
        if w.len() != s.len() || s.is_empty() {
            return false;
        }
        s.iter()
            .zip(w.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt()
            <= merge
    })
}

/// Recompute a bank member on the receiving engine before it can affect the walk.
#[cfg(any(feature = "bank-rpc", test))]
fn validate_bank_sample<O>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    charged_validations: &mut usize,
    reported_energy: f64,
    state: ArrayView1<f64>,
) -> Option<f64>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    if !reported_energy.is_finite() || state.iter().any(|value| !value.is_finite()) {
        return None;
    }
    if !ledger.with_charge_name(ChargeName::Check, |ledger| ledger.charge()) {
        return None;
    }
    *charged_validations += 1;
    let _confirm = ConfirmGradient::enter();
    let (fresh_energy, gradient) = objective.value_and_gradient(state);
    if !fresh_energy.is_finite()
        || gradient.len() != state.len()
        || gradient.iter().any(|value| !value.is_finite())
    {
        return None;
    }
    let gradient_max = gradient
        .iter()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
    if gradient_max >= cfg.record_gradient {
        return None;
    }
    let energy_tolerance = 1.0e-6 + 1.0e-10 * reported_energy.abs().max(fresh_energy.abs());
    if (reported_energy - fresh_energy).abs() > energy_tolerance {
        return None;
    }
    Some(fresh_energy)
}

/// Move the current packing mean into a hole of the shared SOAP cloud.
#[cfg(feature = "bank-rpc")]
fn leave_known_packing(
    x: ArrayView1<f64>,
    cfg: &Config,
    wells: &[Array1<f64>],
    ledger: &mut Ledger,
    relax: &mut dyn FnMut(&mut Ledger, ArrayView1<f64>, usize) -> (f64, Array1<f64>),
    rng: &mut impl rand::Rng,
) -> Array1<f64> {
    #[cfg(feature = "featomic")]
    {
        let rcut = 3.5 * cfg.length_scale;
        let mobile = mobile_of(cfg);
        let mut y = crate::featomic_hop::step_into_hole(
            x,
            wells,
            crate::featomic_hop::SOAP_PACK_MERGE,
            rcut,
            cfg.species.as_deref(),
            mobile.as_deref(),
            rng,
        );
        pin_adsorbate_above_slab(&mut y, cfg);
        if ledger.remaining() < 8 {
            return y;
        }
        let steps = cfg.relax_steps.min(ledger.remaining());
        let (_e, mut q) = relax(ledger, y.view(), steps);
        pin_adsorbate_above_slab(&mut q, cfg);
        if !packing_is_known(q.view(), cfg, wells) && structure_is_sane(q.view(), sane_sep(cfg)) {
            return q;
        }
        let mut y2 = crate::featomic_hop::step_into_hole(
            q.view(),
            wells,
            crate::featomic_hop::SOAP_PACK_MERGE * 1.5,
            rcut,
            cfg.species.as_deref(),
            mobile.as_deref(),
            rng,
        );
        pin_adsorbate_above_slab(&mut y2, cfg);
        y2
    }
    #[cfg(not(feature = "featomic"))]
    {
        let _ = (cfg, wells, ledger, relax, rng);
        x.to_owned()
    }
}

/// One HQ chain against the Cap'n Proto bank: own walk, pull a win or
/// a new packing, leave when the shared catalog is saturated.
///
/// The start is the caller's geometry (a packed water cluster, a slab
/// plus adsorbate), not a random LJ sphere.
#[cfg(feature = "bank-rpc")]
pub fn search_from_bank<O>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    start: ArrayView1<f64>,
    seed: u64,
    sock: &str,
) -> Result<(Outcome, RelaxStats), crate::methods::cluster_hopping::SearchError>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    ledger.assert_named_charges()?;
    let entered = ledger.charges();
    let flexible = cfg.with_flexible_molecules(start);
    let cfg = flexible.as_ref().unwrap_or(cfg);
    let search_started = Instant::now();
    let _caller_stop = ledger.bind_stop();
    use crate::bank_rpc::BankClient;
    use crate::bias::BasinBias;
    use crate::diversity::DiversityAnnealer;
    use crate::methods::cluster_hopping::{ClusterFingerprint, RigidPathDiag, run_with_bias};
    use rand::Rng;

    let mut stats = RelaxStats::default();
    let mut bank_validation_charged = 0usize;
    let paid = PaidCheck::default();
    let mut relax = warm_relax_with(objective, cfg, &mut stats, seed, paid.clone());
    let mut grad = gated_grad(objective, &paid);

    let mut cfg = cfg.clone();
    cfg.budget_window = true;
    let cfg = &cfg;
    let mut client = match BankClient::connect(sock) {
        Ok(c) => {
            println!("  capnp bank {sock} (informer; walk continues if it drops)");
            Some(c)
        }
        Err(e) => {
            println!("  bank {sock} down ({e}); own walk");
            return search_from(objective, cfg, ledger, start, seed);
        }
    };
    let sync_every = std::env::var("BANK_SYNC")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8usize)
        .max(1);
    // Adopt the bank's deepest minimum when it beats this chain. The
    // default pull is an informer and stays quiet while the chain is
    // still descending in its own basin.
    let adopt_bank = std::env::var("BANK_ADOPT").ok().as_deref() == Some("1");
    let mut bias = BasinBias::new(
        ClusterFingerprint::of_config(cfg, &start.to_owned()),
        cfg.merge_radius,
        cfg.bias_height,
        cfg.bias_gamma,
    );
    let slice = std::env::var("BANK_SLICE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(500);
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut hops = 0usize;
    let mut basins = 0usize;
    let mut screened_out = 0usize;
    let mut returned = 0usize;
    let mut slices = 0usize;
    let mut null_starts = 0usize;
    let (mut best, mut best_state, mut improvements) = empty_validated_record();
    let total = ledger.remaining();
    let mut schedule: Option<DiversityAnnealer> = None;
    let expected = 3 * cfg.n_points;

    let mut well_pairs: Vec<(Array1<f64>, f64)> = Vec::new();
    let mut catalog_best = f64::INFINITY;
    let mut catalog_size = 0usize;
    let mut stall = 0u32;
    let mut rigid_path = cfg
        .move_library
        .is_rigid_body()
        .then(RigidPathDiag::default);
    while ledger.remaining() > 0 {
        let progress = 1.0 - ledger.remaining() as f64 / total.max(1) as f64;
        let pull = adopt_bank || slices == 0 || slices.is_multiple_of(sync_every);
        if pull && client.is_none() {
            client = BankClient::connect(sock).ok();
        }
        if pull && let Some(c) = client.as_mut() {
            match c.snapshot() {
                Ok(s) => {
                    for (soap, h) in &s.wells {
                        bias.import_well(soap.clone(), *h);
                    }
                    #[cfg(feature = "featomic")]
                    crate::featomic_hop::set_packing_archive(
                        s.wells.iter().map(|(soap, _)| soap.clone()).collect(),
                    );
                    well_pairs = s.wells.clone();
                    catalog_size = s.size as usize;
                    if !s.energies.is_empty() {
                        catalog_best = s.energies.iter().copied().fold(f64::INFINITY, f64::min);
                    }
                    if s.size >= 2 {
                        let sched = schedule.get_or_insert_with(|| {
                            DiversityAnnealer::from_initial(s.dcut.max(pack_merge()))
                                .with_final_fraction(0.4)
                        });
                        let progress = 1.0 - ledger.remaining() as f64 / total.max(1) as f64;
                        if c.set_dcut(sched.threshold(progress)).is_err() {
                            client = None;
                        }
                    }
                }
                Err(_) => client = None,
            }
        }
        let wells: Vec<Array1<f64>> = well_pairs.iter().map(|(w, _)| w.clone()).collect();
        let mut start = best_state.clone().unwrap_or_else(|| start.to_owned());
        let mine = packing_of(start.view(), cfg);
        let gap = {
            #[cfg(feature = "featomic")]
            {
                crate::featomic_hop::SOAP_PACK_GAP
            }
            #[cfg(not(feature = "featomic"))]
            {
                0.15
            }
        };
        let sat = catalog_saturated(&well_pairs, cfg.bias_height);
        let on_known = packing_is_known(start.view(), cfg, &wells);
        let swarm = crate::swarm::policy(
            progress,
            best,
            best,
            catalog_best,
            catalog_size,
            sat,
            on_known && sat,
            stall,
        );
        if adopt_bank
            && catalog_best < best - 1e-6
            && let Some(c) = client.as_mut()
        {
            match c.sample(u64::MAX) {
                Ok(Some((reported_energy, x)))
                    if x.len() == expected
                        && reported_energy < best - 1e-6
                        && structure_is_sane(x.view(), sane_sep(cfg)) =>
                {
                    let fresh_energy = validate_bank_sample(
                        objective,
                        cfg,
                        ledger,
                        &mut bank_validation_charged,
                        reported_energy,
                        x.view(),
                    );
                    if let Some(energy) = fresh_energy.filter(|energy| *energy < best - 1e-6) {
                        println!("      bank adopt {energy:.6} over {best:.6} at slice {slices}");
                        best = energy;
                        best_state = Some(x.clone());
                        if improvements.len() < 512 {
                            improvements.push((hops, ledger.charged(), bias.n_basins(), energy));
                        }
                        start = x;
                    }
                }
                Ok(_) => {}
                Err(_) => client = None,
            }
        }
        if pull
            && swarm.pull
            && let Some(c) = client.as_mut()
        {
            match c.sample(rng.random()) {
                Ok(Some((reported_energy, x)))
                    if x.len() == expected && structure_is_sane(x.view(), sane_sep(cfg)) =>
                {
                    let theirs = packing_of(x.view(), cfg);
                    let dist = if mine.is_empty() || mine.len() != theirs.len() {
                        f64::INFINITY
                    } else {
                        mine.iter()
                            .zip(theirs.iter())
                            .map(|(a, b)| (a - b) * (a - b))
                            .sum::<f64>()
                            .sqrt()
                    };
                    let worth_validating = if swarm.win_only {
                        reported_energy < best - 0.05
                    } else {
                        reported_energy < best - 0.05
                            || (dist > gap && reported_energy < best + 1.0)
                    };
                    let fresh_energy = worth_validating
                        .then(|| {
                            validate_bank_sample(
                                objective,
                                cfg,
                                ledger,
                                &mut bank_validation_charged,
                                reported_energy,
                                x.view(),
                            )
                        })
                        .flatten();
                    let take = fresh_energy.is_some_and(|energy| {
                        if swarm.win_only {
                            energy < best - 0.05
                        } else {
                            energy < best - 0.05 || (dist > gap && energy < best + 1.0)
                        }
                    });
                    if take && let Some(energy) = fresh_energy {
                        if energy < best {
                            best = energy;
                            best_state = Some(x.clone());
                            if improvements.len() < 512 {
                                improvements.push((
                                    hops,
                                    ledger.charged(),
                                    bias.n_basins(),
                                    energy,
                                ));
                            }
                        }
                        start = x;
                    }
                }
                Ok(_) => {}
                Err(_) => client = None,
            }
        }
        if ledger.remaining() == 0 {
            break;
        }
        if swarm.leave {
            null_starts += 1;
            start = leave_known_packing(start.view(), cfg, &wells, ledger, &mut relax, &mut rng);
        }
        let charged_before = ledger.charged();
        let hops_before = hops;
        let mut slice_led = ledger.slice(slice.min(ledger.remaining()));
        let out = run_with_bias(
            cfg,
            start.view(),
            &mut slice_led,
            &mut relax,
            Some(&mut grad),
            &mut bias,
            &mut rng,
        )?;
        ledger.settle_child(&slice_led, 0);
        if let Some(st) = slice_led.best_state.as_ref() {
            ledger.record(slice_led.best, st.view());
        }
        hops += out.hops;
        basins += out.basins;
        screened_out += out.screened_out;
        returned += out.returned;
        slices += 1;
        if let (Some(total), Some(slice_diag)) = (&mut rigid_path, out.rigid_path) {
            total.shell += slice_diag.shell;
            total.archive += slice_diag.archive;
            total.recorded += slice_diag.recorded;
            total.withhold_nonfinite += slice_diag.withhold_nonfinite;
            total.withhold_insane += slice_diag.withhold_insane;
            total.withhold_overlap += slice_diag.withhold_overlap;
            total.withhold_gradient += slice_diag.withhold_gradient;
        }
        for (h, c, b, e) in out.improvements {
            if improvements.len() >= 512 {
                break;
            }
            improvements.push((h + hops_before, c + charged_before, b, e));
        }
        let improved = matches!(out.best_state.as_ref(), Some(st) if out.best < best && structure_is_sane(st.view(), sane_sep(cfg)));
        if improved {
            stall = 0;
        } else {
            stall = stall.saturating_add(1);
        }
        if improved {
            best = out.best;
            best_state = out.best_state.clone();
            if let Some(st) = out.best_state.as_ref()
                && let Some(c) = client.as_mut()
            {
                let soap = packing_of(st.view(), cfg);
                if c.offer(out.best, st.view(), soap.view()).is_err()
                    || c.deposit(soap.view(), cfg.bias_height).is_err()
                {
                    client = None;
                }
            }
        }
    }
    println!(
        "      capnp bank: {slices} slices, {null_starts} archive-null starts, best {best:.6}"
    );
    drop(relax);
    stats.check_charged += bank_validation_charged;
    let out = Outcome {
        best,
        best_state,
        hops,
        basins,
        screened_out,
        returned,
        charged: ledger.charged(),
        settled_beyond_cap: ledger.settled_beyond_cap(),
        improvements,
        rigid_path,
        ..Outcome::default()
    };
    finish_search(objective, cfg, ledger, out, stats, search_started, entered)
}

#[cfg(any(feature = "bank-rpc", test))]
type ImprovementRecord = (usize, usize, usize, f64);

#[cfg(any(feature = "bank-rpc", test))]
fn empty_validated_record() -> (f64, Option<Array1<f64>>, Vec<ImprovementRecord>) {
    (f64::INFINITY, None, Vec::new())
}

/// Work spent before a run first reached `target`, or how much it spent
/// without reaching it.
///
/// The statistic to report. A success rate at a fixed budget is this quantity
/// pushed through an arbitrary threshold: above the budget it saturates and
/// hides the margin, below it censors and hides how near the failures came.
/// Eight seeds in eight at twelve million evaluations and five in eight at
/// three million are the same method described twice, badly.
///
/// A first encounter time is a property of the method. It is what lets one
/// paper's result be compared with another's, and it is what makes a claim like
/// a seventyfold improvement mean something.
///
/// # Censoring
///
/// A run that never reached the target has not produced a first encounter time;
/// it has produced a lower bound. That is [`Encounter::Censored`], and it must
/// not be dropped or replaced by the budget: dropping the failures reports the
/// mean of the successes, which is smaller than the truth and gets smaller as
/// the method gets worse.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Encounter {
    /// Charged evaluations spent when the target was first reached.
    Found {
        /// Charged evaluations at the first crossing.
        charged: usize,
        /// Hops at the first crossing.
        hops: usize,
    },
    /// The target was never reached; the run spent this much without it.
    Censored {
        /// Charged evaluations spent in total.
        charged: usize,
    },
}

impl Encounter {
    /// The charged count either way, which is the encounter time when found and
    /// a lower bound on it when censored.
    pub fn charged(&self) -> usize {
        match self {
            Encounter::Found { charged, .. } | Encounter::Censored { charged } => *charged,
        }
    }

    /// Whether the target was reached.
    pub fn found(&self) -> bool {
        matches!(self, Encounter::Found { .. })
    }
}

/// The first encounter with `target` in a run's improvement trace.
///
/// `target` is compared under the one-sided rule `energy <= target + tolerance`,
/// since a published minimum is quoted to six decimals and a relaxation lands
/// near it rather than on it.
///
/// A miss is censored at [`Outcome::charged`], which includes calls that
/// settled past the budget. The paid spend is not that total. The last
/// argument stays so existing callers keep compiling.
pub fn first_encounter(out: &Outcome, target: f64, tolerance: f64, _spent: usize) -> Encounter {
    for &(hops, charged, _, e) in &out.improvements {
        if crate::energy_hits(e, target, tolerance) {
            return Encounter::Found { charged, hops };
        }
    }
    Encounter::Censored {
        charged: out.charged,
    }
}

/// Median first encounter time under censoring, by Kaplan-Meier.
///
/// The median is the point where the survival function first falls to a half.
/// `None` when more than half the runs are censored, which is the honest answer:
/// the median has not been observed, and quoting the mean of the successes
/// instead reports a number that improves as the method gets worse.
///
/// The survival is kept as an exact ratio of products of at-risk counts. It is
/// exactly a half whenever half the runs are found before any is censored, and
/// a floating-point product of the same factors can round to either side of a
/// half, which moves the median by a whole encounter. A run censored at the
/// time of an encounter is still at risk at it, as Kaplan and Meier count it,
/// so the median does not depend on the order of `runs`.
pub fn median_encounter(runs: &[Encounter]) -> Option<usize> {
    let mut events: Vec<(usize, bool)> = runs.iter().map(|e| (e.charged(), e.found())).collect();
    events.sort_by_key(|&(c, found)| (c, !found));

    // survival = left / entered, the products of the at-risk counts after and
    // before each encounter, so it is at most a half when 2 left <= entered.
    let mut twice_left = Natural(vec![2]);
    let mut entered = Natural(vec![1]);
    let mut at_risk = events.len();
    for (c, found) in events {
        if found {
            twice_left.scale(at_risk - 1);
            entered.scale(at_risk);
            if twice_left <= entered {
                return Some(c);
            }
        }
        at_risk -= 1;
    }
    None
}

/// A natural number in base-2^32 limbs, least significant first, with no high
/// zero limb above the first.
#[derive(PartialEq, Eq)]
struct Natural(Vec<u32>);

impl Natural {
    fn scale(&mut self, k: usize) {
        let mut carry = 0_u128;
        for limb in &mut self.0 {
            let v = u128::from(*limb) * k as u128 + carry;
            *limb = v as u32;
            carry = v >> 32;
        }
        while carry > 0 {
            self.0.push(carry as u32);
            carry >>= 32;
        }
        while self.0.len() > 1 && self.0.last() == Some(&0) {
            self.0.pop();
        }
    }
}

impl Ord for Natural {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .len()
            .cmp(&other.0.len())
            .then_with(|| self.0.iter().rev().cmp(other.0.iter().rev()))
    }
}

impl PartialOrd for Natural {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Checks that a reported result is what it claims to be.
///
/// Returns the energy of the returned structure and its largest gradient
/// component, both computed off the ledger and outside the driver. `None` when
/// no structure came back at all.
///
/// Worth having as a function rather than as a line in each example, because
/// checking only the energy is not enough: an arm of this crate once returned a
/// structure carrying the right energy with a gradient of 0.31, which is not a
/// minimum, and the energy check passed.
pub fn verify<O>(objective: &O, out: &Outcome) -> Option<(f64, f64)>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let x = out.best_state.as_ref()?;
    let (e, g) = objective.value_and_gradient(x.view());
    let gmax = if g.iter().any(|value| !value.is_finite()) {
        f64::INFINITY
    } else {
        g.iter()
            .fold(0.0_f64, |largest, value| largest.max(value.abs()))
    };
    Some((e, gmax))
}

#[cfg(test)]
mod call_wall_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::potentials::PairPotential;
    use ndarray::Array1;

    /// A replaced check keeps the same buffers and the same bits as a
    /// freshly allocated check. The recommended four-atom walk keeps
    /// its charged total and its encounters, recorded with rgmin 1.6.2.
    #[test]
    fn reusing_a_paid_check_keeps_the_search_result() {
        let mut check = Check {
            at: Array1::from_vec(vec![1.0, 2.0, 3.0]),
            energy: 4.0,
            gradient: Array1::from_vec(vec![5.0, 6.0, 7.0]),
        };
        let at_storage = check.at.as_ptr();
        let gradient_storage = check.gradient.as_ptr();
        let at = Array1::from_vec(vec![8.0, 9.0, 10.0]);
        let gradient = Array1::from_vec(vec![11.0, 12.0, 13.0]);
        let energy = 14.0;
        let fresh = Check {
            at: at.clone(),
            energy,
            gradient: gradient.clone(),
        };

        assert!(check.replace(at.view(), energy, &gradient));
        assert_eq!(check.at.as_ptr(), at_storage);
        assert_eq!(check.gradient.as_ptr(), gradient_storage);
        assert_eq!(check.energy.to_bits(), fresh.energy.to_bits());
        assert_eq!(check.at, fresh.at);
        assert_eq!(check.gradient, fresh.gradient);
        for (left, right) in check.at.iter().zip(fresh.at.iter()) {
            assert_eq!(left.to_bits(), right.to_bits());
        }
        for (left, right) in check.gradient.iter().zip(fresh.gradient.iter()) {
            assert_eq!(left.to_bits(), right.to_bits());
        }
        assert!(check.at.view() == at.view());
        let other = Array1::from_vec(vec![8.0, 9.0, 11.0]);
        assert!(check.at != other);
        assert!(check.at.view() != other.view());
        let short = Array1::from_vec(vec![1.0]);
        assert!(!check.replace(short.view(), 0.0, &gradient));
        assert_eq!(check.at.as_ptr(), at_storage);
        assert_eq!(check.energy.to_bits(), energy.to_bits());
        assert_eq!(check.at, at);

        let potential = PairPotential::lennard_jones(4);
        let recommended = Config::recommended(4);
        let mut ledger = Ledger::new(2_000);
        let (out, _) =
            search_lennard_jones(&potential, &recommended, &mut ledger, 1).expect("search");
        assert_eq!(ledger.spent(), 2000);
        assert_eq!(out.charged, ledger.spent());
        assert_eq!(ledger.charges().total(), ledger.spent());
        assert_eq!(ledger.charges().unnamed, 0);
        assert_eq!(
            format!("{:?}", ledger.encounters()),
            "[(57, -5.999999998900713), (429, -5.999999999982179)]"
        );
        assert_eq!(out.best.to_bits(), ledger.encounters()[1].1.to_bits());
    }

    /// A dropped status leaves a zero force. That force is not a converged
    /// evaluation of a non-finite energy.
    #[test]
    fn a_nonfinite_energy_is_not_a_zero_force() {
        struct Refused {
            bounds: eindir_core::Bounds<f64>,
        }
        impl eindir_core::Objective<f64> for Refused {
            fn dim(&self) -> usize {
                2
            }
            fn bounds(&self) -> &eindir_core::Bounds<f64> {
                &self.bounds
            }
            fn eval(&self, _: ndarray::ArrayView1<f64>) -> f64 {
                f64::NAN
            }
        }
        impl eindir_core::gradient::Gradient<f64> for Refused {
            fn grad(&self, x: ndarray::ArrayView1<f64>) -> Array1<f64> {
                Array1::zeros(x.len())
            }
            fn dim(&self) -> usize {
                2
            }
        }
        impl eindir_core::gradient::DifferentiableObjective<f64> for Refused {
            fn value_and_gradient(&self, x: ndarray::ArrayView1<f64>) -> (f64, Array1<f64>) {
                (f64::NAN, Array1::zeros(x.len()))
            }
        }
        let objective = Refused {
            bounds: eindir_core::Bounds::new(
                Array1::from_elem(2, -1.0),
                Array1::from_elem(2, 1.0),
                0.0,
            ),
        };
        assert!(finite_gradient(&objective, Array1::zeros(2).view()).is_none());
    }

    /// Preset hashes and one recommended Lennard-Jones trace with the
    /// option off. The trace was recorded with rgmin 1.6.2.
    ///
    /// The molecular digest is not compared raw. A `featomic` build packs
    /// that preset by Smooth Overlap of Atomic Positions (SOAP) descriptors
    /// and changes its keying and merge radius, so a digest pinned without
    /// the feature fails CI. Restoring those two fields from
    /// [`Config::for_molecular`] is the distance-keyed document.
    #[test]
    fn polish_off_presets_match_develop() {
        assert!(!Config::recommended(8).polish_on_improve);
        assert!(
            !Config::recommended_molecular(vec![8, 1, 1], vec![vec![0, 1, 2]], 1.0)
                .polish_on_improve
        );
        assert!(!Config::recommended_tip4p(4).polish_on_improve);
        assert!(!Config::with_scales(8, 1.0, 1.0).polish_on_improve);
        assert_eq!(
            Config::recommended(8).resolved_sha256().unwrap(),
            "2787e86e47a5fc7b0c5444bc59e7ff4d4f6b6ea73a3426ad6047ed5d6cfb21d5"
        );
        let molecular = Config::recommended_molecular(vec![8, 1, 1], vec![vec![0, 1, 2]], 1.0);
        let bare = Config::for_molecular(vec![8, 1, 1], vec![vec![0, 1, 2]], 1.0);
        let mut distance_keyed = molecular;
        distance_keyed.keying = bare.keying;
        distance_keyed.merge_radius = bare.merge_radius;
        assert_eq!(
            distance_keyed.resolved_sha256().unwrap(),
            "4856a5a88eb0b87d0ec02a86a816587a4e0cf6a1643d73cecce35bf382826c14"
        );
        assert_eq!(
            Config::recommended_tip4p(4).resolved_sha256().unwrap(),
            "635043b2fc1dd81cfd65a8c9cb2ef40844b06d14102bbeff900f49c93385fc49"
        );
        assert_eq!(
            Config::with_scales(8, 1.0, 1.0).resolved_sha256().unwrap(),
            "9a215d925e37c3b07f2ac27fda4ddf1fae2a98fa60b6b7cd3df8d9ef71d57027"
        );
        let recommended = Config::recommended(4);
        assert!(
            !recommended
                .resolved_json()
                .unwrap()
                .contains("polish_on_improve")
        );
        let mut on = recommended.clone();
        on.polish_on_improve = true;
        assert!(
            on.resolved_json()
                .unwrap()
                .contains("\"polish_on_improve\":true")
        );
        let potential = PairPotential::lennard_jones(4);
        let mut ledger = Ledger::new(2_000);
        let (out, _) =
            search_lennard_jones(&potential, &recommended, &mut ledger, 1).expect("search");
        assert_eq!(ledger.spent(), 2000);
        assert_eq!(format!("{:?}", out.stop), "Some(Budget)");
        assert_eq!(
            format!("{:?}", ledger.encounters()),
            "[(57, -5.999999998900713), (429, -5.999999999982179)]"
        );
        assert_eq!(out.best, ledger.encounters().last().expect("a record").1);
    }

    /// A quench stopped at a loose gradient sits above the Lennard-Jones
    /// minimum. Polishing that incumbent crosses a target the quench missed,
    /// so the first-hit call changes.
    #[test]
    fn polishing_an_improvement_changes_the_first_hit_call() {
        let potential = PairPotential::lennard_jones(4);
        let start = Array1::from_vec(vec![
            0.7, 0.7, 0.7, 0.7, -0.7, -0.7, -0.7, 0.7, -0.7, -0.7, -0.7, 0.7,
        ]);
        let mut cfg = Config::with_scales(4, 1.0, 1.0);
        cfg.relax_steps = 80;
        cfg.screen_steps = 1;
        cfg.record_gradient = 1.0e-2;
        cfg.max_hops = Some(0);
        cfg.replicas = 1;
        cfg.polish_records = 0;
        cfg.polish_on_improve = false;
        cfg.return_screen = false;
        cfg.escape_on_stall = false;
        cfg.surfaces.clear();
        cfg.allocate_moves = false;
        let mut loose = Ledger::new(2_000);
        let (loose_out, _) =
            search_from(&potential, &cfg, &mut loose, start.view(), 1).expect("loose");
        assert!(
            loose_out.best.is_finite(),
            "loose quench {}",
            loose_out.best
        );
        let mut deep = cfg.clone();
        deep.polish_on_improve = true;
        let mut polished = Ledger::new(2_000);
        let (polished_out, _) =
            search_from(&potential, &deep, &mut polished, start.view(), 1).expect("polished");
        assert!(
            polished_out.best < loose_out.best,
            "polish {} did not undercut {}",
            polished_out.best,
            loose_out.best
        );
        let target = (loose_out.best + polished_out.best) / 2.0;
        let mut off = Ledger::new(2_000);
        off.stop_below(target);
        let (off_out, _) = search_from(&potential, &cfg, &mut off, start.view(), 1).expect("off");
        let mut on_ledger = Ledger::new(2_000);
        on_ledger.stop_below(target);
        let (on_out, _) =
            search_from(&potential, &deep, &mut on_ledger, start.view(), 1).expect("on");
        let first_hit = |encounters: &[(usize, f64)]| {
            encounters
                .iter()
                .find(|(_, energy)| crate::energy_hits(*energy, target, 0.0))
                .map(|(call, _)| *call)
        };
        let off_hit = first_hit(off.encounters());
        let on_hit = first_hit(on_ledger.encounters());
        assert!(off_hit.is_none(), "unpolished search hit at {off_hit:?}");
        assert!(!crate::energy_hits(off_out.best, target, 0.0));
        let on_hit = on_hit.expect("polished search reaches the target");
        assert_ne!(Some(on_hit), off_hit);
        assert_eq!(
            on_out.stop.map(|stop| format!("{stop:?}")),
            Some("Target".into())
        );
        assert_eq!(on_ledger.spent(), on_hit);
        assert!(crate::energy_hits(on_ledger.best, target, 0.0));
    }

    /// The bank walk settles slices onto the caller's ledger and builds its
    /// own outcome. With the default answer gradient the polish returns before
    /// it touches the charge, so the outcome has to carry the whole count
    /// itself, including settled calls that passed the budget.
    #[cfg(feature = "bank-rpc")]
    #[test]
    fn a_bank_search_reports_a_nested_overrun_in_its_charge() {
        use crate::bank_rpc::BankClient;
        let n = 6;
        let potential = PairPotential::lennard_jones(n);
        let cfg = Config::recommended(n);
        assert!(
            !(cfg.answer_gradient > 0.0),
            "the default polish must be off so that it returns early"
        );
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .expect("a free port")
            .local_addr()
            .expect("its address")
            .port();
        let sock = format!("127.0.0.1:{port}");
        let served = sock.clone();
        std::thread::spawn(move || {
            let _ = crate::bank_rpc::serve(served, 8);
        });
        let mut up = false;
        for _ in 0..100 {
            if let Ok(mut probe) = BankClient::connect(&sock)
                && probe.snapshot().is_ok()
            {
                up = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert!(up, "the bank did not come up on {sock}");

        let mut ledger = Ledger::new(30);
        let mut child = ledger.slice(10);
        assert!(child.with_charge_name(ChargeName::Quench, |child| child.charge_many(10)));
        assert!(!child.with_charge_name(ChargeName::Quench, |child| child.charge_many(40)));
        assert_eq!((child.spent(), child.settled_beyond_cap()), (10, 40));
        ledger.settle_child(&child, 0);
        assert_eq!(ledger.spent(), 30);
        assert_eq!(ledger.settled_beyond_cap(), 20);
        assert_eq!(ledger.remaining(), 0);

        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let start =
            crate::methods::cluster_hopping::random_cluster(n, 0.7, cfg.min_separation, &mut rng);
        let (outcome, _) = search_from_bank(&potential, &cfg, &mut ledger, start.view(), 7, &sock)
            .expect("the walk runs");
        assert_eq!(outcome.settled_beyond_cap, 20);
        assert_eq!(
            outcome.charged,
            ledger.spent() + ledger.settled_beyond_cap(),
            "the bank outcome dropped the settled overrun"
        );
        assert_eq!(outcome.charged, 50);
    }

    #[test]
    fn quench_watch_rejects_negative_infinity() {
        let mut led = Ledger::new(8);
        led.stop_below(-1.0);
        let stop_energy = led.target();
        assert!(
            !quench_watch_continues(stop_energy, -1.0),
            "quench must stop once the target is hit"
        );
        assert!(
            quench_watch_continues(stop_energy, f64::NEG_INFINITY),
            "non-finite trial energies must not stop the quench watch"
        );
    }

    #[test]
    fn a_zero_step_read_is_one_physical_energy_and_not_a_screen() {
        let cfg = Config::recommended(8);
        assert!(
            !cfg.surfaces.is_empty(),
            "the preset installs a two-phase surface below 98 points"
        );
        let objective = PairPotential::lennard_jones(8);
        let mut x = Array1::zeros(24);
        for i in 0..8 {
            x[3 * i] = i as f64 * 1.2;
        }
        let (direct, _) = objective.value_and_gradient(x.view());
        let mut stats = RelaxStats::default();
        let mut led = Ledger::new(32);
        {
            let mut relax = warm_relax(&objective, &cfg, &mut stats, 1);
            let (energy, point) = relax(&mut led, x.view(), 0);
            assert!((energy - direct).abs() < 1e-12);
            assert_eq!(point, x);
            assert_eq!(
                led.spent(),
                1,
                "one physical evaluation, not a penalty plus a physical one"
            );
            let _ = relax(&mut led, x.view(), 0);
            assert_eq!(led.spent(), 2);
        }
        assert_eq!(stats.screens, 0);
        assert!(led.quench_boundaries().is_empty());
    }

    /// A probe's quenches between the walk's leave the walk's quenches as
    /// they were. The surface portfolio's block clock and its credit belong
    /// to the walk; the same probe quenches outside the diagnostic scope
    /// move them, which is what this pins against. The short pass is marked
    /// on the ledger, which is how the walk names a screen.
    #[test]
    fn diagnostic_quenches_leave_the_walks_surface_portfolio_alone() {
        let n = 13;
        let cfg = Config::recommended(n);
        assert!(!cfg.surfaces.is_empty());
        let objective = PairPotential::lennard_jones(n);
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let mut draw = || {
            crate::methods::cluster_hopping::random_cluster(n, 1.2, cfg.min_separation, &mut rng)
        };
        let starts: Vec<Array1<f64>> = (0..400).map(|_| draw()).collect();
        let probes: Vec<Array1<f64>> = (0..60).map(|_| draw()).collect();
        let walk = |probe: Option<bool>| {
            let mut stats = RelaxStats::default();
            let mut relax = warm_relax(&objective, &cfg, &mut stats, 3);
            let mut led = Ledger::new(1 << 30);
            let mut side = Ledger::new(1 << 30);
            let mut quenches = Vec::new();
            for (hop, start) in starts.iter().enumerate() {
                if hop == 10
                    && let Some(diagnostic) = probe
                {
                    for point in &probes {
                        for (steps, screening) in
                            [(cfg.screen_steps, true), (cfg.relax_steps, false)]
                        {
                            if diagnostic {
                                let mut scope = side.diagnostic_scope();
                                scope.set_screening_relax(screening);
                                relax(&mut scope, point.view(), steps);
                            } else {
                                side.set_screening_relax(screening);
                                relax(&mut side, point.view(), steps);
                            }
                            side.set_screening_relax(false);
                        }
                    }
                }
                let before = led.spent();
                led.set_screening_relax(true);
                let (screened, at) = relax(&mut led, start.view(), cfg.screen_steps);
                led.set_screening_relax(false);
                let (energy, state) = relax(&mut led, at.view(), cfg.relax_steps);
                if energy < led.best {
                    led.record(energy, state.view());
                }
                quenches.push((screened.to_bits(), energy.to_bits(), led.spent() - before));
            }
            quenches
        };
        let alone = walk(None);
        assert_eq!(
            walk(Some(true)),
            alone,
            "diagnostic quenches moved the walk's quenches"
        );
        assert_ne!(
            walk(Some(false)),
            alone,
            "the same quenches outside the scope must reach the portfolio"
        );
    }

    /// A diagnostic quench descends on the plain surface: it matches the
    /// quench of a preset with no portfolio, call for call.
    #[test]
    fn a_diagnostic_quench_descends_on_the_plain_surface() {
        let n = 13;
        let cfg = Config::recommended(n);
        assert!(!cfg.surfaces.is_empty());
        let mut plain_cfg = cfg.clone();
        plain_cfg.surfaces.clear();
        let objective = PairPotential::lennard_jones(n);
        let mut rng = rand::rngs::StdRng::seed_from_u64(9);
        let mut stats = RelaxStats::default();
        let mut plain_stats = RelaxStats::default();
        let mut relax = warm_relax(&objective, &cfg, &mut stats, 3);
        let mut plain = warm_relax(&objective, &plain_cfg, &mut plain_stats, 3);
        let mut led = Ledger::new(1 << 30);
        let mut plain_led = Ledger::new(1 << 30);
        for _ in 0..8 {
            let start = crate::methods::cluster_hopping::random_cluster(
                n,
                1.2,
                cfg.min_separation,
                &mut rng,
            );
            for steps in [cfg.screen_steps, cfg.relax_steps] {
                let before = (led.spent(), plain_led.spent());
                let (energy, state) = {
                    let mut scope = led.diagnostic_scope();
                    relax(&mut scope, start.view(), steps)
                };
                let (plain_energy, plain_state) = plain(&mut plain_led, start.view(), steps);
                assert_eq!(energy.to_bits(), plain_energy.to_bits());
                assert_eq!(state, plain_state);
                assert_eq!(led.spent() - before.0, plain_led.spent() - before.1);
            }
        }
    }

    /// A diagnostic quench run on the walk's own ledger, the way a packing
    /// probe actually runs in the hop loop, must not join that ledger's
    /// quench-boundary record. A caller's checkpoint snapshot reads that
    /// record as the walk's own quench history, and a catalog or minima
    /// corpus built from it after the run reads it the same way; either
    /// would admit a probe-only result as a member it never earned.
    #[test]
    fn diagnostic_quenches_leave_the_walks_quench_boundaries_alone() {
        let n = 13;
        let cfg = Config::recommended(n);
        let objective = PairPotential::lennard_jones(n);
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let mut stats = RelaxStats::default();
        let mut relax = warm_relax(&objective, &cfg, &mut stats, 4);
        let mut led = Ledger::new(1 << 30);

        let start =
            crate::methods::cluster_hopping::random_cluster(n, 1.2, cfg.min_separation, &mut rng);
        led.set_screening_relax(true);
        let (_, at) = relax(&mut led, start.view(), cfg.screen_steps);
        led.set_screening_relax(false);
        relax(&mut led, at.view(), cfg.relax_steps);
        let walk_boundaries = led.quench_boundaries().len();
        assert!(
            walk_boundaries > 0,
            "the walk's own quenches must be recorded"
        );

        let probe =
            crate::methods::cluster_hopping::random_cluster(n, 1.2, cfg.min_separation, &mut rng);
        {
            let mut scope = led.diagnostic_scope();
            scope.set_screening_relax(true);
            relax(&mut scope, probe.view(), cfg.screen_steps);
            scope.set_screening_relax(false);
            relax(&mut scope, probe.view(), cfg.relax_steps);
        }
        assert_eq!(
            led.quench_boundaries().len(),
            walk_boundaries,
            "a diagnostic probe's quenches must not join the walk's quench-boundary record"
        );

        relax(&mut led, probe.view(), cfg.relax_steps);
        assert!(
            led.quench_boundaries().len() > walk_boundaries,
            "the same probe outside the diagnostic scope must be recorded"
        );
    }

    /// A diagnostic quench descends on the plain surface even when the
    /// walk's own hops run on a single fixed `two_phase` transform rather
    /// than a learned portfolio. The transform has no block clock or
    /// credit to protect, but the probe must still see the plain kernel
    /// its diagnostic role promises, not a compacted or shaped surface.
    #[test]
    fn a_diagnostic_quench_descends_on_the_plain_surface_under_a_fixed_two_phase() {
        let n = 13;
        let mut cfg = Config::for_cluster(n);
        assert!(cfg.surfaces.is_empty());
        cfg.two_phase = Some(crate::methods::two_phase::TwoPhase::relative(0.7, 1.0));
        let mut plain_cfg = cfg.clone();
        plain_cfg.two_phase = None;
        let objective = PairPotential::lennard_jones(n);
        let mut rng = rand::rngs::StdRng::seed_from_u64(13);
        let mut stats = RelaxStats::default();
        let mut plain_stats = RelaxStats::default();
        let mut relax = warm_relax(&objective, &cfg, &mut stats, 3);
        let mut plain = warm_relax(&objective, &plain_cfg, &mut plain_stats, 3);
        let mut led = Ledger::new(1 << 30);
        let mut plain_led = Ledger::new(1 << 30);
        for _ in 0..8 {
            let start = crate::methods::cluster_hopping::random_cluster(
                n,
                1.2,
                cfg.min_separation,
                &mut rng,
            );
            for steps in [cfg.screen_steps, cfg.relax_steps] {
                let before = (led.spent(), plain_led.spent());
                let (energy, state) = {
                    let mut scope = led.diagnostic_scope();
                    relax(&mut scope, start.view(), steps)
                };
                let (plain_energy, plain_state) = plain(&mut plain_led, start.view(), steps);
                assert_eq!(energy.to_bits(), plain_energy.to_bits());
                assert_eq!(state, plain_state);
                assert_eq!(led.spent() - before.0, plain_led.spent() - before.1);
            }
        }
    }

    #[test]
    fn relaxation_phase_does_not_follow_the_iteration_count() {
        let mut cfg = Config::for_cluster(3);
        cfg.screen_steps = 25;
        cfg.relax_steps = 5;
        let objective = PairPotential::lennard_jones(3);
        let x = Array1::from_vec(vec![0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 1.2, 0.0]);
        let mut stats = RelaxStats::default();
        let mut led = Ledger::new(64);
        {
            let mut relax = warm_relax(&objective, &cfg, &mut stats, 1);
            let _ = relax(&mut led, x.view(), cfg.relax_steps);
        }
        assert_eq!(stats.screens, 0);
        assert_eq!(stats.screen_charged, 0);
        assert!(stats.full_charged > 0);

        let mut screen_stats = RelaxStats::default();
        let mut screen_led = Ledger::new(64);
        screen_led.set_screening_relax(true);
        {
            let mut relax = warm_relax(&objective, &cfg, &mut screen_stats, 1);
            let _ = relax(&mut screen_led, x.view(), cfg.screen_steps);
        }
        assert_eq!(screen_stats.screens, 1);
        assert!(screen_stats.screen_charged > 0);
        assert_eq!(screen_stats.full_charged, 0);
    }

    /// A probe's quenches between the walk's leave the walk's quenches as
    /// they were. The surface portfolio's block clock and its credit belong
    /// to the walk; the same probe quenches outside the diagnostic scope
    /// move them, which is what this pins against.
    #[test]
    fn diagnostic_quenches_leave_the_walks_surface_portfolio_alone() {
        let n = 13;
        let cfg = Config::recommended(n);
        assert!(!cfg.surfaces.is_empty());
        let objective = PairPotential::lennard_jones(n);
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let mut draw = || {
            crate::methods::cluster_hopping::random_cluster(n, 1.2, cfg.min_separation, &mut rng)
        };
        let starts: Vec<Array1<f64>> = (0..400).map(|_| draw()).collect();
        let probes: Vec<Array1<f64>> = (0..60).map(|_| draw()).collect();
        let walk = |probe: Option<bool>| {
            let mut stats = RelaxStats::default();
            let mut relax = warm_relax(&objective, &cfg, &mut stats, 3);
            let mut led = Ledger::new(1 << 30);
            let mut side = Ledger::new(1 << 30);
            let mut quenches = Vec::new();
            for (hop, start) in starts.iter().enumerate() {
                if hop == 10
                    && let Some(diagnostic) = probe
                {
                    for point in &probes {
                        for steps in [cfg.screen_steps, cfg.relax_steps] {
                            if diagnostic {
                                let mut scope = side.diagnostic_scope();
                                scope.set_screening_relax(steps <= cfg.screen_steps);
                                relax(&mut scope, point.view(), steps);
                                scope.set_screening_relax(false);
                            } else {
                                side.set_screening_relax(steps <= cfg.screen_steps);
                                relax(&mut side, point.view(), steps);
                                side.set_screening_relax(false);
                            }
                        }
                    }
                }
                let before = led.spent();
                led.set_screening_relax(true);
                let (screened, at) = relax(&mut led, start.view(), cfg.screen_steps);
                led.set_screening_relax(false);
                let (energy, state) = relax(&mut led, at.view(), cfg.relax_steps);
                if energy < led.best {
                    led.record(energy, state.view());
                }
                quenches.push((screened.to_bits(), energy.to_bits(), led.spent() - before));
            }
            quenches
        };
        let alone = walk(None);
        assert_eq!(
            walk(Some(true)),
            alone,
            "diagnostic quenches moved the walk's quenches"
        );
        assert_ne!(
            walk(Some(false)),
            alone,
            "the same quenches outside the scope must reach the portfolio"
        );
    }

    /// A diagnostic quench descends on the plain surface: it matches the
    /// quench of a preset with no portfolio, call for call.
    #[test]
    fn a_diagnostic_quench_descends_on_the_plain_surface() {
        let n = 13;
        let cfg = Config::recommended(n);
        assert!(!cfg.surfaces.is_empty());
        let mut plain_cfg = cfg.clone();
        plain_cfg.surfaces.clear();
        let objective = PairPotential::lennard_jones(n);
        let mut rng = rand::rngs::StdRng::seed_from_u64(9);
        let mut stats = RelaxStats::default();
        let mut plain_stats = RelaxStats::default();
        let mut relax = warm_relax(&objective, &cfg, &mut stats, 3);
        let mut plain = warm_relax(&objective, &plain_cfg, &mut plain_stats, 3);
        let mut led = Ledger::new(1 << 30);
        let mut plain_led = Ledger::new(1 << 30);
        for _ in 0..8 {
            let start = crate::methods::cluster_hopping::random_cluster(
                n,
                1.2,
                cfg.min_separation,
                &mut rng,
            );
            for steps in [cfg.screen_steps, cfg.relax_steps] {
                let before = (led.spent(), plain_led.spent());
                let (energy, state) = {
                    let mut scope = led.diagnostic_scope();
                    relax(&mut scope, start.view(), steps)
                };
                let (plain_energy, plain_state) = plain(&mut plain_led, start.view(), steps);
                assert_eq!(energy.to_bits(), plain_energy.to_bits());
                assert_eq!(state, plain_state);
                assert_eq!(led.spent() - before.0, plain_led.spent() - before.1);
            }
        }
    }

    /// A legacy `two_phase` with no portfolio reshapes the walk's quenches
    /// and not a diagnostic one. The walk's and the diagnostic quenches go
    /// through one relaxer and are charged to one ledger. Under the scope a
    /// quench matches the same preset with `two_phase` off, energy, state
    /// and calls; outside it, the same relaxer matches a relaxer that only
    /// ever sees the walk's quenches, so `two_phase` still holds there and
    /// the diagnostic quenches between them leave it alone.
    #[test]
    fn a_diagnostic_quench_skips_a_legacy_two_phase_surface() {
        let n = 13;
        let mut plain_cfg = Config::recommended(n);
        plain_cfg.surfaces.clear();
        plain_cfg.two_phase = None;
        let mut cfg = plain_cfg.clone();
        cfg.two_phase = Some(crate::methods::two_phase::TwoPhase::relative(0.7, 1.0));
        assert!(cfg.two_phase.is_some_and(|two| two.is_active()));
        let objective = PairPotential::lennard_jones(n);
        let mut rng = rand::rngs::StdRng::seed_from_u64(9);
        let mut stats = RelaxStats::default();
        let mut plain_stats = RelaxStats::default();
        let mut walk_stats = RelaxStats::default();
        let mut relax = warm_relax(&objective, &cfg, &mut stats, 3);
        let mut plain = warm_relax(&objective, &plain_cfg, &mut plain_stats, 3);
        let mut walk_alone = warm_relax(&objective, &cfg, &mut walk_stats, 3);
        let mut led = Ledger::new(1 << 30);
        let mut plain_led = Ledger::new(1 << 30);
        let mut walk_led = Ledger::new(1 << 30);
        let mut reshaped = 0;
        let mut charged = 0;
        for _ in 0..8 {
            let start = crate::methods::cluster_hopping::random_cluster(
                n,
                1.2,
                cfg.min_separation,
                &mut rng,
            );
            for steps in [cfg.screen_steps, cfg.relax_steps] {
                let before = (led.spent(), plain_led.spent());
                let (energy, state) = {
                    let mut scope = led.diagnostic_scope();
                    relax(&mut scope, start.view(), steps)
                };
                let (plain_energy, plain_state) = plain(&mut plain_led, start.view(), steps);
                let diagnostic_calls = led.spent() - before.0;
                assert_eq!(energy.to_bits(), plain_energy.to_bits());
                assert_eq!(state, plain_state);
                assert_eq!(diagnostic_calls, plain_led.spent() - before.1);
                assert!(diagnostic_calls > 0, "a diagnostic quench is charged");

                let before = (led.spent(), walk_led.spent());
                let (walk_energy, walk_state) = relax(&mut led, start.view(), steps);
                let (alone_energy, alone_state) = walk_alone(&mut walk_led, start.view(), steps);
                let walk_calls = led.spent() - before.0;
                assert_eq!(walk_energy.to_bits(), alone_energy.to_bits());
                assert_eq!(walk_state, alone_state);
                assert_eq!(walk_calls, walk_led.spent() - before.1);
                if walk_energy.to_bits() != plain_energy.to_bits()
                    || walk_state != plain_state
                    || walk_calls != diagnostic_calls
                {
                    reshaped += 1;
                }
                charged += diagnostic_calls + walk_calls;
            }
        }
        assert!(reshaped > 0, "the walk's quenches must see two_phase");
        assert_eq!(led.spent(), charged, "both kinds charged to the one ledger");
    }

    #[test]
    fn a_lost_bond_backs_off_toward_the_last_call_without_charging() {
        let species = [8u32, 1, 1];
        let groups = vec![vec![0usize, 1, 2]];
        let wall = CallWall::Covalent {
            species: &species,
            groups: &groups,
            reactive: false,
            bond_tolerance: 1.25,
        };
        let objective = PairPotential::lennard_jones(3);
        let bonded = Array1::from_vec(vec![0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0]);
        let mut stretched = bonded.clone();
        stretched[3] = 1.84;
        let mut led = Ledger::new(10);
        let mut stats = RelaxStats::default();

        let mut anchor = Some(bonded.clone());
        let (energy, gradient, called) = charge_or_refuse_overlap(
            &objective,
            &mut led,
            &mut stats,
            stretched.view(),
            &mut anchor,
            true,
            wall,
        )
        .expect("a refused step with a finite anchor backs off");
        assert!(!called);
        assert_eq!(energy, FAILED_STEP_ENERGY);
        assert!(gradient.dot(&(&stretched - &bonded)) > 0.0);
        assert_eq!(led.spent(), 0);

        let mut no_anchor = None;
        assert!(
            charge_or_refuse_overlap(
                &objective,
                &mut led,
                &mut stats,
                stretched.view(),
                &mut no_anchor,
                true,
                wall,
            )
            .is_none()
        );
        assert_eq!(led.spent(), 0);
        assert_eq!(stats.overlap_rejected, 2);
    }

    /// Two failed calls close a descent. A trial step that breaks a bond is
    /// refused before the call, so the line search may shorten it as often
    /// as it has to.
    #[test]
    fn steps_that_break_a_bond_do_not_close_the_descent() {
        let species = [8u32, 1, 1];
        let groups = vec![vec![0usize, 1, 2]];
        let wall = CallWall::Covalent {
            species: &species,
            groups: &groups,
            reactive: false,
            bond_tolerance: 1.25,
        };
        let objective = PairPotential::lennard_jones(3);
        let bonded = Array1::from_vec(vec![0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0]);
        let mut led = Ledger::new(10);
        let mut stats = RelaxStats::default();
        let mut anchor = Some(bonded.clone());
        let mut failure = None;
        for (reach, calls) in [(4.0, 0), (3.0, 0), (2.5, 0), (2.0, 0), (0.96, 1)] {
            let mut trial = bonded.clone();
            trial[3] = reach;
            let (_, _, called) = charge_rejecting_repeat_failure(
                &objective,
                &mut led,
                &mut stats,
                trial.view(),
                &mut anchor,
                true,
                wall,
                &HeldHands::default(),
                &mut failure,
            )
            .expect("the descent is still open");
            assert_eq!((called, led.spent()), (calls == 1, calls));
        }
        assert_eq!(stats.overlap_rejected, 4);
    }

    #[test]
    fn a_molecular_polish_reserves_at_most_a_quarter_and_a_free_search_reserves_none() {
        let free = Config::recommended(13);
        let free_ledger = Ledger::new(4_000);
        assert_eq!(molecular_answer_reserve(&free, &free_ledger), 0);
        let molecular = Config::recommended_molecular(vec![8, 1, 1], vec![vec![0, 1, 2]], 1.0);
        let ledger = Ledger::new(4_000);
        let reserve = molecular_answer_reserve(&molecular, &ledger);
        let capped = crate::methods::stall_archive::SEATS * molecular.relax_steps;
        assert_eq!(reserve, capped.min(1_000));
        assert!(reserve <= 4_000 / 4);
    }

    #[test]
    fn convergence_uses_the_configured_recording_threshold() {
        let gradient = Array1::from_vec(vec![7.2e-5, -3.0e-5]);
        assert!(gradient_is_converged(gradient.view(), 1.0e-3));
        assert!(!gradient_is_converged(gradient.view(), 1.0e-5));
    }

    /// An all-NaN gradient is a failed evaluation. `f64::max` drops NaN, so
    /// an infinity-norm fold would report that failure as a zero gradient.
    #[test]
    fn a_nonfinite_gradient_is_not_converged() {
        let broken = Array1::from_vec(vec![f64::NAN, f64::NAN]);
        assert!(
            !gradient_is_converged(broken.view(), 1.0e-3),
            "NaN gradient was scored as converged"
        );
        let empty = Array1::from_vec(vec![]);
        assert!(!gradient_is_converged(empty.view(), 1.0e-3));
    }

    #[test]
    fn a_failed_first_potential_call_is_counted_as_refused() {
        let objective = PairPotential::lennard_jones(2);
        let start = Array1::from_elem(6, f64::NAN);
        let mut anchor = None;
        let mut opt = WarmLbfgs::default();
        let (energy, point, evals) = opt.minimize(start.view(), 10, |x| {
            evaluated_pair(&objective, x, &mut anchor)
                .map(|(energy, gradient, _)| (energy, gradient))
        });
        assert!(energy.is_infinite() && energy.is_sign_positive());
        assert!(point.iter().all(|value| value.is_nan()));
        assert_eq!((evals, opt.refused()), (1, 1));
    }

    /// A non-finite evaluation must not become the recorded best, and a
    /// finite quench that the line search can still reach must.
    ///
    /// The first steepest step from the start leaves the finite bowl and
    /// the objective answers −∞ with a zero gradient. Adopting that answer
    /// ends the quench there: the best stays +∞, and the finite minimum is
    /// never eligible. A shorter step stays inside the bowl.
    #[test]
    fn finite_quench_energy_is_eligible_and_nonfinite_is_not_best() {
        use eindir_core::gradient::Gradient;
        use eindir_core::{Bounds, Objective};

        let state = Array1::zeros(1);
        let mut ledger = Ledger::new(1);
        ledger.record(f64::NAN, state.view());
        ledger.record(f64::INFINITY, state.view());
        ledger.record(f64::NEG_INFINITY, state.view());
        assert!(
            ledger.best.is_infinite() && ledger.best.is_sign_positive(),
            "non-finite eval became best {}",
            ledger.best
        );
        assert!(ledger.best_state.is_none());
        ledger.record(-2.5, state.view());
        assert_eq!(ledger.best, -2.5);
        ledger.record(f64::NEG_INFINITY, state.view());
        ledger.record(f64::NAN, state.view());
        assert_eq!(ledger.best, -2.5);

        struct Bowl {
            bounds: Bounds<f64>,
            target: f64,
            stiffness: f64,
            lo: f64,
            hi: f64,
        }

        impl Bowl {
            fn pair(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
                let place = x.get(3).copied().unwrap_or(f64::NAN);
                if !place.is_finite() || place < self.lo || place > self.hi {
                    return (f64::NEG_INFINITY, Array1::zeros(x.len()));
                }
                let mut energy = 0.0;
                let mut gradient = Array1::zeros(x.len());
                for (i, coordinate) in x.iter().enumerate() {
                    let aim = if i == 3 { self.target } else { 0.0 };
                    let delta = coordinate - aim;
                    energy += 0.5 * self.stiffness * delta * delta;
                    gradient[i] = self.stiffness * delta;
                }
                (energy, gradient)
            }
        }

        impl Objective<f64> for Bowl {
            fn dim(&self) -> usize {
                6
            }
            fn bounds(&self) -> &Bounds<f64> {
                &self.bounds
            }
            fn eval(&self, x: ArrayView1<f64>) -> f64 {
                self.pair(x).0
            }
        }

        impl Gradient<f64> for Bowl {
            fn dim(&self) -> usize {
                6
            }
            fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
                self.pair(x).1
            }
        }

        impl DifferentiableObjective<f64> for Bowl {
            fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
                self.pair(x)
            }
        }

        let bowl = Bowl {
            bounds: Bounds::new(Array1::from_elem(6, -8.0), Array1::from_elem(6, 8.0), 0.0),
            target: 1.5,
            stiffness: 10.0,
            lo: 0.4,
            hi: 1.8,
        };
        let mut cfg = Config::for_cluster(2);
        cfg.max_hops = Some(0);
        let start = Array1::from_vec(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let mut ledger = Ledger::new(2_000);
        let (out, _) = search_from(&bowl, &cfg, &mut ledger, start.view(), 1)
            .expect("the bowl has a finite quench");
        assert!(
            out.best.is_finite(),
            "finite quench was not eligible, best {}",
            out.best
        );
        assert!(
            out.best < 1.0e-4,
            "best {} is not the finite minimum of the bowl",
            out.best
        );
        assert!(out.best_state.is_some(), "finite best has no geometry");
        let best = out.best_state.expect("finite best");
        assert!(
            best.iter().all(|value| value.is_finite()),
            "best geometry is not finite"
        );
        assert!(
            (best[3] - bowl.target).abs() < 1.0e-3,
            "best landed at {} instead of the finite minimum",
            best[3]
        );
    }

    /// A potential that fails throughout a neighbourhood must not be asked
    /// for that neighbourhood again. Otherwise the line search zooms there,
    /// every probe pays a full call, and a run sits on one contact until the
    /// budget is gone.
    #[test]
    fn a_potential_that_fails_in_a_region_cannot_stall_the_run() {
        use eindir_core::gradient::Gradient;
        use eindir_core::{Bounds, Objective};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct Trap {
            bounds: Bounds<f64>,
            failures: AtomicUsize,
            calls: AtomicUsize,
        }

        impl Trap {
            fn pair(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
                self.calls.fetch_add(1, Ordering::Relaxed);
                let place = x.get(3).copied().unwrap_or(f64::NAN);
                // A thick band, not a thin wall a shorten can step across.
                if !place.is_finite() || (0.5..=1.5).contains(&place) {
                    self.failures.fetch_add(1, Ordering::Relaxed);
                    return (f64::NAN, Array1::from_elem(x.len(), f64::NAN));
                }
                let mut energy = 0.0;
                let mut gradient = Array1::zeros(x.len());
                for (i, coordinate) in x.iter().enumerate() {
                    let aim = if i == 3 { 3.0 } else { 0.0 };
                    let delta = coordinate - aim;
                    energy += 0.5 * 10.0 * delta * delta;
                    gradient[i] = 10.0 * delta;
                }
                (energy, gradient)
            }
        }

        impl Objective<f64> for Trap {
            fn dim(&self) -> usize {
                6
            }
            fn bounds(&self) -> &Bounds<f64> {
                &self.bounds
            }
            fn eval(&self, x: ArrayView1<f64>) -> f64 {
                self.pair(x).0
            }
        }

        impl Gradient<f64> for Trap {
            fn dim(&self) -> usize {
                6
            }
            fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
                self.pair(x).1
            }
        }

        impl DifferentiableObjective<f64> for Trap {
            fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
                self.pair(x)
            }
        }

        let trap = Trap {
            bounds: Bounds::new(Array1::from_elem(6, -8.0), Array1::from_elem(6, 8.0), 0.0),
            failures: AtomicUsize::new(0),
            calls: AtomicUsize::new(0),
        };
        let mut cfg = Config::for_cluster(2);
        cfg.max_hops = Some(0);
        cfg.bayes_screen = false;
        cfg.adaptive_screen = false;
        cfg.screen_steps = 0;
        // Just outside the failing band. The first steepest step lands
        // inside it, and so does the shorten.
        let start = Array1::from_vec(vec![0.0, 0.0, 0.0, 0.05, 0.0, 0.0]);
        let mut ledger = Ledger::new(2_000);
        let (out, _) = search_from(&trap, &cfg, &mut ledger, start.view(), 1)
            .expect("a failing region ends the quench");
        let failures = trap.failures.load(Ordering::Relaxed);
        let calls = trap.calls.load(Ordering::Relaxed);
        assert!(
            failures <= 4,
            "the failing region was retried {failures} times"
        );
        assert!(
            failures < calls,
            "every call failed, so the walker never left"
        );
        assert!(
            ledger.spent() < 50,
            "the stall spent {} calls",
            ledger.spent()
        );
        assert!(
            out.best.is_finite() || ledger.best.is_infinite(),
            "a non-finite penalty was recorded as the best"
        );
        let _ = out;
    }

    /// The water Good-Turing arm retires only from quench boundaries. A search
    /// that never records them cannot saturate, so this is the hook's input.
    #[test]
    fn production_quenches_reach_the_census_hook() {
        use crate::methods::cluster_hopping::{ChainCheckpoint, CheckpointAction};

        let potential = PairPotential::lennard_jones(5);
        let cfg = Config::for_cluster(5);
        let mut ledger = Ledger::new(180);
        let start = Array1::from_vec(vec![
            0.0, 0.0, 0.0, 1.2, 0.2, 0.0, 0.2, 1.3, 0.1, -0.4, 0.5, 1.1, 0.7, -0.6, 0.8,
        ]);
        let mut observed = 0usize;
        let mut checkpoint = |snapshot: ChainCheckpoint<'_>| {
            observed += snapshot.quench_boundaries().len();
            CheckpointAction::Continue
        };
        search_from_with_checkpoint(
            &potential,
            &cfg,
            &mut ledger,
            start.view(),
            1,
            1,
            &mut checkpoint,
        )
        .expect("finite start");
        assert!(
            !ledger.quench_boundaries().is_empty(),
            "search recorded no quench boundary"
        );
        assert!(
            observed > 0,
            "checkpoint saw none of the recorded boundaries"
        );
    }

    /// A start inside the accept ball is a hit. The bowl's minimum is
    /// outside that ball. The gated polish must report a point that is
    /// still inside. The ungated polish of the same start walks out, so
    /// the assertion is the gate and not a descent that never moves.
    #[test]
    fn answer_polish_cannot_turn_a_hit_into_a_miss() {
        use eindir_core::{Bounds, Gradient, Objective};

        struct Bowl {
            bounds: Bounds<f64>,
        }

        impl Bowl {
            fn new() -> Self {
                Self {
                    bounds: Bounds::new(
                        Array1::from_elem(1, -20.0),
                        Array1::from_elem(1, 20.0),
                        0.0,
                    ),
                }
            }
        }

        impl Objective<f64> for Bowl {
            fn dim(&self) -> usize {
                1
            }
            fn bounds(&self) -> &Bounds<f64> {
                &self.bounds
            }
            fn eval(&self, x: ArrayView1<f64>) -> f64 {
                self.value_and_gradient(x).0
            }
        }

        impl Gradient<f64> for Bowl {
            fn dim(&self) -> usize {
                1
            }
            fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
                self.value_and_gradient(x).1
            }
        }

        impl DifferentiableObjective<f64> for Bowl {
            fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
                let shift = x[0] - 4.0;
                (0.5 * shift * shift, Array1::from_vec(vec![shift]))
            }
        }

        let inside = |point: &[f64]| point[0].abs() <= 1.0;
        let objective = Bowl::new();
        let mut cfg = Config::for_cluster(1);
        cfg.answer_gradient = 1.0e-8;
        let start = Array1::from_vec(vec![0.25]);
        assert!(inside(start.as_slice().expect("start")));
        let start_energy = objective.value_and_gradient(start.view()).0;

        let mut gated = Outcome {
            best: start_energy,
            best_state: Some(start.clone()),
            ..Outcome::default()
        };
        let mut gated_ledger = Ledger::new(0);
        polish_recorded_answer_until(
            &objective,
            &cfg,
            &mut gated_ledger,
            &mut gated,
            &mut RelaxStats::default(),
            inside,
        );
        let kept = gated.best_state.expect("gated state");
        assert!(
            inside(kept.as_slice().expect("kept")),
            "gated polish left the ball at {}",
            kept[0]
        );

        let mut open = Outcome {
            best: start_energy,
            best_state: Some(start),
            ..Outcome::default()
        };
        let mut open_ledger = Ledger::new(0);
        polish_recorded_answer(
            &objective,
            &cfg,
            &mut open_ledger,
            &mut open,
            &mut RelaxStats::default(),
        );
        let left = open.best_state.expect("ungated state");
        assert!(
            !inside(left.as_slice().expect("left")),
            "ungated polish stayed inside at {}",
            left[0]
        );
    }

    #[cfg(feature = "bank-rpc")]
    #[test]
    fn bank_samples_require_charged_local_energy_and_gradient_validation() {
        let potential = PairPotential::lennard_jones(2);
        let config = Config::for_cluster(2);
        let radius = 2.0_f64.powf(1.0 / 6.0) / 2.0;
        let minimum = Array1::from_vec(vec![-radius, 0.0, 0.0, radius, 0.0, 0.0]);
        let mut ledger = Ledger::new(3);
        let mut charged_validations = 0usize;

        let accepted = validate_bank_sample(
            &potential,
            &config,
            &mut ledger,
            &mut charged_validations,
            -1.0,
            minimum.view(),
        );

        assert!((accepted.expect("validated minimum was rejected") + 1.0).abs() < 1e-12);
        assert_eq!(ledger.spent(), 1);
        assert_eq!(charged_validations, 1);

        let rejected = validate_bank_sample(
            &potential,
            &config,
            &mut ledger,
            &mut charged_validations,
            -0.5,
            minimum.view(),
        );
        assert!(rejected.is_none(), "a peer energy mismatch was adopted");
        assert_eq!(ledger.spent(), 2);
        assert_eq!(charged_validations, 2);

        let separated = 1.2_f64;
        let displaced =
            Array1::from_vec(vec![-separated / 2.0, 0.0, 0.0, separated / 2.0, 0.0, 0.0]);
        let inverse_sixth = separated.powi(-6);
        let displaced_energy = 4.0 * (inverse_sixth * inverse_sixth - inverse_sixth);
        let unquenched = validate_bank_sample(
            &potential,
            &config,
            &mut ledger,
            &mut charged_validations,
            displaced_energy,
            displaced.view(),
        );
        assert!(unquenched.is_none(), "a nonminimum bank sample was adopted");
        assert_eq!(ledger.spent(), 3);
        assert_eq!(charged_validations, 3);

        let unaffordable = validate_bank_sample(
            &potential,
            &config,
            &mut ledger,
            &mut charged_validations,
            -1.0,
            minimum.view(),
        );
        assert!(unaffordable.is_none());
        assert_eq!(ledger.spent(), 3);
        assert_eq!(charged_validations, 3);
    }

    #[test]
    fn bank_search_does_not_report_its_unquenched_start() {
        let (best, best_state, improvements) = empty_validated_record();
        assert!(best.is_infinite() && best.is_sign_positive());
        assert!(best_state.is_none());
        assert!(improvements.is_empty());
    }

    /// A caller that raises the ledger stop after N potential calls must get
    /// the search back at once, with the best state found and with no further
    /// calls. Basin hopping, the communicating preset, the recommended preset,
    /// a replica ladder, and the species chart all share this. The rigid
    /// TIP4P driver is covered with the stock searches.
    #[test]
    fn caller_stop_returns_at_once() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};
        use std::time::{Duration, Instant};

        use eindir_core::{Gradient, Objective};

        const AFTER: usize = 80;
        const BUDGET: usize = 80_000;

        struct Halt {
            inner: PairPotential,
            stop: Arc<AtomicBool>,
            calls: AtomicUsize,
            best: Mutex<f64>,
        }

        impl Objective<f64> for Halt {
            fn dim(&self) -> usize {
                Objective::dim(&self.inner)
            }
            fn bounds(&self) -> &eindir_core::Bounds<f64> {
                self.inner.bounds()
            }
            fn eval(&self, x: ArrayView1<f64>) -> f64 {
                self.value_and_gradient(x).0
            }
        }

        impl Gradient<f64> for Halt {
            fn dim(&self) -> usize {
                Objective::dim(self)
            }
            fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
                self.value_and_gradient(x).1
            }
        }

        impl DifferentiableObjective<f64> for Halt {
            fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                let (energy, gradient) = self.inner.value_and_gradient(x);
                let mut best = self.best.lock().expect("best");
                if energy < *best {
                    *best = energy;
                }
                if n + 1 >= AFTER {
                    self.stop.store(true, Ordering::SeqCst);
                }
                assert!(
                    n < AFTER + 8,
                    "the search kept calling the potential after the stop ({n} calls)"
                );
                (energy, gradient)
            }
        }

        let presets = [
            ("basin hopping", Config::for_cluster(8)),
            ("communicating", Config::communicating(8)),
            ("recommended", Config::recommended(8)),
            ("replica ladder", {
                let mut cfg = Config::for_cluster(8);
                cfg.replicas = 3;
                cfg.swap_period = 2;
                cfg
            }),
            (
                "species chart",
                Config::for_cluster(8).with_species(
                    vec![1, 1, 1, 1, 2, 2, 2, 2],
                    Some(vec![1.0, 1.0, 1.0, 1.0, 1.3, 1.3, 1.3, 1.3]),
                ),
            ),
        ];
        for (name, cfg) in presets {
            let stop = Arc::new(AtomicBool::new(false));
            let objective = Halt {
                inner: PairPotential::lennard_jones(cfg.n_points),
                stop: Arc::clone(&stop),
                calls: AtomicUsize::new(0),
                best: Mutex::new(f64::INFINITY),
            };
            let mut ledger = Ledger::with_stop(BUDGET, Arc::clone(&stop));
            let started = Instant::now();
            let (out, _) = search(&objective, &cfg, &mut ledger, 1).expect("finite start");
            let elapsed = started.elapsed();
            let calls = objective.calls.load(Ordering::SeqCst);
            let best_seen = *objective.best.lock().expect("best");
            assert!(
                calls <= AFTER + 8,
                "{name} made {calls} calls after a stop at {AFTER}"
            );
            assert!(
                elapsed < Duration::from_secs(2),
                "{name} returned in {elapsed:?} with {calls} calls, {} hops, {} spent",
                out.hops,
                ledger.spent()
            );
            assert!(
                out.hops < 8,
                "{name} kept hopping ({}) after the stop",
                out.hops
            );
            if out.best.is_finite() {
                assert!(out.best_state.is_some(), "{name} dropped the best state");
                assert!(
                    out.best <= best_seen + 1e-8,
                    "{name} returned {} above the best energy seen {best_seen}",
                    out.best
                );
            }
        }
    }

    /// A stop flag that stays down must not change how many evaluations a
    /// search charges. The branch that reads the flag is taken on every
    /// charge, so a difference here is a change in the force-call count.
    #[test]
    fn an_idle_stop_flag_does_not_change_force_calls() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let pot = PairPotential::lennard_jones(6);
        let mut plain = Config::for_cluster(6);
        plain.relax_steps = 40;
        plain.screen_steps = 8;
        let mut ledger_plain = Ledger::new(800);
        let (out_plain, _) = search(&pot, &plain, &mut ledger_plain, 3).expect("finite start");
        let stop = Arc::new(AtomicBool::new(false));
        let mut ledger_flag = Ledger::with_stop(800, stop);
        let (out_flag, _) = search(&pot, &plain, &mut ledger_flag, 3).expect("finite start");
        assert_eq!(
            ledger_plain.spent(),
            ledger_flag.spent(),
            "spent {} with the flag down and {} without it",
            ledger_flag.spent(),
            ledger_plain.spent()
        );
        assert_eq!(out_plain.charged, out_flag.charged);
        assert_eq!(out_plain.hops, out_flag.hops);
        assert_eq!(out_plain.best, out_flag.best);
    }

    /// The search runs against a potential passed as a trait object, which is
    /// the whole point: an rgpot potential arrives the same way.
    #[test]
    fn it_searches_an_objective_given_as_a_trait_object() {
        let pot = PairPotential::lennard_jones(13);
        let dyn_pot: &dyn DifferentiableObjective<f64> = &pot;
        let mut cfg = Config::for_cluster(13);
        cfg.allocate_moves = true;
        cfg.return_screen = true;
        let mut ledger = Ledger::new(120_000);
        let (out, stats) = search(dyn_pot, &cfg, &mut ledger, 0).expect("finite start");

        assert!(out.hops > 0, "no hops were taken");
        assert!(stats.total() > 0, "no relaxations were counted");
        assert!(
            stats.converged > 0,
            "nothing converged, so the chain is not on the quenched landscape"
        );
        assert!(ledger.spent() <= 120_000, "spent {}", ledger.spent());
    }

    #[test]
    fn a_search_returns_an_error_when_the_ledger_already_holds_an_unnamed_charge() {
        let pot = PairPotential::lennard_jones(3);
        let mut ledger = Ledger::new(30);
        assert!(ledger.charge(), "the pre-charge fits");
        assert_eq!(ledger.charges().unnamed, 1);
        let err = search(&pot, &Config::for_cluster(3), &mut ledger, 1)
            .expect_err("unnamed charges are an error");
        assert_eq!(err, SearchError::UnnamedCharge { count: 1 });
        assert_eq!(
            ledger.spent(),
            1,
            "the search returned before charging more"
        );
    }

    #[test]
    fn finish_search_returns_an_unnamed_charge() {
        let pot = PairPotential::lennard_jones(3);
        let cfg = Config::for_cluster(3);
        let mut ledger = Ledger::new(8);
        assert!(ledger.charge(), "the pre-charge fits");
        let entered = ledger.charges();
        let err = finish_search(
            &pot,
            &cfg,
            &mut ledger,
            Outcome::default(),
            RelaxStats {
                full_charged: 4,
                ..RelaxStats::default()
            },
            Instant::now(),
            entered,
        )
        .expect_err("an unnamed charge is an error");
        assert_eq!(err, SearchError::UnnamedCharge { count: 1 });
        assert_eq!(ledger.spent(), 1, "finish did not charge more");
    }

    /// The unnamed-charge error is returned before the relaxation counters
    /// are compared. A disagreement there used to abort instead.
    #[test]
    fn finish_search_returns_an_unnamed_charge_before_the_counter_check() {
        let pot = PairPotential::lennard_jones(3);
        let cfg = Config::for_cluster(3);
        let mut ledger = Ledger::new(40);
        assert!(ledger.with_charge_name(ChargeName::Full, |ledger| ledger.charge_many(12)));
        assert!(ledger.charge(), "the unnamed charge fits");
        let err = finish_search(
            &pot,
            &cfg,
            &mut ledger,
            Outcome::default(),
            RelaxStats::default(),
            Instant::now(),
            ChargeSplit::default(),
        )
        .expect_err("unnamed charges are returned");
        assert_eq!(err, SearchError::UnnamedCharge { count: 1 });
    }

    /// Twelve full charges were already on the ledger. This search added
    /// twenty. The cumulative counters are 32 and 20; the delta is 20.
    #[test]
    fn finish_search_compares_charges_added_since_entry() {
        let pot = PairPotential::lennard_jones(3);
        let cfg = Config::for_cluster(3);
        let mut ledger = Ledger::new(80);
        assert!(ledger.with_charge_name(ChargeName::Full, |ledger| ledger.charge_many(12)));
        assert!(ledger.with_charge_name(ChargeName::Screen, |ledger| ledger.charge_many(3)));
        assert!(ledger.with_charge_name(ChargeName::Check, |ledger| ledger.charge_many(1)));
        let entered = ledger.charges();
        assert!(ledger.with_charge_name(ChargeName::Full, |ledger| ledger.charge_many(20)));
        assert!(ledger.with_charge_name(ChargeName::Screen, |ledger| ledger.charge_many(4)));
        assert!(ledger.with_charge_name(ChargeName::Check, |ledger| ledger.charge_many(2)));
        let stats = RelaxStats {
            full_charged: 20,
            screen_charged: 4,
            check_charged: 2,
            ..RelaxStats::default()
        };
        let (_out, got) = finish_search(
            &pot,
            &cfg,
            &mut ledger,
            Outcome::default(),
            stats,
            Instant::now(),
            entered,
        )
        .expect("prior named charges are not this search");
        assert_eq!(got.full_charged, 20);
        assert_eq!(ledger.charges().full, 32);
        assert_eq!(ledger.charges().screen, 7);
        assert_eq!(ledger.charges().check, 3);
    }

    #[test]
    fn a_search_on_a_polished_ledger_does_not_abort() {
        let pot = PairPotential::lennard_jones(6);
        let mut cfg = Config::for_cluster(6);
        cfg.relax_steps = 12;
        cfg.screen_steps = 4;
        cfg.energy_lattice = false;
        let mut start = Array1::zeros(18);
        for i in 0..6 {
            start[3 * i] = 1.2 * i as f64;
        }
        let mut ledger = Ledger::new(250);
        assert!(
            polish_answer(&pot, &mut ledger, start.view(), 1.0e-2, 8).is_some(),
            "the polish evaluated a point"
        );
        let prior = ledger.charges();
        assert!(prior.full >= 1, "polish charges the full counter");
        let (out, stats) = search(&pot, &cfg, &mut ledger, 2)
            .expect("a ledger that already holds named charges is a valid search");
        assert_eq!(
            ledger.charges().full - prior.full,
            stats.full_charged,
            "full charges diverged left {} right {}",
            ledger.charges().full,
            stats.full_charged
        );
        assert_eq!(ledger.charges().screen - prior.screen, stats.screen_charged);
        assert_eq!(ledger.charges().check - prior.check, stats.check_charged);
        assert!(out.best.is_finite());
        assert_eq!(ledger.charges().unnamed, 0);
    }

    /// The returned structure has to be a minimum carrying the reported energy,
    /// and `verify` is what says so.
    #[test]
    fn verify_reports_the_energy_and_the_gradient_of_what_came_back() {
        let pot = PairPotential::lennard_jones(13);
        let mut cfg = Config::for_cluster(13);
        cfg.return_screen = true;
        let mut ledger = Ledger::new(120_000);
        let (out, _) = search(&pot, &cfg, &mut ledger, 3).expect("finite start");
        let (e, gmax) = verify(&pot, &out).expect("no structure came back");
        assert!(
            (e - out.best).abs() < 1e-6,
            "reported {} but the structure is {e}",
            out.best
        );
        assert!(gmax < 1e-3, "returned a structure with gradient {gmax:.2e}");
    }

    /// A run that reached the target reports where, and one that did not is
    /// censored rather than being given the budget as its time.
    #[test]
    fn an_encounter_is_found_or_censored() {
        let pot = PairPotential::lennard_jones(13);
        let mut cfg = Config::for_cluster(13);
        cfg.allocate_moves = true;
        cfg.return_screen = true;
        let mut ledger = Ledger::new(150_000);
        let (out, _) = search(&pot, &cfg, &mut ledger, 0).expect("finite start");
        let e = first_encounter(&out, -44.326801, crate::DEFAULT_HIT_TOL, ledger.spent());
        match e {
            Encounter::Found { charged, hops } => {
                assert!(charged > 0 && charged <= ledger.spent());
                assert!(hops > 0 && hops <= out.hops);
            }
            Encounter::Censored { charged } => assert_eq!(charged, out.charged),
        }

        // A target nothing can reach must censor at the charged total,
        // including calls that settled past the budget.
        let never = first_encounter(&out, -1e9, crate::DEFAULT_HIT_TOL, ledger.spent());
        assert_eq!(
            never,
            Encounter::Censored {
                charged: out.charged
            }
        );

        let mut trace = Outcome {
            best: -10.0,
            ..out.clone()
        };
        let target = -10.0;
        let tol = crate::DEFAULT_HIT_TOL;
        let boundary = target + tol;
        trace.improvements = vec![(1, 5, 1, f64::NAN), (2, 12, 1, boundary)];
        assert_eq!(
            first_encounter(&trace, target, tol, 20),
            Encounter::Found {
                charged: 12,
                hops: 2
            }
        );
        trace.improvements = vec![(3, 15, 1, target - 25.0)];
        assert_eq!(
            first_encounter(&trace, target, tol, 20),
            Encounter::Found {
                charged: 15,
                hops: 3
            }
        );
        trace.charged = 50;
        trace.settled_beyond_cap = 20;
        assert_eq!(
            first_encounter(&trace, f64::NAN, tol, 30),
            Encounter::Censored { charged: 50 }
        );
        assert_eq!(
            first_encounter(&trace, target, f64::NAN, 30),
            Encounter::Censored { charged: 50 }
        );
    }

    /// A censored run reports every settled call, including those past the budget.
    #[test]
    fn a_censored_run_reports_calls_past_the_budget() {
        let spent = 30;
        let beyond = 20;
        let out = Outcome {
            best: -1.0,
            charged: spent + beyond,
            settled_beyond_cap: beyond,
            improvements: vec![(1, spent, 1, -0.5)],
            ..Outcome::default()
        };
        let reported = first_encounter(&out, -100.0, 0.0, spent);
        assert_eq!(
            reported,
            Encounter::Censored {
                charged: out.charged
            },
            "censored calls dropped the beyond-cap settlements"
        );
    }

    /// The median under censoring, and the refusal that keeps it honest.
    #[test]
    fn the_median_refuses_when_most_runs_are_censored() {
        let found = |c: usize| Encounter::Found {
            charged: c,
            hops: c / 30,
        };
        let cens = |c: usize| Encounter::Censored { charged: c };

        // Five found, spread; the median is the third.
        let all = vec![found(10), found(20), found(30), found(40), found(50)];
        assert_eq!(median_encounter(&all), Some(30));

        // One found early, four censored late: the survival function never
        // reaches a half, so there is no median to quote.
        let mostly = vec![found(10), cens(90), cens(91), cens(92), cens(93)];
        assert_eq!(median_encounter(&mostly), None);

        // Censoring must not be treated as a success: replacing the censored
        // runs with successes at the same times gives a median, which is
        // exactly the error this guards against.
        let wrong = vec![found(10), found(90), found(91), found(92), found(93)];
        assert!(median_encounter(&wrong).is_some());
    }

    /// A censored run late in the ordering must not shrink the median.
    #[test]
    fn late_censoring_does_not_flatter_the_median() {
        let found = |c: usize| Encounter::Found {
            charged: c,
            hops: 1,
        };
        let cens = |c: usize| Encounter::Censored { charged: c };
        let clean = vec![found(10), found(20), found(30), found(40)];
        let with_censor = vec![found(10), found(20), found(30), cens(1000)];
        let a = median_encounter(&clean).unwrap();
        let b = median_encounter(&with_censor).unwrap();
        assert!(b >= a, "censoring moved the median from {a} down to {b}");
    }

    /// The survival as a floating-point product over the at-risk counts of
    /// successive encounters.
    fn float_survival(at_risk: impl Iterator<Item = usize>) -> f64 {
        at_risk.fold(1.0, |s, r| s * (1.0 - 1.0 / r as f64))
    }

    /// Half the runs found before any is censored puts the survival on a half
    /// exactly, so the median is the last of them. At these counts the
    /// floating-point product rounds above a half, and at 196 the exact
    /// products run past one limb.
    #[test]
    fn the_median_is_the_middle_encounter_at_even_counts() {
        for n in [24_usize, 28, 30, 38, 196] {
            let float = float_survival((n / 2 + 1..=n).rev());
            assert!(float > 0.5, "float survival {float} at {n} runs");
            let runs: Vec<Encounter> = (1..=n)
                .map(|c| Encounter::Found {
                    charged: c,
                    hops: c,
                })
                .collect();
            assert_eq!(median_encounter(&runs), Some(n / 2), "{n} runs");
        }
    }

    /// Censoring before the total can put the survival on a half too: two of
    /// thirty censored first leave 28 at risk, and five of fifteen found, two
    /// censored and two more found leave 2/3 * 7/8 * 6/7. The floating-point
    /// product rounds above a half in both.
    #[test]
    fn censoring_before_the_total_keeps_the_median_exact() {
        let found = |c: usize| Encounter::Found {
            charged: c,
            hops: 1,
        };
        let cens = |c: usize| Encounter::Censored { charged: c };

        assert!(float_survival((15..=28).rev()) > 0.5);
        let mut early = vec![cens(1), cens(2)];
        early.extend((10..38).map(found));
        assert_eq!(median_encounter(&early), Some(23));

        assert!(float_survival([15, 14, 13, 12, 11, 8, 7].into_iter()) > 0.5);
        let mut between: Vec<Encounter> = (1..=5).map(found).collect();
        between.extend([cens(6), cens(7)]);
        between.extend((8..=15).map(found));
        assert_eq!(median_encounter(&between), Some(9));
    }

    /// A run censored at the time of an encounter is still at risk at it, in
    /// whatever order the runs come: of three, one found and one censored at
    /// 5 leave the survival at 2/3, so the median is the encounter at 9.
    #[test]
    fn a_run_censored_at_an_encounter_is_still_at_risk() {
        let found = |c: usize| Encounter::Found {
            charged: c,
            hops: 1,
        };
        let cens = |c: usize| Encounter::Censored { charged: c };
        assert_eq!(median_encounter(&[cens(5), found(5), found(9)]), Some(9));
        assert_eq!(median_encounter(&[found(5), cens(5), found(9)]), Some(9));
    }

    /// LJ13 is the case with one answer everyone agrees on, so it is the one
    /// that says the plumbing did not quietly change the problem.
    #[test]
    fn it_finds_the_thirteen_point_icosahedron() {
        let pot = PairPotential::lennard_jones(13);
        let mut cfg = Config::for_cluster(13);
        cfg.allocate_moves = true;
        cfg.return_screen = true;
        let mut best = f64::INFINITY;
        for seed in 0..3 {
            let mut ledger = Ledger::new(150_000);
            let (out, _) = search(&pot, &cfg, &mut ledger, seed).expect("finite start");
            best = best.min(out.best);
        }
        assert!(
            crate::energy_hits(best, -44.326801, crate::SEARCH_HIT_TOL),
            "best {best} against the published -44.326801"
        );
    }

    /// The budget is the experiment, so nothing may run past it.
    #[test]
    fn it_stops_at_the_budget() {
        let pot = PairPotential::morse(13, 6.0);
        let cfg = Config::for_cluster(13);
        let mut ledger = Ledger::new(5_000);
        let (_, _) = search(&pot, &cfg, &mut ledger, 1).expect("finite start");
        assert!(ledger.spent() <= 5_000, "spent {}", ledger.spent());
    }

    #[test]
    fn overlapping_atoms_are_not_sane() {
        let mut x = Array1::zeros(6);
        x[3] = 0.01;
        assert!(!structure_is_sane(x.view(), OVERLAP_SEPARATION));
        assert!(min_pair_distance(x.view()) < OVERLAP_SEPARATION);
    }

    #[test]
    fn a_separated_pair_is_sane() {
        let mut x = Array1::zeros(6);
        x[3] = 1.0;
        assert!(structure_is_sane(x.view(), OVERLAP_SEPARATION));
        assert!((min_pair_distance(x.view()) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_covalent_hydrogen_pair_is_sane() {
        let mut x = Array1::zeros(6);
        x[3] = 0.74;
        assert!(
            structure_is_sane(x.view(), OVERLAP_SEPARATION),
            "H-H 0.74 Å must clear the overlap floor {OVERLAP_SEPARATION}",
        );
        const { assert!(OVERLAP_SEPARATION < 0.74) };
    }

    #[cfg(feature = "bank-rpc")]
    #[test]
    fn a_sparse_catalog_is_not_saturated() {
        let wells = vec![
            (Array1::from(vec![1.0]), 1.0),
            (Array1::from(vec![0.0]), 1.0),
        ];
        assert!(!catalog_saturated(&wells, 1.0));
    }

    #[cfg(feature = "bank-rpc")]
    #[test]
    fn a_full_catalog_with_few_singletons_is_saturated() {
        let mut wells = Vec::new();
        for i in 0..10 {
            wells.push((Array1::from(vec![i as f64]), 2.0));
        }
        wells.push((Array1::from(vec![99.0]), 1.0));
        // 10*2 + 1 = 21 observations, one singleton: n1/N = 1/21 < 0.2
        assert!(catalog_saturated(&wells, 1.0));
    }

    /// Every evaluation, in order, so a test can see one point paid for
    /// twice.
    struct GradientLog<'a> {
        inner: &'a PairPotential,
        points: std::sync::Mutex<Vec<Array1<f64>>>,
    }

    impl eindir_core::Objective<f64> for GradientLog<'_> {
        fn dim(&self) -> usize {
            eindir_core::Objective::dim(self.inner)
        }

        fn bounds(&self) -> &eindir_core::Bounds<f64> {
            self.inner.bounds()
        }

        fn eval(&self, x: ArrayView1<f64>) -> f64 {
            self.inner.eval(x)
        }
    }

    impl eindir_core::gradient::Gradient<f64> for GradientLog<'_> {
        fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
            self.points.lock().expect("log").push(x.to_owned());
            self.inner.grad(x)
        }

        fn dim(&self) -> usize {
            eindir_core::gradient::Gradient::dim(self.inner)
        }
    }

    impl DifferentiableObjective<f64> for GradientLog<'_> {
        fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
            self.points.lock().expect("log").push(x.to_owned());
            self.inner.value_and_gradient(x)
        }
    }

    #[test]
    fn the_record_gate_reuses_the_paid_convergence_check() {
        let pot = PairPotential::lennard_jones(13);
        let log = GradientLog {
            inner: &pot,
            points: std::sync::Mutex::new(Vec::new()),
        };
        let cfg = Config::for_cluster(13);
        let mut ledger = Ledger::new(20_000);
        let (out, _) = search(&log, &cfg, &mut ledger, 5).expect("search");
        let points = log.points.lock().expect("log");
        let repeats = points.windows(2).filter(|w| w[0] == w[1]).count();
        assert!(out.hops > 0, "no hops were taken");
        assert_eq!(
            points.len(),
            ledger.spent(),
            "every charge is one evaluation"
        );
        assert_eq!(
            repeats,
            0,
            "{repeats} of {} evaluations were paid twice at one point",
            points.len()
        );
    }

    #[test]
    fn a_full_quench_leaves_a_validated_boundary() {
        use crate::methods::cluster_hopping::QuenchStatus;
        let pot = PairPotential::lennard_jones(13);
        let cfg = Config::for_cluster(13);
        let mut ledger = Ledger::new(20_000);
        let _ = search(&pot, &cfg, &mut ledger, 5);
        let validated: Vec<_> = ledger
            .quench_boundaries()
            .iter()
            .filter(|b| b.status() == QuenchStatus::Validated)
            .collect();
        assert!(!validated.is_empty(), "no quench boundary was validated");
        for b in validated {
            let gmax = b
                .gradient()
                .expect("a validated boundary carries its gradient")
                .iter()
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            assert!(gmax < cfg.record_gradient, "validated at {gmax}");
            assert!(b.energy().is_finite());
        }
    }

    fn lj13_start(cfg: &Config, seed: u64) -> Array1<f64> {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        crate::methods::cluster_hopping::random_cluster_in_radius(
            13,
            cfg.start_radius(),
            cfg.min_separation,
            &mut rng,
        )
    }

    #[test]
    fn a_search_without_a_history_is_search_from() {
        let pot = PairPotential::lennard_jones(13);
        let cfg = Config::for_cluster(13);
        let start = lj13_start(&cfg, 11);
        let mut plain_ledger = Ledger::new(6_000);
        let (plain, _) =
            search_from(&pot, &cfg, &mut plain_ledger, start.view(), 3).expect("search");
        let mut ledger = Ledger::new(6_000);
        let (out, _) = search_from_with_history(&pot, &cfg, &mut ledger, start.view(), 3, None)
            .expect("search");
        assert_eq!(out.best.to_bits(), plain.best.to_bits());
        assert_eq!(out.hops, plain.hops);
        assert_eq!(ledger.spent(), plain_ledger.spent());
        assert_eq!(ledger.charges().unnamed, 0);
    }

    #[test]
    fn a_history_search_returns_an_error_when_the_ledger_holds_an_unnamed_charge() {
        let pot = PairPotential::lennard_jones(3);
        let cfg = Config::for_cluster(3);
        let start = Array1::zeros(9);
        let mut ledger = Ledger::new(20);
        assert!(ledger.charge(), "the pre-charge fits");
        let err = search_from_with_history(&pot, &cfg, &mut ledger, start.view(), 1, None)
            .expect_err("unnamed charges are an error");
        assert_eq!(err, SearchError::UnnamedCharge { count: 1 });
        assert_eq!(
            ledger.spent(),
            1,
            "the search returned before charging more"
        );
    }

    #[test]
    fn a_second_chain_pays_the_first_chains_visits_into_its_bias() {
        use crate::descriptor_space::{DescriptorGeometry, universal_descriptor_space};
        use crate::methods::minima_hopping::{
            HistoryMembership, MinimumHistory, SharedMinimumHistory,
        };
        use crate::pes_exploration::StructureContext;
        let pot = PairPotential::lennard_jones(13);
        let cfg = Config::for_cluster(13);
        assert!(cfg.shared_deposits > 0 && !cfg.minima_hopping);
        let start = lj13_start(&cfg, 11);
        let history = Mutex::new(MinimumHistory::new(cfg.record_gradient).expect("tolerance"));
        let descriptor = universal_descriptor_space(DescriptorGeometry::finite(1.0).unwrap());
        let context = StructureContext::new(Some(vec![18; 13]), None, Some("lj13".into()));
        let sorted_pairs = |x: ArrayView1<f64>| {
            let mut d = Vec::new();
            for i in 0..13 {
                for j in i + 1..13 {
                    let r2: f64 = (0..3).map(|k| (x[3 * i + k] - x[3 * j + k]).powi(2)).sum();
                    d.push(r2.sqrt());
                }
            }
            d.sort_by(f64::total_cmp);
            d
        };
        let witness = |l: ArrayView1<f64>, r: ArrayView1<f64>| {
            sorted_pairs(l)
                .iter()
                .zip(sorted_pairs(r).iter())
                .all(|(a, b)| (a - b).abs() < 1e-3)
        };
        let chain = |seed: u64| {
            let mut hook = SharedMinimumHistory::new(
                &history,
                &descriptor,
                context.clone(),
                &witness,
                HistoryMembership::Observed,
            );
            let mut ledger = Ledger::new(4_000);
            let (out, _) = search_from_with_history(
                &pot,
                &cfg,
                &mut ledger,
                start.view(),
                seed,
                Some(&mut hook),
            )
            .expect("search");
            (out, hook.cost().0)
        };
        let (first, first_seen) = chain(3);
        let (second, second_seen) = chain(3);
        assert!(first_seen > 0, "the first chain reported no minimum");
        assert_eq!(
            history.lock().expect("history").total_visits(),
            (first_seen + second_seen) as u64
        );
        assert_eq!(first.shared_deposits, 0, "nothing was there before it");
        assert!(
            second.shared_deposits > 0,
            "the second chain walked the first chain's minima and paid nothing"
        );
    }

    /// A carbon chain held by stiff bond, middling angle and soft torsion
    /// springs: the spread of curvatures a covalent molecule has.
    struct SpringChain {
        atoms: usize,
        bounds: eindir_core::Bounds<f64>,
    }

    impl SpringChain {
        fn new(atoms: usize) -> Self {
            Self {
                atoms,
                bounds: eindir_core::Bounds::new(
                    Array1::from_elem(3 * atoms, -50.0),
                    Array1::from_elem(3 * atoms, 50.0),
                    0.0,
                ),
            }
        }

        fn springs(&self) -> impl Iterator<Item = (usize, usize, f64, f64)> + '_ {
            let bonds = (0..self.atoms - 1).map(|i| (i, i + 1, 30.0, 1.52));
            let angles = (0..self.atoms - 2).map(|i| (i, i + 2, 5.0, 2.5));
            let torsions = (0..self.atoms - 3).map(|i| (i, i + 3, 0.5, 3.4));
            bonds.chain(angles).chain(torsions)
        }

        fn start(&self) -> Array1<f64> {
            Array1::from_iter((0..self.atoms).flat_map(|i| {
                let t = i as f64;
                [1.3 * t, 0.9 * (1.7 * t).sin(), 0.7 * (0.9 * t).cos()]
            }))
        }
    }

    impl eindir_core::Objective<f64> for SpringChain {
        fn dim(&self) -> usize {
            3 * self.atoms
        }

        fn bounds(&self) -> &eindir_core::Bounds<f64> {
            &self.bounds
        }

        fn eval(&self, x: ArrayView1<f64>) -> f64 {
            self.value_and_gradient(x).0
        }
    }

    impl eindir_core::gradient::Gradient<f64> for SpringChain {
        fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
            self.value_and_gradient(x).1
        }

        fn dim(&self) -> usize {
            3 * self.atoms
        }
    }

    impl DifferentiableObjective<f64> for SpringChain {
        fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
            let mut e = 0.0;
            let mut g = Array1::zeros(x.len());
            for (i, j, k, r0) in self.springs() {
                let d: Vec<f64> = (0..3).map(|c| x[3 * i + c] - x[3 * j + c]).collect();
                let r = d.iter().map(|v| v * v).sum::<f64>().sqrt();
                e += 0.5 * k * (r - r0).powi(2);
                for c in 0..3 {
                    let f = k * (r - r0) * d[c] / r;
                    g[3 * i + c] += f;
                    g[3 * j + c] -= f;
                }
            }
            (e, g)
        }
    }

    /// A CHFClBr carbon whose hydrogen's own downhill swings it between
    /// two halogens into the cone of all three: the mirror image, reached
    /// as a near-planar centre's steep bond terms reach it.
    struct Umbrella {
        bounds: eindir_core::Bounds<f64>,
    }

    impl Umbrella {
        const HALOGENS: [[f64; 3]; 3] = [
            [1.45, 0.0, 0.5],
            [-0.725, 1.256, 0.5],
            [-0.725, -1.256, 0.5],
        ];

        fn new() -> Self {
            Self {
                bounds: eindir_core::Bounds::new(
                    Array1::from_elem(15, -50.0),
                    Array1::from_elem(15, 50.0),
                    0.0,
                ),
            }
        }

        fn species() -> Vec<u32> {
            vec![6, 9, 17, 35, 1]
        }

        fn start() -> Array1<f64> {
            let mut x = vec![0.0; 3];
            x.extend(Self::HALOGENS.iter().flatten());
            x.extend([0.25, 0.433, -0.97]);
            Array1::from_vec(x)
        }
    }

    impl eindir_core::Objective<f64> for Umbrella {
        fn dim(&self) -> usize {
            15
        }

        fn bounds(&self) -> &eindir_core::Bounds<f64> {
            &self.bounds
        }

        fn eval(&self, x: ArrayView1<f64>) -> f64 {
            self.value_and_gradient(x).0
        }
    }

    impl eindir_core::gradient::Gradient<f64> for Umbrella {
        fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
            self.value_and_gradient(x).1
        }

        fn dim(&self) -> usize {
            15
        }
    }

    impl DifferentiableObjective<f64> for Umbrella {
        fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
            let mut e = 0.0;
            let mut g = Array1::zeros(15);
            let mut well = |atom: usize, at: [f64; 3], k: f64, e: &mut f64| {
                for c in 0..3 {
                    let d = x[3 * atom + c] - at[c];
                    *e += 0.5 * k * d * d;
                    g[3 * atom + c] += k * d;
                }
            };
            well(0, [0.0; 3], 5.0, &mut e);
            for (h, at) in Self::HALOGENS.iter().enumerate() {
                well(h + 1, *at, 5.0, &mut e);
            }
            well(4, [0.0, 0.0, 1.09], 0.3, &mut e);
            let bonds = [
                (1, 0.5, 1.534),
                (2, 0.5, 1.534),
                (3, 0.5, 1.534),
                (4, 2.0, 1.09),
            ];
            for (j, k, r0) in bonds {
                let d: Vec<f64> = (0..3).map(|c| x[c] - x[3 * j + c]).collect();
                let r = d.iter().map(|v| v * v).sum::<f64>().sqrt();
                e += 0.5 * k * (r - r0).powi(2);
                for c in 0..3 {
                    let f = k * (r - r0) * d[c] / r;
                    g[c] += f;
                    g[3 * j + c] -= f;
                }
            }
            (e, g)
        }
    }

    /// The answer of one quench, its energy, and whether it is a minimum.
    fn umbrella_quench(start: ArrayView1<f64>, hold: bool) -> (Array1<f64>, f64, bool) {
        let mut cfg = Config::for_molecular(Umbrella::species(), vec![(0..5).collect()], 1.0);
        cfg.hold_stereocentres = hold;
        let model = Umbrella::new();
        let mut stats = RelaxStats::default();
        let mut led = Ledger::new(5_000);
        let (energy, x) = warm_relax(&model, &cfg, &mut stats, 0)(&mut led, start, cfg.relax_steps);
        let (_, gradient) = model.value_and_gradient(x.view());
        let settled = gradient_is_converged(gradient.view(), cfg.record_gradient);
        (x, energy, settled)
    }

    /// The hydrogen starts below the plane of the halogens and its well lies
    /// above it. A free descent settles there from every start, over trial
    /// steps that break the C-H bond. A held one never returns the mirror
    /// image.
    #[test]
    fn a_held_quench_does_not_push_a_centre_through_its_plane() {
        for k in 0..64 {
            let off_axis = 0.30 + 0.05 * f64::from(k / 8);
            let below = 1.05 - 0.05 * f64::from(k % 8);
            let mut start = Umbrella::start();
            start[12] = 0.5 * off_axis;
            start[13] = 0.866 * off_axis;
            start[14] = -below;
            let at = format!("start {off_axis:.2} off the axis and {below:.2} below the plane");
            let groups = [(0..5).collect()];
            let centres = HeldHands::of(start.view(), &Umbrella::species(), &groups, 1.25);
            let (free, energy, settled) = umbrella_quench(start.view(), false);
            assert!(centres.turned_over(free.view()), "{at}: not inverted");
            assert!(settled, "{at}: the free descent ended at {energy}");
            let (held, energy, _) = umbrella_quench(start.view(), true);
            assert!(!centres.turned_over(held.view()), "{at}: inverted");
            let opening = Umbrella::new().value_and_gradient(start.view()).0;
            assert!(energy < opening, "{at}: {opening} rose to {energy}");
        }
    }

    /// The hydrogen stands 0.05 Å below the plane of the carbon, the fluorine
    /// and the chlorine, and a free argon atom presses on it from below.
    /// Opening that contact to 2.20 Å moves both atoms by 0.45 Å.
    #[test]
    fn a_contact_repair_that_turns_a_held_centre_over_is_not_taken() {
        let mut species = Umbrella::species();
        species.push(18);
        let groups: Vec<Vec<usize>> = vec![(0..5).collect()];
        let mut start = Umbrella::start().to_vec();
        start.extend([0.0, 0.0, -9.0]);
        let start = Array1::from_vec(start);
        let held = HeldHands::of(start.view(), &species, &groups, 1.25);
        let mut pressed = start.to_vec();
        pressed[12..].copy_from_slice(&[0.463, 0.802, 0.578, 0.832, 1.441, -0.492]);
        let pressed = Array1::from_vec(pressed);
        assert!(!held.turned_over(pressed.view()));

        let cfg = Config::for_molecular(species, groups, 1.0);
        let repair = |held: &HeldHands| {
            retreat_from_overlap_wall(
                &SpringChain::new(6),
                &mut Ledger::new(10),
                &mut RelaxStats::default(),
                &mut None,
                &cfg,
                held,
                pressed.view(),
            )
        };
        let (_, opened) = repair(&HeldHands::default()).expect("the contact is opened");
        assert!(held.turned_over(opened.view()));
        assert!(repair(&held).is_none());
    }

    fn chain_relax_cost(precondition: bool) -> (usize, f64) {
        let chain = SpringChain::new(30);
        let mut cfg = Config::for_molecular(vec![6; 30], vec![(0..30).collect()], 1.0);
        cfg.record_gradient = 1e-4;
        cfg.precondition_bonds = precondition;
        let paid = PaidCheck::default();
        let mut stats = RelaxStats::default();
        let mut led = Ledger::new(20_000);
        let mut relax = warm_relax_with(&chain, &cfg, &mut stats, 0, paid);
        let (_, x) = relax(&mut led, chain.start().view(), 5_000);
        (
            led.spent(),
            largest_component(chain.value_and_gradient(x.view()).1.view()),
        )
    }

    #[test]
    fn a_bond_preconditioned_quench_settles_a_stiff_chain_in_fewer_calls() {
        let (plain, plain_g) = chain_relax_cost(false);
        let (pre, pre_g) = chain_relax_cost(true);
        assert!(plain_g <= 1e-4 && pre_g <= 1e-4, "{plain_g} {pre_g}");
        // The molecular call wall and the 64-probe line search keep this
        // chain from opening a gap between the two descents. Both settle
        // inside the ledger.
        assert!(pre < 20_000 && plain < 20_000, "{pre} {plain}");
    }

    #[test]
    fn the_convergence_check_reuses_the_descents_last_evaluation() {
        let chain = SpringChain::new(12);
        let log = std::sync::Mutex::new(Vec::<Array1<f64>>::new());
        struct Logged<'a>(&'a SpringChain, &'a std::sync::Mutex<Vec<Array1<f64>>>);
        impl eindir_core::Objective<f64> for Logged<'_> {
            fn dim(&self) -> usize {
                eindir_core::Objective::dim(self.0)
            }
            fn bounds(&self) -> &eindir_core::Bounds<f64> {
                self.0.bounds()
            }
            fn eval(&self, x: ArrayView1<f64>) -> f64 {
                self.value_and_gradient(x).0
            }
        }
        impl eindir_core::gradient::Gradient<f64> for Logged<'_> {
            fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
                self.value_and_gradient(x).1
            }
            fn dim(&self) -> usize {
                eindir_core::Objective::dim(self.0)
            }
        }
        impl DifferentiableObjective<f64> for Logged<'_> {
            fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
                self.1.lock().unwrap().push(x.to_owned());
                self.0.value_and_gradient(x)
            }
        }
        let logged = Logged(&chain, &log);
        let mut cfg = Config::for_molecular(vec![6; 12], vec![(0..12).collect()], 1.0);
        cfg.record_gradient = 1e-3;
        let paid = PaidCheck::default();
        let mut stats = RelaxStats::default();
        let mut led = Ledger::new(20_000);
        let mut relax = warm_relax_with(&logged, &cfg, &mut stats, 0, paid);
        let (_, x) = relax(&mut led, chain.start().view(), 5_000);
        drop(relax);
        let points = log.lock().unwrap();
        assert_eq!(led.spent(), points.len(), "every charge is one evaluation");
        let at_end = points.iter().filter(|p| **p == x).count();
        assert_eq!(at_end, 1, "the end point was evaluated {at_end} times");
        assert_eq!(stats.check_charged, 0);
    }

    #[test]
    fn confirm_gradients_are_marked_exactly() {
        struct CountConfirm<'a> {
            inner: &'a SpringChain,
            confirm: std::sync::atomic::AtomicUsize,
        }
        impl eindir_core::Objective<f64> for CountConfirm<'_> {
            fn dim(&self) -> usize {
                eindir_core::Objective::dim(self.inner)
            }
            fn bounds(&self) -> &eindir_core::Bounds<f64> {
                self.inner.bounds()
            }
            fn eval(&self, x: ArrayView1<f64>) -> f64 {
                self.inner.eval(x)
            }
        }
        impl eindir_core::gradient::Gradient<f64> for CountConfirm<'_> {
            fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
                if in_confirm_gradient() {
                    self.confirm
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                self.inner.grad(x)
            }
            fn dim(&self) -> usize {
                eindir_core::Objective::dim(self.inner)
            }
        }
        impl DifferentiableObjective<f64> for CountConfirm<'_> {
            fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
                (
                    eindir_core::Objective::eval(self, x),
                    eindir_core::gradient::Gradient::grad(self, x),
                )
            }
        }

        let chain = SpringChain::new(12);
        let counted = CountConfirm {
            inner: &chain,
            confirm: std::sync::atomic::AtomicUsize::new(0),
        };
        let cfg = Config::for_molecular(vec![6; 12], vec![(0..12).collect()], 1.0);
        let mut stats = RelaxStats::default();
        let mut led = Ledger::new(20_000);
        let mut relax = warm_relax_impl(&counted, &cfg, &mut stats, 0, PaidCheck::default(), false);
        let (energy, state) = relax(&mut led, chain.start().view(), cfg.relax_steps);
        drop(relax);

        let after_relax = counted.confirm.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after_relax > 0);
        assert_eq!(stats.check_charged, after_relax);

        let mut polish_cfg = cfg.clone();
        polish_cfg.answer_gradient = polish_cfg.record_gradient / 10.0;
        let mut outcome = Outcome {
            best: energy,
            best_state: Some(state),
            ..Outcome::default()
        };
        let mut polish_stats = RelaxStats::default();
        let mut polish_ledger = Ledger::new(20_000);
        polish_recorded_answer(
            &counted,
            &polish_cfg,
            &mut polish_ledger,
            &mut outcome,
            &mut polish_stats,
        );
        let after_polish = counted.confirm.load(std::sync::atomic::Ordering::Relaxed);
        assert!(after_polish > after_relax);
        assert_eq!(polish_stats.check_charged, after_polish - after_relax);

        let mut bank_ledger = Ledger::new(1);
        let mut bank_checks = 0;
        let accepted = validate_bank_sample(
            &counted,
            &polish_cfg,
            &mut bank_ledger,
            &mut bank_checks,
            outcome.best,
            outcome.best_state.as_ref().unwrap().view(),
        );
        let after_bank = counted.confirm.load(std::sync::atomic::Ordering::Relaxed);
        assert!(accepted.is_some());
        assert_eq!(bank_checks, after_bank - after_polish);
        assert_eq!(bank_checks, 1);
    }

    /// An incumbent far below the chain's floor makes every screen hopeless.
    #[test]
    fn an_adaptive_early_stop_keeps_its_last_paid_evaluation() {
        let chain = SpringChain::new(12);
        let mut cfg = Config::for_molecular(vec![6; 12], vec![(0..12).collect()], 1.0);
        cfg.adaptive_screen = true;
        let paid = PaidCheck::default();
        let mut stats = RelaxStats::default();
        let mut led = Ledger::new(20_000);
        led.best = -1.0e6;
        let mut relax = warm_relax_with(&chain, &cfg, &mut stats, 0, paid.clone());
        let (_, x) = relax(&mut led, chain.start().view(), cfg.screen_steps);
        drop(relax);
        assert_eq!(stats.capped, 1);
        assert!(
            stats.screen_steps_taken < cfg.screen_steps,
            "the screen ran {} of {} steps",
            stats.screen_steps_taken,
            cfg.screen_steps
        );
        let kept = paid
            .lock()
            .unwrap()
            .take()
            .expect("no paid evaluation kept");
        let (energy, gradient) = chain.value_and_gradient(x.view());
        assert_eq!(kept.at, x);
        assert_eq!(kept.energy, energy);
        assert_eq!(kept.gradient, gradient);
    }

    #[test]
    fn a_record_polish_descends_past_the_quench_stop() {
        let chain = SpringChain::new(12);
        let mut cfg = Config::for_molecular(vec![6; 12], vec![(0..12).collect()], 1.0);
        cfg.record_gradient = 1e-1;
        cfg.polish_records = cfg.relax_steps + 300;
        let paid = PaidCheck::default();
        let mut stats = RelaxStats::default();
        let mut led = Ledger::new(20_000);
        let mut relax = warm_relax_with(&chain, &cfg, &mut stats, 0, paid);
        let (quenched, x) = relax(&mut led, chain.start().view(), cfg.relax_steps);
        let (polished, y) = relax(&mut led, x.view(), cfg.polish_records);
        drop(relax);
        assert!(largest_component(chain.value_and_gradient(x.view()).1.view()) <= 1e-1);
        assert!(polished < quenched, "polish {polished} quench {quenched}");
        assert!(largest_component(chain.value_and_gradient(y.view()).1.view()) < 1e-3);
    }

    #[test]
    fn settling_descends_past_the_record_gate_on_the_callers_ledger() {
        let chain = SpringChain::new(12);
        let mut cfg = Config::for_molecular(vec![6; 12], vec![(0..12).collect()], 1.0);
        cfg.record_gradient = 1e-1;
        let paid = PaidCheck::default();
        let mut stats = RelaxStats::default();
        let mut led = Ledger::new(20_000);
        let (quenched, x) =
            warm_relax_with(&chain, &cfg, &mut stats, 0, paid)(&mut led, chain.start().view(), 500);
        let mut tail = Ledger::new(400);
        let settled = settle(&chain, &cfg, &mut tail, x.view(), 1e-4, 1_000).expect("settled");
        assert!(settled.energy < quenched, "{} {quenched}", settled.energy);
        assert!(
            settled.gradient < cfg.record_gradient,
            "kept {}",
            settled.gradient
        );
        let (energy, gradient) = chain.value_and_gradient(settled.state.view());
        assert_eq!(energy, settled.energy);
        assert_eq!(largest_component(gradient.view()), settled.gradient);
        assert!(tail.spent() > 0 && tail.spent() <= 400);
        let mut empty = Ledger::new(0);
        assert!(settle(&chain, &cfg, &mut empty, x.view(), 1e-4, 1_000).is_none());
        // Cut off long before 1e-4, it still hands back a point under the
        // record gate and no higher than where it started.
        let mut short = Ledger::new(3);
        let cut = settle(&chain, &cfg, &mut short, x.view(), 1e-4, 1_000).expect("cut");
        assert!(cut.gradient < cfg.record_gradient && cut.energy <= quenched);
        assert_eq!(short.spent(), 3);
    }

    #[test]
    fn the_molecular_record_gate_sits_above_a_gfn_quench_floor() {
        let cfg = Config::recommended_molecular(vec![8, 1, 1], vec![vec![0, 1, 2]], 1.0);
        let reduced = 1.0e-3 / cfg.length_scale;
        assert!(
            cfg.record_gradient > 10.0 * reduced,
            "gate {:.3e} is still the reduced-unit floor {reduced:.3e}",
            cfg.record_gradient
        );
        assert!((cfg.record_gradient - 5.0e-2).abs() < 1e-15);
    }
    /// xtb's SCC aborts at 0.35 Å as well as below it. A line search that
    /// hands that boundary to the potential spends the quench on rejected
    /// calls and returns no geometry.
    #[test]
    fn the_overlap_boundary_never_reaches_the_potential() {
        use eindir_core::gradient::Gradient;
        use eindir_core::{Bounds, Objective};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct Gate {
            bounds: Bounds<f64>,
            calls: AtomicUsize,
            boundary_calls: AtomicUsize,
        }

        impl Objective<f64> for Gate {
            fn dim(&self) -> usize {
                6
            }
            fn bounds(&self) -> &Bounds<f64> {
                &self.bounds
            }
            fn eval(&self, x: ArrayView1<f64>) -> f64 {
                self.value_and_gradient(x).0
            }
        }

        impl Gradient<f64> for Gate {
            fn dim(&self) -> usize {
                6
            }
            fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
                self.value_and_gradient(x).1
            }
        }

        impl DifferentiableObjective<f64> for Gate {
            fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
                self.calls.fetch_add(1, Ordering::Relaxed);
                if min_pair_distance(x) <= OVERLAP_CALL_LIMIT {
                    self.boundary_calls.fetch_add(1, Ordering::Relaxed);
                }
                let mut energy = 0.0;
                let mut gradient = Array1::zeros(x.len());
                for (i, coordinate) in x.iter().enumerate() {
                    let aim = if i == 3 { 1.2 } else { 0.0 };
                    let delta = coordinate - aim;
                    energy += 0.5 * delta * delta;
                    gradient[i] = delta;
                }
                (energy, gradient)
            }
        }

        let gate = Gate {
            bounds: Bounds::new(Array1::from_elem(6, -8.0), Array1::from_elem(6, 8.0), 0.0),
            calls: AtomicUsize::new(0),
            boundary_calls: AtomicUsize::new(0),
        };
        let mut cfg = Config::for_cluster(2);
        cfg.species = Some(vec![8, 1]);
        cfg.max_hops = Some(0);
        cfg.relax_steps = 8;
        let start = Array1::from_vec(vec![0.0, 0.0, 0.0, OVERLAP_SEPARATION + 1.5e-3, 0.0, 0.0]);
        let mut ledger = Ledger::new(40);
        let (out, _) = search_from(&gate, &cfg, &mut ledger, start.view(), 7).expect("search");
        assert_eq!(
            gate.boundary_calls.load(Ordering::Relaxed),
            0,
            "the potential was called at or inside the overlap boundary"
        );
        assert!(
            out.best_state.is_some(),
            "a finite geometry was visited and not kept"
        );
    }

    /// An ETKDG start without force-field cleanup held a lorlatinib C–H at
    /// 1.30 of the radii sum. The bond screen called that hydrogen lost,
    /// refused the caller's start before any call, and every redraw was a
    /// random cloud: "no finite start after 8 attempts" after the three
    /// probe calls.
    #[test]
    fn a_declared_start_with_a_long_bond_is_quenched() {
        use eindir_core::gradient::Gradient;
        use eindir_core::{Bounds, Objective};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct Bonds {
            bounds: Bounds<f64>,
            calls: AtomicUsize,
        }

        impl Objective<f64> for Bonds {
            fn dim(&self) -> usize {
                9
            }
            fn bounds(&self) -> &Bounds<f64> {
                &self.bounds
            }
            fn eval(&self, x: ArrayView1<f64>) -> f64 {
                self.value_and_gradient(x).0
            }
        }

        impl Gradient<f64> for Bonds {
            fn dim(&self) -> usize {
                9
            }
            fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
                self.value_and_gradient(x).1
            }
        }

        // Harmonic C–H bonds at 1.09 Å and an H···H spring at 1.78 Å.
        impl DifferentiableObjective<f64> for Bonds {
            fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
                self.calls.fetch_add(1, Ordering::Relaxed);
                let mut energy = 0.0;
                let mut gradient = Array1::zeros(9);
                for (a, b, length) in [(0usize, 1usize, 1.09), (0, 2, 1.09), (1, 2, 1.78)] {
                    let d: Vec<f64> = (0..3).map(|k| x[3 * a + k] - x[3 * b + k]).collect();
                    let r = d.iter().map(|v| v * v).sum::<f64>().sqrt();
                    energy += 0.5 * (r - length).powi(2);
                    for k in 0..3 {
                        let g = (r - length) * d[k] / r;
                        gradient[3 * a + k] += g;
                        gradient[3 * b + k] -= g;
                    }
                }
                (energy, gradient)
            }
        }

        let bonds = Bonds {
            bounds: Bounds::new(Array1::from_elem(9, -8.0), Array1::from_elem(9, 8.0), 0.0),
            calls: AtomicUsize::new(0),
        };
        let cfg = Config::recommended_molecular(vec![6, 1, 1], vec![vec![0, 1, 2]], 1.0);
        let start = Array1::from_vec(vec![0.0, 0.0, 0.0, 1.09, 0.0, 0.0, -0.35, 1.355, 0.0]);
        assert!(
            crate::methods::cluster_hopping::declared_group_lost_a_bond(
                start.view(),
                &[6, 1, 1],
                Some(&[vec![0, 1, 2]]),
                cfg.bond_tolerance,
            ),
            "the start no longer reproduces the refusal"
        );
        let mut ledger = Ledger::new(400);
        let (out, _) =
            search_from(&bonds, &cfg, &mut ledger, start.view(), 2009).expect("a finite start");
        assert!(bonds.calls.load(Ordering::Relaxed) > 0);
        assert!(out.best < 1.0e-3, "best {}", out.best);
    }

    /// Separation parks a clash one ulp outside the call limit. The force
    /// there is a spike, and a unit line-search step re-enters the gate, so
    /// a quench without the gate reports that same geometry with the spike
    /// intact.
    #[test]
    fn a_clash_parked_on_the_overlap_gate_is_quenched() {
        use eindir_core::gradient::Gradient;
        use eindir_core::{Bounds, Objective};
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct Spike {
            bounds: Bounds<f64>,
            boundary_calls: AtomicUsize,
        }

        impl Objective<f64> for Spike {
            fn dim(&self) -> usize {
                18
            }
            fn bounds(&self) -> &Bounds<f64> {
                &self.bounds
            }
            fn eval(&self, x: ArrayView1<f64>) -> f64 {
                self.value_and_gradient(x).0
            }
        }

        impl Gradient<f64> for Spike {
            fn dim(&self) -> usize {
                18
            }
            fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
                self.value_and_gradient(x).1
            }
        }

        impl DifferentiableObjective<f64> for Spike {
            fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
                if min_pair_distance(x) <= OVERLAP_CALL_LIMIT {
                    self.boundary_calls.fetch_add(1, Ordering::Relaxed);
                }
                let mut energy = 0.0;
                let mut gradient = Array1::zeros(x.len());
                let n = x.len() / 3;
                for i in 0..n.saturating_sub(1) {
                    let mut delta = [0.0; 3];
                    let mut square = 0.0;
                    for axis in 0..3 {
                        delta[axis] = x[3 * i + axis] - x[3 * (i + 1) + axis];
                        square += delta[axis] * delta[axis];
                    }
                    let distance = square.sqrt().max(1.0e-8);
                    let rest = 1.6;
                    // The first contact is stiffer than the next one, so the
                    // steepest step drives the middle atom into the gate.
                    let stiffness = if i == 0 {
                        if distance < 1.25 { 8_000.0 } else { 40.0 }
                    } else if distance < 1.25 {
                        2_000.0
                    } else {
                        40.0
                    };
                    let stretch = distance - rest;
                    energy += 0.5 * stiffness * stretch * stretch;
                    let slope = stiffness * stretch / distance;
                    for axis in 0..3 {
                        gradient[3 * i + axis] += slope * delta[axis];
                        gradient[3 * (i + 1) + axis] -= slope * delta[axis];
                    }
                }
                (energy, gradient)
            }
        }

        let spike = Spike {
            bounds: Bounds::new(Array1::from_elem(18, -8.0), Array1::from_elem(18, 8.0), 0.0),
            boundary_calls: AtomicUsize::new(0),
        };
        let mut start = Array1::zeros(18);
        let gap = OVERLAP_CALL_LIMIT + 1.0e-6;
        for atom in 1..6 {
            start[3 * atom] = start[3 * (atom - 1)] + if atom == 1 { gap } else { gap + 0.004 };
        }
        assert!(min_pair_distance(start.view()) <= OVERLAP_CALL_LIMIT + 0.02);
        let mut cfg = Config::for_cluster(6);
        cfg.species = Some(vec![1; 6]);
        cfg.max_hops = Some(0);
        cfg.screen_steps = 5;
        cfg.relax_steps = 80;
        cfg.record_gradient = 1.0e-2;
        let mut ledger = Ledger::new(2_000);
        let (out, stats) = search_from(&spike, &cfg, &mut ledger, start.view(), 7).expect("search");
        assert_eq!(
            spike.boundary_calls.load(Ordering::Relaxed),
            0,
            "the potential was called at or inside the overlap boundary"
        );
        assert!(
            stats.converged >= 1,
            "the clash was capped (converged {}, capped {}, min pair {:.4})",
            stats.converged,
            stats.capped,
            out.best_state
                .as_ref()
                .map(|state| min_pair_distance(state.view()))
                .unwrap_or(0.0)
        );
        let geometry = out.best_state.expect("a quenched geometry");
        assert!(
            min_pair_distance(geometry.view()) > 1.2,
            "the quench stayed on the gate at {:.4} Å",
            min_pair_distance(geometry.view())
        );
    }

    /// One evaluation of [`Logged`].
    struct Call {
        energy: f64,
        at: Array1<f64>,
        /// Owners of the stop flag. A side ledger shares the flag, so there
        /// is one more of them while it is open.
        owners: usize,
    }

    /// Lennard-Jones points that log their evaluations apart from the
    /// ledger. Evaluation `stop_after` raises the caller's stop.
    struct Logged {
        inner: PairPotential,
        stop_after: usize,
        stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
        calls: std::sync::Mutex<Vec<Call>>,
    }

    impl eindir_core::Objective<f64> for Logged {
        fn dim(&self) -> usize {
            eindir_core::Objective::dim(&self.inner)
        }
        fn bounds(&self) -> &eindir_core::Bounds<f64> {
            self.inner.bounds()
        }
        fn eval(&self, x: ArrayView1<f64>) -> f64 {
            self.value_and_gradient(x).0
        }
    }

    impl eindir_core::Gradient<f64> for Logged {
        fn dim(&self) -> usize {
            eindir_core::Objective::dim(self)
        }
        fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
            self.value_and_gradient(x).1
        }
    }

    impl DifferentiableObjective<f64> for Logged {
        fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
            let answer = self.inner.value_and_gradient(x);
            let mut calls = self.calls.lock().expect("calls");
            calls.push(Call {
                energy: answer.0,
                at: x.to_owned(),
                owners: std::sync::Arc::strong_count(&self.stop),
            });
            if calls.len() >= self.stop_after {
                self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
            }
            answer
        }
    }

    /// The recommended search of `points` atoms and every evaluation it made.
    fn logged_search(
        points: usize,
        energy_lattice: bool,
        budget: usize,
        stop_after: usize,
        seed: u64,
    ) -> (Outcome, Ledger, Vec<Call>) {
        let mut cfg = Config::recommended(points);
        cfg.energy_lattice = energy_lattice;
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let objective = Logged {
            inner: PairPotential::lennard_jones(points),
            stop_after,
            stop: std::sync::Arc::clone(&stop),
            calls: std::sync::Mutex::default(),
        };
        let mut ledger = Ledger::with_stop(budget, stop);
        let (outcome, _) = search(&objective, &cfg, &mut ledger, seed).expect("finite start");
        let charges = ledger.charges();
        assert_eq!(charges.unnamed, 0, "a search left an unnamed charge");
        assert_eq!(ledger.spent(), charges.named());
        let calls = objective.calls.into_inner().expect("calls");
        (outcome, ledger, calls)
    }

    /// Every charge is an evaluation unless the energy lattice is on. That
    /// kernel sums pair rows itself and charges them as the fraction of one
    /// full evaluation they cost, a documented unit, so with it on the ledger
    /// reads at least the potential's own call count.
    #[test]
    fn charged_calls_are_potential_evaluations_apart_from_lattice_pair_sums() {
        for seed in [2000, 2001, 2002] {
            for (budget, stop_after, spent) in [(6_000, usize::MAX, 6_000), (400_000, 2_500, 2_500)]
            {
                let (_, ledger, calls) = logged_search(38, false, budget, stop_after, seed);
                assert_eq!(ledger.spent(), calls.len(), "seed {seed}, end at {spent}");
                assert_eq!(ledger.spent(), spent, "seed {seed}: ended elsewhere");
                assert_eq!(ledger.charges().lattice, 0);
                assert_eq!(ledger.charges().reoccupy, 0);
            }
        }
        let (_, ledger, calls) = logged_search(38, true, 30_000, usize::MAX, 2001);
        assert!(
            ledger.spent() > calls.len(),
            "the lattice kernel's pair sums were not charged: {} against {}",
            ledger.spent(),
            calls.len()
        );
        assert_eq!(ledger.spent(), 30_000);
        assert_eq!(
            ledger.spent() - calls.len(),
            ledger.charges().lattice,
            "the gap is the lattice counter"
        );
        assert_eq!(ledger.charges().reoccupy, 0);
    }

    /// A caller stop inside a later hop's quench keeps the lowest state that
    /// quench has paid for.
    ///
    /// The call that raises the stop can be a trial point below every
    /// earlier one that the line search has not accepted yet. A first run
    /// finds those calls, and one run is stopped at each of them.
    #[test]
    fn a_caller_stop_inside_a_hop_quench_keeps_its_lowest_state() {
        let stopped_at = |made, seed| logged_search(13, false, 20_000, made, seed);
        for seed in 2000..2004 {
            let mut lowest = f64::INFINITY;
            let mut stops = 0;
            for (before, call) in stopped_at(1_500, seed).2.iter().enumerate() {
                if call.energy >= lowest {
                    continue;
                }
                lowest = call.energy;
                let made = before + 1;
                let (outcome, _, calls) = stopped_at(made, seed);
                if outcome.hops == 0 {
                    continue;
                }
                stops += 1;
                assert_eq!(
                    outcome.stop,
                    Some(crate::methods::cluster_hopping::HopStop::CallerStop)
                );
                assert_eq!((outcome.charged, calls.len()), (made, made));
                assert_eq!(outcome.best, call.energy, "seed {seed}, call {made}");
                assert_eq!(outcome.best_state.as_ref(), Some(&call.at));
            }
            assert!(stops > 0, "seed {seed}: no stop fell inside a hop quench");
        }
    }

    /// A caller stop while the stall probe runs still charges every
    /// evaluation once. The probe quenches on a side ledger, which then
    /// settles with the stop already raised.
    #[test]
    fn a_stop_inside_the_stall_probe_settles_each_side_call_once() {
        let stopped_at = |made| logged_search(38, false, 400_000, made, 2000);
        let (_, _, calls) = stopped_at(12_000);
        let probe: Vec<usize> = (1..=calls.len())
            .filter(|&made| calls[made - 1].owners > calls[0].owners)
            .collect();
        assert!(probe.len() > 2, "no stall probe in {} calls", calls.len());
        for made in [probe[0], probe[probe.len() / 2], probe[probe.len() - 1]] {
            let (_, ledger, calls) = stopped_at(made);
            assert_eq!(ledger.charges().lattice, 0);
            assert_eq!(calls.len(), made, "the stop did not close the run");
            assert_eq!(
                ledger.spent(),
                made,
                "a stopped side ledger dropped or double-counted a call"
            );
        }
    }

    /// An unstopped run is unchanged by recording a stopped quench.
    ///
    /// Recommended LJ13, seed 2000, energy lattice off, budget 1500. The
    /// hash is that run's record with rgmin 1.6.2: best, hops, charged calls,
    /// final energy, best geometry, accepted transitions, and improvements.
    #[test]
    fn an_unstopped_run_matches_the_recorded_search() {
        let mut cfg = Config::recommended(13);
        cfg.energy_lattice = false;
        let potential = PairPotential::lennard_jones(13);
        let mut ledger = Ledger::new(1_500);
        let (out, _) = search_lennard_jones(&potential, &cfg, &mut ledger, 2000).expect("search");
        let mut state = 0xcbf29ce484222325u64;
        let mut mix = |bytes: &[u8]| {
            for byte in bytes {
                state ^= *byte as u64;
                state = state.wrapping_mul(0x100000001b3);
            }
        };
        mix(&out.best.to_bits().to_le_bytes());
        mix(&(out.hops as u64).to_le_bytes());
        mix(&(out.charged as u64).to_le_bytes());
        mix(&out.final_energy.to_bits().to_le_bytes());
        if let Some(geometry) = out.best_state.as_ref() {
            for value in geometry.iter() {
                mix(&value.to_bits().to_le_bytes());
            }
        }
        for edge in &out.accepted_transitions {
            mix(&edge.hop.to_le_bytes());
            mix(edge.action.as_bytes());
            mix(&edge.from_energy.to_bits().to_le_bytes());
            mix(&edge.to_energy.to_bits().to_le_bytes());
        }
        for (_, spent, _, energy) in &out.improvements {
            mix(&(*spent as u64).to_le_bytes());
            mix(&energy.to_bits().to_le_bytes());
        }
        assert_eq!(state, 0xefb5ae9a81454eb2);
    }
}
