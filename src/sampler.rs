//! `trait Sampler<T>`: a single-step interface for the SA driver loop.
//!
//! Stan's `base_mcmc::transition` (`stan/mcmc/base_mcmc.hpp:21`) factors
//! the per-step logic into one virtual call, with the driver loop in
//! `services/util/generate_transitions.hpp:42` independent of which
//! sampler is wired. Without it, `run_rs` is monomorphised on five type
//! parameters `<O, C, N, M, A>`; this trait gives the driver a single
//! type bound and a single dispatch point.

use eindir_core::{Bounds, FPair};
use ndarray::{Array1, ArrayView1};
use num_traits::Float;
use rand::Rng;
use std::sync::Mutex;

use crate::accept::AcceptRule;
use crate::cool::Cooling;
use crate::history::State;
use crate::movekernel::MoveKernel;
use crate::neigh::Neighborhood;
use crate::variant::SaVariant;

/// One step of an SA driver: take the current state at the given epoch,
/// produce a new state, and report whether the proposal was accepted.
///
/// The trait is intentionally minimal: state, temperature schedule, and
/// proposal+accept logic all live behind `step`. This lets the driver
/// loop (`run_rs`) treat preset, custom, and adaptive variants through a
/// single dispatch point.
pub trait Sampler<T: Float>: Send + Sync {
    /// Draws an initial state from the sampler's prior (uniform on the
    /// objective's bounds for the shipped impl).
    fn initial_state<R: Rng>(&self, rng: &mut R) -> State;

    /// Bounds for low-discrepancy starts when the sampler can construct
    /// a state from an externally supplied position.
    fn qmc_bounds(&self) -> Option<&Bounds<f64>> {
        None
    }

    /// Constructs an initial state from a bounded design point.
    fn initial_state_from_position(&self, _pos: Array1<f64>) -> Option<State> {
        None
    }

    /// One proposal + accept cycle at the given epoch. Mutates `state`
    /// in place and returns `true` iff the proposal was accepted.
    fn step<R: Rng>(&self, state: &mut State, epoch: usize, rng: &mut R) -> bool;

    /// [`Self::step`] for a sampler that can fail for a reason no later step
    /// repairs. The `run_rs` drivers call this one.
    ///
    /// # Errors
    ///
    /// The default never fails.
    fn try_step<R: Rng>(
        &self,
        state: &mut State,
        epoch: usize,
        rng: &mut R,
    ) -> Result<bool, crate::InputError> {
        Ok(self.step(state, epoch, rng))
    }

    /// Best-seen pair for the given state. Default impl returns `state.best`.
    fn best_pair(&self, state: &State) -> FPair<f64> {
        state.best.clone()
    }
}

/// Basin-hopping sampler with interchangeable proposal and quench kernels.
///
/// `run_rs` owns the hop loop. This type supplies the basin-hopping step:
/// propose from the current local minimum, quench the proposal, then apply the
/// configured acceptance rule to the two quenched objective values. Cluster
/// moves and ordinary continuous-space kernels therefore use the same driver.
pub struct HoppingSampler<C, M, A, Q> {
    initial_position: Array1<f64>,
    mover: M,
    cooling: C,
    accept: A,
    quench_steps: usize,
    quench: Mutex<Q>,
}

impl<C, M, A, Q> HoppingSampler<C, M, A, Q>
where
    Q: for<'a> FnMut(ArrayView1<'a, f64>, usize) -> FPair<f64> + Send,
{
    /// Constructs a basin-hopping sampler from general sampler components.
    pub fn new(
        initial_position: Array1<f64>,
        mover: M,
        cooling: C,
        accept: A,
        quench_steps: usize,
        quench: Q,
    ) -> Self {
        assert!(
            !initial_position.is_empty(),
            "initial position must not be empty"
        );
        assert!(quench_steps > 0, "quench_steps must be positive");
        Self {
            initial_position,
            mover,
            cooling,
            accept,
            quench_steps,
            quench: Mutex::new(quench),
        }
    }
}

impl<C, M, A, Q> Sampler<f64> for HoppingSampler<C, M, A, Q>
where
    C: Cooling<f64>,
    M: MoveKernel<f64>,
    A: AcceptRule<f64>,
    Q: for<'a> FnMut(ArrayView1<'a, f64>, usize) -> FPair<f64> + Send,
{
    fn initial_state<R: Rng>(&self, _rng: &mut R) -> State {
        let pair = self
            .quench
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)(
            self.initial_position.view(),
            self.quench_steps,
        );
        State {
            cur: pair.clone(),
            best: pair,
        }
    }

    fn initial_state_from_position(&self, pos: Array1<f64>) -> Option<State> {
        let pair = self
            .quench
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)(
            pos.view(), self.quench_steps
        );
        Some(State {
            cur: pair.clone(),
            best: pair,
        })
    }

    fn step<R: Rng>(&self, state: &mut State, epoch: usize, rng: &mut R) -> bool {
        let temperature = self.cooling.temperature(epoch);
        let proposal = self.mover.propose(state.cur.pos.view(), temperature, rng);
        let quenched = self
            .quench
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)(
            proposal.view(), self.quench_steps
        );
        let probability = self
            .accept
            .accept_prob(quenched.val - state.cur.val, temperature);
        if rng.random::<f64>() >= probability {
            return false;
        }
        state.cur = quenched;
        if state.cur.val < state.best.val {
            state.best = state.cur.clone();
        }
        true
    }
}

// ---------------------------------------------------------------------------
// SaVariant impl: glues the typed component algebra to the Sampler trait.
// ---------------------------------------------------------------------------

/// `val - cur` with NaN ranked above every number, `+inf` included, and level
/// with another NaN: a chain at a NaN takes any proposal, and a chain at a
/// number never takes a NaN. Two infinities of the same sign are level as
/// well. `inf - inf` is NaN, which every acceptance rule rejects, so a walk
/// on that plateau would never leave it.
fn ranked_delta(val: f64, cur: f64) -> f64 {
    match (val.is_nan(), cur.is_nan()) {
        (false, false) => {
            if val == cur && val.is_infinite() {
                0.0
            } else {
                val - cur
            }
        }
        (true, false) => f64::INFINITY,
        (false, true) => f64::NEG_INFINITY,
        (true, true) => 0.0,
    }
}

/// `val < best` with NaN ranked above every number: any number, `+inf`
/// included, improves on a NaN, and a NaN improves on nothing.
pub(crate) fn improves(val: f64, best: f64) -> bool {
    val < best || (best.is_nan() && !val.is_nan())
}

/// A uniform draw on `bounds`. An axis with `low == high` is that value.
/// `Bounds::mkpoint` panics on such an axis, and it is the draw whenever
/// every axis has a positive width, so the seed stream of a non-degenerate
/// box stays the one `mkpoint` already used.
fn initial_position<R: Rng>(bounds: &Bounds<f64>, rng: &mut R) -> Array1<f64> {
    let pinned = bounds
        .low
        .iter()
        .zip(bounds.high.iter())
        .any(|(lo, hi)| lo == hi);
    if !pinned {
        return bounds.mkpoint(rng);
    }
    Array1::from_iter(bounds.low.iter().zip(bounds.high.iter()).map(|(&lo, &hi)| {
        if lo == hi {
            lo
        } else {
            rng.random_range(lo..hi)
        }
    }))
}

impl<O, C, N, M, A> Sampler<f64> for SaVariant<f64, O, C, N, M, A>
where
    O: eindir_core::Objective<f64> + Send + Sync,
    C: Cooling<f64>,
    N: Neighborhood<f64>,
    M: MoveKernel<f64>,
    A: AcceptRule<f64>,
{
    fn initial_state<R: Rng>(&self, rng: &mut R) -> State {
        let pos = initial_position(self.obj.bounds(), rng);
        let val = self.obj.eval(pos.view());
        let pair = FPair { pos, val };
        State {
            cur: pair.clone(),
            best: pair,
        }
    }

    fn qmc_bounds(&self) -> Option<&Bounds<f64>> {
        Some(self.obj.bounds())
    }

    fn initial_state_from_position(&self, pos: Array1<f64>) -> Option<State> {
        let pos = self.obj.bounds().clip(pos.view());
        let val = self.obj.eval(pos.view());
        let pair = FPair { pos, val };
        Some(State {
            cur: pair.clone(),
            best: pair,
        })
    }

    fn step<R: Rng>(&self, state: &mut State, epoch: usize, rng: &mut R) -> bool {
        let temp = self.cool.temperature(epoch);
        let proposal_pos = self.mover.propose(state.cur.pos.view(), temp, rng);
        if !self
            .neigh
            .contains(state.cur.pos.view(), proposal_pos.view())
        {
            return false;
        }
        let proposal_val = self.obj.eval(proposal_pos.view());
        let delta = ranked_delta(proposal_val, state.cur.val);
        let p = self.accept.accept_prob(delta, temp);
        let u: f64 = rng.random();
        if u < p {
            state.cur = FPair {
                pos: proposal_pos,
                val: proposal_val,
            };
            if improves(state.cur.val, state.best.val) {
                state.best = state.cur.clone();
            }
            true
        } else {
            false
        }
    }
}
