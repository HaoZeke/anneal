//! `run_rs`: the pure-Rust SA driver loop. Drives any `Sampler<f64>`
//! and returns a `History`. The `Sampler` trait keeps the driver loop
//! independent of the concrete proposal and acceptance machinery.

use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::cool::Cooling;
use crate::error::InputError;
use crate::history::{EpochLine, History, State};
use crate::input;
use crate::sampler::{Sampler, improves};
use crate::variant::SaVariant;

/// The Halton points of `bounds`, except that an axis with an infinite wall,
/// which has no uniform measure, holds every point on its finite wall, or at
/// zero when both walls are infinite.
fn qmc_starts(bounds: &eindir_core::Bounds<f64>, n: usize, skip: u64) -> ndarray::Array2<f64> {
    let (low, high): (Vec<f64>, Vec<f64>) = bounds
        .low
        .iter()
        .zip(&bounds.high)
        .map(|(&lo, &hi)| match (lo.is_finite(), hi.is_finite()) {
            (true, true) => (lo, hi),
            (true, false) => (lo, lo),
            (false, true) => (hi, hi),
            (false, false) => (0.0, 0.0),
        })
        .unzip();
    let finite = eindir_core::Bounds::new(low.into(), high.into(), 0.0);
    eindir_core::low_discrepancy_points(&finite, n, skip)
}

/// Deterministic positive Halton skip derived from a run seed.
pub fn qmc_skip_from_seed(seed: u64) -> u64 {
    seed.wrapping_add(1).max(1)
}

fn drive_rs<S: Sampler<f64>>(
    sampler: &S,
    cooling: &dyn Cooling<f64>,
    state: State,
    n_epochs: usize,
    steps_per_epoch: usize,
    rng: &mut StdRng,
) -> Result<History, InputError> {
    drive_rs_capped(
        sampler,
        cooling,
        state,
        n_epochs,
        steps_per_epoch,
        rng,
        usize::MAX,
    )
}

/// The driver loop, stopped after `max_steps` proposals. An epoch the cap
/// cuts short is recorded with the steps it took; later epochs are not run.
fn drive_rs_capped<S: Sampler<f64>>(
    sampler: &S,
    cooling: &dyn Cooling<f64>,
    mut state: State,
    n_epochs: usize,
    steps_per_epoch: usize,
    rng: &mut StdRng,
    max_steps: usize,
) -> Result<History, InputError> {
    let init_pair = state.best.clone();
    let mut history = History::with_capacity(n_epochs, init_pair);
    let mut steps_left = max_steps;

    for epoch in 0..n_epochs {
        if steps_left == 0 || crate::caller_stop::raised() {
            break;
        }
        let temp = cooling.temperature(epoch);
        let mut accepted: usize = 0;
        let mut rejected: usize = 0;

        for _ in 0..steps_per_epoch.min(steps_left) {
            if crate::caller_stop::raised() {
                break;
            }
            if sampler.try_step(&mut state, epoch, rng)? {
                accepted += 1;
            } else {
                rejected += 1;
            }
        }
        steps_left -= accepted + rejected;

        history.epochs.push(EpochLine {
            epoch,
            temp,
            accepted,
            rejected,
            best_val: state.best.val,
        });
    }

    history.refresh_stationarity_flags();
    history.best = state.best;
    Ok(history)
}

/// The history of a run whose caller has no way to return an error.
fn unstopped(run: Result<History, InputError>) -> History {
    run.unwrap_or_else(|err| panic!("the sampler stopped the run: {err}"))
}

/// Proposals left once the start has been charged against `max_evals`.
fn steps_within(max_evals: Option<usize>) -> usize {
    max_evals.map_or(usize::MAX, |cap| cap.saturating_sub(1))
}

/// Runs the Metropolis-Hastings SA driver for `n_epochs` epochs of
/// `steps_per_epoch` proposals each, seeded from `seed`.
///
/// Initial position is drawn uniformly from `variant.obj.bounds()`.
/// Per epoch: temperature `T_k = variant.cool.temperature(epoch)`;
/// each proposal goes through `variant.mover.propose -> variant.obj.eval ->
/// variant.accept.accept_prob`; bookkeeping per epoch is collected into an
/// `EpochLine`. Best-seen `(pos, val)` is updated after every accepted move.
///
/// Determinism: same `seed` produces bitwise-identical `History.best.pos`
/// and per-epoch `accepted` / `rejected` counters.
///
/// # Panics
///
/// Panics when [`Sampler::try_step`] returns an error. [`try_run_rs`] returns
/// that error instead.
pub fn run_rs<S: Sampler<f64>>(
    sampler: S,
    cooling: &dyn Cooling<f64>,
    n_epochs: usize,
    steps_per_epoch: usize,
    seed: u64,
) -> History {
    unstopped(try_run_rs(
        sampler,
        cooling,
        n_epochs,
        steps_per_epoch,
        seed,
    ))
}

/// Checked form of [`run_rs`].
///
/// # Errors
///
/// The first [`InputError`] that [`Sampler::try_step`] returns. The run ends
/// at that step.
pub fn try_run_rs<S: Sampler<f64>>(
    sampler: S,
    cooling: &dyn Cooling<f64>,
    n_epochs: usize,
    steps_per_epoch: usize,
    seed: u64,
) -> Result<History, InputError> {
    let mut rng = StdRng::seed_from_u64(seed);
    let state = sampler.initial_state(&mut rng);
    drive_rs(
        &sampler,
        cooling,
        state,
        n_epochs,
        steps_per_epoch,
        &mut rng,
    )
}

/// Convenience wrapper: drives a `SaVariant` through `run_rs`, supplying
/// the variant's own cooling schedule. Equivalent to the pre-A1 API.
pub fn run_rs_variant<O, C, N, M, A>(
    variant: SaVariant<f64, O, C, N, M, A>,
    n_epochs: usize,
    steps_per_epoch: usize,
    seed: u64,
) -> History
where
    O: eindir_core::Objective<f64> + Send + Sync,
    C: Cooling<f64> + Clone,
    N: crate::neigh::Neighborhood<f64>,
    M: crate::movekernel::MoveKernel<f64>,
    A: crate::accept::AcceptRule<f64>,
{
    let cooling = variant.cool.clone();
    run_rs(variant, &cooling, n_epochs, steps_per_epoch, seed)
}

/// Drives a `SaVariant` from `x0` when one is supplied, else from a uniform
/// draw on the objective's bounds. The start costs one evaluation, so the run
/// makes `1 + n_epochs * steps_per_epoch` objective calls, or `max_evals`
/// when that is smaller.
pub fn run_rs_variant_from<O, C, N, M, A>(
    variant: SaVariant<f64, O, C, N, M, A>,
    n_epochs: usize,
    steps_per_epoch: usize,
    seed: u64,
    x0: Option<ndarray::Array1<f64>>,
    max_evals: Option<usize>,
) -> History
where
    O: eindir_core::Objective<f64> + Send + Sync,
    C: Cooling<f64> + Clone,
    N: crate::neigh::Neighborhood<f64>,
    M: crate::movekernel::MoveKernel<f64>,
    A: crate::accept::AcceptRule<f64>,
{
    let cooling = variant.cool.clone();
    let mut rng = StdRng::seed_from_u64(seed);
    let state = match x0 {
        Some(x0) => variant
            .initial_state_from_position(x0)
            .unwrap_or_else(|| panic!("SaVariant constructs a state from any position")),
        None => variant.initial_state(&mut rng),
    };
    unstopped(drive_rs_capped(
        &variant,
        &cooling,
        state,
        n_epochs,
        steps_per_epoch,
        &mut rng,
        steps_within(max_evals),
    ))
}

/// Resumable variant driver: runs epochs `[start_epoch, start_epoch + n_epochs)`
/// of the variant's own cooling schedule, continuing from a prior chain
/// position when one is supplied, and returns the history together with the
/// final chain state so a caller can extend the same annealing trajectory
/// across allocation slices. Slice-restarted SA never anneals; a persistent
/// chain recovers the long-schedule behaviour of the classical presets.
pub fn run_rs_variant_resumed<O, C, N, M, A>(
    variant: SaVariant<f64, O, C, N, M, A>,
    start_epoch: usize,
    n_epochs: usize,
    steps_per_epoch: usize,
    seed: u64,
    resume: Option<eindir_core::FPair<f64>>,
) -> (History, eindir_core::FPair<f64>)
where
    O: eindir_core::Objective<f64> + Send + Sync,
    C: Cooling<f64> + Clone,
    N: crate::neigh::Neighborhood<f64>,
    M: crate::movekernel::MoveKernel<f64>,
    A: crate::accept::AcceptRule<f64>,
{
    let mut rng =
        StdRng::seed_from_u64(seed ^ (start_epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut state = match resume {
        Some(cur) => State {
            best: cur.clone(),
            cur,
        },
        None => variant.initial_state(&mut rng),
    };
    let init_pair = state.best.clone();
    let mut history = History::with_capacity(n_epochs, init_pair);
    for epoch in start_epoch..start_epoch.saturating_add(n_epochs) {
        let temp = variant.cool.temperature(epoch);
        let mut accepted: usize = 0;
        let mut rejected: usize = 0;
        for _ in 0..steps_per_epoch {
            if variant.step(&mut state, epoch, &mut rng) {
                accepted += 1;
            } else {
                rejected += 1;
            }
        }
        history.epochs.push(EpochLine {
            epoch,
            temp,
            accepted,
            rejected,
            best_val: state.best.val,
        });
    }
    history.refresh_stationarity_flags();
    history.best = state.best.clone();
    (history, state.cur)
}

/// Runs the same `SaVariant` from a bounded low-discrepancy start set and
/// returns the best history across starts.
pub fn run_rs_qmc_variant<O, C, N, M, A>(
    variant: SaVariant<f64, O, C, N, M, A>,
    n_starts: usize,
    n_epochs: usize,
    steps_per_epoch: usize,
    seed: u64,
) -> History
where
    O: eindir_core::Objective<f64> + Send + Sync,
    C: Cooling<f64> + Clone,
    N: crate::neigh::Neighborhood<f64>,
    M: crate::movekernel::MoveKernel<f64>,
    A: crate::accept::AcceptRule<f64>,
{
    run_rs_qmc_variant_from(
        variant,
        n_starts,
        n_epochs,
        steps_per_epoch,
        seed,
        None,
        None,
    )
}

/// [`run_rs_qmc_variant`] with `x0`, when supplied, in place of the first
/// low-discrepancy start. `max_evals`, when supplied, is split as evenly as
/// possible over the starts, each start's share counting its first
/// evaluation; a start whose share is zero is not run.
pub fn run_rs_qmc_variant_from<O, C, N, M, A>(
    variant: SaVariant<f64, O, C, N, M, A>,
    n_starts: usize,
    n_epochs: usize,
    steps_per_epoch: usize,
    seed: u64,
    x0: Option<ndarray::Array1<f64>>,
    max_evals: Option<usize>,
) -> History
where
    O: eindir_core::Objective<f64> + Send + Sync,
    C: Cooling<f64> + Clone,
    N: crate::neigh::Neighborhood<f64>,
    M: crate::movekernel::MoveKernel<f64>,
    A: crate::accept::AcceptRule<f64>,
{
    let cooling = variant.cool.clone();
    let n_starts = n_starts.max(1);
    let mut starts = qmc_starts(variant.obj.bounds(), n_starts, qmc_skip_from_seed(seed));
    if let Some(x0) = x0 {
        starts.row_mut(0).assign(&x0);
    }
    // Serial multi-start: Python objectives cannot be driven from Rayon
    // without GIL deadlock. Native multi-walker scaling lives in dmc_pop.
    let mut best_history = None;
    for idx in 0..n_starts {
        let share = max_evals.map(|cap| cap / n_starts + usize::from(idx < cap % n_starts));
        if share == Some(0) {
            break;
        }
        let start = starts.row(idx);
        let state = variant
            .initial_state_from_position(start.to_owned())
            .unwrap_or_else(|| panic!("SaVariant constructs a state from any position"));
        let chain_seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15_u64.wrapping_mul(idx as u64 + 1));
        let mut rng = StdRng::seed_from_u64(chain_seed);
        let history = unstopped(drive_rs_capped(
            &variant,
            &cooling,
            state,
            n_epochs,
            steps_per_epoch,
            &mut rng,
            steps_within(share),
        ));
        if best_history
            .as_ref()
            .is_none_or(|best: &History| improves(history.best.val, best.best.val))
        {
            best_history = Some(history);
        }
    }
    best_history.unwrap_or_else(|| panic!("n_starts.max(1) guarantees at least one chain"))
}

/// Refuse a run whose history no allocator can hold. Each epoch costs a line
/// of five words, a flag, and a copy when the flags are computed.
pub(crate) fn reserve_history(
    n_epochs: usize,
    steps_per_epoch: usize,
    max_evals: Option<usize>,
) -> Result<(), InputError> {
    const WORDS_PER_EPOCH: usize = 8;
    let epochs = match steps_within(max_evals).checked_div(steps_per_epoch) {
        Some(full) => n_epochs.min(full.saturating_add(1)),
        None => n_epochs,
    };
    input::reserve(
        &format!("a history of {epochs} epochs"),
        epochs.checked_mul(WORDS_PER_EPOCH),
    )
}

fn some_evals(max_evals: Option<usize>) -> Result<(), InputError> {
    if max_evals == Some(0) {
        return Err(input::argument(
            "max_evals must be at least 1: the start costs one evaluation",
        ));
    }
    Ok(())
}

/// Checked form of [`run_rs_variant_from`].
///
/// # Errors
///
/// [`InputError::Bounds`] unless the box is finite with `low < high` on each
/// axis, [`InputError::Argument`] for an `x0` of the wrong length, not finite
/// or outside the box, and for `max_evals` of zero, and
/// [`InputError::Memory`] for a history that the allocator cannot hold.
pub fn try_run_rs_variant_from<O, C, N, M, A>(
    variant: SaVariant<f64, O, C, N, M, A>,
    n_epochs: usize,
    steps_per_epoch: usize,
    seed: u64,
    x0: Option<ndarray::Array1<f64>>,
    max_evals: Option<usize>,
) -> Result<History, InputError>
where
    O: eindir_core::Objective<f64> + Send + Sync,
    C: Cooling<f64> + Clone,
    N: crate::neigh::Neighborhood<f64>,
    M: crate::movekernel::MoveKernel<f64>,
    A: crate::accept::AcceptRule<f64>,
{
    let bounds = variant.obj.bounds();
    input::search_box(bounds)?;
    some_evals(max_evals)?;
    if let Some(x0) = &x0 {
        input::start_inside("x0", x0.view(), bounds)?;
    }
    reserve_history(n_epochs, steps_per_epoch, max_evals)?;
    Ok(run_rs_variant_from(
        variant,
        n_epochs,
        steps_per_epoch,
        seed,
        x0,
        max_evals,
    ))
}

/// Checked form of [`run_rs_qmc_variant_from`].
///
/// A fixed axis is allowed. So is an infinite wall, which the starts treat as
/// [`run_rs_qmc_variant_from`] does; [`crate::try_boltzmann_in_box`] and its
/// siblings refuse one for the moves that reflect at it.
///
/// # Errors
///
/// [`InputError::Bounds`] for a box that is empty, not ordered or not a
/// number, [`InputError::Argument`] for an `x0` of the wrong length, not
/// finite or outside the box, and for zero `n_starts` or `max_evals`, and
/// [`InputError::Memory`] for starts or a history that the allocator cannot
/// hold.
pub fn try_run_rs_qmc_variant_from<O, C, N, M, A>(
    variant: SaVariant<f64, O, C, N, M, A>,
    n_starts: usize,
    n_epochs: usize,
    steps_per_epoch: usize,
    seed: u64,
    x0: Option<ndarray::Array1<f64>>,
    max_evals: Option<usize>,
) -> Result<History, InputError>
where
    O: eindir_core::Objective<f64> + Send + Sync,
    C: Cooling<f64> + Clone,
    N: crate::neigh::Neighborhood<f64>,
    M: crate::movekernel::MoveKernel<f64>,
    A: crate::accept::AcceptRule<f64>,
{
    let bounds = variant.obj.bounds();
    input::try_bounds(bounds.low.clone(), bounds.high.clone(), bounds.slack)?;
    if bounds.low.is_empty() {
        return Err(InputError::Bounds(
            "bounds must have at least one dimension".into(),
        ));
    }
    input::at_least("n_starts", n_starts, 1)?;
    some_evals(max_evals)?;
    if let Some(x0) = &x0 {
        input::start_inside("x0", x0.view(), bounds)?;
    }
    input::reserve(
        &format!("n_starts = {n_starts} starts"),
        n_starts.checked_mul(bounds.dims),
    )?;
    reserve_history(n_epochs, steps_per_epoch, max_evals)?;
    Ok(run_rs_qmc_variant_from(
        variant,
        n_starts,
        n_epochs,
        steps_per_epoch,
        seed,
        x0,
        max_evals,
    ))
}

/// [`run_rs_variant_from`] with no evaluation cap.
pub fn run_rs_variant_at<O, C, N, M, A>(
    variant: SaVariant<f64, O, C, N, M, A>,
    n_epochs: usize,
    steps_per_epoch: usize,
    seed: u64,
    x0: Option<ndarray::Array1<f64>>,
) -> History
where
    O: eindir_core::Objective<f64> + Send + Sync,
    C: Cooling<f64> + Clone,
    N: crate::neigh::Neighborhood<f64>,
    M: crate::movekernel::MoveKernel<f64>,
    A: crate::accept::AcceptRule<f64>,
{
    run_rs_variant_from(variant, n_epochs, steps_per_epoch, seed, x0, None)
}

/// [`run_rs_variant_from`] with the start before the schedule lengths.
pub fn run_rs_variant_start<O, C, N, M, A>(
    variant: SaVariant<f64, O, C, N, M, A>,
    start: Option<ndarray::Array1<f64>>,
    n_epochs: usize,
    steps_per_epoch: usize,
    seed: u64,
) -> History
where
    O: eindir_core::Objective<f64> + Send + Sync,
    C: Cooling<f64> + Clone,
    N: crate::neigh::Neighborhood<f64>,
    M: crate::movekernel::MoveKernel<f64>,
    A: crate::accept::AcceptRule<f64>,
{
    run_rs_variant_from(variant, n_epochs, steps_per_epoch, seed, start, None)
}

/// [`run_rs_variant_from`] with the start after the seed.
pub fn run_rs_variant_from_position<O, C, N, M, A>(
    variant: SaVariant<f64, O, C, N, M, A>,
    n_epochs: usize,
    steps_per_epoch: usize,
    seed: u64,
    start: Option<ndarray::Array1<f64>>,
) -> History
where
    O: eindir_core::Objective<f64> + Send + Sync,
    C: Cooling<f64> + Clone,
    N: crate::neigh::Neighborhood<f64>,
    M: crate::movekernel::MoveKernel<f64>,
    A: crate::accept::AcceptRule<f64>,
{
    run_rs_variant_from(variant, n_epochs, steps_per_epoch, seed, start, None)
}

/// [`run_rs_qmc_variant_from`] with the anchor before the start count.
pub fn run_rs_qmc_variant_start<O, C, N, M, A>(
    variant: SaVariant<f64, O, C, N, M, A>,
    start: Option<ndarray::Array1<f64>>,
    n_starts: usize,
    n_epochs: usize,
    steps_per_epoch: usize,
    seed: u64,
) -> History
where
    O: eindir_core::Objective<f64> + Send + Sync,
    C: Cooling<f64> + Clone,
    N: crate::neigh::Neighborhood<f64>,
    M: crate::movekernel::MoveKernel<f64>,
    A: crate::accept::AcceptRule<f64>,
{
    run_rs_qmc_variant_from(
        variant,
        n_starts,
        n_epochs,
        steps_per_epoch,
        seed,
        start,
        None,
    )
}

/// [`run_rs_qmc_variant_from`] with the anchor after the seed.
pub fn run_rs_qmc_variant_from_position<O, C, N, M, A>(
    variant: SaVariant<f64, O, C, N, M, A>,
    n_starts: usize,
    n_epochs: usize,
    steps_per_epoch: usize,
    seed: u64,
    anchor: Option<ndarray::Array1<f64>>,
) -> History
where
    O: eindir_core::Objective<f64> + Send + Sync,
    C: Cooling<f64> + Clone,
    N: crate::neigh::Neighborhood<f64>,
    M: crate::movekernel::MoveKernel<f64>,
    A: crate::accept::AcceptRule<f64>,
{
    run_rs_qmc_variant_from(
        variant,
        n_starts,
        n_epochs,
        steps_per_epoch,
        seed,
        anchor,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::{InputError, drive_rs_capped, run_rs, try_run_rs};
    use crate::cool::{Cooling, ReciprocalCool};
    use crate::history::State;
    use crate::sampler::Sampler;
    use eindir_core::FPair;
    use ndarray::Array1;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct Halt {
        stop: Arc<AtomicBool>,
        steps: AtomicUsize,
    }

    impl Sampler<f64> for Halt {
        fn initial_state<R: rand::Rng>(&self, _rng: &mut R) -> State {
            let pos = Array1::zeros(1);
            let pair = FPair { pos, val: 1.0 };
            State {
                cur: pair.clone(),
                best: pair,
            }
        }

        fn step<R: rand::Rng>(&self, state: &mut State, _epoch: usize, _rng: &mut R) -> bool {
            let n = self.steps.fetch_add(1, Ordering::SeqCst);
            if n + 1 >= 6 {
                self.stop.store(true, Ordering::SeqCst);
            }
            assert!(n < 20, "the driver kept stepping after the stop ({n})");
            state.cur.val = 1.0 / (n as f64 + 2.0);
            if state.cur.val < state.best.val {
                state.best.val = state.cur.val;
                state.best.pos = state.cur.pos.clone();
            }
            true
        }
    }

    #[test]
    fn caller_stop_ends_the_sa_driver() {
        let stop = Arc::new(AtomicBool::new(false));
        let sampler = Halt {
            stop: Arc::clone(&stop),
            steps: AtomicUsize::new(0),
        };
        let _bound = crate::caller_stop::Bind::new(stop);
        let cooling = ReciprocalCool::new(1.0);
        let mut rng = StdRng::seed_from_u64(1);
        let state = sampler.initial_state(&mut rng);
        let history = drive_rs_capped(&sampler, &cooling, state, 40, 50, &mut rng, 10_000).unwrap();
        let steps = sampler.steps.load(Ordering::SeqCst);
        assert!(steps <= 20, "steps {steps}");
        assert!(history.best.val < 1.0);
        assert_eq!(history.best.pos.len(), 1);
        let _ = cooling.temperature(0);
    }

    #[test]
    fn an_idle_stop_does_not_change_sa_steps() {
        fn once(bound: bool) -> (usize, f64) {
            struct Count {
                steps: AtomicUsize,
            }
            impl Sampler<f64> for Count {
                fn initial_state<R: rand::Rng>(&self, _rng: &mut R) -> State {
                    let pos = Array1::from_elem(1, 0.25);
                    let pair = FPair { pos, val: 0.25 };
                    State {
                        cur: pair.clone(),
                        best: pair,
                    }
                }
                fn step<R: rand::Rng>(
                    &self,
                    state: &mut State,
                    _epoch: usize,
                    rng: &mut R,
                ) -> bool {
                    self.steps.fetch_add(1, Ordering::SeqCst);
                    let draw: f64 = rng.random();
                    state.cur.val = draw;
                    if draw < state.best.val {
                        state.best.val = draw;
                    }
                    draw < 0.5
                }
            }
            let stop = Arc::new(AtomicBool::new(false));
            let _guard = bound.then(|| crate::caller_stop::Bind::new(stop));
            let sampler = Count {
                steps: AtomicUsize::new(0),
            };
            let cooling = ReciprocalCool::new(2.0);
            let mut rng = StdRng::seed_from_u64(9);
            let state = sampler.initial_state(&mut rng);
            let history = drive_rs_capped(&sampler, &cooling, state, 3, 7, &mut rng, 100).unwrap();
            (sampler.steps.load(Ordering::SeqCst), history.best.val)
        }
        assert_eq!(once(false), once(true));
    }

    /// Fails at step `fails_at` and counts the steps it was asked for.
    struct Failing {
        fails_at: usize,
        steps: Arc<AtomicUsize>,
    }

    impl Sampler<f64> for Failing {
        fn initial_state<R: rand::Rng>(&self, _rng: &mut R) -> State {
            let pair = FPair {
                pos: Array1::zeros(1),
                val: 1.0,
            };
            State {
                cur: pair.clone(),
                best: pair,
            }
        }

        fn step<R: rand::Rng>(&self, state: &mut State, epoch: usize, rng: &mut R) -> bool {
            self.try_step(state, epoch, rng).unwrap()
        }

        fn try_step<R: rand::Rng>(
            &self,
            _state: &mut State,
            _epoch: usize,
            _rng: &mut R,
        ) -> Result<bool, InputError> {
            let n = self.steps.fetch_add(1, Ordering::SeqCst) + 1;
            if n == self.fails_at {
                return Err(InputError::Argument("no metric".into()));
            }
            Ok(true)
        }
    }

    #[test]
    fn a_failed_step_ends_the_run_with_its_error() {
        let steps = Arc::new(AtomicUsize::new(0));
        let sampler = Failing {
            fails_at: 5,
            steps: Arc::clone(&steps),
        };
        let run = try_run_rs(sampler, &ReciprocalCool::new(1.0), 4, 3, 1);
        assert_eq!(
            run.unwrap_err(),
            InputError::Argument("no metric".to_string())
        );
        assert_eq!(steps.load(Ordering::SeqCst), 5);
    }

    #[test]
    #[should_panic(expected = "the sampler stopped the run: no metric")]
    fn run_rs_panics_with_the_error_of_a_failed_step() {
        let sampler = Failing {
            fails_at: 2,
            steps: Arc::default(),
        };
        run_rs(sampler, &ReciprocalCool::new(1.0), 1, 3, 1);
    }
}
