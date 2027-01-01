//! `HmcSaSampler`: HMC inside SA, generic over the momentum kernel.
//!
//! Gaussian and q-Gaussian momentum drive the same `Sampler<f64>` impl
//! through the `Momentum` trait. Fixed-step integrators are likewise
//! pluggable, so leapfrog and Omelyan maps share the sampler surface.

use eindir_core::{Bounds, FPair, Objective};
use ndarray::Array1;
use rand::Rng;

use crate::cool::Cooling;
use crate::error::InputError;
use crate::history::{History, State};
use crate::hmc::integrator::{HmcIntegrator, LeapfrogIntegrator, OmelyanIntegrator};
use crate::hmc::momentum::{GaussianMomentum, Momentum, QGaussianMomentum};
use crate::input;
use crate::sampler::Sampler;
use eindir_core::Gradient;

/// HMC-driven SA sampler with pluggable momentum kernel.
///
/// `M = GaussianMomentum` recovers Phase 1 standard HMC. `M =
/// QGaussianMomentum` enables the q-deformed dynamics: heavy-tailed
/// momentum draws let the chain escape local cups at the cost of
/// less efficient exploitation in smooth regions.
pub struct HmcSaSampler<O, G, C, M = GaussianMomentum, I = LeapfrogIntegrator>
where
    O: Objective<f64> + Send + Sync,
    G: Gradient<f64>,
    C: Cooling<f64>,
    M: Momentum,
    I: HmcIntegrator,
{
    /// The objective.
    pub obj: O,
    /// The gradient (analytic or finite-difference).
    pub gradient: G,
    /// The cooling schedule.
    pub cool: C,
    /// The momentum kernel (Gaussian, q-Gaussian, or custom).
    pub momentum: M,
    /// The fixed-step HMC integrator (epsilon, L, temp_ref).
    pub integrator: I,
    /// Optional deterministic starting position.
    pub initial_pos: Option<Array1<f64>>,
}

impl<O, G, C, I> HmcSaSampler<O, G, C, GaussianMomentum, I>
where
    O: Objective<f64> + Send + Sync,
    G: Gradient<f64>,
    C: Cooling<f64>,
    I: HmcIntegrator,
{
    /// Constructs an HMC-SA sampler with standard Gaussian momentum.
    /// Equivalent to `HmcSaSampler::with_momentum` with `GaussianMomentum`.
    pub fn new(obj: O, gradient: G, cool: C, integrator: I) -> Self {
        Self {
            obj,
            gradient,
            cool,
            momentum: GaussianMomentum,
            integrator,
            initial_pos: None,
        }
    }
}

impl<O, G, C, M, I> HmcSaSampler<O, G, C, M, I>
where
    O: Objective<f64> + Send + Sync,
    G: Gradient<f64>,
    C: Cooling<f64>,
    M: Momentum,
    I: HmcIntegrator,
{
    /// Constructs with a user-chosen momentum kernel.
    pub fn with_momentum(obj: O, gradient: G, cool: C, momentum: M, integrator: I) -> Self {
        Self {
            obj,
            gradient,
            cool,
            momentum,
            integrator,
            initial_pos: None,
        }
    }

    /// Returns a sampler that starts from the supplied position.
    pub fn with_initial_pos(mut self, pos: Array1<f64>) -> Self {
        assert_eq!(
            pos.len(),
            self.obj.dim(),
            "initial position dimension must match objective dimension"
        );
        self.initial_pos = Some(pos);
        self
    }
}

impl<O, G, C, M, I> Sampler<f64> for HmcSaSampler<O, G, C, M, I>
where
    O: Objective<f64> + Send + Sync,
    G: Gradient<f64>,
    C: Cooling<f64>,
    M: Momentum,
    I: HmcIntegrator,
{
    fn initial_state<R: Rng>(&self, rng: &mut R) -> State {
        let pos = self
            .initial_pos
            .clone()
            .map(|pos| self.obj.bounds().clip(pos.view()))
            .unwrap_or_else(|| self.obj.bounds().mkpoint(rng));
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
        let dim = state.cur.pos.len();
        let p0 = self.momentum.sample(dim, rng);
        let x0 = state.cur.pos.clone();
        let u0 = state.cur.val;

        let obj = &self.obj;
        let bounds = obj.bounds();
        let result = self.integrator.evolve(
            x0,
            p0,
            u0,
            temp,
            &self.gradient,
            &self.momentum,
            &|x: &ndarray::Array1<f64>| {
                let view = x.view();
                if bounds.contains(view) {
                    obj.eval(view)
                } else {
                    f64::INFINITY
                }
            },
        );

        if result.diverged {
            return false;
        }

        let alpha = rgsafemath_core::exp_certified(-result.delta_h).min(1.0);
        let u: f64 = rng.random();
        if u < alpha {
            let new_val = obj.eval(result.x.view());
            state.cur = FPair {
                pos: result.x,
                val: new_val,
            };
            if new_val < state.best.val {
                state.best = state.cur.clone();
            }
            true
        } else {
            false
        }
    }
}

/// Momentum indices this close to one draw Gaussian momentum: the shape of
/// the q-Gaussian's Gamma variate grows like `1 / (q - 1)`.
const GAUSSIAN_Q: f64 = 1.0 + 1e-9;

/// HMC inside SA from checked input: Omelyan trajectories under logarithmic
/// cooling, with Gaussian momentum at `q <= 1` and q-Gaussian momentum above.
///
/// This is what `anneal.run_hmc` calls. A sampler built by hand from
/// [`HmcSaSampler`] and [`crate::run_rs`] takes other parts and asserts on
/// its input.
///
/// # Errors
///
/// [`InputError::Bounds`] unless the box is finite with `low < high` on each
/// axis. [`InputError::Argument`] for a `t_init` or `epsilon` that is not
/// finite and positive, for no `l_steps`, for a `q` that is not finite or
/// not below `1 + 2/dim`, and for an `x0` of the wrong length or not finite;
/// the rest of `x0` is clipped onto the box. [`InputError::Memory`] for a
/// history that the allocator cannot hold.
#[allow(clippy::too_many_arguments)]
pub fn try_hmc_sa<O, G>(
    obj: O,
    gradient: G,
    t_init: f64,
    epsilon: f64,
    l_steps: usize,
    q: f64,
    n_epochs: usize,
    steps_per_epoch: usize,
    seed: u64,
    x0: Option<Array1<f64>>,
) -> Result<History, InputError>
where
    O: Objective<f64> + Send + Sync,
    G: Gradient<f64>,
{
    let bounds = obj.bounds();
    input::search_box(bounds)?;
    input::positive("t_init", t_init)?;
    input::positive("epsilon", epsilon)?;
    input::at_least("l_steps", l_steps, 1)?;
    input::finite("q", q)?;
    let q_max = 1.0 + 2.0 / bounds.dims as f64;
    if q > 1.0 && q >= q_max {
        return Err(input::argument(format!(
            "q-Gaussian momentum requires q < 1 + 2/dim = {q_max} for dim = {}; got q = {q}",
            bounds.dims
        )));
    }
    if let Some(x0) = &x0 {
        input::start("x0", x0.view(), bounds)?;
    }
    crate::runner::reserve_history(n_epochs, steps_per_epoch, None)?;

    let cool = crate::cool::LogCool::new(t_init, 2.0_f64);
    let integrator = OmelyanIntegrator::new(epsilon, l_steps, t_init);
    Ok(if q <= GAUSSIAN_Q {
        let mut sampler =
            HmcSaSampler::with_momentum(obj, gradient, cool.clone(), GaussianMomentum, integrator);
        sampler.initial_pos = x0;
        crate::runner::run_rs(sampler, &cool, n_epochs, steps_per_epoch, seed)
    } else {
        let momentum = QGaussianMomentum::new(q);
        let mut sampler =
            HmcSaSampler::with_momentum(obj, gradient, cool.clone(), momentum, integrator);
        sampler.initial_pos = x0;
        crate::runner::run_rs(sampler, &cool, n_epochs, steps_per_epoch, seed)
    })
}
