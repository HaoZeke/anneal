//! Hamiltonian proposals inside SA, on the kernels of [`eindir_sample`].
//!
//! [`HmcTrajectory`] says how a proposal moves: a fixed number of leapfrog or
//! Omelyan steps, or a no-U-turn tree, with Gaussian or q-Gaussian momentum.
//! [`HmcSaSampler`] runs it as a [`Sampler`] for `U(x) = f(x)` at the
//! temperature of its cooling schedule.
//!
//! A fixed trajectory of `L` steps costs one objective call, at its end, and
//! `L + 1` gradients for leapfrog or `2 L + 1` for Omelyan. A no-U-turn leaf
//! costs one of each.

use std::sync::{Mutex, PoisonError};

use eindir_core::{Bounds, FPair, Gradient, Objective};
use eindir_sample::{
    Chain, DEPTH_GROWTH_BOUND, Draw, Error, Evaluation, HmcConfig, Integrator, Metric, NutsConfig,
    OMELYAN_LAMBDA, Setup, Slope, Tangent, Target, max_dimension,
};
use ndarray::{Array1, ArrayView1, ArrayViewMut1};
use rand::Rng;

use crate::cool::Cooling;
use crate::error::InputError;
use crate::history::{History, State};
use crate::hmc::{energy_cap, refused};
use crate::input;
use crate::sampler::Sampler;

/// Momentum indices this close to one draw Gaussian momentum: the shape of
/// the q-Gaussian's Gamma variate grows like `1 / (q - 1)`.
const GAUSSIAN_Q: f64 = 1.0 + 1e-9;

/// How a Hamiltonian proposal moves: the map, its length and its momentum.
///
/// `epsilon` is the step at the temperature `temp_ref`. At temperature `T` the
/// step is `epsilon * sqrt(T / temp_ref)`, so a cooling chain keeps its
/// acceptance.
///
/// ```
/// use anneal_core::hmc::HmcTrajectory;
/// let trajectory = HmcTrajectory::omelyan(0.05, 5, 5.0)?.with_q(1.5)?;
/// assert!(HmcTrajectory::no_u_turn(0.05, 21, 5.0).is_err());
/// # let _ = trajectory;
/// # Ok::<(), anneal_core::InputError>(())
/// ```
#[derive(Clone, Debug)]
pub struct HmcTrajectory(Kind);

#[derive(Clone, Debug)]
enum Kind {
    Fixed(HmcConfig),
    Tree(NutsConfig),
}

impl HmcTrajectory {
    /// `steps` leapfrog steps.
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] for an `epsilon` or a `temp_ref` that is not
    /// finite and positive, and for no `steps`.
    pub fn leapfrog(epsilon: f64, steps: usize, temp_ref: f64) -> Result<Self, InputError> {
        Self::fixed(epsilon, steps, temp_ref, Integrator::Leapfrog)
    }

    /// `steps` steps of the Omelyan minimum-norm map, with two gradients each.
    ///
    /// # Errors
    ///
    /// As [`Self::leapfrog`].
    pub fn omelyan(epsilon: f64, steps: usize, temp_ref: f64) -> Result<Self, InputError> {
        let map = Integrator::Omelyan(OMELYAN_LAMBDA);
        Self::fixed(epsilon, steps, temp_ref, map)
    }

    /// A no-U-turn trajectory of at most `max_depth` doublings.
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] for an `epsilon` or a `temp_ref` that is not
    /// finite and positive, and for a `max_depth` outside `1..=20`.
    pub fn no_u_turn(epsilon: f64, max_depth: u32, temp_ref: f64) -> Result<Self, InputError> {
        if !(1..=DEPTH_GROWTH_BOUND).contains(&max_depth) {
            return Err(input::argument(format!(
                "max_depth must lie in 1..={DEPTH_GROWTH_BOUND} (got {max_depth})"
            )));
        }
        let config = NutsConfig::new(core_step(epsilon, temp_ref)?, max_depth).map_err(refused)?;
        Ok(Self(Kind::Tree(
            config.with_energy_cap(energy_cap().map_err(refused)?),
        )))
    }

    /// Draws q-Gaussian momentum of index `q`, which has a heavier tail than
    /// Gaussian momentum. `q <= 1` draws Gaussian momentum.
    ///
    /// The index has to stay below `1 + 2/dim`, which [`HmcSaSampler::new`]
    /// checks once the dimension is known.
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] for a `q` that is not finite.
    pub fn with_q(self, q: f64) -> Result<Self, InputError> {
        input::finite("q", q)?;
        let draw = if q <= GAUSSIAN_Q {
            Draw::Gaussian
        } else {
            Draw::QGaussian(q)
        };
        Ok(Self(match self.0 {
            Kind::Fixed(config) => Kind::Fixed(config.with_draw(draw)),
            Kind::Tree(config) => Kind::Tree(config.with_draw(draw)),
        }))
    }

    fn fixed(
        epsilon: f64,
        steps: usize,
        temp_ref: f64,
        map: Integrator,
    ) -> Result<Self, InputError> {
        input::at_least("steps", steps, 1)?;
        let config = HmcConfig::new(core_step(epsilon, temp_ref)?, steps)
            .and_then(|config| config.with_integrator(map))
            .and_then(|config| Ok(config.with_energy_cap(energy_cap()?)))
            .map_err(refused)?;
        Ok(Self(Kind::Fixed(config)))
    }

    fn draw(&self) -> Draw {
        match &self.0 {
            Kind::Fixed(config) => config.draw(),
            Kind::Tree(config) => config.draw(),
        }
    }
}

/// The core draws `v ~ N(0, T)`, so one core step covers the documented
/// `epsilon * sqrt(T / temp_ref)` at every temperature.
fn core_step(epsilon: f64, temp_ref: f64) -> Result<f64, InputError> {
    input::positive("epsilon", epsilon)?;
    input::positive("temp_ref", temp_ref)?;
    Ok(epsilon / temp_ref.sqrt())
}

/// The caller's objective and gradient on its box.
///
/// The box holds for a point the chain can keep. A fixed trajectory may cross
/// a face and come back, so [`Target::slope`] does not check it.
struct Boxed<'a, O, G> {
    obj: &'a O,
    gradient: &'a G,
}

impl<O: Objective<f64>, G: Gradient<f64>> Target for Boxed<'_, O, G> {
    fn dim(&self) -> usize {
        self.obj.dim()
    }

    fn evaluate(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Evaluation, Error> {
        let point = ArrayView1::from(q);
        if !self.obj.bounds().contains(point) {
            return Ok(Evaluation::Outside);
        }
        self.slope(q, gradient)?;
        Ok(Evaluation::Energy(self.obj.eval(point)))
    }

    fn slope(&mut self, q: &[f64], gradient: &mut [f64]) -> Result<Slope, Error> {
        let slope = self.gradient.grad(ArrayView1::from(q));
        if slope.len() != gradient.len() {
            return Err(Error::Dimension {
                expected: gradient.len(),
                got: slope.len(),
            });
        }
        ArrayViewMut1::from(gradient).assign(&slope);
        Ok(Slope::Ready)
    }
}

/// Buffers and geometry that one sampler reuses between steps. Every step
/// loads its [`State`] into the chain, so nothing here carries information.
struct Work {
    chain: Chain,
    metric: Metric,
    tangent: Tangent,
}

/// Hamiltonian proposals behind [`Sampler`].
///
/// A step whose temperature or gradient the sampler cannot use is an error of
/// [`Sampler::try_step`]. A divergent trajectory, one that ends outside the
/// box and a start without a finite value or gradient are rejections.
pub struct HmcSaSampler<O, G, C> {
    obj: O,
    gradient: G,
    cool: C,
    trajectory: HmcTrajectory,
    initial_pos: Option<Array1<f64>>,
    work: Mutex<Work>,
}

impl<O, G, C> HmcSaSampler<O, G, C>
where
    O: Objective<f64> + Send + Sync,
    G: Gradient<f64>,
    C: Cooling<f64>,
{
    /// A sampler for `obj` that moves along `trajectory` and draws its start
    /// from the box.
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] for a gradient of another dimension than the
    /// objective, for no dimension, and for a momentum index `q` that is not
    /// below `1 + 2/dim`.
    pub fn new(
        obj: O,
        gradient: G,
        cool: C,
        trajectory: HmcTrajectory,
    ) -> Result<Self, InputError> {
        let dim = obj.dim();
        if gradient.dim() != dim {
            return Err(input::argument(format!(
                "the gradient has dimension {} but the objective has {dim}",
                gradient.dim()
            )));
        }
        if let Draw::QGaussian(q) = trajectory.draw()
            && max_dimension(q).is_none_or(|most| dim > most)
        {
            let q_max = 1.0 + 2.0 / dim as f64;
            return Err(input::argument(format!(
                "q-Gaussian momentum requires q < 1 + 2/dim = {q_max} for dim = {dim}; got q = {q}"
            )));
        }
        let work = Work {
            chain: Chain::from_energy(&vec![0.0; dim], 0.0, 1.0).map_err(refused)?,
            metric: Metric::identity(dim).map_err(refused)?,
            tangent: Tangent::free(dim).map_err(refused)?,
        };
        Ok(Self {
            obj,
            gradient,
            cool,
            trajectory,
            initial_pos: None,
            work: Mutex::new(work),
        })
    }

    /// Starts from `pos`, clipped onto the box.
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] for a `pos` of the wrong length or with a
    /// value that is not finite.
    pub fn with_initial_pos(mut self, pos: Array1<f64>) -> Result<Self, InputError> {
        input::start("pos", pos.view(), self.obj.bounds())?;
        self.initial_pos = Some(pos);
        Ok(self)
    }

    fn state_at(&self, pos: Array1<f64>) -> State {
        let pos = self.obj.bounds().clip(pos.view());
        let val = self.obj.eval(pos.view());
        let pair = FPair { pos, val };
        State {
            cur: pair.clone(),
            best: pair,
        }
    }
}

impl<O, G, C> Sampler<f64> for HmcSaSampler<O, G, C>
where
    O: Objective<f64> + Send + Sync,
    G: Gradient<f64>,
    C: Cooling<f64>,
{
    fn initial_state<R: Rng>(&self, rng: &mut R) -> State {
        let start = self.initial_pos.clone();
        self.state_at(start.unwrap_or_else(|| self.obj.bounds().mkpoint(rng)))
    }

    fn qmc_bounds(&self) -> Option<&Bounds<f64>> {
        Some(self.obj.bounds())
    }

    fn initial_state_from_position(&self, pos: Array1<f64>) -> Option<State> {
        Some(self.state_at(pos))
    }

    /// # Panics
    ///
    /// Panics on the errors that [`Self::try_step`] returns.
    fn step<R: Rng>(&self, state: &mut State, epoch: usize, rng: &mut R) -> bool {
        self.try_step(state, epoch, rng)
            .unwrap_or_else(|err| panic!("the sampler stopped the run: {err}"))
    }

    /// # Errors
    ///
    /// [`InputError::Argument`] for a temperature that is not finite and
    /// positive, and for a state or a gradient of the wrong length.
    fn try_step<R: Rng>(
        &self,
        state: &mut State,
        epoch: usize,
        rng: &mut R,
    ) -> Result<bool, InputError> {
        let mut work = self.work.lock().unwrap_or_else(PoisonError::into_inner);
        let Work {
            chain,
            metric,
            tangent,
        } = &mut *work;
        chain
            .set_temperature(self.cool.temperature(epoch))
            .map_err(refused)?;
        let dim = self.obj.dim();
        if state.cur.pos.len() != dim {
            return Err(refused(Error::Dimension {
                expected: dim,
                got: state.cur.pos.len(),
            }));
        }
        // No trajectory leaves a point without a finite energy or force. A
        // swap between rungs can still replace the state, so this rejects.
        if !state.cur.val.is_finite() {
            return Ok(false);
        }
        let slope = self.gradient.grad(state.cur.pos.view());
        if slope.len() == dim && slope.iter().any(|g| !g.is_finite()) {
            return Ok(false);
        }
        let mut target = Boxed {
            obj: &self.obj,
            gradient: &self.gradient,
        };
        let setup = Setup {
            metric,
            constraint: None,
            tangent,
        };
        let (start, slope) = (
            state.cur.pos.as_standard_layout(),
            slope.as_standard_layout(),
        );
        let known = (state.cur.val, slope.as_slice().unwrap_or_default());
        let drawing = chain
            .reload(
                &mut target,
                start.as_slice().unwrap_or_default(),
                None,
                Some(known),
            )
            .and_then(|()| match &self.trajectory.0 {
                Kind::Fixed(config) => chain.hmc(&mut target, &setup, config, config.step(), rng),
                Kind::Tree(config) => chain.nuts(&mut target, &setup, config, config.step(), rng),
            })
            .map_err(refused)?;
        drop(start);
        if drawing.accepted {
            state.cur.pos.assign(&ArrayView1::from(chain.position()));
            state.cur.val = chain.energy();
            if state.cur.val < state.best.val {
                state.best = state.cur.clone();
            }
        }
        Ok(drawing.accepted)
    }
}

/// HMC inside SA from checked input: Omelyan trajectories under logarithmic
/// cooling, with Gaussian momentum at `q <= 1` and q-Gaussian momentum above.
///
/// This is what `anneal.run_hmc` calls. [`HmcSaSampler`] with
/// [`try_run_rs`](crate::try_run_rs) takes other parts.
///
/// # Errors
///
/// [`InputError::Bounds`] unless the box is finite with `low < high` on each
/// axis. [`InputError::Argument`] for a `t_init` or `epsilon` that is not
/// finite and positive, for no `l_steps`, for a `q` that is not finite or
/// not below `1 + 2/dim`, and for an `x0` of the wrong length or not finite;
/// the rest of `x0` is clipped onto the box. [`InputError::Memory`] for a
/// history that the allocator cannot hold. A gradient that returns another
/// length than its dimension ends the run with [`InputError::Argument`].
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
    input::search_box(obj.bounds())?;
    input::positive("t_init", t_init)?;
    input::positive("epsilon", epsilon)?;
    input::at_least("l_steps", l_steps, 1)?;
    if let Some(x0) = &x0 {
        input::start("x0", x0.view(), obj.bounds())?;
    }
    crate::runner::reserve_history(n_epochs, steps_per_epoch, None)?;

    let cool = crate::cool::LogCool::new(t_init, 2.0_f64);
    let trajectory = HmcTrajectory::omelyan(epsilon, l_steps, t_init)?.with_q(q)?;
    let mut sampler = HmcSaSampler::new(obj, gradient, cool.clone(), trajectory)?;
    if let Some(x0) = x0 {
        sampler = sampler.with_initial_pos(x0)?;
    }
    crate::runner::try_run_rs(sampler, &cool, n_epochs, steps_per_epoch, seed)
}
