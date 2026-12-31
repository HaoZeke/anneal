//! Bounded local refinement used as the deterministic polish stage after a
//! stochastic annealing or pilot phase.

use eindir_core::Bounds;
use eindir_core::Gradient;
use eindir_core::Objective;
use ndarray::{Array1, Array2, ArrayView1};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::accept::{AcceptRule, TsallisAccept};
use crate::cool::{Cooling, TsallisCool};
use crate::error::InputError;
use crate::input;
use crate::movekernel::{MoveKernel, Reflected, TsallisVisit};

const ARMIJO_SUFFICIENT_DECREASE: f64 = 1e-4;
const BACKTRACK_SHRINK: f64 = 0.5;
const MIN_BACKTRACK_STEP: f64 = f64::EPSILON;
const FULL_LINE_SEARCH_STEP: f64 = 1.0;
const TRUST_REGION_RADIUS_DIMENSION_SCALE: f64 = 2.0;

/// Result of bounded local refinement.
#[derive(Clone, Debug)]
pub struct LocalPolishResult {
    /// Best point found by the local refinement.
    pub best_pos: Array1<f64>,
    /// Objective value at `best_pos`.
    pub best_val: f64,
    /// Objective evaluations consumed by the refinement.
    pub n_evals: usize,
    /// Gradient evaluations consumed by the refinement.
    pub n_grads: usize,
    /// Norm of the projected gradient at `best_pos`.
    pub projected_grad_norm: f64,
    /// Whether the projected gradient satisfies the requested tolerance.
    pub projected_stationary: bool,
    /// Unprojected gradient at [`LocalPolishResult::best_pos`], when paid.
    pub best_grad: Option<Array1<f64>>,
}

/// Result of QMC-seeded bounded local refinement.
#[derive(Clone, Debug)]
pub struct QmcPolishResult {
    /// Best point found across the screened low-discrepancy starts.
    pub best_pos: Array1<f64>,
    /// Objective value at `best_pos`.
    pub best_val: f64,
    /// Objective evaluations consumed by screening and refinement.
    pub n_evals: usize,
    /// Gradient evaluations consumed by refinement.
    pub n_grads: usize,
    /// Number of low-discrepancy starts screened.
    pub n_starts: usize,
    /// Number of screened starts sent to local refinement.
    pub n_polished: usize,
    /// Objective values returned by each local refinement, in polish order.
    pub polished_values: Vec<f64>,
    /// Projected-gradient norms returned by each local refinement, in polish order.
    pub polished_projected_grad_norms: Vec<f64>,
    /// Stationarity flags returned by each local refinement, in polish order.
    pub polished_stationary: Vec<bool>,
}

fn sample_index_excluding<R: Rng + ?Sized>(rng: &mut R, len: usize, excluded: usize) -> usize {
    let mut idx = rng.random_range(0..(len - 1));
    if idx >= excluded {
        idx += 1;
    }
    idx
}

fn sample_two_indices_excluding<R: Rng + ?Sized>(
    rng: &mut R,
    len: usize,
    excluded: usize,
) -> (usize, usize) {
    let first = sample_index_excluding(rng, len, excluded);
    let mut second = sample_index_excluding(rng, len, excluded);
    while second == first {
        second = sample_index_excluding(rng, len, excluded);
    }
    (first, second)
}

pub(super) fn projected_gradient(
    x: &Array1<f64>,
    grad: &Array1<f64>,
    low: &Array1<f64>,
    high: &Array1<f64>,
) -> Array1<f64> {
    let mut out = grad.clone();
    for i in 0..out.len() {
        if (x[i] <= low[i] && grad[i] > 0.0) || (x[i] >= high[i] && grad[i] < 0.0) {
            out[i] = 0.0;
        }
    }
    out
}

/// Number of correction pairs retained by the limited-memory inverse-Hessian.
const LBFGS_MEMORY: usize = 10;

/// Limited-memory BFGS inverse-Hessian, stored as a ring of correction pairs.
///
/// A dense inverse Hessian costs `dim * dim` storage and `dim * dim` work per
/// step, which is 9 GB and a billion operations on a 34000-variable problem.
/// The two-loop recursion reproduces the same quasi-Newton direction from the
/// last `LBFGS_MEMORY` pairs in `O(dim * LBFGS_MEMORY)` time and storage, so
/// the polish scales to native CUTEst sizes.
#[derive(Default)]
struct LbfgsMemory {
    /// `(s, y, 1 / y.s)` triples, oldest first.
    pairs: std::collections::VecDeque<(Array1<f64>, Array1<f64>, f64)>,
    /// Initial-Hessian scale `gamma = (s.y) / (y.y)` from the newest pair.
    gamma: f64,
}

impl LbfgsMemory {
    fn new(step0: f64) -> Self {
        Self {
            pairs: std::collections::VecDeque::with_capacity(LBFGS_MEMORY),
            gamma: step0,
        }
    }

    fn reset(&mut self, step0: f64) {
        self.pairs.clear();
        self.gamma = step0;
    }

    /// Records a correction pair, rejecting those that violate the curvature
    /// condition. Returns whether the pair was accepted.
    fn push(&mut self, s: Array1<f64>, y: Array1<f64>) -> bool {
        let ys = y.dot(&s);
        let s_norm = vector_norm(&s);
        let y_norm = vector_norm(&y);
        // The rejection criterion is the scale-invariant curvature cosine
        // ys / (|s||y|). A sqrt(eps) floor (~1.5e-8) silently discards every
        // pair on a kappa ~ 1e8 valley, emptying the memory exactly where
        // quasi-Newton curvature matters most; an 8*eps floor still rejects
        // sign violations and pure round-off pairs.
        let curvature_floor = 8.0 * f64::EPSILON * s_norm * y_norm;
        if !ys.is_finite() || ys <= curvature_floor {
            return false;
        }
        let yy = y.dot(&y);
        if yy > 0.0 && yy.is_finite() {
            self.gamma = ys / yy;
        }
        if self.pairs.len() == LBFGS_MEMORY {
            self.pairs.pop_front();
        }
        self.pairs.push_back((s, y, 1.0 / ys));
        true
    }

    /// Two-loop recursion: returns the inverse-Hessian times `-pgrad`.
    fn descent(&self, pgrad: &Array1<f64>) -> Array1<f64> {
        let mut q = pgrad.clone();
        let mut alphas = Vec::with_capacity(self.pairs.len());
        for (s, y, rho) in self.pairs.iter().rev() {
            let alpha = rho * s.dot(&q);
            q.scaled_add(-alpha, y);
            alphas.push(alpha);
        }
        q.mapv_inplace(|v| v * self.gamma);
        for ((s, y, rho), alpha) in self.pairs.iter().zip(alphas.iter().rev()) {
            let beta = rho * y.dot(&q);
            q.scaled_add(alpha - beta, s);
        }
        -q
    }
}

fn active_descent_direction(
    memory: &LbfgsMemory,
    x: &Array1<f64>,
    pgrad: &Array1<f64>,
    low: &Array1<f64>,
    high: &Array1<f64>,
) -> Array1<f64> {
    let mut direction = memory.descent(pgrad);
    apply_active_bounds(&mut direction, x, low, high);
    if pgrad.dot(&direction) < 0.0 {
        return direction;
    }

    let mut fallback = -pgrad;
    apply_active_bounds(&mut fallback, x, low, high);
    fallback
}

fn vector_norm(x: &Array1<f64>) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn box_diagonal(low: &Array1<f64>, high: &Array1<f64>) -> f64 {
    low.iter()
        .zip(high.iter())
        .map(|(lo, hi)| {
            let width = hi - lo;
            width * width
        })
        .sum::<f64>()
        .sqrt()
}

fn unit_coordinate(pos: f64, low: f64, high: f64) -> f64 {
    let width = high - low;
    if width > 0.0 && width.is_finite() {
        ((pos - low) / width).clamp(0.0, 1.0)
    } else {
        0.5
    }
}

fn unit_to_box(unit: &Array1<f64>, low: &Array1<f64>, high: &Array1<f64>) -> Array1<f64> {
    // `low + (high - low) * 1` can round past `high`, as on [-3, 0.7].
    Array1::from_iter(unit.iter().enumerate().map(|(axis, value)| {
        (low[axis] + (high[axis] - low[axis]) * (*value).clamp(0.0, 1.0))
            .clamp(low[axis], high[axis])
    }))
}

fn initial_line_search_step(direction: &Array1<f64>, low: &Array1<f64>, high: &Array1<f64>) -> f64 {
    let direction_norm = vector_norm(direction);
    let diagonal = box_diagonal(low, high);
    if direction_norm.is_finite() && diagonal.is_finite() && direction_norm > diagonal {
        (diagonal / direction_norm).max(MIN_BACKTRACK_STEP)
    } else {
        FULL_LINE_SEARCH_STEP
    }
}

fn line_search_trial_limit(dim: usize) -> usize {
    dim.saturating_add((f64::MANTISSA_DIGITS as usize).div_ceil(2))
        .max(1)
}

fn apply_active_bounds(
    direction: &mut Array1<f64>,
    x: &Array1<f64>,
    low: &Array1<f64>,
    high: &Array1<f64>,
) {
    for i in 0..direction.len() {
        if (x[i] <= low[i] && direction[i] < 0.0) || (x[i] >= high[i] && direction[i] > 0.0) {
            direction[i] = 0.0;
        }
    }
}

/// Refine a point with bounded quasi-Newton backtracking inside objective bounds.
pub fn projected_gradient_polish<O, G>(
    obj: &O,
    gradient: &G,
    x0: Array1<f64>,
    max_fevals: usize,
    step0: f64,
    grad_tol: f64,
) -> LocalPolishResult
where
    O: Objective<f64>,
    G: Gradient<f64>,
{
    assert!(max_fevals > 0, "max_fevals must be positive");
    assert!(step0 > 0.0, "step0 must be positive");
    assert!(grad_tol >= 0.0, "grad_tol must be non-negative");

    let bounds = obj.bounds();
    let low = &bounds.low;
    let high = &bounds.high;
    let mut x = bounds.clip(x0.view());
    let mut value = obj.eval(x.view());
    let mut n_evals = 1usize;
    let mut n_grads = 0usize;
    let mut best_pos = x.clone();
    let mut best_val = value;
    let mut memory = LbfgsMemory::new(step0);
    let mut prev_x = None;
    let mut prev_pgrad = None;
    let mut final_projected_grad_norm = f64::INFINITY;
    let mut final_grad_matches_x = false;
    let mut best_grad: Option<Array1<f64>> = None;
    // Stall-recovery scale: each failed line search restarts the memory two
    // orders finer from the best point instead of abandoning the remaining
    // budget. The floor ties to machine precision at the incumbent scale.
    let mut stall_scale = step0;

    while n_evals < max_fevals && !crate::caller_stop::raised() {
        let grad = gradient.grad(x.view());
        n_grads += 1;
        if grad.len() != x.len() || grad.iter().any(|v| !v.is_finite()) {
            break;
        }
        let pgrad = projected_gradient(&x, &grad, low, high);
        final_projected_grad_norm = vector_norm(&pgrad);
        final_grad_matches_x = true;
        best_grad = Some(grad);
        if final_projected_grad_norm <= grad_tol {
            break;
        }
        if let (Some(px), Some(pg)) = (prev_x.take(), prev_pgrad.take()) {
            let s = &x - &px;
            let y = &pgrad - &pg;
            memory.push(s, y);
        }
        let mut accepted = false;
        let mut direction = active_descent_direction(&memory, &x, &pgrad, low, high);
        let mut fallback_attempted = false;
        loop {
            let directional_decrease = -pgrad.dot(&direction);
            if !directional_decrease.is_finite() || directional_decrease <= 0.0 {
                break;
            }

            let mut alpha = initial_line_search_step(&direction, low, high);
            let mut trials = 0usize;
            let max_trials = line_search_trial_limit(x.len());
            while n_evals < max_fevals
                && alpha > MIN_BACKTRACK_STEP
                && trials < max_trials
                && !crate::caller_stop::raised()
            {
                trials += 1;
                let trial = bounds.clip((&x + &(direction.mapv(|v| alpha * v))).view());
                if trial
                    .iter()
                    .zip(x.iter())
                    .all(|(a, b)| (*a - *b).abs() <= f64::EPSILON)
                {
                    alpha *= BACKTRACK_SHRINK;
                    continue;
                }
                let trial_value = obj.eval(trial.view());
                n_evals += 1;
                if trial_value.is_finite()
                    && trial_value
                        <= value - ARMIJO_SUFFICIENT_DECREASE * alpha * directional_decrease
                {
                    prev_x = Some(x.clone());
                    prev_pgrad = Some(pgrad.clone());
                    x = trial;
                    value = trial_value;
                    if trial_value < best_val {
                        best_val = trial_value;
                        best_pos = x.clone();
                    }
                    final_grad_matches_x = false;
                    accepted = true;
                    break;
                }
                // Quadratic interpolation on f(x + a p) from f, f', and the
                // rejected trial; the safeguarded minimizer replaces naive
                // halving and roughly doubles the accept rate per trial on
                // ill-conditioned valleys.
                if trial_value.is_finite() {
                    let denom = trial_value - value + alpha * directional_decrease;
                    if denom > 0.0 && denom.is_finite() {
                        let alpha_q = 0.5 * directional_decrease * alpha * alpha / denom;
                        alpha = alpha_q.clamp(0.1 * alpha, BACKTRACK_SHRINK * alpha);
                    } else {
                        alpha *= BACKTRACK_SHRINK;
                    }
                } else {
                    alpha *= BACKTRACK_SHRINK;
                }
            }
            if accepted || fallback_attempted {
                break;
            }
            let mut fallback = -&pgrad;
            apply_active_bounds(&mut fallback, &x, low, high);
            if fallback
                .iter()
                .zip(direction.iter())
                .all(|(a, b)| (*a - *b).abs() <= f64::EPSILON)
            {
                break;
            }
            memory.reset(step0);
            direction = fallback;
            fallback_attempted = true;
        }
        if !accepted {
            // Line search failed with budget remaining: restart two orders
            // finer from the best point instead of abandoning the polish.
            // Rebuilding the memory at the finer scale recovers curvature
            // pairs that cancellation destroyed at the coarse scale.
            stall_scale *= 1e-2;
            let x_scale = 1.0 + vector_norm(&best_pos);
            if stall_scale < rgsafemath_core::pow_certified(f64::EPSILON, 2.0 / 3.0) * x_scale {
                break;
            }
            memory.reset(stall_scale);
            x = best_pos.clone();
            value = best_val;
            prev_x = None;
            prev_pgrad = None;
            continue;
        }
    }

    if !final_grad_matches_x {
        n_grads += 1;
        let grad = gradient.grad(best_pos.view());
        if grad.len() == best_pos.len() && grad.iter().all(|v| v.is_finite()) {
            let pgrad = projected_gradient(&best_pos, &grad, low, high);
            final_projected_grad_norm = vector_norm(&pgrad);
            best_grad = Some(grad);
        } else {
            final_projected_grad_norm = f64::INFINITY;
            best_grad = None;
        }
    }
    let projected_stationary =
        final_projected_grad_norm.is_finite() && final_projected_grad_norm <= grad_tol;

    LocalPolishResult {
        best_pos,
        best_val,
        n_evals,
        n_grads,
        projected_grad_norm: final_projected_grad_norm,
        projected_stationary,
        best_grad,
    }
}

/// Refine low-discrepancy starts with bounded quasi-Newton polish.
#[allow(clippy::too_many_arguments)]
pub fn qmc_projected_gradient_polish<O, G>(
    obj: &O,
    gradient: &G,
    n_starts: usize,
    max_fevals_per_start: usize,
    seed: u64,
    step0: f64,
    grad_tol: f64,
    top_k: usize,
) -> QmcPolishResult
where
    O: Objective<f64>,
    G: Gradient<f64>,
{
    qmc_projected_gradient_polish_with_proposals(
        obj,
        gradient,
        n_starts,
        max_fevals_per_start,
        seed,
        step0,
        grad_tol,
        top_k,
        None,
    )
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn qmc_projected_gradient_polish_with_proposals<O, G>(
    obj: &O,
    gradient: &G,
    n_starts: usize,
    max_fevals_per_start: usize,
    seed: u64,
    step0: f64,
    grad_tol: f64,
    top_k: usize,
    prepare: Option<&dyn Fn(ndarray::ArrayView1<f64>, &mut Array1<f64>) -> bool>,
) -> QmcPolishResult
where
    O: Objective<f64>,
    G: Gradient<f64>,
{
    assert!(n_starts > 0, "n_starts must be positive");
    assert!(
        max_fevals_per_start > 0,
        "max_fevals_per_start must be positive"
    );

    let bounds = obj.bounds();
    let starts = eindir_core::boundary_anchored_low_discrepancy_points(
        bounds,
        n_starts,
        crate::runner::qmc_skip_from_seed(seed),
    );
    // Clip starts into a dense matrix, then batch-evaluate in parallel.
    let mut clipped = Array2::<f64>::zeros((n_starts, bounds.dims));
    for (i, start) in starts.outer_iter().enumerate() {
        let mut pos = bounds.clip(start);
        if let Some(prepare) = prepare {
            prepare(start, &mut pos);
        }
        clipped.row_mut(i).assign(&pos);
    }
    // Trait eval_batch: Python overrides for single-GIL / process-pool walkers;
    // native types may use Rayon in their own override. Never Rayon over
    // Python::attach here (GIL deadlock).
    let values = obj.eval_batch(clipped.view());
    let n_evals_screen = values.len();
    let mut screened: Vec<(f64, Array1<f64>)> = values
        .iter()
        .enumerate()
        .filter_map(|(i, &value)| {
            if value.is_finite() {
                Some((value, clipped.row(i).to_owned()))
            } else {
                None
            }
        })
        .collect();
    screened.sort_by(|left, right| left.0.total_cmp(&right.0));
    let (mut best_pos, mut best_val) = if let Some((v, p)) = screened.first() {
        (p.clone(), *v)
    } else {
        (bounds.clip(starts.row(0)), f64::INFINITY)
    };

    let polish_limit = if top_k == 0 {
        screened.len()
    } else {
        top_k.min(screened.len())
    };
    // Serial polish of top-k: Python gradients cannot run under Rayon (GIL).
    let mut n_evals = n_evals_screen;
    let mut n_grads = 0usize;
    let mut n_polished = 0usize;
    let mut polished_values = Vec::with_capacity(polish_limit);
    let mut polished_projected_grad_norms = Vec::with_capacity(polish_limit);
    let mut polished_stationary = Vec::with_capacity(polish_limit);
    for (_value, start) in screened.into_iter().take(polish_limit) {
        let result =
            projected_gradient_polish(obj, gradient, start, max_fevals_per_start, step0, grad_tol);
        n_evals += result.n_evals;
        n_grads += result.n_grads;
        n_polished += 1;
        polished_values.push(result.best_val);
        polished_projected_grad_norms.push(result.projected_grad_norm);
        polished_stationary.push(result.projected_stationary);
        if result.best_val.is_finite() && result.best_val < best_val {
            best_val = result.best_val;
            best_pos = result.best_pos;
        }
    }

    QmcPolishResult {
        best_pos,
        best_val,
        n_evals,
        n_grads,
        n_starts,
        n_polished,
        polished_values,
        polished_projected_grad_norms,
        polished_stationary,
    }
}

/// Run a QMC-initialized `best/1/bin` differential-evolution scout.
pub fn qmc_best1bin_scout<O>(
    obj: &O,
    max_evals: usize,
    seed: u64,
    population_size: usize,
    weight_min: f64,
    weight_span: f64,
    crossover_rate: f64,
) -> QmcPolishResult
where
    O: Objective<f64>,
{
    assert!(max_evals > 0, "max_evals must be positive");
    assert!(population_size >= 4, "population_size must be at least 4");
    assert!(
        max_evals >= population_size,
        "max_evals must cover the initial population"
    );
    assert!(
        weight_min.is_finite() && weight_min >= 0.0,
        "weight_min must be finite and non-negative"
    );
    assert!(
        weight_span.is_finite() && weight_span >= 0.0,
        "weight_span must be finite and non-negative"
    );
    assert!(
        crossover_rate.is_finite() && (0.0..=1.0).contains(&crossover_rate),
        "crossover_rate must be in [0, 1]"
    );

    let bounds = obj.bounds();
    let dim = bounds.dims;
    assert!(dim > 0, "objective dimension must be positive");
    let mut rng = StdRng::seed_from_u64(seed);
    let starts = eindir_core::shifted_low_discrepancy_points(
        bounds,
        population_size,
        crate::runner::qmc_skip_from_seed(seed),
        seed,
    );
    let mut population: Vec<Array1<f64>> = starts
        .outer_iter()
        .map(|point| bounds.clip(point))
        .collect();
    let mut values = Vec::with_capacity(population_size);
    let mut best_pos = population[0].clone();
    let mut best_val = f64::INFINITY;
    let mut n_evals = 0usize;

    for point in &population {
        let value = obj.eval(point.view());
        n_evals += 1;
        values.push(value);
        if value.is_finite() && value < best_val {
            best_val = value;
            best_pos = point.clone();
        }
    }

    while n_evals < max_evals && !crate::caller_stop::raised() {
        let weight = weight_min + weight_span * rng.random::<f64>();
        for slot in 0..population.len() {
            if n_evals >= max_evals {
                break;
            }
            let (left, right) = sample_two_indices_excluding(&mut rng, population.len(), slot);
            let mut mutant = best_pos.clone();
            for axis in 0..dim {
                mutant[axis] += weight * (population[left][axis] - population[right][axis]);
            }
            let forced_axis = rng.random_range(0..dim);
            let mut trial = population[slot].clone();
            for axis in 0..dim {
                if axis == forced_axis || rng.random::<f64>() < crossover_rate {
                    trial[axis] = mutant[axis];
                }
            }
            let trial = bounds.clip(trial.view());
            let value = obj.eval(trial.view());
            n_evals += 1;
            if value.is_finite() && (!values[slot].is_finite() || value < values[slot]) {
                population[slot] = trial.clone();
                values[slot] = value;
                if value < best_val {
                    best_val = value;
                    best_pos = trial;
                }
            }
        }
    }

    QmcPolishResult {
        best_pos,
        best_val,
        n_evals,
        n_grads: 0,
        n_starts: population_size,
        n_polished: 0,
        polished_values: Vec::new(),
        polished_projected_grad_norms: Vec::new(),
        polished_stationary: Vec::new(),
    }
}

/// Run bounded QMC-initialized generalized simulated annealing.
pub fn qmc_gsa_global_search<O>(
    obj: &O,
    max_evals: usize,
    seed: u64,
    n_chains: usize,
    t_init: f64,
    q_v: f64,
    q_a: f64,
) -> QmcPolishResult
where
    O: Objective<f64>,
{
    qmc_gsa_global_search_from(obj, max_evals, seed, n_chains, t_init, q_v, q_a, None)
}

/// [`qmc_gsa_global_search`] with `x0`, when supplied, in place of the first
/// chain's low-discrepancy start.
#[allow(clippy::too_many_arguments)]
pub fn qmc_gsa_global_search_from<O>(
    obj: &O,
    max_evals: usize,
    seed: u64,
    n_chains: usize,
    t_init: f64,
    q_v: f64,
    q_a: f64,
    x0: Option<ArrayView1<f64>>,
) -> QmcPolishResult
where
    O: Objective<f64>,
{
    qmc_gsa_global_search_with_proposals(obj, max_evals, seed, n_chains, t_init, q_v, q_a, x0, None)
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn qmc_gsa_global_search_with_proposals<O>(
    obj: &O,
    max_evals: usize,
    seed: u64,
    n_chains: usize,
    t_init: f64,
    q_v: f64,
    q_a: f64,
    x0: Option<ArrayView1<f64>>,
    prepare: Option<&dyn Fn(ndarray::ArrayView1<f64>, &mut Array1<f64>) -> bool>,
) -> QmcPolishResult
where
    O: Objective<f64>,
{
    assert!(max_evals > 0, "max_evals must be positive");
    assert!(n_chains > 0, "n_chains must be positive");
    assert!(
        t_init.is_finite() && t_init > 0.0,
        "t_init must be finite and positive"
    );
    assert!(
        q_v.is_finite() && q_v > 1.0 && q_v < 3.0,
        "q_v must lie in (1, 3)"
    );
    assert!(q_a.is_finite(), "q_a must be finite");

    let bounds = obj.bounds();
    let dim = bounds.dims;
    assert!(dim > 0, "objective dimension must be positive");
    let chain_count = n_chains.min(max_evals).max(1);
    let mut starts = eindir_core::shifted_low_discrepancy_points(
        bounds,
        chain_count,
        crate::runner::qmc_skip_from_seed(seed),
        seed,
    );
    if let Some(x0) = x0 {
        assert_eq!(x0.len(), dim, "x0 must have the objective's dimension");
        starts.row_mut(0).assign(&x0);
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let cooling = TsallisCool::new(t_init, q_v);
    let visit = Reflected::new(
        TsallisVisit::new(q_v),
        Bounds::new(Array1::zeros(dim), Array1::ones(dim), 0.0),
    );
    let accept = TsallisAccept::new(q_a);
    let mut units = Vec::with_capacity(chain_count);
    let mut values = Vec::with_capacity(chain_count);
    let mut best_pos = bounds.clip(starts.row(0));
    let mut best_val = f64::INFINITY;
    let mut n_evals = 0usize;

    for start in starts.outer_iter() {
        let mut pos = bounds.clip(start);
        if let Some(prepare) = prepare {
            prepare(start, &mut pos);
        }
        let unit = Array1::from_iter(
            (0..dim).map(|axis| unit_coordinate(pos[axis], bounds.low[axis], bounds.high[axis])),
        );
        let value = obj.eval(pos.view());
        n_evals += 1;
        if value.is_finite() && value < best_val {
            best_val = value;
            best_pos = pos.clone();
        }
        units.push(unit);
        values.push(value);
    }

    let refine_budget = max_evals / dim.saturating_add(1);
    let global_budget = chain_count.max(max_evals.saturating_sub(refine_budget));
    let mut epoch = 0usize;
    while n_evals < global_budget && !crate::caller_stop::raised() {
        let temp = cooling.temperature(epoch);
        for chain in 0..chain_count {
            if n_evals >= global_budget {
                break;
            }
            let mut proposal_unit = visit.propose(units[chain].view(), temp, &mut rng);
            let mut proposal_pos = unit_to_box(&proposal_unit, &bounds.low, &bounds.high);
            if let Some(prepare) = prepare {
                let anchor = unit_to_box(&units[chain], &bounds.low, &bounds.high);
                if prepare(anchor.view(), &mut proposal_pos) {
                    proposal_unit = Array1::from_iter((0..dim).map(|axis| {
                        unit_coordinate(proposal_pos[axis], bounds.low[axis], bounds.high[axis])
                    }));
                }
            }
            let proposal_val = obj.eval(proposal_pos.view());
            n_evals += 1;
            if proposal_val.is_finite() && proposal_val < best_val {
                best_val = proposal_val;
                best_pos = proposal_pos.clone();
            }
            let accepted = if !proposal_val.is_finite() {
                false
            } else if !values[chain].is_finite() {
                true
            } else {
                let probability = accept
                    .accept_prob(proposal_val - values[chain], temp)
                    .clamp(0.0, 1.0);
                rng.random::<f64>() < probability
            };
            if accepted {
                units[chain] = proposal_unit;
                values[chain] = proposal_val;
            }
        }
        epoch += 1;
    }
    if n_evals < max_evals && best_val.is_finite() {
        let trust_seed = seed
            .wrapping_add(max_evals as u64)
            .wrapping_add((dim * chain_count) as u64);
        let trust = qmc_trust_region_poll(
            obj,
            best_pos.clone(),
            max_evals - n_evals,
            trust_seed,
            0.0,
            dim.max(1),
            0,
        );
        n_evals += trust.n_evals;
        if trust.best_val.is_finite() && trust.best_val < best_val {
            best_val = trust.best_val;
            best_pos = trust.best_pos;
        }
    }

    QmcPolishResult {
        best_pos,
        best_val,
        n_evals,
        n_grads: 0,
        n_starts: chain_count,
        n_polished: 0,
        polished_values: Vec::new(),
        polished_projected_grad_norms: Vec::new(),
        polished_stationary: Vec::new(),
    }
}

/// Poll a local trust region with shifted low-discrepancy batches.
pub fn qmc_trust_region_poll<O>(
    obj: &O,
    center: Array1<f64>,
    max_evals: usize,
    seed: u64,
    radius_fraction: f64,
    n_levels: usize,
    points_per_level: usize,
) -> QmcPolishResult
where
    O: Objective<f64>,
{
    assert!(max_evals > 0, "max_evals must be positive");
    assert!(
        radius_fraction.is_finite() && radius_fraction >= 0.0,
        "radius_fraction must be finite and non-negative"
    );
    let bounds = obj.bounds();
    assert_eq!(
        center.len(),
        bounds.dims,
        "center dimension must match objective bounds"
    );

    let levels = n_levels.max(1);
    let dim_scale = (bounds.dims * bounds.dims).max(1) as f64;
    let base_radius_fraction = if radius_fraction > 0.0 {
        radius_fraction
    } else {
        1.0 / (TRUST_REGION_RADIUS_DIMENSION_SCALE * dim_scale)
    };
    let inferred_points_per_level = max_evals.saturating_sub(1).div_ceil(levels).max(1);
    let batch_size = if points_per_level == 0 {
        inferred_points_per_level
    } else {
        points_per_level
    };

    let mut n_evals = 0usize;
    let mut current_center = bounds.clip(center.view());
    let mut best_pos = current_center.clone();
    let mut best_val = obj.eval(best_pos.view());
    n_evals += 1;

    for level in 0..levels {
        if n_evals >= max_evals {
            break;
        }
        let scale = base_radius_fraction * 2.0_f64.powi(level as i32);
        let radius = Array1::from_iter(
            (0..bounds.dims).map(|axis| ((bounds.high[axis] - bounds.low[axis]) * scale).max(0.0)),
        );
        let remaining = max_evals - n_evals;
        let n_batch = batch_size.min(remaining);
        let line_probes_per_axis = (n_batch / bounds.dims.max(1)).max(1);
        let mut level_improved = false;
        for axis in 0..bounds.dims {
            for probe in 1..=line_probes_per_axis {
                if n_evals >= max_evals {
                    break;
                }
                let scalar = 2.0 * eindir_core::radical_inverse(probe as u64, 2) - 1.0;
                if scalar.abs() <= f64::EPSILON {
                    continue;
                }
                let mut trial = current_center.clone();
                trial[axis] += radius[axis] * scalar;
                let trial = bounds.clip(trial.view());
                let value = obj.eval(trial.view());
                n_evals += 1;
                if value.is_finite() && value < best_val {
                    best_val = value;
                    best_pos = trial;
                    current_center = best_pos.clone();
                    level_improved = true;
                }
            }
        }
        if n_evals >= max_evals {
            break;
        }
        let zoom_low = Array1::from_iter(
            (0..bounds.dims)
                .map(|axis| (current_center[axis] - radius[axis]).max(bounds.low[axis])),
        );
        let zoom_high = Array1::from_iter(
            (0..bounds.dims)
                .map(|axis| (current_center[axis] + radius[axis]).min(bounds.high[axis])),
        );
        let zoom_bounds = Bounds::new(zoom_low, zoom_high, bounds.slack);
        let replica_count = bounds.dims.min(n_batch).max(1);
        let points_per_replica = n_batch.div_ceil(replica_count).max(1);
        let mut direct_points = 0usize;
        for replica in 0..replica_count {
            if n_evals >= max_evals || direct_points >= n_batch {
                break;
            }
            let remaining_direct = n_batch - direct_points;
            let replica_batch = points_per_replica.min(remaining_direct);
            let level_seed = seed.wrapping_add((level * replica_count + replica) as u64);
            let points = eindir_core::shifted_low_discrepancy_points(
                &zoom_bounds,
                replica_batch,
                crate::runner::qmc_skip_from_seed(level_seed),
                level_seed,
            );
            for point in points.outer_iter() {
                direct_points += 1;
                let pos = bounds.clip(point);
                let value = obj.eval(pos.view());
                n_evals += 1;
                if value.is_finite() && value < best_val {
                    best_val = value;
                    best_pos = pos;
                    level_improved = true;
                }
                if n_evals >= max_evals {
                    break;
                }
                let reflected = bounds.clip((&current_center * 2.0 - point).view());
                let reflected_value = obj.eval(reflected.view());
                n_evals += 1;
                if reflected_value.is_finite() && reflected_value < best_val {
                    best_val = reflected_value;
                    best_pos = reflected;
                    level_improved = true;
                }
                if n_evals >= max_evals {
                    break;
                }
            }
        }
        if level_improved {
            current_center = best_pos.clone();
        }
    }

    QmcPolishResult {
        best_pos,
        best_val,
        n_evals,
        n_grads: 0,
        n_starts: n_evals,
        n_polished: 0,
        polished_values: Vec::new(),
        polished_projected_grad_norms: Vec::new(),
        polished_stationary: Vec::new(),
    }
}

/// Refine replicated shifted low-discrepancy starts with bounded polish.
#[allow(clippy::too_many_arguments)]
pub fn shifted_qmc_projected_gradient_polish<O, G>(
    obj: &O,
    gradient: &G,
    n_starts: usize,
    max_fevals_per_start: usize,
    seed: u64,
    n_replicates: usize,
    step0: f64,
    grad_tol: f64,
    top_k: usize,
) -> QmcPolishResult
where
    O: Objective<f64>,
    G: Gradient<f64>,
{
    assert!(n_starts > 0, "n_starts must be positive");
    assert!(
        max_fevals_per_start > 0,
        "max_fevals_per_start must be positive"
    );
    assert!(n_replicates > 0, "n_replicates must be positive");

    let bounds = obj.bounds();
    let mut best_pos = bounds.low.clone();
    let mut best_val = f64::INFINITY;
    let mut n_evals = 0usize;
    let mut n_grads = 0usize;
    let mut n_polished = 0usize;
    let mut polished_values = Vec::new();
    let mut polished_projected_grad_norms = Vec::new();
    let mut polished_stationary = Vec::new();

    for replica in 0..n_replicates {
        let replica_seed = seed.wrapping_add(replica as u64);
        let starts = eindir_core::shifted_low_discrepancy_points(
            bounds,
            n_starts,
            crate::runner::qmc_skip_from_seed(replica_seed),
            replica_seed,
        );
        let mut screened = Vec::with_capacity(n_starts);
        for start in starts.outer_iter() {
            let pos = bounds.clip(start);
            let value = obj.eval(pos.view());
            n_evals += 1;
            if value.is_finite() {
                if value < best_val {
                    best_val = value;
                    best_pos = pos.clone();
                }
                screened.push((value, pos));
            }
        }
        screened.sort_by(|left, right| left.0.total_cmp(&right.0));

        let polish_limit = if top_k == 0 {
            screened.len()
        } else {
            top_k.min(screened.len())
        };
        for (_value, start) in screened.into_iter().take(polish_limit) {
            let result = projected_gradient_polish(
                obj,
                gradient,
                start,
                max_fevals_per_start,
                step0,
                grad_tol,
            );
            n_evals += result.n_evals;
            n_grads += result.n_grads;
            n_polished += 1;
            polished_values.push(result.best_val);
            polished_projected_grad_norms.push(result.projected_grad_norm);
            polished_stationary.push(result.projected_stationary);
            if result.best_val.is_finite() && result.best_val < best_val {
                best_val = result.best_val;
                best_pos = result.best_pos;
            }
        }
    }

    QmcPolishResult {
        best_pos,
        best_val,
        n_evals,
        n_grads,
        n_starts: n_starts * n_replicates,
        n_polished,
        polished_values,
        polished_projected_grad_norms,
        polished_stationary,
    }
}

fn polish_settings(step0: f64, grad_tol: f64) -> Result<(), InputError> {
    input::positive("step0", step0)?;
    input::non_negative("grad_tol", grad_tol)
}

/// Checked form of [`projected_gradient_polish`]. `x0` is clipped onto the
/// box, and an axis with `low == high` keeps its value.
///
/// # Errors
///
/// [`InputError::Bounds`] for a box that is not finite or not ordered, and
/// [`InputError::Argument`] for an `x0` of the wrong length or not finite, no
/// `max_fevals`, a `step0` that is not finite and positive, or a `grad_tol`
/// that is not finite and non-negative.
pub fn try_projected_gradient_polish<O, G>(
    obj: &O,
    gradient: &G,
    x0: Array1<f64>,
    max_fevals: usize,
    step0: f64,
    grad_tol: f64,
) -> Result<LocalPolishResult, InputError>
where
    O: Objective<f64>,
    G: Gradient<f64>,
{
    let bounds = obj.bounds();
    input::search_box_with_fixed_axes(bounds)?;
    input::start("x0", x0.view(), bounds)?;
    input::at_least("max_fevals", max_fevals, 1)?;
    polish_settings(step0, grad_tol)?;
    Ok(projected_gradient_polish(
        obj, gradient, x0, max_fevals, step0, grad_tol,
    ))
}

/// Numbers held by `n` screened starts: the design, its clipped copy, the
/// values, and each kept point with its value.
fn screening_size(n: usize, dim: usize) -> Option<usize> {
    n.checked_mul(dim.checked_mul(3)?.checked_add(8)?)
}

/// Checked form of [`qmc_projected_gradient_polish`]. An axis with
/// `low == high` keeps its value.
///
/// # Errors
///
/// [`InputError::Bounds`] for a box that is not finite or not ordered,
/// [`InputError::Argument`] for no `n_starts` or `max_fevals_per_start`, a
/// `step0` that is not finite and positive, or a `grad_tol` that is not
/// finite and non-negative, and [`InputError::Memory`] for more starts than
/// the allocator can hold.
#[allow(clippy::too_many_arguments)]
pub fn try_qmc_projected_gradient_polish<O, G>(
    obj: &O,
    gradient: &G,
    n_starts: usize,
    max_fevals_per_start: usize,
    seed: u64,
    step0: f64,
    grad_tol: f64,
    top_k: usize,
) -> Result<QmcPolishResult, InputError>
where
    O: Objective<f64>,
    G: Gradient<f64>,
{
    let bounds = obj.bounds();
    input::search_box_with_fixed_axes(bounds)?;
    input::at_least("n_starts", n_starts, 1)?;
    input::at_least("max_fevals_per_start", max_fevals_per_start, 1)?;
    polish_settings(step0, grad_tol)?;
    input::reserve(
        &format!("n_starts = {n_starts} starts"),
        screening_size(n_starts, bounds.dims),
    )?;
    Ok(qmc_projected_gradient_polish(
        obj,
        gradient,
        n_starts,
        max_fevals_per_start,
        seed,
        step0,
        grad_tol,
        top_k,
    ))
}

/// Checked form of [`qmc_best1bin_scout`]. An axis with `low == high` keeps
/// its value.
///
/// # Errors
///
/// [`InputError::Bounds`] for a box that is not finite or not ordered.
/// [`InputError::Argument`] for a `population_size` below 4, `max_evals`
/// below `population_size`, a `weight_min` or `weight_span` that is not
/// finite and non-negative or whose sum is not finite, or a `crossover_rate`
/// outside [0, 1]. [`InputError::Memory`] for a population that the allocator
/// cannot hold.
pub fn try_qmc_best1bin_scout<O>(
    obj: &O,
    max_evals: usize,
    seed: u64,
    population_size: usize,
    weight_min: f64,
    weight_span: f64,
    crossover_rate: f64,
) -> Result<QmcPolishResult, InputError>
where
    O: Objective<f64>,
{
    let bounds = obj.bounds();
    input::search_box_with_fixed_axes(bounds)?;
    input::at_least("max_evals", max_evals, 1)?;
    input::at_least("population_size", population_size, 4)?;
    if max_evals < population_size {
        return Err(input::argument(format!(
            "max_evals must cover the initial population (got {max_evals} for {population_size})"
        )));
    }
    input::non_negative("weight_min", weight_min)?;
    input::non_negative("weight_span", weight_span)?;
    input::finite("weight_min + weight_span", weight_min + weight_span)?;
    input::fraction("crossover_rate", crossover_rate)?;
    input::reserve(
        &format!("a population of {population_size}"),
        screening_size(population_size, bounds.dims),
    )?;
    Ok(qmc_best1bin_scout(
        obj,
        max_evals,
        seed,
        population_size,
        weight_min,
        weight_span,
        crossover_rate,
    ))
}

/// Checked form of [`qmc_gsa_global_search`].
///
/// # Errors
///
/// As [`try_qmc_gsa_global_search_from`].
pub fn try_qmc_gsa_global_search<O>(
    obj: &O,
    max_evals: usize,
    seed: u64,
    n_chains: usize,
    t_init: f64,
    q_v: f64,
    q_a: f64,
) -> Result<QmcPolishResult, InputError>
where
    O: Objective<f64>,
{
    try_qmc_gsa_global_search_from(obj, max_evals, seed, n_chains, t_init, q_v, q_a, None)
}

/// Checked form of [`qmc_gsa_global_search_from`].
///
/// # Errors
///
/// [`InputError::Bounds`] unless the box is finite with `low < high` on each
/// axis. [`InputError::Argument`] for no `max_evals` or `n_chains`, a
/// `t_init` that is not finite and positive, a `q_v` outside (1, 3), a `q_a`
/// that is not finite, or an `x0` of the wrong length, not finite or outside
/// the box. [`InputError::Memory`] for chains, or a last poll of the trust
/// region, that the allocator cannot hold.
#[allow(clippy::too_many_arguments)]
pub fn try_qmc_gsa_global_search_from<O>(
    obj: &O,
    max_evals: usize,
    seed: u64,
    n_chains: usize,
    t_init: f64,
    q_v: f64,
    q_a: f64,
    x0: Option<ArrayView1<f64>>,
) -> Result<QmcPolishResult, InputError>
where
    O: Objective<f64>,
{
    let bounds = obj.bounds();
    input::search_box(bounds)?;
    input::at_least("max_evals", max_evals, 1)?;
    input::at_least("n_chains", n_chains, 1)?;
    input::positive("t_init", t_init)?;
    input::visiting_index(q_v)?;
    input::finite("q_a", q_a)?;
    if let Some(x0) = x0 {
        input::start_inside("x0", x0, bounds)?;
    }
    let chains = n_chains.min(max_evals);
    input::reserve(
        &format!("n_chains = {n_chains} chains"),
        screening_size(chains, bounds.dims),
    )?;
    reserve_poll(
        bounds.dims,
        max_evals / bounds.dims.saturating_add(1),
        bounds.dims,
        0,
    )?;
    Ok(qmc_gsa_global_search_from(
        obj, max_evals, seed, n_chains, t_init, q_v, q_a, x0,
    ))
}

/// Ask for the largest batch of points that a poll of the trust region draws.
fn reserve_poll(
    dim: usize,
    max_evals: usize,
    n_levels: usize,
    points_per_level: usize,
) -> Result<(), InputError> {
    let remaining = max_evals.saturating_sub(1);
    let batch = if points_per_level == 0 {
        remaining.div_ceil(n_levels.max(1)).max(1)
    } else {
        points_per_level
    }
    .min(remaining);
    let replicas = dim.min(batch).max(1);
    input::reserve(
        &format!("a poll of {batch} points per level"),
        batch.div_ceil(replicas).checked_mul(dim),
    )
}

/// Checked form of [`qmc_trust_region_poll`]. `center` is clipped onto the
/// box, and an axis with `low == high` keeps its value.
///
/// # Errors
///
/// [`InputError::Bounds`] for a box that is not finite or not ordered,
/// [`InputError::Argument`] for a `center` of the wrong length or not finite,
/// no `max_evals` or `n_levels`, or a `radius_fraction` that is not finite
/// and non-negative, and [`InputError::Memory`] for a batch that the
/// allocator cannot hold.
pub fn try_qmc_trust_region_poll<O>(
    obj: &O,
    center: Array1<f64>,
    max_evals: usize,
    seed: u64,
    radius_fraction: f64,
    n_levels: usize,
    points_per_level: usize,
) -> Result<QmcPolishResult, InputError>
where
    O: Objective<f64>,
{
    let bounds = obj.bounds();
    input::search_box_with_fixed_axes(bounds)?;
    input::start("center", center.view(), bounds)?;
    input::at_least("max_evals", max_evals, 1)?;
    input::non_negative("radius_fraction", radius_fraction)?;
    input::at_least("n_levels", n_levels, 1)?;
    reserve_poll(bounds.dims, max_evals, n_levels, points_per_level)?;
    Ok(qmc_trust_region_poll(
        obj,
        center,
        max_evals,
        seed,
        radius_fraction,
        n_levels,
        points_per_level,
    ))
}

/// Checked form of [`shifted_qmc_projected_gradient_polish`]. An axis with
/// `low == high` keeps its value.
///
/// # Errors
///
/// As [`try_qmc_projected_gradient_polish`], and [`InputError::Argument`] for
/// no `n_replicates`.
#[allow(clippy::too_many_arguments)]
pub fn try_shifted_qmc_projected_gradient_polish<O, G>(
    obj: &O,
    gradient: &G,
    n_starts: usize,
    max_fevals_per_start: usize,
    seed: u64,
    n_replicates: usize,
    step0: f64,
    grad_tol: f64,
    top_k: usize,
) -> Result<QmcPolishResult, InputError>
where
    O: Objective<f64>,
    G: Gradient<f64>,
{
    /// A value, a gradient norm and a flag for each polished start.
    const RESULT: usize = 3;
    let bounds = obj.bounds();
    input::search_box_with_fixed_axes(bounds)?;
    input::at_least("n_starts", n_starts, 1)?;
    input::at_least("max_fevals_per_start", max_fevals_per_start, 1)?;
    input::at_least("n_replicates", n_replicates, 1)?;
    polish_settings(step0, grad_tol)?;
    input::reserve(
        &format!("n_starts = {n_starts} starts"),
        screening_size(n_starts, bounds.dims),
    )?;
    let polished = if top_k == 0 {
        n_starts
    } else {
        top_k.min(n_starts)
    };
    input::reserve(
        &format!("n_starts = {n_starts} times n_replicates = {n_replicates}"),
        n_starts
            .checked_mul(n_replicates)
            .and_then(|_| polished.checked_mul(n_replicates)?.checked_mul(RESULT)),
    )?;
    Ok(shifted_qmc_projected_gradient_polish(
        obj,
        gradient,
        n_starts,
        max_fevals_per_start,
        seed,
        n_replicates,
        step0,
        grad_tol,
        top_k,
    ))
}
