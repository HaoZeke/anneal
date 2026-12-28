//! Limited-memory quasi-Newton relaxation whose curvature can survive between calls.
//!
//! The solver is [`rgmin::Lbfgs`]: L-BFGS two-loop recursion
//! (Nocedal-Wright 7.4, scaling 7.20) with the strong Wolfe conditions
//! (algorithms 3.5 and 3.6). This type is the hopping-chain handle: it
//! keeps the pair history across relaxations, exposes `forget` when the
//! structure changes, and offers a watch hook for screening predictors.
//!
//! # Measured status
//!
//! `examples/warm_quench_lj.rs` relaxes a 75-point Lennard-Jones cluster 400
//! times from perturbed minima, with overlapping pairs repaired first:
//!
//! | arm  | evals per relaxation | largest gradient left |
//! |------|----------------------|-----------------------|
//! | cold | 396.1                | 2.9e-5                |
//! | warm | 473.6                | 2.1                   |
//!
//! With an earlier release of the solver the cold arm took 386 evaluations,
//! against 273 for SciPy's L-BFGS-B on the same protocol.
//!
//! # Carried curvature does not pay on a cluster
//!
//! A relaxation that ends on a failed line search discards the memory, so 151
//! of the 400 warm starts held curvature. They took 90993 evaluations, against
//! 59974 from a cold start, with a median ratio of 1.04. Eight of them did not
//! converge and account for 28148 of the 31019 additional evaluations: the
//! pairs of the old minimum do not describe the perturbed cluster, so the first
//! step, up to 194 pair diameters over all coordinates, tears it apart. The
//! hopping drivers therefore start every relaxation cold, with a new handle or
//! after [`WarmLbfgs::forget`](crate::methods::warm_lbfgs::WarmLbfgs::forget). On a quadratic surface, where the curvature is
//! the same everywhere, carrying it saves evaluations.
//!
//! Two facts from building it do transfer. Backtracking that enforces only
//! sufficient decrease produces curvature pairs describing curvature never
//! measured, and since every direction is built from the stored pairs, one bad
//! pair degrades the whole memory: with Armijo alone, carrying curvature took
//! 1.8 times as many evaluations as discarding it, with the strong Wolfe
//! conditions 1.2 times. And a relaxation benchmark has to check the final
//! gradient, since an unrepaired overlap returns a gradient near 1e13 that no
//! line search recovers from, making a cost comparison count failures instead
//! of work.
//!
//! # Refused evaluations
//!
//! An engine that refuses a geometry, such as an SCF that does not
//! converge, answers with a non-finite value or gradient. The line search
//! takes that for a step that is too long and bisects back towards the
//! accepted one. A refused start has no accepted step to return to and ends
//! that relaxation at `+inf`. [`WarmLbfgs::refused`](crate::methods::warm_lbfgs::WarmLbfgs::refused) counts such answers.
//!
//! The zoom may keep bisecting, and where the engine fails beside the
//! accepted step as well every probe is a call it refuses.
//! [`WarmLbfgs::refusal_spacing`](crate::methods::warm_lbfgs::WarmLbfgs::refusal_spacing) ends that line search instead, at the
//! accepted step, once the next probe lies that close to a refused probe
//! just before it.
//!
//! # Step length
//!
//! `rgmin` takes the capped step of the eOn client unless a caller selects
//! the line search. Its cap is 0.2 per atom in the unit of the coordinates:
//! a fifth of an Angstrom on one surface, a fifth of the pair diameter on a
//! reduced Lennard-Jones one, and no length at all on a surface without
//! atoms. The strong Wolfe search takes the length of a step from the
//! surface, so every relaxation of this crate starts from `wolfe_lbfgs`.

use crate::error::InputError;
use crate::input;
use crate::methods::cluster_hopping::covalent_radius;
use ndarray::{Array1, ArrayView1};
use rgmin::{Control, GradNorm, Lbfgs, LineSearch, Method, PathSettings, SolverIdentity, StopNorm};

/// A cold [`Lbfgs`] with the strong Wolfe search, which stops once `norm` of
/// the gradient is below `gtol`.
pub(crate) fn wolfe_lbfgs(gtol: f64, norm: GradNorm) -> Lbfgs {
    Lbfgs::builder().tolerance(gtol).norm(norm).wolfe().build()
}

/// Stands between the caller's objective and the solver.
struct Refusals<F> {
    fg: F,
    refused: usize,
    spacing: f64,
    last_refused: Option<Array1<f64>>,
}

/// The method and the settings of a run of `solver` over at most `steps`
/// steps, in the form a record of the point it finds stores them.
pub(crate) fn lbfgs_identity(solver: &Lbfgs, steps: usize) -> SolverIdentity {
    let control = Control::default()
        .with_maxiter(steps)
        .with_gtol(solver.gtol)
        .with_stop_norm(match solver.norm {
            GradNorm::Euclidean => StopNorm::Two,
            GradNorm::Infinity => StopNorm::Inf,
        });
    let search = LineSearch::wolfe(solver.armijo, solver.curvature, solver.max_line_evals);
    SolverIdentity::new(
        Method::lbfgs_with_memory(solver.max_pairs),
        PathSettings::from_control(control).with_linesearch(search),
    )
}

impl<F> Refusals<F>
where
    F: FnMut(ArrayView1<f64>) -> Option<(f64, Array1<f64>)>,
{
    fn new(fg: F, spacing: f64) -> Self {
        Self {
            fg,
            refused: 0,
            spacing,
            last_refused: None,
        }
    }

    fn eval(&mut self, x: ArrayView1<f64>) -> Option<(f64, Array1<f64>)> {
        if let Some(last) = &self.last_refused
            && x.iter()
                .zip(last.iter())
                .all(|(a, b)| (a - b).abs() < self.spacing)
        {
            return None;
        }
        let (f, g) = (self.fg)(x)?;
        if f.is_finite() && g.iter().all(|v| v.is_finite()) {
            self.last_refused = None;
            return Some((f, g));
        }
        self.refused += 1;
        if self.spacing > 0.0 {
            self.last_refused = Some(x.to_owned());
        }
        Some((f, g))
    }
}

/// L-BFGS with memory that persists across relaxations.
///
/// Delegates the two-loop map and strong Wolfe search to
/// [`rgmin::Lbfgs`]. Public fields are copied onto the inner
/// solver at the start of each [`WarmLbfgs::minimize`] call.
pub struct WarmLbfgs {
    inner: Lbfgs,
    /// Declared bonds the trial steps must not stretch past.
    ///
    /// Unset, the relaxation is [`rgmin::Lbfgs`] unchanged. Set, an empty
    /// memory still opens along the steepest direction, and the trial is
    /// the longest fraction of that step that leaves every declared bond
    /// inside its bond check.
    bonds: Option<BondLimit>,
    /// Pairs retained; the usual choice is between five and ten.
    pub max_pairs: usize,
    /// Gradient infinity norm below which a relaxation is converged.
    pub gtol: f64,
    /// Armijo sufficient-decrease constant, `c1` in the Wolfe conditions.
    pub armijo: f64,
    /// Curvature constant, `c2`. The usual choice for quasi-Newton is 0.9.
    pub curvature: f64,
    /// Line-search evaluations attempted before the direction is abandoned.
    pub max_line_evals: usize,
    /// A probe whose every coordinate lies within this of the probe before
    /// it, when that one was refused, is not asked: the line search ends at
    /// its accepted step, as [`rgmin::Lbfgs`] ends it when the budget is
    /// spent. In the objective's length unit; zero, the default, asks every
    /// probe.
    pub refusal_spacing: f64,
    refused: usize,
}

impl Default for WarmLbfgs {
    fn default() -> Self {
        Self {
            inner: wolfe_lbfgs(1e-6, GradNorm::Infinity),
            bonds: None,
            max_pairs: 8,
            gtol: 1e-6,
            armijo: 1e-4,
            curvature: 0.9,
            max_line_evals: 20,
            refusal_spacing: 0.0,
            refused: 0,
        }
    }
}

impl WarmLbfgs {
    fn sync(&mut self) {
        self.inner.max_pairs = self.max_pairs;
        self.inner.gtol = self.gtol;
        self.inner.armijo = self.armijo;
        self.inner.curvature = self.curvature;
        self.inner.max_line_evals = self.max_line_evals;
        self.inner.norm = GradNorm::Infinity;
        self.inner.trim();
    }

    /// Discards the stored curvature.
    ///
    /// Called when the chain moves somewhere structurally different, where the
    /// retained pairs describe a Hessian that no longer applies.
    pub fn forget(&mut self) {
        self.inner.forget();
    }

    /// Pairs currently held.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// True when no curvature is stored.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Two-loop direction \(d=-Hg\) on the stored pairs.
    pub fn two_loop(&self, g: ArrayView1<f64>) -> Array1<f64> {
        self.inner.two_loop(g)
    }

    /// Store one accepted curvature pair.
    pub fn record_pair(&mut self, s: Array1<f64>, y: Array1<f64>) {
        self.inner.record(s, y);
    }

    /// Keep each declared bond inside `tolerance` times its covalent radii.
    ///
    /// The tolerance and the radii are the caller's bond check. A step that
    /// already fits is not shortened. No bond information leaves the
    /// relaxation on the solver's own line search.
    pub(crate) fn keep_declared_bonds(
        &mut self,
        species: &[u32],
        groups: &[Vec<usize>],
        tolerance: f64,
    ) {
        self.bonds = Some(BondLimit {
            species: species.to_vec(),
            groups: groups.to_vec(),
            tolerance,
        });
    }

    /// Drop a bond limit installed by [`Self::keep_declared_bonds`].
    pub(crate) fn clear_bond_limit(&mut self) {
        self.bonds = None;
    }

    /// Evaluations answered with a non-finite value or gradient, over every
    /// relaxation this handle has run.
    pub fn refused(&self) -> usize {
        self.refused
    }

    /// Relaxes `x0`, calling `fg` for value and gradient.
    ///
    /// `fg` returns `None` when the caller's budget is spent, which ends the
    /// relaxation where it stands. A non-finite value or gradient is a
    /// refused evaluation: the line search backtracks from it, and a refused
    /// start returns `+inf` at `x0`. Returns the value, the point, and the
    /// number of evaluations used.
    pub fn minimize<F>(
        &mut self,
        x0: ArrayView1<f64>,
        max_iter: usize,
        fg: F,
    ) -> (f64, Array1<f64>, usize)
    where
        F: FnMut(ArrayView1<f64>) -> Option<(f64, Array1<f64>)>,
    {
        self.minimize_watched(x0, max_iter, fg, |_, _| true)
    }

    /// Checked form of [`Self::minimize`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] unless [`Self::gtol`] is finite and positive
    /// and `x0` is finite.
    pub fn try_minimize<F>(
        &mut self,
        x0: ArrayView1<f64>,
        max_iter: usize,
        fg: F,
    ) -> Result<(f64, Array1<f64>, usize), InputError>
    where
        F: FnMut(ArrayView1<f64>) -> Option<(f64, Array1<f64>)>,
    {
        input::positive("gtol", self.gtol)?;
        input::finite_values("x0", x0)?;
        Ok(self.minimize(x0, max_iter, fg))
    }

    /// Relaxes `x0`, consulting `recognise` at each accepted iterate.
    ///
    /// The warm layer's face of [`rgmin::Lbfgs::minimize_recognized`]:
    /// a recogniser that certifies where this descent ends -- a minimum
    /// already on file whose catchment the iterate has entered -- ends the
    /// relaxation with the stand-in and refunds the rest of the descent.
    /// The flag separates refunded descents from completed ones, which is
    /// what an auditing caller needs to estimate its recogniser's error
    /// rate against the budget `Hop.refund_with_errors` prices.
    pub fn minimize_recognized<F, R>(
        &mut self,
        x0: ArrayView1<f64>,
        max_iter: usize,
        fg: F,
        recognise: R,
    ) -> (f64, Array1<f64>, usize, bool)
    where
        F: FnMut(ArrayView1<f64>) -> Option<(f64, Array1<f64>)>,
        R: FnMut(usize, f64, ArrayView1<f64>) -> Option<(f64, Array1<f64>)>,
    {
        self.sync();
        let mut guard = Refusals::new(fg, self.refusal_spacing);
        let out = if let Some(bonds) = self.bonds.clone() {
            let mut recognise = recognise;
            self.descend_within_bonds(
                x0,
                max_iter,
                |v| guard.eval(v),
                |it, f, x| Some(recognise(it, f, x)),
                &bonds,
            )
        } else {
            self.inner
                .minimize_recognized(x0, max_iter, |v| guard.eval(v), recognise)
        };
        self.refused += guard.refused;
        out
    }

    /// Relaxes `x0`, offering each accepted iterate to `watch`.
    ///
    /// `watch` receives the iteration index and the value at that iterate;
    /// returning `false` ends the relaxation at that accepted point. The hook
    /// does not interrupt a line search, so the returned coordinates and value
    /// remain consistent. `fg` returns `None` when its budget is exhausted.
    pub fn minimize_watched<F, W>(
        &mut self,
        x0: ArrayView1<f64>,
        max_iter: usize,
        fg: F,
        watch: W,
    ) -> (f64, Array1<f64>, usize)
    where
        F: FnMut(ArrayView1<f64>) -> Option<(f64, Array1<f64>)>,
        W: FnMut(usize, f64) -> bool,
    {
        self.sync();
        let mut guard = Refusals::new(fg, self.refusal_spacing);
        let out = if let Some(bonds) = self.bonds.clone() {
            let mut watch = watch;
            let (f, x, evals, _) = self.descend_within_bonds(
                x0,
                max_iter,
                |v| guard.eval(v),
                |it, f, _x| watch(it, f).then_some(None),
                &bonds,
            );
            (f, x, evals)
        } else {
            self.inner
                .minimize_watched(x0, max_iter, |v| guard.eval(v), watch)
        };
        self.refused += guard.refused;
        out
    }

    /// The same loop as [`rgmin::Lbfgs::minimize_watched`], with every
    /// trial held inside the bond check.
    ///
    /// An empty memory takes `min(1, 1/||g||)` along `-g`. That length is
    /// one coordinate unit whenever the gradient is longer than one, which
    /// stretches a covalent bond past the check before any curvature exists
    /// to size the step. The trial here is that same direction, shortened
    /// to the largest factor that leaves every currently bonded pair at or
    /// inside the check. A direction that never reaches the check keeps the
    /// factor the solver would have used.
    fn descend_within_bonds<F, R>(
        &mut self,
        x0: ArrayView1<f64>,
        max_iter: usize,
        mut fg: F,
        mut recognise: R,
        bonds: &BondLimit,
    ) -> (f64, Array1<f64>, usize, bool)
    where
        F: FnMut(ArrayView1<f64>) -> Option<(f64, Array1<f64>)>,
        R: FnMut(usize, f64, ArrayView1<f64>) -> Option<Option<(f64, Array1<f64>)>>,
    {
        let mut x = x0.to_owned();
        let mut evals = 0usize;
        let (mut f, mut g) = match fg(x.view()) {
            Some(v) => v,
            None => return (f64::INFINITY, x, evals, false),
        };
        evals += 1;
        if g.len() != x.len() || !finite_pair(f, g.view()) {
            return (f64::INFINITY, x, evals, false);
        }
        let mut stalled = false;
        for it in 0..max_iter {
            if g.len() != x.len() {
                break;
            }
            match recognise(it, f, x.view()) {
                None => break,
                Some(Some((f_known, x_known))) => return (f_known, x_known, evals, true),
                Some(None) => {}
            }
            if stalled || gradient_norm(self.inner.norm, &g) < self.inner.gtol {
                break;
            }
            let f_old = f;
            let d = self.inner.two_loop(g.view());
            let slope = rgmin::vecops::dot(d.view(), g.view());
            if !slope.is_finite() && self.inner.is_empty() {
                break;
            }
            if slope >= 0.0 || !slope.is_finite() {
                self.inner.forget();
                continue;
            }
            let a_max = max_bond_alpha(x.view(), d.view(), bonds);
            let (outcome, used) = line_search_capped(
                &mut self.inner,
                &mut x,
                &mut f,
                &mut g,
                &d,
                slope,
                &mut fg,
                a_max,
            );
            evals += used;
            match outcome {
                CappedStep::Accepted => {
                    stalled = self.inner.ftol > 0.0
                        && f_old - f <= self.inner.ftol * f_old.abs().max(f.abs()).max(1.0);
                }
                CappedStep::RoundingBlocked => break,
                CappedStep::Failed if self.inner.is_empty() => break,
                CappedStep::Failed => self.inner.forget(),
            }
        }
        (f, x, evals, false)
    }
}

/// Species, declared groups, and the bond-check factor `tolerance`.
#[derive(Clone, Debug)]
struct BondLimit {
    species: Vec<u32>,
    groups: Vec<Vec<usize>>,
    tolerance: f64,
}

fn gradient_norm(norm: GradNorm, g: &Array1<f64>) -> f64 {
    match norm {
        GradNorm::Euclidean => {
            if g.iter().any(|v| !v.is_finite()) {
                return f64::INFINITY;
            }
            l2(g)
        }
        GradNorm::Infinity => {
            let mut peak = 0.0_f64;
            for v in g.iter() {
                if !v.is_finite() {
                    return f64::INFINITY;
                }
                peak = peak.max(v.abs());
            }
            peak
        }
    }
}

fn l2(g: &Array1<f64>) -> f64 {
    g.iter().fold(0.0_f64, |acc, v| acc + v * v).sqrt()
}

/// Largest `alpha` for which `x + alpha * direction` keeps every declared
/// bond inside the check. Infinite when the direction does not stretch one.
fn max_bond_alpha(x: ArrayView1<f64>, direction: ArrayView1<f64>, bonds: &BondLimit) -> f64 {
    let n = bonds.species.len();
    if !(bonds.tolerance > 0.0) || x.len() != 3 * n || direction.len() != x.len() {
        return f64::INFINITY;
    }
    let mut cap = f64::INFINITY;
    for atoms in &bonds.groups {
        if atoms.len() < 2 {
            continue;
        }
        for (left, &a) in atoms.iter().enumerate() {
            if a >= n {
                continue;
            }
            for &b in atoms.iter().skip(left + 1) {
                if b >= n || a == b {
                    continue;
                }
                let reach = bonds.tolerance
                    * (covalent_radius(bonds.species[a]) + covalent_radius(bonds.species[b]));
                if !(reach > 0.0) {
                    continue;
                }
                let mut separated = [0.0; 3];
                let mut relative = [0.0; 3];
                for axis in 0..3 {
                    separated[axis] = x[3 * b + axis] - x[3 * a + axis];
                    relative[axis] = direction[3 * b + axis] - direction[3 * a + axis];
                }
                let step = alpha_until_reach(separated, relative, reach);
                if step < cap {
                    cap = step;
                }
            }
        }
    }
    cap
}

/// Largest nonnegative scale at which `||v + s w||` is still at most `limit`.
///
/// Infinite when `s = 0` is already past the limit, or when the ray never
/// reaches it. The closed form is the positive root of that quadratic. A
/// root that rounds past the limit is walked back by bisection onto the
/// legal side of the same comparison.
fn alpha_until_reach(v: [f64; 3], w: [f64; 3], limit: f64) -> f64 {
    let distance = |scale: f64| -> f64 {
        let mut square = 0.0;
        for axis in 0..3 {
            let delta = v[axis] + scale * w[axis];
            square += delta * delta;
        }
        square.sqrt()
    };
    if distance(0.0) > limit {
        return f64::INFINITY;
    }
    let vv = v.iter().map(|c| c * c).sum::<f64>();
    let ww = w.iter().map(|c| c * c).sum::<f64>();
    let vw = v
        .iter()
        .zip(w)
        .map(|(left, right)| left * right)
        .sum::<f64>();
    let limit2 = limit * limit;
    let root = if ww == 0.0 {
        if vw <= 0.0 {
            f64::INFINITY
        } else {
            (limit2 - vv) / (2.0 * vw)
        }
    } else {
        let linear = 2.0 * vw;
        let constant = vv - limit2;
        let disc = linear * linear - 4.0 * ww * constant;
        if disc < 0.0 || constant > 0.0 {
            f64::INFINITY
        } else {
            (-linear + disc.sqrt()) / (2.0 * ww)
        }
    };
    if !root.is_finite() || root < 0.0 {
        return f64::INFINITY;
    }
    if distance(root) <= limit {
        return root;
    }
    let mut lo = 0.0;
    let mut hi = root;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if distance(mid) <= limit {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

fn finite_pair(f: f64, g: ArrayView1<f64>) -> bool {
    f.is_finite() && g.iter().all(|v| v.is_finite())
}

fn probed(f: f64, d: &Array1<f64>, g: &Array1<f64>) -> (f64, f64) {
    if g.len() == d.len() && finite_pair(f, g.view()) {
        (f, rgmin::vecops::dot(d.view(), g.view()))
    } else {
        (f64::INFINITY, f64::NAN)
    }
}

enum CappedStep {
    Accepted,
    RoundingBlocked,
    Failed,
}

fn cubic_min(a: f64, fa: f64, da: f64, b: f64, fb: f64, db: f64) -> Option<f64> {
    let w = b - a;
    if w == 0.0 || ![a, fa, da, b, fb, db, w].iter().all(|v| v.is_finite()) {
        return None;
    }
    let theta = 3.0 * (fa - fb) / w + da + db;
    let s = theta.abs().max(da.abs()).max(db.abs());
    if s.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || !s.is_finite() {
        return None;
    }
    let disc = (theta / s) * (theta / s) - (da / s) * (db / s);
    if disc.is_nan() || disc < 0.0 {
        return None;
    }
    let mut gamma = s * disc.sqrt();
    if w < 0.0 {
        gamma = -gamma;
    }
    let p = (gamma - da) + theta;
    let q = ((gamma - da) + gamma) + db;
    if q == 0.0 {
        return None;
    }
    let t = a + (p / q) * w;
    t.is_finite().then_some(t)
}

fn zoom_trial(lo: f64, f_lo: f64, slope_lo: f64, hi: f64, f_hi: f64, slope_hi: f64) -> f64 {
    let width = hi - lo;
    let mut trial = lo + 0.5 * width;
    let scale = 1.0 + f_lo.abs() + slope_lo.abs() * width.abs();
    let model_holds = f_hi.is_finite() && (f_hi - f_lo).abs() <= 1e3 * scale;
    if !model_holds {
        return trial;
    }
    if slope_hi.is_finite() {
        let d1 = slope_lo + slope_hi - 3.0 * (f_lo - f_hi) / (lo - hi);
        let disc = d1 * d1 - slope_lo * slope_hi;
        let terms = d1.abs().max(slope_lo.abs()).max(slope_hi.abs());
        if disc.is_finite() && terms > 1e-140 {
            if disc >= 0.0 && (lo - hi).abs() > 1e-16 {
                let d2 = (hi - lo).signum() * disc.sqrt();
                let denom = slope_hi - slope_lo + 2.0 * d2;
                let level = slope_lo.abs().max(slope_hi.abs()).max(d2.abs());
                if denom.abs() > 1e-16 * level {
                    let q = hi - (hi - lo) * (slope_hi + d2 - d1) / denom;
                    if (q - lo) / width > 0.1 && (q - lo) / width < 0.9 {
                        trial = q;
                    }
                }
            }
        } else if let Some(q) = cubic_min(lo, f_lo, slope_lo, hi, f_hi, slope_hi)
            && (q - lo) / width > 0.1
            && (q - lo) / width < 0.9
        {
            trial = q;
        }
    } else {
        let span = slope_lo * width;
        let denom = 2.0 * (f_hi - f_lo - span);
        let level = f_hi.abs().max(f_lo.abs()).max(span.abs());
        if denom.abs() > 1e-16 * level {
            let q = lo - slope_lo * width * width / denom;
            if (q - lo) / width > 0.1 && (q - lo) / width < 0.9 {
                trial = q;
            }
        }
    }
    trial
}

fn bracket_rounding_blocked(lo: f64, hi: f64) -> bool {
    let scale = lo.abs().max(hi.abs());
    let width = (hi - lo).abs();
    width.is_finite() && scale.is_finite() && width <= 8.0 * f64::EPSILON * scale
}

fn value_rounding_blocked(f: f64, reference: f64) -> bool {
    if !f.is_finite() || !reference.is_finite() {
        return false;
    }
    let scale = f.abs().max(reference.abs());
    if scale == 0.0 {
        return true;
    }
    let diff = (f - reference).abs();
    diff.is_finite() && diff <= 8.0 * f64::EPSILON * scale
}

fn resolvable_slope_crossing(slope: f64, endpoint: f64, initial: f64) -> bool {
    slope.is_finite()
        && endpoint.is_finite()
        && initial.is_finite()
        && slope != 0.0
        && endpoint != 0.0
        && slope.is_sign_positive() != endpoint.is_sign_positive()
        && slope.abs() > 32.0 * initial.abs()
}

/// Strong Wolfe search of `rgmin` 2.1, with `a_max` as a ceiling.
///
/// The opening length matches that solver: one, or `1/||d||` when the
/// memory is empty and the direction is longer than one. The ceiling is
/// the bond check. A direction the check does not constrain has an
/// infinite ceiling, and the arithmetic below is then the solver's search.
#[allow(clippy::too_many_arguments)]
fn line_search_capped<F>(
    solver: &mut Lbfgs,
    x: &mut Array1<f64>,
    f: &mut f64,
    g: &mut Array1<f64>,
    d: &Array1<f64>,
    slope: f64,
    fg: &mut F,
    a_max: f64,
) -> (CappedStep, usize)
where
    F: FnMut(ArrayView1<f64>) -> Option<(f64, Array1<f64>)>,
{
    let f0 = *f;
    let mut evals = 0usize;
    let mut scratch = x.clone();
    let probe = |a: f64, fg: &mut F, evals: &mut usize, scratch: &mut Array1<f64>| {
        scratch.assign(x);
        scratch.scaled_add(a, d);
        let r = fg(scratch.view());
        if r.is_some() {
            *evals += 1;
        }
        r
    };

    let mut a_prev = 0.0;
    let mut f_prev = f0;
    let mut slope_prev = slope;
    let mut a = if solver.is_empty() {
        let dnorm = rgmin::vecops::nrm2(d.view());
        if dnorm > 1.0 { 1.0 / dnorm } else { 1.0 }
    } else {
        1.0
    }
    .min(a_max);
    if !(a > 0.0) {
        return (CappedStep::Failed, evals);
    }
    let mut lo = 0.0;
    let mut f_lo = f0;
    let mut slope_lo = slope;
    let mut hi = f64::NAN;
    let mut f_hi = f64::NAN;
    let mut slope_hi = f64::NAN;
    let mut bracketed = false;

    let bracket_cap = solver.max_line_evals;
    let total_cap = 2 * solver.max_line_evals;
    let f_err = solver.approx_wolfe * f0.abs();
    let flat = -solver.curvature * slope;
    let in_error = |fa: f64| f_err > 0.0 && fa <= f0 + f_err;
    let approx_wolfe = |fa: f64, slope_a: f64| in_error(fa) && slope_a.abs() <= flat;
    let mut best_armijo: Option<(f64, f64, Array1<f64>)> = None;

    for i in 0..bracket_cap {
        let (fa, ga) = match probe(a, fg, &mut evals, &mut scratch) {
            Some(v) => v,
            None => return (CappedStep::Failed, evals),
        };
        let (fa, slope_a) = probed(fa, d, &ga);
        let armijo_holds = fa <= f0 + solver.armijo * a * slope;
        if armijo_holds && fa < f0 && best_armijo.as_ref().is_none_or(|best| fa < best.1) {
            best_armijo = Some((a, fa, ga.clone()));
        }
        let descending = slope_a < 0.0 && in_error(fa);
        if (fa > f0 + solver.armijo * a * slope || (i > 0 && fa >= f_prev)) && !descending {
            if approx_wolfe(fa, slope_a) {
                accept_step(solver, x, f, g, d, a, fa, ga);
                return (CappedStep::Accepted, evals);
            }
            lo = a_prev;
            f_lo = f_prev;
            slope_lo = slope_prev;
            hi = a;
            f_hi = fa;
            slope_hi = slope_a;
            bracketed = true;
            break;
        }
        if slope_a.abs() <= -solver.curvature * slope {
            accept_step(solver, x, f, g, d, a, fa, ga);
            return (CappedStep::Accepted, evals);
        }
        if slope_a >= 0.0 {
            lo = a;
            f_lo = fa;
            slope_lo = slope_a;
            hi = a_prev;
            f_hi = f_prev;
            slope_hi = slope_prev;
            bracketed = true;
            break;
        }
        if a >= a_max {
            accept_step(solver, x, f, g, d, a, fa, ga);
            return (CappedStep::Accepted, evals);
        }
        a_prev = a;
        f_prev = fa;
        slope_prev = slope_a;
        a = (2.0 * a).min(a_max);
    }

    if !bracketed {
        return (CappedStep::Failed, evals);
    }

    let mut unresolved_failures = 0;
    while evals < total_cap {
        if bracket_rounding_blocked(lo, hi) {
            if let Some((step, value, grad)) = best_armijo {
                accept_step(solver, x, f, g, d, step, value, grad);
            }
            return (CappedStep::RoundingBlocked, evals);
        }
        let trial = zoom_trial(lo, f_lo, slope_lo, hi, f_hi, slope_hi);
        let (ft, gt) = match probe(trial, fg, &mut evals, &mut scratch) {
            Some(v) => v,
            None => return (CappedStep::Failed, evals),
        };
        let (ft, slope_t) = probed(ft, d, &gt);
        let armijo_holds = ft <= f0 + solver.armijo * trial * slope;
        if armijo_holds && ft < f0 && best_armijo.as_ref().is_none_or(|best| ft < best.1) {
            best_armijo = Some((trial, ft, gt.clone()));
        }
        if f_err == 0.0 && !armijo_holds && value_rounding_blocked(ft, f_lo) {
            unresolved_failures += 1;
        } else {
            unresolved_failures = 0;
        }
        if unresolved_failures >= 8 {
            if resolvable_slope_crossing(slope_t, slope_lo, slope) {
                unresolved_failures = 0;
                hi = trial;
                f_hi = ft;
                slope_hi = slope_t;
                continue;
            }
            if let Some((step, value, grad)) = best_armijo {
                accept_step(solver, x, f, g, d, step, value, grad);
            }
            return (CappedStep::RoundingBlocked, evals);
        }
        if ft > f0 + solver.armijo * trial * slope || ft >= f_lo {
            if approx_wolfe(ft, slope_t) {
                accept_step(solver, x, f, g, d, trial, ft, gt);
                return (CappedStep::Accepted, evals);
            }
            if slope_t * (hi - lo) < 0.0 && in_error(ft) {
                lo = trial;
                f_lo = ft;
                slope_lo = slope_t;
            } else {
                hi = trial;
                f_hi = ft;
                slope_hi = slope_t;
            }
        } else {
            if slope_t.abs() <= -solver.curvature * slope {
                accept_step(solver, x, f, g, d, trial, ft, gt);
                return (CappedStep::Accepted, evals);
            }
            if slope_t * (hi - lo) >= 0.0 {
                hi = lo;
                f_hi = f_lo;
                slope_hi = slope_lo;
            }
            lo = trial;
            f_lo = ft;
            slope_lo = slope_t;
        }
    }
    (CappedStep::Failed, evals)
}

#[allow(clippy::too_many_arguments)]
fn accept_step(
    solver: &mut Lbfgs,
    x: &mut Array1<f64>,
    f: &mut f64,
    g: &mut Array1<f64>,
    d: &Array1<f64>,
    step: f64,
    f_new: f64,
    g_new: Array1<f64>,
) {
    let mut s = d.clone();
    s *= step;
    let mut y = g_new.clone();
    y -= &*g;
    solver.record(s, y);
    x.scaled_add(step, d);
    *f = f_new;
    *g = g_new;
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    /// Two runs that take different paths have different identities.
    #[test]
    fn the_identity_changes_with_every_setting_of_the_solver() {
        let solver = wolfe_lbfgs(1e-6, GradNorm::Infinity);
        let identity = lbfgs_identity(&solver, 40);
        assert_eq!(identity.path.control.stop_norm, StopNorm::Inf);
        assert_eq!(identity.path.control.gtol, 1e-6);
        assert_eq!(identity.path.control.maxiter, 40);
        let mut others = vec![
            lbfgs_identity(&solver, 41),
            lbfgs_identity(&wolfe_lbfgs(1e-7, GradNorm::Infinity), 40),
            lbfgs_identity(&wolfe_lbfgs(1e-6, GradNorm::Euclidean), 40),
        ];
        let changes: [fn(&mut Lbfgs); 4] = [
            |solver| solver.max_pairs += 1,
            |solver| solver.armijo *= 2.0,
            |solver| solver.curvature *= 0.5,
            |solver| solver.max_line_evals += 1,
        ];
        for change in changes {
            let mut changed = wolfe_lbfgs(1e-6, GradNorm::Infinity);
            change(&mut changed);
            others.push(lbfgs_identity(&changed, 40));
        }
        for other in others {
            assert_ne!(other, identity);
        }
    }

    /// The watched form has to agree with the plain one when the hook never
    /// stops it, or every measurement taken through one does not describe the
    /// other.
    #[test]
    fn watching_without_stopping_changes_nothing() {
        let x0 = Array1::from(vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        let mut a = WarmLbfgs::default();
        let (fa, xa, ea) = a.minimize(x0.view(), 50, |v| Some(quad(v)));
        let mut b = WarmLbfgs::default();
        let (fb, xb, eb) = b.minimize_watched(x0.view(), 50, |v| Some(quad(v)), |_, _| true);
        assert_eq!(ea, eb);
        assert_eq!(fa, fb);
        assert_eq!(xa, xb);
    }

    /// And it has to actually stop, at an accepted point rather than a trial
    /// step: the value handed back must be the one the hook last saw.
    #[test]
    fn a_hook_that_refuses_stops_at_an_accepted_point() {
        let x0 = Array1::from(vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        let mut opt = WarmLbfgs::default();
        let mut seen = Vec::new();
        let (f, _, _) = opt.minimize_watched(
            x0.view(),
            50,
            |v| Some(quad(v)),
            |it, fv| {
                seen.push(fv);
                it < 3
            },
        );
        assert_eq!(seen.len(), 4, "hook saw {} iterates", seen.len());
        assert_eq!(f, *seen.last().unwrap());
        assert!(f > 1e-10, "stopped hook still ran to convergence");
    }

    /// Ill-conditioned quadratic: the case where curvature reuse should pay.
    fn quad(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let scales = [1.0, 10.0, 100.0, 1000.0];
        let mut f = 0.0;
        let mut g = Array1::zeros(x.len());
        for i in 0..x.len() {
            let c = scales[i % scales.len()];
            f += 0.5 * c * x[i] * x[i];
            g[i] = c * x[i];
        }
        (f, g)
    }

    #[test]
    fn converges_on_an_ill_conditioned_quadratic() {
        let mut opt = WarmLbfgs::default();
        let x0 = Array1::from(vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        let (f, x, evals) = opt.minimize(x0.view(), 200, |v| Some(quad(v)));
        assert!(f < 1e-10, "did not converge, f = {f}, evals = {evals}");
        assert!(x.iter().all(|v| v.abs() < 1e-4));
    }

    /// The property the type exists for: a second relaxation starting near the
    /// first one's answer costs fewer evaluations when curvature is retained.
    #[test]
    fn retained_curvature_costs_fewer_evaluations() {
        let x0 = Array1::from(vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);

        let mut warm = WarmLbfgs::default();
        let (_, xa, _) = warm.minimize(x0.view(), 200, |v| Some(quad(v)));
        let mut perturbed = xa.clone();
        for (i, v) in perturbed.iter_mut().enumerate() {
            *v += if i % 2 == 0 { 0.02 } else { -0.02 };
        }
        let (_, _, warm_evals) = warm.minimize(perturbed.view(), 200, |v| Some(quad(v)));

        let mut cold = WarmLbfgs::default();
        let (_, _, cold_evals) = cold.minimize(perturbed.view(), 200, |v| Some(quad(v)));

        assert!(
            warm_evals < cold_evals,
            "retained curvature should cost less: warm {warm_evals}, cold {cold_evals}"
        );
    }

    #[test]
    fn forget_clears_the_memory() {
        let mut opt = WarmLbfgs::default();
        let x0 = Array1::from(vec![1.0, 1.0, 1.0, 1.0]);
        opt.minimize(x0.view(), 50, |v| Some(quad(v)));
        assert!(!opt.is_empty(), "a relaxation should store curvature");
        opt.forget();
        assert!(opt.is_empty());
    }

    #[test]
    fn stops_when_the_budget_ends() {
        let mut opt = WarmLbfgs::default();
        let x0 = Array1::from(vec![1.0, 1.0, 1.0, 1.0]);
        let mut left = 3;
        let (_, _, evals) = opt.minimize(x0.view(), 200, |v| {
            if left == 0 {
                return None;
            }
            left -= 1;
            Some(quad(v))
        });
        assert!(evals <= 3, "spent {evals} with a budget of 3");
    }

    /// A bowl centred at 3 that the engine answers only inside `|x_i| <= 2`,
    /// as an SCF that fails away from a bound geometry does.
    fn refused_outside(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        if x.iter().any(|v| v.abs() > 2.0) {
            return (f64::NAN, Array1::from_elem(x.len(), f64::NAN));
        }
        let f = x.iter().map(|v| (v - 3.0) * (v - 3.0)).sum();
        (f, x.mapv(|v| 2.0 * (v - 3.0)))
    }

    #[test]
    fn a_refusal_shrinks_the_step_instead_of_doubling_it() {
        let mut opt = WarmLbfgs::default();
        let x0 = Array1::zeros(6);
        let mut farthest = 0.0_f64;
        let mut non_finite = 0;
        let (f, x, evals) = opt.minimize(x0.view(), 200, |v| {
            if v.iter().any(|c| !c.is_finite()) {
                non_finite += 1;
            }
            farthest = v.iter().fold(farthest, |m, c| m.max(c.abs()));
            Some(refused_outside(v))
        });
        assert_eq!(non_finite, 0, "NaN coordinates reached the engine");
        assert!(farthest < 8.0, "a trial went {farthest} out");
        assert!(f.is_finite() && f < refused_outside(x0.view()).0, "f = {f}");
        assert!(x.iter().all(|c| c.abs() <= 2.0), "ended outside at {x}");
        assert!(opt.refused() > 0 && opt.refused() < evals);
    }

    #[test]
    fn a_spacing_changes_nothing_where_nothing_is_refused() {
        let x0 = Array1::from(vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        let mut plain = WarmLbfgs::default();
        let mut spaced = WarmLbfgs {
            refusal_spacing: 1.0e-3,
            ..WarmLbfgs::default()
        };
        assert_eq!(
            plain.minimize(x0.view(), 50, |v| Some(quad(v))),
            spaced.minimize(x0.view(), 50, |v| Some(quad(v)))
        );
    }

    /// The bowl's minimum within reach is on the boundary the engine refuses
    /// past, so the zoom bisects towards it on refused calls. A spacing
    /// stops each such line search once its probes stop moving the point,
    /// and the relaxation ends where it would have.
    #[test]
    fn a_spacing_stops_bisecting_beside_a_refused_probe() {
        let x0 = Array1::zeros(6);
        let mut plain = WarmLbfgs::default();
        let (f_plain, _, _) = plain.minimize(x0.view(), 200, |v| Some(refused_outside(v)));
        let mut spaced = WarmLbfgs {
            refusal_spacing: 1.0e-3,
            ..WarmLbfgs::default()
        };
        let (f, x, evals) = spaced.minimize(x0.view(), 200, |v| Some(refused_outside(v)));
        assert!(
            spaced.refused() < plain.refused(),
            "refused {} against {}",
            spaced.refused(),
            plain.refused()
        );
        assert!(evals > spaced.refused());
        assert!(x.iter().all(|c| c.abs() <= 2.0), "ended outside at {x}");
        assert!((f - f_plain).abs() < 1.0e-9, "f = {f} against {f_plain}");
    }

    #[test]
    fn a_refused_start_ends_only_that_relaxation() {
        let mut opt = WarmLbfgs::default();
        let refused = Array1::from_elem(4, 2.5);
        let mut calls = 0;
        let (f, x, evals) = opt.minimize(refused.view(), 200, |v| {
            calls += 1;
            Some(refused_outside(v))
        });
        assert_eq!((calls, evals, opt.refused()), (1, 1, 1));
        assert_eq!(f, f64::INFINITY);
        assert_eq!(x, refused);
        let (f, _, _) = opt.minimize(Array1::zeros(4).view(), 200, |v| Some(refused_outside(v)));
        assert!(f.is_finite() && f < 36.0, "the next relaxation gave {f}");
    }

    /// The line search doubles a first step of unit length until the slope
    /// has dropped by a tenth, and the stored pair then has the curvature of
    /// the bowl. A step of a fixed length needs one iteration per length:
    /// 866 of 0.2 over this distance of 173.
    #[test]
    fn the_distance_to_the_minimum_is_covered_by_doubling() {
        let bowl = |x: ArrayView1<f64>| Some((0.5 * x.dot(&x), x.to_owned()));
        let start = Array1::from_elem(3, 100.0);
        let runs = [
            WarmLbfgs::default().minimize(start.view(), 200, bowl),
            wolfe_lbfgs(1e-6, GradNorm::Infinity).minimize(start.view(), 200, bowl),
        ];
        for (_, x, evals) in runs {
            assert!(x.iter().all(|c| c.abs() < 1e-6), "stopped at {x}");
            assert!(evals < 20, "{evals} evaluations");
        }
    }
    /// Harmonic O–H. `k` is the test spring, not a quench parameter.
    fn oh_spring(x: ArrayView1<f64>, equilibrium: f64, stiffness: f64) -> (f64, Array1<f64>) {
        let mut square = 0.0;
        for axis in 0..3 {
            let delta = x[3 + axis] - x[axis];
            square += delta * delta;
        }
        let distance = square.sqrt();
        let gap = distance - equilibrium;
        let energy = 0.5 * stiffness * gap * gap;
        let mut gradient = Array1::zeros(x.len());
        if distance > 0.0 {
            let scale = stiffness * gap / distance;
            for axis in 0..3 {
                let delta = x[3 + axis] - x[axis];
                gradient[axis] = -scale * delta;
                gradient[3 + axis] = scale * delta;
            }
        }
        (energy, gradient)
    }

    fn bond_length(x: ArrayView1<f64>) -> f64 {
        (0..3)
            .map(|axis| {
                let delta = x[3 + axis] - x[axis];
                delta * delta
            })
            .sum::<f64>()
            .sqrt()
    }

    /// Develop's empty memory steps one coordinate unit along `-g`. On this
    /// bond that point fails the bond check. The opening trial must not.
    #[test]
    fn an_empty_memory_opening_stays_inside_the_bond_check() {
        use crate::methods::cluster_hopping::declared_group_lost_a_bond;

        let tolerance = 1.25;
        let species = [8u32, 1];
        let groups = vec![vec![0usize, 1]];
        let mut x0 = Array1::zeros(6);
        x0[3] = 0.90;
        let (_, gradient) = oh_spring(x0.view(), 0.96, 400.0);
        let mut direction = gradient;
        direction.mapv_inplace(|component| -component);
        let norm = direction.iter().fold(0.0_f64, |acc, v| acc + v * v).sqrt();
        assert!(norm > 1.0, "||g|| = {norm}, so the opening is not one unit");
        let mut uncapped = x0.clone();
        uncapped.scaled_add(1.0 / norm, &direction);
        let uncapped_length = uncapped
            .iter()
            .zip(x0.iter())
            .fold(0.0_f64, |acc, (left, right)| {
                let delta = left - right;
                acc + delta * delta
            })
            .sqrt();
        assert!(
            (uncapped_length - 1.0).abs() < 1e-12,
            "uncapped length {uncapped_length}"
        );
        assert!(
            declared_group_lost_a_bond(uncapped.view(), &species, Some(&groups), tolerance),
            "the one-unit step has to be the trial the check refuses"
        );

        let mut opt = WarmLbfgs::default();
        opt.keep_declared_bonds(&species, &groups, tolerance);
        let mut probes = Vec::new();
        let start = oh_spring(x0.view(), 0.96, 400.0).0;
        let (energy, done, _) = opt.minimize(x0.view(), 40, |point| {
            probes.push(point.to_owned());
            Some(oh_spring(point, 0.96, 400.0))
        });
        assert!(probes.len() >= 2, "the line search never left the start");
        assert!(
            !declared_group_lost_a_bond(probes[1].view(), &species, Some(&groups), tolerance),
            "first trial broke the check at length {}",
            bond_length(probes[1].view())
        );
        let taken = probes[1]
            .iter()
            .zip(x0.iter())
            .fold(0.0_f64, |acc, (left, right)| {
                let delta = left - right;
                acc + delta * delta
            })
            .sqrt();
        assert!(taken > 0.0 && taken < 1.0, "first trial length {taken}");
        assert!(energy.is_finite() && energy < start, "energy {energy}");
        assert!(
            !declared_group_lost_a_bond(done.view(), &species, Some(&groups), tolerance),
            "settled length {}",
            bond_length(done.view())
        );
        assert!(
            (bond_length(done.view()) - 0.96).abs() < 1e-4,
            "settled at {}",
            bond_length(done.view())
        );
    }

    /// A first step the check already allows is the solver's own step.
    #[test]
    fn a_step_inside_the_check_matches_the_uncapped_solver() {
        use crate::methods::cluster_hopping::declared_group_lost_a_bond;

        let tolerance = 1.25;
        let species = [8u32, 1];
        let groups = vec![vec![0usize, 1]];
        let mut x0 = Array1::zeros(6);
        x0[3] = 0.962;
        let (_, gradient) = oh_spring(x0.view(), 0.96, 50.0);
        let mut direction = gradient;
        direction.mapv_inplace(|component| -component);
        let norm = direction.iter().fold(0.0_f64, |acc, v| acc + v * v).sqrt();
        let alpha = if norm > 1.0 { 1.0 / norm } else { 1.0 };
        let mut opening = x0.clone();
        opening.scaled_add(alpha, &direction);
        assert!(
            !declared_group_lost_a_bond(opening.view(), &species, Some(&groups), tolerance),
            "this opening is the control, and it has to fit the check"
        );

        let mut plain = WarmLbfgs::default();
        let mut capped = WarmLbfgs::default();
        capped.keep_declared_bonds(&species, &groups, tolerance);
        let (plain_energy, plain_x, plain_evals) =
            plain.minimize(x0.view(), 40, |point| Some(oh_spring(point, 0.96, 50.0)));
        let (capped_energy, capped_x, capped_evals) =
            capped.minimize(x0.view(), 40, |point| Some(oh_spring(point, 0.96, 50.0)));
        assert_eq!(plain_evals, capped_evals);
        assert_eq!(plain_energy.to_bits(), capped_energy.to_bits());
        assert_eq!(plain_x, capped_x);
    }
}
