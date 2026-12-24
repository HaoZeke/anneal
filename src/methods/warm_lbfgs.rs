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
//! after [`WarmLbfgs::forget`]. On a quadratic surface, where the curvature is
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
//! that relaxation at `+inf`. [`WarmLbfgs::refused`] counts such answers.
//!
//! # Step length
//!
//! `rgmin` takes the capped step of the eOn client unless a caller selects
//! the line search. Its cap is 0.2 per atom in the unit of the coordinates:
//! a fifth of an Angstrom on one surface, a fifth of the pair diameter on a
//! reduced Lennard-Jones one, and no length at all on a surface without
//! atoms. The strong Wolfe search takes the length of a step from the
//! surface, so every relaxation of this crate starts from `wolfe_lbfgs`.

use ndarray::{Array1, ArrayView1};
use rgmin::{Control, GradNorm, Lbfgs, LineSearch, Method, PathSettings, SolverIdentity, StopNorm};

/// A cold [`Lbfgs`] with the strong Wolfe search, which stops once `norm` of
/// the gradient is below `gtol`.
pub(crate) fn wolfe_lbfgs(gtol: f64, norm: GradNorm) -> Lbfgs {
    Lbfgs::builder().tolerance(gtol).norm(norm).wolfe().build()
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

/// `fg`, with each non-finite value or gradient counted in `refused`.
fn counting<F>(
    refused: &mut usize,
    mut fg: F,
) -> impl FnMut(ArrayView1<f64>) -> Option<(f64, Array1<f64>)>
where
    F: FnMut(ArrayView1<f64>) -> Option<(f64, Array1<f64>)>,
{
    move |x| {
        let (f, g) = fg(x)?;
        if !f.is_finite() || g.iter().any(|v| !v.is_finite()) {
            *refused += 1;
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
    refused: usize,
}

impl Default for WarmLbfgs {
    fn default() -> Self {
        Self {
            inner: wolfe_lbfgs(1e-6, GradNorm::Infinity),
            max_pairs: 8,
            gtol: 1e-6,
            armijo: 1e-4,
            curvature: 0.9,
            max_line_evals: 20,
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
        let fg = counting(&mut self.refused, fg);
        self.inner.minimize_recognized(x0, max_iter, fg, recognise)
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
        let fg = counting(&mut self.refused, fg);
        self.inner.minimize_watched(x0, max_iter, fg, watch)
    }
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
}
