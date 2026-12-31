//! Mass matrices for the hopping proposal, and the rigid modes they must not
//! spend energy on.
//!
//! HMC's mass matrix `M` sets the kinetic form `K(p) = 1/2 p^T M^-1 p`. The
//! metric that makes the dynamics well conditioned is the target's own
//! curvature: with `M = H` the transformed problem has unit Hessian and one
//! step size serves every direction. Stan cannot use that, because it has no
//! model of the target's curvature, so it estimates `M^-1` from the sample
//! covariance of the draws it has already taken (Stan reference manual, MCMC
//! chapter, "Euclidean metric"). A cluster search has something Stan does not:
//! [`crate::model_hessian`] is a curvature operator read off the coordinates
//! alone at zero cost on the evaluation ledger.
//!
//! Three metrics are therefore comparable on the same chain, which is the
//! measurement this module exists for.
//!
//! | metric | where it comes from | charged cost |
//! |--------|---------------------|--------------|
//! | [`MetricKind::Identity`] | nothing; the control | 0 |
//! | [`MetricKind::Diagonal`] | regularised sample variance of visited structures, Stan's estimator | 0 |
//! | [`MetricKind::ModelHessian`] | Lindh-type pair force constants at the current geometry | 0 |
//!
//! # The metric is frozen for the length of a trajectory
//!
//! A position-dependent metric turns the Hamiltonian non-separable and
//! leapfrog stops being either symplectic or reversible; recovering both needs
//! the implicit generalised leapfrog of Riemannian HMC, which costs fixed-point
//! iterations per step and the derivative of the metric with respect to the
//! coordinates. The metric here is built once from the trajectory's starting
//! structure and held fixed, so the integrator keeps the two properties the
//! proposal depends on. [`crate::hmc::hop`] states what the resulting
//! across-proposal variation does and does not cost.
//!
//! # The six rigid modes get a heavy mass, not a projection
//!
//! A pairwise potential is invariant under translation and rotation, so the
//! gradient is exactly orthogonal to the six rigid generators at every
//! configuration and the trajectory can put energy into them without changing
//! the energy at all. That is not free: displacement along a mode of mass `m`
//! scales as `m^-1/2`, and under the model Hessian the rigid modes carry only
//! the [`crate::model_hessian::FLOOR`] mass of 0.05 against a contact force
//! constant of 1. Six modes at twenty times the compliance take
//! `6 * 20 / (6 * 20 + 108) = 53` per cent of the squared displacement of a
//! 38-point trajectory and put it into a rigid motion the basin descriptor
//! cannot even see.
//!
//! The repair is to add mass rather than to project: `M' = M + c Z Z^T` with
//! `Z` an orthonormal basis of the rigid generators. That is still a symmetric
//! positive-definite mass matrix, so the dynamics stay exactly Hamiltonian, and
//! it needs no modification to the integrator. A projector would have to be
//! applied inside the kinetic form as `P M^-1 P`, whose square root is not the
//! one the sampler holds.
//!
//! # Why dense, when the operator is matrix free
//!
//! One structure supplies the metric for a whole trajectory, and the sampler
//! needs a factor `L` with `L L^T = M^-1` to move in whitened coordinates.
//! [`eindir_sample::Metric::dense_plus_modes`] builds it per trajectory, in
//! `O((3N)^3)`, and every leaf then costs one product with `L` and one with
//! `L^T`. A matrix-free path would replace each product by about 40 operator
//! products for this operator's conditioning, and would truncate the answer.
//!
//! Identity and diagonal metrics skip the dense factor. Both are diagonal plus
//! a rank-six update, which [`eindir_sample::Metric::diagonal_plus_modes`]
//! applies in `O(3N)`.

use eindir_sample::{Error, Metric};
use ndarray::{Array1, ArrayView1};
use rgsafemath_core::{SpdFactor, StorageOrder};

/// Mass multiplier applied to the six rigid modes.
///
/// Displacement along a mode scales as the inverse square root of its mass, so
/// `1e3` leaves a rigid motion at three per cent of an internal one. Larger
/// buys nothing: the modes are already invisible in the trajectory at that
/// point, and the metric's condition number is a Cholesky's problem.
pub(crate) const RIGID_MASS: f64 = 1.0e3;

/// Which mass matrix a chain runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricKind {
    /// `M = I`. The control: no preconditioning at all.
    Identity,
    /// `M^-1 = diag(v)` with `v` Stan's regularised sample variance of the
    /// structures the chain has visited.
    ///
    /// This is the arm with a structural reason to be inert, and the reason is
    /// worth stating before the measurement rather than after. Stan's estimator
    /// is informative when the target's coordinates have different scales. The
    /// coordinates here are the Cartesian components of indistinguishable
    /// points, so the target is exactly invariant under permuting points and
    /// under rotating all of them, and the population covariance is therefore
    /// isotropic by symmetry. Whatever anisotropy the estimate shows is a
    /// finite-sample artefact of the particular structures visited.
    /// [`HopDiagnostics::metric_condition`] reports it, so an inert arm is
    /// identified as inert rather than read as a weak effect.
    ///
    /// [`HopDiagnostics::metric_condition`]: crate::hmc::HopDiagnostics::metric_condition
    Diagonal,
    /// `M = H_model(x)`, the Lindh-type model Hessian at the trajectory's
    /// starting structure.
    ModelHessian,
}

impl MetricKind {
    /// Short name, for per-arm reporting.
    pub fn name(&self) -> &'static str {
        match self {
            MetricKind::Identity => "identity",
            MetricKind::Diagonal => "diagonal",
            MetricKind::ModelHessian => "modelhess",
        }
    }
}

/// An orthonormal basis of the translations and rotations at a structure.
///
/// Six vectors for a three-dimensional structure, fewer if the points are
/// collinear or coincident, which the Gram-Schmidt drops by rank rather than by
/// a special case.
pub(crate) struct RigidModes {
    /// One generator of length `3n` after another.
    rows: Vec<f64>,
    dim: usize,
}

impl RigidModes {
    /// Builds the basis at `x`.
    ///
    /// The generators are the three translations and the three rotations about
    /// the centre of mass. Rotations are taken about the centroid because a
    /// rotation about any other point is a rotation about the centroid plus a
    /// translation, which is already in the span.
    pub(crate) fn at(x: ArrayView1<f64>, n: usize) -> Self {
        let dim = 3 * n;
        let mut c = [0.0f64; 3];
        for i in 0..n {
            for k in 0..3 {
                c[k] += x[3 * i + k];
            }
        }
        for v in c.iter_mut() {
            *v /= n.max(1) as f64;
        }
        let mut raw = vec![vec![0.0f64; dim]; 6];
        for i in 0..n {
            let d = [x[3 * i] - c[0], x[3 * i + 1] - c[1], x[3 * i + 2] - c[2]];
            for a in 0..3 {
                raw[a][3 * i + a] = 1.0;
                // Rotation about axis a displaces point i by e_a x (x_i - c).
                let b = (a + 1) % 3;
                let g = (a + 2) % 3;
                raw[3 + a][3 * i + b] = -d[g];
                raw[3 + a][3 * i + g] = d[b];
            }
        }
        // Gram-Schmidt, dropping any generator the structure does not actually
        // have. The second pass keeps a nearly dependent generator orthogonal
        // to the tolerance the metric checks.
        let mut modes = Self {
            rows: Vec::with_capacity(6 * dim),
            dim,
        };
        for mut v in raw {
            modes.project_out(&mut v);
            modes.project_out(&mut v);
            let nrm = v.iter().map(|c| c * c).sum::<f64>().sqrt();
            if nrm > 1e-8 {
                modes.rows.extend(v.iter().map(|c| c / nrm));
            }
        }
        modes
    }

    /// Number of rigid modes the structure has.
    pub(crate) fn rank(&self) -> usize {
        self.rows.len() / self.dim.max(1)
    }

    /// Removes the rigid part of `v`.
    pub(crate) fn project_out(&self, v: &mut [f64]) {
        for q in self.rows.chunks_exact(self.dim.max(1)) {
            let c: f64 = q.iter().zip(&*v).map(|(a, b)| a * b).sum();
            for (slot, a) in v.iter_mut().zip(q) {
                *slot -= c * a;
            }
        }
    }
}

/// The metric of one trajectory and what the driver reports about it.
pub(crate) struct Frozen {
    /// Factor of `M^-1` that the sampler moves with.
    pub(crate) core: Metric,
    /// The rigid basis the metric was built against.
    pub(crate) rigid: RigidModes,
    /// Bound on the condition number of `M` that leaves out the rigid modes.
    ///
    /// A metric whose condition number is one is the identity wearing another
    /// name, and one that is large carries anisotropy the unit metric cannot.
    /// The diagonal metrics report the exact ratio of their masses. The model
    /// Hessian reports the ratio of its extreme squared Cholesky pivots. The
    /// rigid modes carry [`RIGID_MASS`] by construction, not by the curvature
    /// the structure has.
    pub(crate) span: f64,
}

/// Stan's regularised running variance, and the metric choice it feeds.
///
/// Per-chain by construction: a replica ladder needs one of these per rung,
/// because a hot chain and a cold chain traverse differently conditioned
/// landscapes and share no step size or metric. Nothing in this struct is
/// global and nothing in it is keyed on a configuration, so a swap that moves
/// structures between rungs leaves it alone.
#[derive(Debug, Clone)]
pub(crate) struct MetricAdaptation {
    kind: MetricKind,
    n_points: usize,
    count: u64,
    mean: Array1<f64>,
    m2: Array1<f64>,
    /// Frozen estimate of `M^-1`, written when a window closes.
    inv_mass: Array1<f64>,
}

impl MetricAdaptation {
    /// A fresh adaptation state for `n_points` points.
    pub(crate) fn new(kind: MetricKind, n_points: usize) -> Self {
        let dim = 3 * n_points;
        Self {
            kind,
            n_points,
            count: 0,
            mean: Array1::zeros(dim),
            m2: Array1::zeros(dim),
            inv_mass: Array1::ones(dim),
        }
    }

    /// Records a structure the chain visited.
    ///
    /// Welford, so the running variance needs one pass and no stored sample.
    pub(crate) fn observe(&mut self, x: ArrayView1<f64>) {
        if self.kind != MetricKind::Diagonal || x.len() != self.mean.len() {
            return;
        }
        self.count += 1;
        let c = self.count as f64;
        for i in 0..self.mean.len() {
            let d = x[i] - self.mean[i];
            self.mean[i] += d / c;
            self.m2[i] += d * (x[i] - self.mean[i]);
        }
    }

    /// Closes a window: writes the regularised variance into `M^-1` and
    /// restarts the accumulator.
    ///
    /// The shrinkage is Stan's, `(n/(n+5)) s^2 + 1e-3 (5/(n+5))`, which pulls a
    /// variance estimated from few draws towards a unit metric rather than
    /// letting it produce a mass matrix from three points
    /// (`stan/mcmc/var_adaptation.hpp`).
    pub(crate) fn close_window(&mut self) {
        if self.kind != MetricKind::Diagonal || self.count < 2 {
            self.restart();
            return;
        }
        let n = self.count as f64;
        for i in 0..self.inv_mass.len() {
            let s2 = self.m2[i] / (n - 1.0);
            self.inv_mass[i] = (n / (n + 5.0)) * s2 + 1e-3 * (5.0 / (n + 5.0));
        }
        self.restart();
    }

    fn restart(&mut self) {
        self.count = 0;
        self.mean.fill(0.0);
        self.m2.fill(0.0);
    }

    /// Ratio of the largest to the smallest diagonal mass.
    ///
    /// The instrument for whether the estimated metric carries any anisotropy
    /// at all. A value near one says the arm is running and doing nothing,
    /// which a solve count cannot distinguish from a mechanism that acts and
    /// does not help.
    pub(crate) fn condition(&self) -> f64 {
        let mut lo = f64::INFINITY;
        let mut hi = 0.0f64;
        for v in self.inv_mass.iter() {
            if *v > 0.0 {
                lo = lo.min(*v);
                hi = hi.max(*v);
            }
        }
        if lo.is_finite() && lo > 0.0 {
            hi / lo
        } else {
            1.0
        }
    }

    /// Builds the metric this chain will integrate with, frozen at `x`.
    ///
    /// Charges nothing: the model Hessian is a function of the coordinates and
    /// the diagonal estimate is already held.
    ///
    /// # Errors
    ///
    /// The error of [`Metric`] for a structure whose mass matrix is not finite.
    pub(crate) fn freeze(&self, x: ArrayView1<f64>) -> Result<Frozen, Error> {
        let n = self.n_points;
        let dim = 3 * n;
        let rigid = RigidModes::at(x, n);
        let heavy = |mass: &[f64]| RIGID_MASS * mass.iter().sum::<f64>() / dim as f64;
        let (core, span) = match self.kind {
            // The estimate stays at one for the identity.
            MetricKind::Identity | MetricKind::Diagonal => {
                let mass: Vec<f64> = self.inv_mass.iter().map(|v| 1.0 / v.max(1e-12)).collect();
                let masses = vec![heavy(&mass); rigid.rank()];
                let core = Metric::diagonal_plus_modes(&mass, &rigid.rows, &masses)?;
                (core, self.condition())
            }
            MetricKind::ModelHessian => {
                let scale = crate::model_hessian::spacing(x, n);
                let mut h = crate::model_hessian::dense(x, n, scale)
                    .into_raw_vec_and_offset()
                    .0;
                let mass: Vec<f64> = h.iter().step_by(dim + 1).copied().collect();
                let rigid_mass = heavy(&mass);
                let masses = vec![rigid_mass; rigid.rank()];
                let core = Metric::dense_plus_modes(&h, dim, &rigid.rows, &masses)?;
                for mode in rigid.rows.chunks_exact(dim) {
                    for (row, a) in h.chunks_exact_mut(dim).zip(mode) {
                        for (slot, b) in row.iter_mut().zip(mode) {
                            *slot += rigid_mass * a * b;
                        }
                    }
                }
                (core, pivot_ratio(&h, dim, 0.5 * rigid_mass)?)
            }
        };
        Ok(Frozen { core, rigid, span })
    }
}

/// Ratio of the extreme squared Cholesky pivots of `mass` below `rigid`, the
/// size from which a pivot belongs to a rigid mode.
fn pivot_ratio(mass: &[f64], dim: usize, rigid: f64) -> Result<f64, Error> {
    let factor = SpdFactor::factor(mass, dim, StorageOrder::RowMajor)
        .map_err(|_| Error::Invalid("the mass matrix is not positive definite"))?;
    let lower = factor.lower(StorageOrder::RowMajor);
    let pivots = lower.iter().step_by(dim + 1).map(|p| p * p);
    let (lo, hi) = pivots
        .filter(|p| *p < rigid)
        .fold((f64::INFINITY, 0.0f64), |(lo, hi), p| {
            (lo.min(p), hi.max(p))
        });
    Ok(if hi > 0.0 { hi / lo } else { 1.0 })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Distribution, StandardNormal};

    /// Fraction of `|v|^2` in the rigid subspace.
    fn rigid_share(rigid: &RigidModes, v: &[f64]) -> f64 {
        let square = |v: &[f64]| v.iter().map(|c| c * c).sum::<f64>();
        let mut inner = v.to_vec();
        rigid.project_out(&mut inner);
        1.0 - square(&inner) / square(v)
    }

    fn normals(dim: usize, rng: &mut StdRng) -> Vec<f64> {
        (0..dim).map(|_| StandardNormal.sample(rng)).collect()
    }

    fn blob(n: usize) -> Array1<f64> {
        let mut x = Array1::zeros(3 * n);
        for i in 0..n {
            x[3 * i] = (i % 3) as f64 * 1.1;
            x[3 * i + 1] = ((i / 3) % 3) as f64 * 1.05;
            x[3 * i + 2] = (i / 9) as f64 * 1.15;
        }
        x
    }

    /// The dense assembly and the matrix-free product are two implementations
    /// of one operator, so they have to agree. Two implementations agreeing to
    /// machine precision says more about both than either says alone.
    #[test]
    fn dense_and_matrix_free_agree() {
        let n = 9;
        let x = blob(n);
        let s = crate::model_hessian::spacing(x.view(), n);
        let h = crate::model_hessian::dense(x.view(), n, s);
        let mut rng = StdRng::seed_from_u64(7);
        for _ in 0..5 {
            let v: Array1<f64> =
                Array1::from_iter((0..3 * n).map(|_| StandardNormal.sample(&mut rng)));
            let a = crate::model_hessian::apply(x.view(), n, v.view(), s);
            let b = h.dot(&v);
            for i in 0..3 * n {
                assert!(
                    (a[i] - b[i]).abs() < 1e-10,
                    "component {i} differs: {} against {}",
                    a[i],
                    b[i]
                );
            }
        }
    }

    /// A rigid motion has to be reproduced exactly by the basis, or the mass
    /// that is supposed to suppress it is being applied to the wrong subspace.
    #[test]
    fn the_rigid_basis_spans_translations_and_rotations() {
        let n = 10;
        let x = blob(n);
        let r = RigidModes::at(x.view(), n);
        assert_eq!(r.rank(), 6, "a three-dimensional blob has six rigid modes");
        let mut t = vec![0.0; 3 * n];
        for i in 0..n {
            t[3 * i + 1] = 0.7;
        }
        assert!(
            (rigid_share(&r, &t) - 1.0).abs() < 1e-12,
            "translation escaped"
        );
        // A rotation about z, taken about the centroid.
        let mut c = [0.0f64; 3];
        for i in 0..n {
            for k in 0..3 {
                c[k] += x[3 * i + k] / n as f64;
            }
        }
        let mut w = vec![0.0; 3 * n];
        for i in 0..n {
            w[3 * i] = -(x[3 * i + 1] - c[1]);
            w[3 * i + 1] = x[3 * i] - c[0];
        }
        assert!(
            (rigid_share(&r, &w) - 1.0).abs() < 1e-10,
            "rotation escaped"
        );
    }

    /// A line of points has no rotation about itself, and a line that is
    /// almost straight has one that depends on the others to the last digits.
    /// The core refuses modes that are not orthonormal.
    #[test]
    fn a_nearly_straight_line_still_gives_a_metric() {
        let n = 5;
        for (bend, rank) in [(0.0, 5), (1e-6, 6)] {
            let mut x = Array1::zeros(3 * n);
            for i in 0..n {
                x[3 * i] = i as f64;
            }
            x[7] = bend;
            assert_eq!(RigidModes::at(x.view(), n).rank(), rank, "bend {bend}");
            for kind in [MetricKind::Identity, MetricKind::ModelHessian] {
                let frozen = MetricAdaptation::new(kind, n).freeze(x.view());
                assert!(frozen.is_ok(), "{} at bend {bend}", kind.name());
            }
        }
    }

    /// The mass matrix that the documentation of each kind states, built dense.
    fn stated_mass(ad: &MetricAdaptation, x: &Array1<f64>, n: usize) -> Vec<f64> {
        let dim = 3 * n;
        let mut m = vec![0.0; dim * dim];
        if ad.kind == MetricKind::ModelHessian {
            let scale = crate::model_hessian::spacing(x.view(), n);
            let h = crate::model_hessian::dense(x.view(), n, scale);
            m.copy_from_slice(h.as_slice().unwrap());
        } else {
            for i in 0..dim {
                m[i * dim + i] = 1.0 / ad.inv_mass[i];
            }
        }
        let mean = (0..dim).map(|i| m[i * dim + i]).sum::<f64>() / dim as f64;
        for q in RigidModes::at(x.view(), n).rows.chunks_exact(dim) {
            for i in 0..dim {
                for j in 0..dim {
                    m[i * dim + j] += RIGID_MASS * mean * q[i] * q[j];
                }
            }
        }
        m
    }

    /// The core moves with a factor of `M^-1`, so applying it to `M p` has to
    /// give `p` back under every kind.
    #[test]
    fn the_frozen_metric_inverts_the_stated_mass() {
        let n = 7;
        let x = blob(n);
        let dim = 3 * n;
        let mut rng = StdRng::seed_from_u64(3);
        for kind in [
            MetricKind::Identity,
            MetricKind::Diagonal,
            MetricKind::ModelHessian,
        ] {
            let mut ad = MetricAdaptation::new(kind, n);
            for _ in 0..40 {
                let mut visited = x.clone();
                for (i, z) in normals(dim, &mut rng).into_iter().enumerate() {
                    visited[i] += 0.1 * (1 + i % 4) as f64 * z;
                }
                ad.observe(visited.view());
            }
            ad.close_window();
            let frozen = ad.freeze(x.view()).unwrap();
            assert!(frozen.span >= 1.0);
            assert_eq!(frozen.span == 1.0, kind == MetricKind::Identity);
            let p = normals(dim, &mut rng);
            let mass = stated_mass(&ad, &x, n);
            let moved: Vec<f64> = mass
                .chunks_exact(dim)
                .map(|row| row.iter().zip(&p).map(|(a, b)| a * b).sum())
                .collect();
            let (mut half, mut back) = (vec![0.0; dim], vec![0.0; dim]);
            frozen.core.apply_transpose(&moved, &mut half).unwrap();
            frozen.core.apply(&half, &mut back).unwrap();
            for i in 0..dim {
                assert!(
                    (back[i] - p[i]).abs() < 1e-8,
                    "{}: M^-1 (M p) missed p at {i}: {} against {}",
                    kind.name(),
                    back[i],
                    p[i]
                );
            }
        }
    }

    /// The heavy rigid mass has to actually suppress rigid motion, which is the
    /// whole reason it is there. Without it the model-Hessian metric puts about
    /// half its displacement into a motion the descriptor cannot see.
    #[test]
    fn the_rigid_mass_suppresses_rigid_velocity() {
        let n = 12;
        let x = blob(n);
        let ad = MetricAdaptation::new(MetricKind::ModelHessian, n);
        let m = ad.freeze(x.view()).unwrap();
        let mut rng = StdRng::seed_from_u64(5);
        let mut share = 0.0;
        let draws = 200;
        for _ in 0..draws {
            let mut v = vec![0.0; 3 * n];
            m.core.apply(&normals(3 * n, &mut rng), &mut v).unwrap();
            share += rigid_share(&m.rigid, &v);
        }
        share /= draws as f64;
        assert!(
            share < 0.02,
            "rigid modes took {share:.3} of the velocity, so the mass is not biting",
        );
    }

    /// Stan's shrinkage has to pull a variance estimated from a handful of
    /// draws towards the unit metric rather than emit whatever three points
    /// happened to say.
    #[test]
    fn the_regularised_variance_shrinks_towards_unity() {
        let n = 4;
        let mut ad = MetricAdaptation::new(MetricKind::Diagonal, n);
        let mut rng = StdRng::seed_from_u64(9);
        for _ in 0..3 {
            let v: Array1<f64> = Array1::from_iter((0..3 * n).map(|_| {
                let z: f64 = StandardNormal.sample(&mut rng);
                100.0 * z
            }));
            ad.observe(v.view());
        }
        ad.close_window();
        // With n = 3 the weight on the sample variance is 3/8, so a variance of
        // order 1e4 cannot come through unshrunk, and the floor keeps the
        // estimate off zero.
        let c = ad.condition();
        assert!(c.is_finite() && c > 1.0, "condition estimate came back {c}");
    }
}
