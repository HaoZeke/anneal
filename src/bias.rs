//! `trait Bias<S>`: cost-augmenting operator for enhanced-sampling
//! methods inside SA. The standard well-tempered metadynamics
//! (Barducci/Bussi/Parrinello 2008) is the canonical impl; the trait
//! is open so SGOOP-style or VES bias kernels can implement the same surface.
//!
//! In the typed algebra, `Bias` augments the cost as
//! `F_eff(x) = F(x) + V(s(x))`. `Sampler` sees `F_eff` via a wrapped
//! objective, while the bias remains stateful: `deposit` mutates internal
//! state and `potential` reads it.
//! This keeps biasing in the objective transform instead of folding it into
//! the sampler implementation.

use crate::error::InputError;
use crate::input;
use ndarray::{Array1, Array2, ArrayView1};

#[cfg(test)]
mod distance_bound_tests;
#[cfg(test)]
mod pair_threshold_tests;

#[cfg(test)]
std::thread_local! {
    static PAIR_SPECTRUM_PREPARATIONS: std::cell::Cell<usize> = const {
        std::cell::Cell::new(0)
    };
}

#[cfg(test)]
pub(crate) fn pair_spectrum_preparation_count() -> usize {
    PAIR_SPECTRUM_PREPARATIONS.with(std::cell::Cell::get)
}

/// Cost-augmenting bias on a low-dimensional collective variable `s = phi(x)`.
/// Implementors maintain internal state that is updated by `deposit`
/// and read by `potential`.
pub trait Bias: Send + Sync {
    /// Map a position to its CV value.
    fn cv(&self, x: ArrayView1<f64>) -> Array1<f64>;

    /// Bias potential at the CV value `s`.
    fn potential(&self, s: ArrayView1<f64>) -> f64;

    /// Deposit a Gaussian at CV value `s` at temperature `temp`.
    /// Mutating; the well-tempered weight depends on the current
    /// `potential(s)` and `temp`.
    fn deposit(&mut self, s: ArrayView1<f64>, temp: f64);

    /// Reweighting factor `exp(+V(s) / T)` for post-hoc unbiasing of
    /// observables computed under the biased ensemble.
    fn reweight(&self, s: ArrayView1<f64>, temp: f64) -> f64 {
        libm::exp(self.potential(s) / temp)
    }
}

/// Well-tempered metadynamics (Barducci, Bussi, Parrinello 2008).
///
/// State: a 2D grid of bin values storing the deposited bias.
/// The deposit rule is `w_k = w_0 * exp(-V_{k-1}(s_k) / ((gamma - 1) * T))`,
/// so the asymptotic bias is `V_inf(s) = -((gamma - 1)/gamma) * F(s)`.
///
/// Asymmetric box bounds are supported on each CV axis. The CV map
/// is a fixed linear projection from `R^dim` to `R^2` configured at
/// construction time -- typical use: pass the top-2 TICA components.
pub struct WellTemperedBias {
    /// Linear projection `phi: R^dim -> R^2`, shape (dim, 2).
    pub projector: Array2<f64>,
    /// Mean offset in `R^dim` subtracted before projection.
    pub mu: Array1<f64>,
    /// CV-space lower corner.
    pub low: [f64; 2],
    /// CV-space upper corner.
    pub high: [f64; 2],
    /// Gaussian width in CV space.
    pub sigma: f64,
    /// Initial deposition height.
    pub w0: f64,
    /// Well-tempered bias factor; `gamma > 1`.
    pub gamma: f64,
    /// Number of bins per CV axis.
    pub grid_n: usize,
    /// Bias values on the `(grid_n, grid_n)` grid.
    pub v: Array2<f64>,
}

impl WellTemperedBias {
    /// Constructs with the given linear projector + bias parameters.
    /// Requires gamma > 1, sigma > 0, and grid_n >= 2.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        projector: Array2<f64>,
        mu: Array1<f64>,
        low: [f64; 2],
        high: [f64; 2],
        sigma: f64,
        w0: f64,
        gamma: f64,
        grid_n: usize,
    ) -> Self {
        assert!(gamma > 1.0, "gamma must be > 1");
        assert!(sigma > 0.0, "sigma must be > 0");
        assert!(grid_n >= 2, "grid_n must be >= 2");
        assert!(low[0] < high[0] && low[1] < high[1], "low < high required");
        assert_eq!(projector.shape()[1], 2, "projector must be (dim, 2)");
        assert_eq!(
            projector.shape()[0],
            mu.len(),
            "mu / projector dim mismatch"
        );
        Self {
            projector,
            mu,
            low,
            high,
            sigma,
            w0,
            gamma,
            grid_n,
            v: Array2::zeros((grid_n, grid_n)),
        }
    }

    /// Returns the (i_f, j_f) fractional grid indices for the CV value `s`.
    fn frac_indices(&self, s: ArrayView1<f64>) -> (f64, f64) {
        let sx = s[0].clamp(self.low[0], self.high[0]);
        let sy = s[1].clamp(self.low[1], self.high[1]);
        let i_f = (sx - self.low[0]) / (self.high[0] - self.low[0]) * (self.grid_n as f64 - 1.0);
        let j_f = (sy - self.low[1]) / (self.high[1] - self.low[1]) * (self.grid_n as f64 - 1.0);
        (i_f, j_f)
    }
}

impl Bias for WellTemperedBias {
    fn cv(&self, x: ArrayView1<f64>) -> Array1<f64> {
        let n = x.len();
        let mut centred = Array1::zeros(n);
        for i in 0..n {
            centred[i] = x[i] - self.mu[i];
        }
        // s = projector^T * centred, shape (2,).
        let mut s = Array1::zeros(2);
        for d in 0..2 {
            let mut acc = 0.0;
            for i in 0..n {
                acc += self.projector[[i, d]] * centred[i];
            }
            s[d] = acc;
        }
        s
    }

    fn potential(&self, s: ArrayView1<f64>) -> f64 {
        let (i_f, j_f) = self.frac_indices(s);
        let i0 = (i_f.floor() as usize).min(self.grid_n - 2);
        let j0 = (j_f.floor() as usize).min(self.grid_n - 2);
        let di = i_f - i0 as f64;
        let dj = j_f - j0 as f64;
        let v00 = self.v[[i0, j0]];
        let v10 = self.v[[i0 + 1, j0]];
        let v01 = self.v[[i0, j0 + 1]];
        let v11 = self.v[[i0 + 1, j0 + 1]];
        v00 * (1.0 - di) * (1.0 - dj)
            + v10 * di * (1.0 - dj)
            + v01 * (1.0 - di) * dj
            + v11 * di * dj
    }

    fn deposit(&mut self, s: ArrayView1<f64>, temp: f64) {
        let v_at_s = self.potential(s);
        let w = self.w0 * libm::exp(-v_at_s / ((self.gamma - 1.0) * temp));
        let dx = (self.high[0] - self.low[0]) / (self.grid_n as f64 - 1.0);
        let dy = (self.high[1] - self.low[1]) / (self.grid_n as f64 - 1.0);
        let two_sigma2 = 2.0 * self.sigma * self.sigma;
        for i in 0..self.grid_n {
            let gx = self.low[0] + i as f64 * dx;
            for j in 0..self.grid_n {
                let gy = self.low[1] + j as f64 * dy;
                let dx2 = (gx - s[0]).powi(2) + (gy - s[1]).powi(2);
                self.v[[i, j]] += w * libm::exp(-dx2 / two_sigma2);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Raw;
    impl Fingerprint for Raw {
        fn describe(&self, x: ArrayView1<f64>) -> Array1<f64> {
            x.to_owned()
        }
    }

    struct CountedLine {
        calls: Arc<AtomicUsize>,
    }

    impl BasinMetric for CountedLine {
        fn distance(&self, a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64 {
            self.calls.fetch_add(1, Ordering::Relaxed);
            (a[0] - b[0]).abs()
        }

        fn is_euclidean(&self) -> bool {
            true
        }
    }

    fn operation_cost(centres: usize) -> (usize, usize, usize) {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut index = BasinIndex::new(Raw, 0.25).with_metric(Box::new(CountedLine {
            calls: Arc::clone(&calls),
        }));
        for i in 0..centres {
            assert_eq!(index.push(array![2.0 * i as f64]), i);
        }
        let insert_calls_per_basin = calls.load(Ordering::Relaxed).div_ceil(centres);
        let query = array![-1.0];
        calls.store(0, Ordering::Relaxed);
        assert!(
            index
                .centres
                .iter()
                .rev()
                .all(|centre| index.metric.distance_bounded(
                    centre.view(),
                    query.view(),
                    index.merge_radius
                ) > index.merge_radius)
        );
        let linear = calls.load(Ordering::Relaxed);
        calls.store(0, Ordering::Relaxed);
        assert_eq!(index.lookup(query.view()), None);
        (
            linear,
            calls.load(Ordering::Relaxed),
            insert_calls_per_basin,
        )
    }

    #[test]
    fn index_work_is_sublinear_in_the_number_of_basins() {
        let small_n = 256;
        let large_n = 4_096;
        let (small_linear, small, small_insert) = operation_cost(small_n);
        let (large_linear, large, large_insert) = operation_cost(large_n);
        eprintln!(
            "basin lookup distance calls per miss: \
             linear n={small_n}: {small_linear}, tree n={small_n}: {small}; \
             linear n={large_n}: {large_linear}, tree n={large_n}: {large}; \
             tree insertion calls per basin: n={small_n}: {small_insert}, \
             n={large_n}: {large_insert}"
        );
        assert_eq!((small_linear, large_linear), (small_n, large_n));
        assert!(large < large_linear);
        assert!(
            large * small_n < small * large_n,
            "distance work scaled linearly: {small} calls at {small_n}, \
             {large} calls at {large_n}"
        );
        assert!(
            large_insert * small_n < small_insert * large_n,
            "insertion work scaled linearly: {small_insert} calls per basin at {small_n}, \
             {large_insert} calls per basin at {large_n}"
        );
    }

    #[test]
    fn a_custom_metric_never_sees_mismatched_descriptor_lengths() {
        struct SameLengthOnly;
        impl BasinMetric for SameLengthOnly {
            fn distance(&self, a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64 {
                assert_eq!(a.len(), b.len());
                EuclideanMetric.distance(a, b)
            }
        }

        let mut index = BasinIndex::new(Raw, 0.1).with_metric(Box::new(SameLengthOnly));
        assert_eq!(index.basin_of(array![0.0].view()), 0);
        assert_eq!(index.basin_of(array![0.0, 0.0].view()), 1);
        assert_eq!(index.lookup(array![0.05].view()), Some(0));
        assert_eq!(index.lookup(array![0.05, 0.05].view()), Some(1));
    }

    /// Euclidean distance with no triangle key, so the ball tree is the index.
    struct EuclideanNoKey;

    impl BasinMetric for EuclideanNoKey {
        fn distance(&self, a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64 {
            EuclideanMetric.distance(a, b)
        }

        fn distance_bounded(&self, a: ArrayView1<f64>, b: ArrayView1<f64>, bound: f64) -> f64 {
            EuclideanMetric.distance_bounded(a, b, bound)
        }

        fn is_euclidean(&self) -> bool {
            true
        }
    }

    /// Newest centre whose plain Euclidean distance is within `radius`.
    fn exhaustive_scan(
        centres: &[Array1<f64>],
        query: ArrayView1<f64>,
        radius: f64,
    ) -> Option<usize> {
        centres.iter().enumerate().rev().find_map(|(i, centre)| {
            (centre.len() == query.len()
                && EuclideanMetric.distance(centre.view(), query) <= radius)
                .then_some(i)
        })
    }

    #[test]
    fn lookup_matches_the_exhaustive_scan_at_the_seat_cap() {
        let radius = 0.5;
        let cap = 4;
        for dim in [8usize, 40] {
            let centres: Vec<Array1<f64>> = (0..cap)
                .map(|i| {
                    let mut value = vec![0.0; dim];
                    value[0] = i as f64 * 10.0;
                    Array1::from(value)
                })
                .collect();
            let mut keyed = BasinIndex::new(Raw, radius).with_cap(cap);
            let mut unkeyed = BasinIndex::new(Raw, radius)
                .with_cap(cap)
                .with_metric(Box::new(EuclideanNoKey));
            for centre in &centres {
                let next = keyed.n_basins();
                assert_eq!(keyed.push(centre.clone()), next);
                assert_eq!(unkeyed.push(centre.clone()), next);
            }
            assert!(keyed.tree.is_none(), "a keyed metric does not build a tree");
            assert!(unkeyed.tree.is_some(), "a keyless metric keeps the tree");
            assert!(keyed.seats_full() && unkeyed.seats_full());
            let refused = Array1::from(vec![100.0; dim]);
            assert_eq!(keyed.push(refused.clone()), cap - 1);
            assert_eq!(unkeyed.push(refused.clone()), cap - 1);
            assert_eq!(keyed.n_basins(), cap);
            assert_eq!(unkeyed.n_basins(), cap);

            let mut on_radius = centres[cap - 1].to_vec();
            on_radius[1] += radius;
            let mut outside = centres[cap - 1].to_vec();
            outside[1] += radius + 1.0e-6;
            let mut older = centres[0].to_vec();
            older[1] += radius * 0.5;
            let queries = [
                centres[0].clone(),
                centres[cap - 1].clone(),
                Array1::from(on_radius),
                Array1::from(outside),
                Array1::from(older),
                refused,
            ];
            for query in &queries {
                let want = exhaustive_scan(&centres, query.view(), radius);
                assert_eq!(keyed.lookup(query.view()), want, "keyed dim {dim}");
                assert_eq!(unkeyed.lookup(query.view()), want, "tree dim {dim}");
            }
            assert_eq!(
                keyed.lookup(Array1::from(vec![100.0; dim]).view()),
                None,
                "lookup does not invent a seat"
            );
            assert_eq!(keyed.n_basins(), cap);
            assert_eq!(
                keyed.basin_of(Array1::from(vec![100.0; dim]).view()),
                cap - 1
            );
        }
    }

    /// A custom metric has no ball tree. The walk must reject on the key
    /// before asking for a distance, then stop at the newest centre inside
    /// the radius.
    #[test]
    fn a_custom_metric_stops_at_the_newest_in_radius_hit() {
        struct CountingShape {
            calls: Arc<AtomicUsize>,
        }
        impl BasinMetric for CountingShape {
            fn distance(&self, a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64 {
                self.calls.fetch_add(1, Ordering::SeqCst);
                EuclideanMetric.distance(a, b)
            }

            fn distance_bounded(&self, a: ArrayView1<f64>, b: ArrayView1<f64>, _bound: f64) -> f64 {
                self.calls.fetch_add(1, Ordering::SeqCst);
                EuclideanMetric.distance(a, b)
            }

            fn key(&self, v: ArrayView1<f64>) -> Option<f64> {
                v.first().copied()
            }
        }

        let calls = Arc::new(AtomicUsize::new(0));
        let mut index = BasinIndex::new(Raw, 0.5).with_metric(Box::new(CountingShape {
            calls: Arc::clone(&calls),
        }));
        // 0 is the closest. 1 is inside the radius and newer. 2 is inside
        // the key window and outside the radius. 3 is the newest and the
        // key alone puts it outside.
        index.push(array![0.0, 0.0]);
        index.push(array![0.2, 0.0]);
        index.push(array![0.4, 0.4]);
        index.push(array![9.0, 0.0]);
        assert!(index.tree.is_none(), "a custom metric keeps no tree");
        calls.store(0, Ordering::SeqCst);
        assert_eq!(index.lookup(array![0.0, 0.0].view()), Some(1));
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "the key skip and the early stop leave two distances"
        );
        calls.store(0, Ordering::SeqCst);
        assert_eq!(index.lookup(array![0.2, 0.0].view()), Some(2));
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "the newest centre inside the radius is the only distance"
        );
    }

    #[test]
    fn the_metric_tree_matches_linear_newest_first_lookup() {
        fn axis(dim: usize, head: f64) -> Array1<f64> {
            let mut value = vec![0.0; dim];
            value[0] = head;
            Array1::from(value)
        }

        let radius = 0.5;
        let dim = 8;
        let mut index = BasinIndex::new(Raw, radius).with_metric(Box::new(EuclideanNoKey));
        let mut centres = Vec::new();
        for head in [0.0, -radius, radius, 2.0] {
            let centre = axis(dim, head);
            centres.push(centre.clone());
            index.push(centre);
        }
        assert!(
            index.tree.is_some(),
            "a keyless Euclidean metric keeps the tree"
        );
        // From the origin, index 0 is interior, 1 and 2 sit on the radius,
        // and 3 is outside. The newer boundary centre wins.
        let origin = axis(dim, 0.0);
        assert_eq!(
            EuclideanMetric.distance(centres[2].view(), origin.view()),
            radius
        );
        assert_eq!(index.lookup(origin.view()), Some(2));
        assert_eq!(
            index.lookup(origin.view()),
            exhaustive_scan(&centres, origin.view(), radius)
        );
        // Both boundary centres are exactly one radius from the origin, so
        // the same query is a tie. A query on the far boundary of the newer
        // centre still accepts that centre and refuses the older one.
        let outside = axis(dim, radius + radius);
        assert_eq!(
            EuclideanMetric.distance(centres[2].view(), outside.view()),
            radius
        );
        assert!(EuclideanMetric.distance(centres[0].view(), outside.view()) > radius);
        assert_eq!(index.lookup(outside.view()), Some(2));
        assert_eq!(
            index.lookup(outside.view()),
            exhaustive_scan(&centres, outside.view(), radius)
        );

        let mut state = 0x5A17_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for dim in [8usize, 48] {
            for radius in [0.2, 0.5, 1.5] {
                let centres: Vec<Array1<f64>> = (0..40)
                    .map(|_| Array1::from((0..dim).map(|_| next() * 2.0 - 1.0).collect::<Vec<_>>()))
                    .collect();
                let mut index = BasinIndex::new(Raw, radius).with_metric(Box::new(EuclideanNoKey));
                for centre in &centres {
                    index.push(centre.clone());
                }
                assert!(index.tree.is_some());
                let mut queries = centres.clone();
                queries.push(axis(dim, 0.0));
                queries.push(axis(dim, radius));
                for query in &queries {
                    assert_eq!(
                        index.lookup(query.view()),
                        exhaustive_scan(&centres, query.view(), radius),
                        "dim {dim} radius {radius}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_capped_index_reuses_the_latest_seat() {
        let mut index = BasinIndex::new(Raw, 0.1).with_cap(2);
        assert_eq!(index.basin_of(array![0.0].view()), 0);
        assert_eq!(index.basin_of(array![1.0].view()), 1);
        assert_eq!(index.n_basins(), 2);
        assert_eq!(index.basin_of(array![5.0].view()), 1);
        assert_eq!(index.n_basins(), 2);
        assert!(index.seats_full());
        assert_eq!(index.visits(1), 2);
        assert_eq!(index.centre(1), array![1.0].view());
    }

    #[test]
    fn a_capped_bias_deposits_on_the_latest_seat() {
        let mut bias = BasinBias::new(Raw, 0.1, 1.0, 5.0);
        bias.cap_basins(2);
        bias.deposit(array![0.0].view(), 1.0);
        bias.deposit(array![1.0].view(), 1.0);
        let first = bias.well_depth(0);
        let before = bias.well_depth(1);
        bias.deposit(array![5.0].view(), 1.0);
        bias.deposit_scaled_n(array![5.0].view(), 1.0, 1.0, 4);
        assert_eq!(bias.deposit_at(array![5.0].view(), None, 1.0), 1);
        let aliased = bias.well_depth(1);
        bias.import_well(array![9.0], 1.0e9);
        bias.merge_wells(&[(array![9.0], 1.0e9)], 0.5, false);
        assert_eq!(bias.n_basins(), 2);
        assert!(aliased > before);
        assert_eq!(bias.well_depth(1), aliased);
        assert_eq!(bias.well_depth(0), first);
        assert_eq!(bias.potential(array![0.05].view()), bias.well_depth(0));
        assert_eq!(bias.potential(array![0.95].view()), bias.well_depth(1));
    }

    fn identity_projector_2d() -> WellTemperedBias {
        // 2D identity projector: CV is x itself.
        let projector = array![[1.0, 0.0], [0.0, 1.0]];
        let mu = array![0.0, 0.0];
        WellTemperedBias::new(projector, mu, [-5.0, -5.0], [5.0, 5.0], 0.5, 1.0, 5.0, 32)
    }

    /// The prune is exact, so it has to agree with an exhaustive scan on every
    /// query. A metric that reports no key is the exhaustive scan, which makes
    /// this a comparison of the two paths through the same code on the same
    /// data.
    #[test]
    fn the_triangle_prune_agrees_with_an_exhaustive_scan() {
        /// The descriptor is the state, so the test exercises the index and
        /// not a fingerprint.
        struct RawFingerprint;
        impl Fingerprint for RawFingerprint {
            fn describe(&self, x: ArrayView1<f64>) -> Array1<f64> {
                x.to_owned()
            }
        }

        /// Euclidean distance with the key suppressed.
        struct NoKey;
        impl BasinMetric for NoKey {
            fn distance(&self, a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64 {
                EuclideanMetric.distance(a, b)
            }
        }

        let mut rng = 88172645463325252u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) as f64 / (1u64 << 53) as f64
        };
        let dim = 24;
        let points: Vec<Array1<f64>> = (0..300)
            .map(|_| Array1::from((0..dim).map(|_| next() * 3.0).collect::<Vec<_>>()))
            .collect();

        for radius in [0.05, 0.4, 1.2, 3.0] {
            let mut fast = BasinIndex::new(RawFingerprint, radius);
            let mut slow = BasinIndex::new(RawFingerprint, radius).with_metric(Box::new(NoKey));
            for p in &points {
                let a = fast.basin_of(p.view());
                let b = slow.basin_of(p.view());
                assert_eq!(
                    a, b,
                    "radius {radius}: pruned scan gave {a:?}, exhaustive {b:?}"
                );
            }
            assert_eq!(fast.n_basins(), slow.n_basins(), "radius {radius}");
        }
    }

    #[test]
    fn potential_is_zero_before_deposit() {
        let b = identity_projector_2d();
        let s = array![0.0, 0.0];
        assert_eq!(b.potential(s.view()), 0.0);
    }

    #[test]
    fn a_gossip_step_moves_two_biases_toward_their_average() {
        let f = SortedPairs { n_points: 2 };
        let mut a = BasinBias::new(f, 0.05, 1.0, 10.0);
        let mut b = BasinBias::new(SortedPairs { n_points: 2 }, 0.05, 1.0, 10.0);
        let p = ndarray::array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let q = ndarray::array![0.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        for _ in 0..4 {
            a.deposit(a.cv(p.view()).view(), 1.0);
        }
        b.deposit(b.cv(p.view()).view(), 1.0);
        b.deposit(b.cv(q.view()).view(), 1.0);
        let va = a.well_depth(0);
        let vb = b.well_depth(0);
        let vq = b.well_depth(1);
        let theirs = b.wells();
        a.merge_wells(&theirs, 0.5, true);
        assert!((a.well_depth(0) - 0.5 * (va + vb)).abs() < 1e-12);
        assert_eq!(a.n_basins(), 2, "the well only b held opens in a");
        assert!((a.well_depth(1) - 0.5 * vq).abs() < 1e-12);
        // A stubborn step keeps most of the own view.
        let before = a.well_depth(0);
        a.merge_wells(&[(a.cv(p.view()), 0.0)], 0.1, true);
        assert!((a.well_depth(0) - 0.9 * before).abs() < 1e-12);
        // Out-of-range weights are refused, not clamped.
        a.merge_wells(&theirs, 1.5, true);
        assert!((a.well_depth(0) - 0.9 * before).abs() < 1e-12);
        // A sparsified table leaves unmatched local wells alone and comes
        // deepest first.
        let top = b.deepest_wells(1);
        assert_eq!(top.len(), 1);
        assert!((top[0].1 - b.well_depth(0).max(b.well_depth(1))).abs() < 1e-12);
        let untouched = a.well_depth(1);
        a.merge_wells(&[(a.cv(p.view()), a.well_depth(0))], 0.5, false);
        assert!((a.well_depth(1) - untouched).abs() < 1e-12);
    }

    #[test]
    fn deposit_increases_potential_at_centre() {
        let mut b = identity_projector_2d();
        let s = array![1.0, 1.0];
        let v_before = b.potential(s.view());
        b.deposit(s.view(), 1.0);
        let v_after = b.potential(s.view());
        assert!(
            v_after > v_before,
            "deposit should increase V at the deposit point: {v_before} -> {v_after}",
        );
    }

    #[test]
    fn well_tempered_height_decays_with_existing_bias() {
        let mut b = identity_projector_2d();
        let s = array![0.0, 0.0];
        // Deposit 10x at the same place; the height should monotonically shrink.
        let mut last_increment = f64::INFINITY;
        for _ in 0..10 {
            let v_before = b.potential(s.view());
            b.deposit(s.view(), 1.0);
            let v_after = b.potential(s.view());
            let delta = v_after - v_before;
            assert!(delta > 0.0);
            assert!(
                delta <= last_increment + 1e-12,
                "well-tempered height failed to decay"
            );
            last_increment = delta;
        }
    }
}

/// Well-tempered repulsion over fingerprint-defined search regions.
///
/// Descriptors within `merge_radius` share a history penalty. The fingerprint,
/// metric and radius define coverage granularity; proximity does not prove
/// that two states belong to the same minimum or energy funnel. Deposits do
/// not require gradients, quenches or stationary-point certificates.
///
/// Local visits and imported visits both raise the penalty, discouraging
/// redundant exploration. Only local arrivals enter publishable visit deltas;
/// imported information must not circulate as newly performed search work.
/// A driver retains its best state under the original objective separately
/// from the bias used to choose exploration moves.
///
/// The fingerprint should respect the objective's declared symmetries when
/// equivalent states are intended to share coverage. [`SortedPairs`] provides
/// translation-, rotation- and permutation-invariant features for point sets;
/// arbitrary design spaces can supply their own [`Fingerprint`] and metric.
pub struct BasinBias<F: Fingerprint> {
    index: BasinIndex<F>,
    w0: f64,
    gamma: f64,
    v: Vec<f64>,
    /// Local and imported deposits, used by the visit-dependent height.
    /// The index counts only this bias owner's actual search arrivals.
    deposit_counts: Vec<u64>,
    /// Whether each deposit carries the configurational entropy of the
    /// basin it lands on, \(T\ln n\) for a basin reached \(n\) ways.
    pub entropic: bool,
}

/// A dynamically balanced ball tree over Euclidean basin descriptors.
///
/// Every node's ball contains every descriptor below it. Lookup can therefore
/// discard a whole subtree by the triangle inequality, while subtree rebuilds
/// keep insertion work sublinear on the measured ordered stream.
struct MetricTree {
    pivot: usize,
    radius: f64,
    size: usize,
    nearer: Option<Box<Self>>,
    farther: Option<Box<Self>>,
}

impl MetricTree {
    fn singleton(pivot: usize) -> Self {
        Self {
            pivot,
            radius: 0.0,
            size: 1,
            nearer: None,
            farther: None,
        }
    }

    fn distance(
        metric: &dyn BasinMetric,
        centres: &[Array1<f64>],
        left: usize,
        right: usize,
    ) -> f64 {
        if centres[left].len() != centres[right].len() {
            return f64::INFINITY;
        }
        let distance = metric.distance(centres[left].view(), centres[right].view());
        if distance.is_finite() {
            distance
        } else {
            f64::INFINITY
        }
    }

    fn build(metric: &dyn BasinMetric, centres: &[Array1<f64>], mut indices: Vec<usize>) -> Self {
        let Some(pivot) = indices.pop() else {
            panic!("a metric tree is built from a basin");
        };
        if indices.is_empty() {
            return Self::singleton(pivot);
        }

        let mut by_distance: Vec<(usize, f64)> = indices
            .into_iter()
            .map(|index| (index, Self::distance(metric, centres, pivot, index)))
            .collect();
        by_distance.sort_unstable_by(|(left_i, left_d), (right_i, right_d)| {
            left_d.total_cmp(right_d).then_with(|| left_i.cmp(right_i))
        });
        let radius = by_distance
            .iter()
            .map(|(_, distance)| *distance)
            .fold(0.0, f64::max);
        let farther = by_distance.split_off(by_distance.len().div_ceil(2));
        let nearer = by_distance;
        let nearer = (!nearer.is_empty()).then(|| {
            Box::new(Self::build(
                metric,
                centres,
                nearer.into_iter().map(|(index, _)| index).collect(),
            ))
        });
        let farther = (!farther.is_empty()).then(|| {
            Box::new(Self::build(
                metric,
                centres,
                farther.into_iter().map(|(index, _)| index).collect(),
            ))
        });
        let mut tree = Self {
            pivot,
            radius,
            size: 1,
            nearer,
            farther,
        };
        tree.refresh();
        tree
    }

    fn refresh(&mut self) {
        self.size = 1;
        for child in [&self.nearer, &self.farther].into_iter().flatten() {
            self.size += child.size;
        }
    }

    fn collect_indices(&self, indices: &mut Vec<usize>) {
        indices.push(self.pivot);
        if let Some(child) = &self.nearer {
            child.collect_indices(indices);
        }
        if let Some(child) = &self.farther {
            child.collect_indices(indices);
        }
    }

    fn insert(&mut self, index: usize, metric: &dyn BasinMetric, centres: &[Array1<f64>]) {
        let distance = Self::distance(metric, centres, self.pivot, index);
        self.radius = self.radius.max(distance);

        match (&mut self.nearer, &mut self.farther) {
            (slot @ None, _) | (_, slot @ None) => {
                *slot = Some(Box::new(Self::singleton(index)));
            }
            (Some(nearer), Some(farther)) => {
                let to_nearer = Self::distance(metric, centres, nearer.pivot, index);
                let to_farther = Self::distance(metric, centres, farther.pivot, index);
                let nearer_growth = (to_nearer - nearer.radius).max(0.0);
                let farther_growth = (to_farther - farther.radius).max(0.0);
                if nearer_growth < farther_growth
                    || (nearer_growth == farther_growth && nearer.size <= farther.size)
                {
                    nearer.insert(index, metric, centres);
                } else {
                    farther.insert(index, metric, centres);
                }
            }
        }
        self.refresh();

        let largest_child = self
            .nearer
            .iter()
            .chain(&self.farther)
            .map(|child| child.size)
            .max()
            .unwrap_or(0);
        if largest_child.saturating_mul(3) > self.size.saturating_mul(2) {
            let mut indices = Vec::with_capacity(self.size);
            self.collect_indices(&mut indices);
            *self = Self::build(metric, centres, indices);
        }
    }

    fn collect_candidates(
        &self,
        metric: &dyn BasinMetric,
        centres: &[Array1<f64>],
        query: ArrayView1<f64>,
        merge_radius: f64,
        candidates: &mut Vec<(usize, f64)>,
    ) {
        if centres[self.pivot].len() != query.len() {
            if let Some(child) = &self.nearer {
                child.collect_candidates(metric, centres, query, merge_radius, candidates);
            }
            if let Some(child) = &self.farther {
                child.collect_candidates(metric, centres, query, merge_radius, candidates);
            }
            return;
        }
        let bound = self.radius + merge_radius;
        let distance = metric.distance_bounded(centres[self.pivot].view(), query, bound);
        let rounding = SUM_ORDER_GAP * bound.abs().max(1.0);
        if distance.is_finite() && distance > bound + rounding {
            return;
        }

        candidates.push((self.pivot, distance));
        if let Some(child) = &self.nearer {
            child.collect_candidates(metric, centres, query, merge_radius, candidates);
        }
        if let Some(child) = &self.farther {
            child.collect_candidates(metric, centres, query, merge_radius, candidates);
        }
    }
}

/// Which fingerprint-defined region a state occupies, with no potential attached.
///
/// The region-indexing half of [`BasinBias`], split out because more than one
/// mechanism needs to ask "have I been here before" and only one of them
/// answers by depositing. History-conditioned escape uses the same rule to
/// decide how hard to push next, and reading that off a bias would tie the two
/// together: under replica exchange each rung owns its own bias, so the basin
/// numbering of one rung means nothing in another, while a controller
/// following one chain needs a numbering that outlives the swap. These region
/// identifiers are not minimum certificates or proofs of structural equivalence.
pub struct BasinIndex<F: Fingerprint> {
    fingerprint: F,
    metric: Box<dyn BasinMetric>,
    merge_radius: f64,
    centres: Vec<Array1<f64>>,
    /// Last 32 components of each centre, packed in basin order.
    ///
    /// The suffix test is the one that separates most isomers, and it
    /// only needs those components. Keeping them together means a miss
    /// does not load the rest of the descriptor.
    centre_suffix: Vec<f64>,
    /// Triangle-inequality keys, parallel to `centres`.
    keys: Vec<Option<f64>>,
    /// Block sums of every centre, packed in basin order.
    ///
    /// A centre that the key cannot rule out is most often still several
    /// radii away. The block sums bound its distance from below at one
    /// read in thirty-two, so most of those centres are dismissed without
    /// touching the descriptor.
    centre_blocks: Vec<f64>,
    /// Where each centre's block sums start in `centre_blocks`.
    block_start: Vec<usize>,
    /// Largest entry magnitude of each centre, which bounds the rounding
    /// of its block sums. Infinite for a centre with a non-finite entry.
    centre_magnitude: Vec<f64>,
    /// Exact Euclidean metric tree over every centre.
    tree: Option<Box<MetricTree>>,
    visits: Vec<u64>,
    /// Most seats the index opens. `None` grows with every new region.
    cap: Option<usize>,
}

impl<F: Fingerprint> BasinIndex<F> {
    /// Index over `fingerprint`, calling two states the same within
    /// `merge_radius`.
    pub fn new(fingerprint: F, merge_radius: f64) -> Self {
        assert!(merge_radius > 0.0, "merge_radius must be > 0");
        Self {
            fingerprint,
            metric: Box::new(EuclideanMetric),
            merge_radius,
            centres: Vec::new(),
            centre_suffix: Vec::new(),
            keys: Vec::new(),
            centre_blocks: Vec::new(),
            block_start: Vec::new(),
            centre_magnitude: Vec::new(),
            tree: None,
            visits: Vec::new(),
            cap: None,
        }
    }

    /// Stops opening seats once `cap` regions are registered.
    ///
    /// A lookup walks every seat that the triangle test cannot skip. An
    /// uncapped index makes that walk longer on every later hop. Past the
    /// cap a region that matches no seat reuses the latest one, so the
    /// walk stops growing. The cap is at least one.
    pub fn with_cap(mut self, cap: usize) -> Self {
        self.cap = Some(cap.max(1));
        self
    }

    /// Whether another seat would pass the cap.
    pub fn seats_full(&self) -> bool {
        self.cap.is_some_and(|cap| self.centres.len() >= cap)
    }

    /// Installs a seat cap on an index that was built uncapped.
    pub fn set_cap(&mut self, cap: usize) {
        self.cap = Some(cap.max(1));
    }

    /// Replaces the distance used to decide sameness.
    pub fn with_metric(mut self, metric: Box<dyn BasinMetric>) -> Self {
        self.metric = metric;
        // Keys belong to the metric that produced them, so any already held
        // are recomputed rather than carried into a different distance.
        self.keys = self
            .centres
            .iter()
            .map(|c| self.metric.key(c.view()))
            .collect();
        self.tree = self.fresh_tree();
        self
    }

    /// Ball tree for a Euclidean metric that publishes no triangle key.
    ///
    /// A key rejects a centre with one subtraction, and the block bound
    /// rejects the rest without a pivot distance. Building the tree on
    /// top of those bounds repeats a full descriptor read per centre.
    /// With no key the pivot distance is the only bound, and the tree
    /// is the index.
    fn fresh_tree(&self) -> Option<Box<MetricTree>> {
        (self.metric.is_euclidean()
            && !self.centres.is_empty()
            && self.keys.iter().all(Option::is_none))
        .then(|| {
            Box::new(MetricTree::build(
                self.metric.as_ref(),
                &self.centres,
                (0..self.centres.len()).collect(),
            ))
        })
    }

    /// Descriptor of a state.
    pub fn describe(&self, x: ArrayView1<f64>) -> Array1<f64> {
        self.fingerprint.describe(x)
    }

    /// Whether the packed suffix of basin `i` is already past the radius.
    ///
    /// A sum of squares over any components is a lower bound on the
    /// squared distance, so skipping here cannot hide a centre that is
    /// inside the radius. The slack matches the packed full sum.
    fn suffix_separates(&self, index: usize, d: ArrayView1<f64>) -> bool {
        const SUFFIX: usize = 32;
        if d.len() <= SUFFIX || self.centre_suffix.len() != self.centres.len() * SUFFIX {
            return false;
        }
        let query = d.len() - SUFFIX;
        let base = index * SUFFIX;
        let limit = self.merge_radius * self.merge_radius;
        let mut acc = 0.0;
        for k in (0..SUFFIX).rev() {
            let diff = d[query + k] - self.centre_suffix[base + k];
            acc += diff * diff;
            if clearly_past(acc, limit, 1.0e-8) {
                return true;
            }
        }
        false
    }

    /// Whether the block sums of basin `i` already put it past the radius.
    ///
    /// By Cauchy-Schwarz the squared sum of a block's differences over the
    /// block length is at most the block's squared distance, so the sum of
    /// those terms is a lower bound on the squared distance. Each block
    /// difference is first shrunk by the most the rounding of its two block
    /// sums can have moved it, and the total must clear the same slack as
    /// the packed full sum, so a centre the full sum keeps is never skipped.
    /// The long end is summed first, where a sorted spectrum differs most.
    fn blocks_separate(&self, i: usize, query: &BlockSums) -> bool {
        let n = self.centres[i].len();
        let count = n.div_ceil(BLOCK);
        if query.sums.len() != count {
            return false;
        }
        let start = self.block_start[i];
        let centre = &self.centre_blocks[start..start + count];
        let magnitude = query.magnitude + self.centre_magnitude[i];
        let limit = self.merge_radius * self.merge_radius;
        let mut acc = 0.0;
        for b in (0..count).rev() {
            let width = (n - b * BLOCK).min(BLOCK);
            let slack = 2.0 * gamma(width) * width as f64 * magnitude;
            let gap = (query.sums[b] - centre[b]).abs() * (1.0 - f64::EPSILON) - slack;
            if gap > 0.0 {
                // Squaring `gap` before the division overflows once `gap`
                // exceeds the square root of the largest finite value, and
                // the infinite term skips a centre the plain walk keeps.
                // Dividing first leaves a finite quotient there.
                acc += gap * (gap / width as f64);
                if clearly_past(acc, limit, 1.0e-8) {
                    return true;
                }
            }
        }
        false
    }

    /// Index of the newest registered basin within `merge_radius`.
    ///
    /// The answer is the first centre inside the radius when centres are
    /// read newest first, rather than the nearest centre.
    ///
    /// A chain revisits the basin it is already in far more often than any
    /// other, measured at roughly nineteen proposals in twenty near a deep
    /// minimum, so the recent end is where the answer almost always is. A
    /// merge radius asks whether any centre is within it, so the linear
    /// walk stops at the first hit.
    ///
    /// With Euclidean distance an exhaustive scan was cheap. A shape
    /// distance costs milliseconds per comparison, and the full shape scan
    /// did not finish an LJ38 run.
    ///
    /// A metric with no ball tree, including a custom shape distance, walks
    /// newest first. The key, the block sums and the suffix run before any
    /// distance, and the first centre inside the radius is the answer. A
    /// Euclidean metric that publishes a key uses that same walk. A
    /// Euclidean metric with no key keeps the ball tree: the pivot distance
    /// is its bound, and the same filters then run on the centres the tree
    /// returns.
    pub fn lookup(&self, d: ArrayView1<f64>) -> Option<usize> {
        let Some(tree) = &self.tree else {
            return self.lookup_keyed(d);
        };
        let dk = self.metric.key(d);
        let bounded = self.metric.is_euclidean() && aggregate_rounding_is_small(d.len());
        let mut blocks: Option<BlockSums> = None;
        let mut candidates = Vec::new();
        tree.collect_candidates(
            self.metric.as_ref(),
            &self.centres,
            d,
            self.merge_radius,
            &mut candidates,
        );
        candidates.sort_unstable_by_key(|(index, _)| std::cmp::Reverse(*index));
        for (i, distance) in candidates {
            if self.centre_inside(i, d, dk, bounded, &mut blocks, distance) {
                return Some(i);
            }
        }
        None
    }

    /// Newest centre the key, the block bound and the suffix all keep,
    /// and whose bounded distance lies inside the radius.
    ///
    /// Every metric that does not keep a ball tree uses this walk: a
    /// Euclidean metric that publishes a key, and a custom metric. The
    /// filters run before the distance, and the scan returns at the first
    /// hit.
    fn lookup_keyed(&self, d: ArrayView1<f64>) -> Option<usize> {
        let dk = self.metric.key(d);
        let bounded = self.metric.is_euclidean() && aggregate_rounding_is_small(d.len());
        let mut blocks: Option<BlockSums> = None;
        for (i, centre) in self.centres.iter().enumerate().rev() {
            if centre.len() != d.len() {
                continue;
            }
            if let (Some(k), Some(ck)) = (dk, self.keys[i])
                && (k - ck).abs() > self.merge_radius
            {
                continue;
            }
            if bounded && self.blocks_separate(i, blocks.get_or_insert_with(|| BlockSums::of(d))) {
                continue;
            }
            if self.suffix_separates(i, d) {
                continue;
            }
            let distance = self
                .metric
                .distance_bounded(centre.view(), d, self.merge_radius);
            if distance <= self.merge_radius {
                return Some(i);
            }
        }
        None
    }

    fn centre_inside(
        &self,
        i: usize,
        d: ArrayView1<f64>,
        dk: Option<f64>,
        bounded: bool,
        blocks: &mut Option<BlockSums>,
        distance: f64,
    ) -> bool {
        let centre = &self.centres[i];
        if centre.len() != d.len() {
            return false;
        }
        // Exact, not a heuristic: the reverse triangle inequality says a
        // centre whose key differs by more than the radius is further away
        // than the radius, so skipping it cannot change the answer.
        if let (Some(k), Some(ck)) = (dk, self.keys[i])
            && (k - ck).abs() > self.merge_radius
        {
            return false;
        }
        if bounded && self.blocks_separate(i, blocks.get_or_insert_with(|| BlockSums::of(d))) {
            return false;
        }
        if self.suffix_separates(i, d) {
            return false;
        }
        distance <= self.merge_radius
    }

    /// Registers a descriptor as a new basin and returns its index.
    ///
    /// Past the cap the latest seat is reused and the index is left unchanged.
    pub fn push(&mut self, d: Array1<f64>) -> usize {
        if self.seats_full() {
            return self.centres.len().saturating_sub(1);
        }
        self.keys.push(self.metric.key(d.view()));
        if d.len() > 32 {
            self.centre_suffix
                .extend(d.iter().skip(d.len() - 32).copied());
        }
        let blocks = BlockSums::of(d.view());
        self.block_start.push(self.centre_blocks.len());
        self.centre_blocks.extend_from_slice(&blocks.sums);
        self.centre_magnitude.push(blocks.magnitude);
        self.centres.push(d);
        self.visits.push(0);
        let index = self.centres.len() - 1;
        if self.metric.is_euclidean() && self.keys.iter().all(Option::is_none) {
            if let Some(tree) = &mut self.tree {
                tree.insert(index, self.metric.as_ref(), &self.centres);
            } else {
                self.tree = Some(Box::new(MetricTree::singleton(index)));
            }
        } else {
            self.tree = None;
        }
        index
    }

    /// Records another visit to `i`.
    pub fn bump(&mut self, i: usize) {
        self.visits[i] += 1;
    }

    /// Index of the basin holding `x`, opening one if it is new, and counting
    /// the visit.
    ///
    /// Past the cap a descriptor that matches no seat reuses the latest one
    /// and that visit is counted there.
    pub fn basin_of(&mut self, x: ArrayView1<f64>) -> usize {
        let d = self.describe(x);
        let i = match self.lookup(d.view()) {
            Some(i) => i,
            None if self.seats_full() => self.centres.len().saturating_sub(1),
            None => self.push(d),
        };
        self.bump(i);
        i
    }

    /// Number of distinct basins registered so far.
    pub fn n_basins(&self) -> usize {
        self.centres.len()
    }

    /// Descriptor centre of basin `i`.
    pub fn centre(&self, i: usize) -> ArrayView1<'_, f64> {
        self.centres[i].view()
    }

    /// Times basin `i` has been recorded.
    pub fn visits(&self, i: usize) -> u64 {
        self.visits.get(i).copied().unwrap_or(0)
    }

    /// Sets the distance below which two descriptors are one basin.
    pub fn set_merge_radius(&mut self, radius: f64) {
        assert!(radius > 0.0, "merge_radius must be > 0");
        self.merge_radius = radius;
    }

    /// Current merge radius.
    pub fn merge_radius(&self) -> f64 {
        self.merge_radius
    }
}

/// How far apart two descriptors are, for deciding whether they are one basin.
///
/// Separate from [`Fingerprint`] because the descriptor and the notion of
/// sameness are separate choices, and getting the second wrong is what a
/// merge radius in descriptor space does. A sorted distance spectrum compared
/// by Euclidean distance needs a threshold with no physical meaning, found
/// empirically and not transferable between system sizes; the same descriptor
/// compared by an optimal-permutation shape distance needs a length, which
/// transfers.
pub trait BasinMetric: Send + Sync {
    /// Distance between two descriptors. Must be symmetric and vanish on
    /// identical inputs.
    fn distance(&self, a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64;

    /// A scalar obeying `|key(a) - key(b)| <= distance(a, b)`, when the metric
    /// has one.
    ///
    /// The reverse triangle inequality turns a scan into a subtraction for
    /// every centre that cannot possibly be within the radius, which on a
    /// 98-point cluster is nearly all of them: the descriptor there has 4753
    /// entries, so one Euclidean comparison costs about as much as a
    /// Lennard-Jones gradient, and a chain that has opened twenty thousand
    /// basins pays that per centre on every miss.
    ///
    /// `None` for metrics with no such quantity, notably shape distances that
    /// minimise over permutations and rotations, where the scan stays exact
    /// and exhaustive.
    fn key(&self, _v: ArrayView1<f64>) -> Option<f64> {
        None
    }

    /// Distance, allowed to stop once it is certain to exceed `bound`.
    ///
    /// A caller asking whether a centre is within the merge radius does not
    /// need the distance to a centre that is not.
    fn distance_bounded(&self, a: ArrayView1<f64>, b: ArrayView1<f64>, _bound: f64) -> f64 {
        self.distance(a, b)
    }

    /// Whether `distance_bounded` is the Euclidean distance between the
    /// descriptors, computed as a sum of squared differences, so that the
    /// index may skip a centre on a lower bound of that distance.
    fn is_euclidean(&self) -> bool {
        false
    }
}

/// Ordinary Euclidean distance between descriptors.
#[derive(Debug, Clone, Copy, Default)]
pub struct EuclideanMetric;

impl BasinMetric for EuclideanMetric {
    fn distance(&self, a: ArrayView1<f64>, b: ArrayView1<f64>) -> f64 {
        if a.len() != b.len() {
            return f64::INFINITY;
        }
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt()
    }

    /// The Euclidean norm, which obeys the reverse triangle inequality.
    fn key(&self, v: ArrayView1<f64>) -> Option<f64> {
        Some(v.iter().map(|x| x * x).sum::<f64>().sqrt())
    }

    fn is_euclidean(&self) -> bool {
        true
    }

    fn distance_bounded(&self, a: ArrayView1<f64>, b: ArrayView1<f64>, bound: f64) -> f64 {
        if a.len() != b.len() {
            return f64::INFINITY;
        }
        let limit = bound * bound;
        // The lookup has already applied this same suffix test. Repeating
        // it never returned, so the packed sum is the next test. A centre
        // inside the radius still falls through to the block sum.
        #[cfg(target_arch = "x86_64")]
        if let (Some(left), Some(right)) = (a.as_slice(), b.as_slice())
            && std::arch::is_x86_feature_detected!("avx2")
            // SAFETY: AVX2 was just detected.
            && unsafe { packed_squared_distance_exceeds(left, right, limit) }
        {
            return f64::INFINITY;
        }
        let mut acc = 0.0;
        // Checked in blocks rather than per element: the branch costs more
        // than the arithmetic on a descriptor whose leading entries are nearly
        // equal for every pair of structures, which is what a sorted distance
        // spectrum is.
        for chunk in 0..a.len().div_ceil(32) {
            let lo = chunk * 32;
            let hi = (lo + 32).min(a.len());
            for k in lo..hi {
                let d = a[k] - b[k];
                acc += d * d;
            }
            if acc > limit {
                return f64::INFINITY;
            }
        }
        acc.sqrt()
    }
}

/// Relative rounding gap between two summation orders of the same squares.
///
/// A sum of `m` non-negative terms is within `(m - 1) u` of the exact sum,
/// relative, with `u = 2^-53`. A 4753-entry spectrum, LJ98, puts two orders
/// about `1e-12` apart. This is a hundred times that.
const SUM_ORDER_GAP: f64 = 1.0e-10;

/// Entries per block of the block-sum bound in [`BasinIndex::lookup`], the
/// width the suffix test and the bounded distance already work in.
///
/// Narrower blocks bound more tightly and cost more reads. Lookups return
/// the same basin at any width.
const BLOCK: usize = 32;

/// Sums of consecutive [`BLOCK`]-entry blocks of a descriptor, with the
/// largest entry magnitude, which bounds how far rounding moved each sum.
struct BlockSums {
    sums: Vec<f64>,
    /// Infinite when an entry is not finite, which turns the bound off.
    magnitude: f64,
}

impl BlockSums {
    fn of(d: ArrayView1<f64>) -> Self {
        let mut sums = Vec::with_capacity(d.len().div_ceil(BLOCK));
        let mut largest = 0.0_f64;
        let mut finite = true;
        let mut acc = 0.0;
        for (k, &v) in d.iter().enumerate() {
            acc += v;
            finite &= v.is_finite();
            largest = largest.max(v.abs());
            if (k + 1) % BLOCK == 0 || k + 1 == d.len() {
                sums.push(acc);
                acc = 0.0;
            }
        }
        let magnitude = if finite { largest } else { f64::INFINITY };
        Self { sums, magnitude }
    }
}

/// The standard bound on the relative rounding of an `n`-term sum,
/// \(n u / (1 - n u)\) with \(u = 2^{-53}\).
fn gamma(n: usize) -> f64 {
    let nu = n as f64 * f64::EPSILON * 0.5;
    nu / (1.0 - nu)
}

/// Whether a descriptor is short enough that the rounding of its full sum
/// and of its block bound stays well inside the relative slack of
/// [`clearly_past`]. Past that the block bound is not used.
fn aggregate_rounding_is_small(n: usize) -> bool {
    gamma(2 * n + 2 * BLOCK) < 0.1 * SUM_ORDER_GAP
}

/// Whether a partial sum of squares is past `limit` in every summation order.
///
/// `slack` is the absolute part, which is all a radius of order one needs.
/// The relative part is what keeps the rule in force when the descriptor is
/// in larger units: the rounding gap grows with `limit`, and an absolute
/// slack stops covering it.
#[inline]
fn clearly_past(partial: f64, limit: f64, slack: f64) -> bool {
    partial > limit + slack.max(SUM_ORDER_GAP * limit)
}

/// Packed squared distance. `true` only when a partial sum already exceeds
/// `limit` by more than the rounding gap to the scalar block sum.
///
/// # Safety
///
/// AVX2 must be enabled. The caller checks it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn packed_squared_distance_exceeds(a: &[f64], b: &[f64], limit: f64) -> bool {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_setzero_pd, _mm256_sub_pd,
    };
    // The long pairs sit at the end of a sorted spectrum. A partial sum
    // that is already far past the radius is a miss, and the forward sum
    // below is what decides every closer comparison, so the answer stays
    // the one the front-to-back sum returns.
    // SAFETY: this function runs with AVX2 enabled.
    if unsafe { long_end_separates(a, b, limit) } {
        return true;
    }
    let n = a.len();
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut acc2 = _mm256_setzero_pd();
    let mut acc3 = _mm256_setzero_pd();
    let mut index = 0usize;
    while index + 16 <= n {
        unsafe {
            let d0 = _mm256_sub_pd(
                _mm256_loadu_pd(a.as_ptr().add(index)),
                _mm256_loadu_pd(b.as_ptr().add(index)),
            );
            let d1 = _mm256_sub_pd(
                _mm256_loadu_pd(a.as_ptr().add(index + 4)),
                _mm256_loadu_pd(b.as_ptr().add(index + 4)),
            );
            let d2 = _mm256_sub_pd(
                _mm256_loadu_pd(a.as_ptr().add(index + 8)),
                _mm256_loadu_pd(b.as_ptr().add(index + 8)),
            );
            let d3 = _mm256_sub_pd(
                _mm256_loadu_pd(a.as_ptr().add(index + 12)),
                _mm256_loadu_pd(b.as_ptr().add(index + 12)),
            );
            acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(d0, d0));
            acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(d1, d1));
            acc2 = _mm256_add_pd(acc2, _mm256_mul_pd(d2, d2));
            acc3 = _mm256_add_pd(acc3, _mm256_mul_pd(d3, d3));
        }
        index += 16;
        if index.is_multiple_of(64) {
            // SAFETY: this function runs with AVX2 enabled.
            let partial = unsafe {
                horizontal(acc0) + horizontal(acc1) + horizontal(acc2) + horizontal(acc3)
            };
            if clearly_past(partial, limit, 1.0e-8) {
                return true;
            }
        }
    }
    // SAFETY: this function runs with AVX2 enabled.
    let mut sum =
        unsafe { horizontal(acc0) + horizontal(acc1) + horizontal(acc2) + horizontal(acc3) };
    while index + 4 <= n {
        unsafe {
            let difference = _mm256_sub_pd(
                _mm256_loadu_pd(a.as_ptr().add(index)),
                _mm256_loadu_pd(b.as_ptr().add(index)),
            );
            let squared = _mm256_mul_pd(difference, difference);
            sum += horizontal(squared);
        }
        index += 4;
        if clearly_past(sum, limit, 1.0e-8) {
            return true;
        }
    }
    while index < n {
        let difference = a[index] - b[index];
        sum += difference * difference;
        index += 1;
    }
    clearly_past(sum, limit, 1.0e-8)
}

/// Whether the long end of a sorted spectrum is already past `limit`.
///
/// The margin is far wider than the rounding of a short vector sum, so a
/// `true` here is also `true` for the front-to-back sum.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn long_end_separates(a: &[f64], b: &[f64], limit: f64) -> bool {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_setzero_pd, _mm256_sub_pd,
    };
    let n = a.len();
    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut acc2 = _mm256_setzero_pd();
    let mut acc3 = _mm256_setzero_pd();
    let mut end = n;
    let mut seen = 0usize;
    while end >= 16 && seen < 256 {
        let index = end - 16;
        unsafe {
            let d0 = _mm256_sub_pd(
                _mm256_loadu_pd(a.as_ptr().add(index)),
                _mm256_loadu_pd(b.as_ptr().add(index)),
            );
            let d1 = _mm256_sub_pd(
                _mm256_loadu_pd(a.as_ptr().add(index + 4)),
                _mm256_loadu_pd(b.as_ptr().add(index + 4)),
            );
            let d2 = _mm256_sub_pd(
                _mm256_loadu_pd(a.as_ptr().add(index + 8)),
                _mm256_loadu_pd(b.as_ptr().add(index + 8)),
            );
            let d3 = _mm256_sub_pd(
                _mm256_loadu_pd(a.as_ptr().add(index + 12)),
                _mm256_loadu_pd(b.as_ptr().add(index + 12)),
            );
            acc0 = _mm256_add_pd(acc0, _mm256_mul_pd(d0, d0));
            acc1 = _mm256_add_pd(acc1, _mm256_mul_pd(d1, d1));
            acc2 = _mm256_add_pd(acc2, _mm256_mul_pd(d2, d2));
            acc3 = _mm256_add_pd(acc3, _mm256_mul_pd(d3, d3));
        }
        end = index;
        seen += 16;
        if seen.is_multiple_of(64) {
            // SAFETY: this function runs with AVX2 enabled.
            let partial = unsafe {
                horizontal(acc0) + horizontal(acc1) + horizontal(acc2) + horizontal(acc3)
            };
            if clearly_past(partial, limit, 1.0e-4) {
                return true;
            }
        }
    }
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn horizontal(value: std::arch::x86_64::__m256d) -> f64 {
    let mut lane = [0.0; 4];
    unsafe { std::arch::x86_64::_mm256_storeu_pd(lane.as_mut_ptr(), value) };
    lane[0] + lane[1] + lane[2] + lane[3]
}

/// Maps a state into descriptor space for coverage lookup and repulsion.
///
/// The descriptor, metric and radius define which observations share a region;
/// descriptor proximity alone does not certify a common stationary minimum.
pub trait Fingerprint: Send + Sync {
    /// Descriptor of `x`, respecting the declared state-space symmetries when
    /// equivalent states are intended to share coverage.
    fn describe(&self, x: ArrayView1<f64>) -> Array1<f64>;
}

/// Sorted pairwise distances of a flattened `(n, 3)` point set.
///
/// Invariant to permutation of the points and to rigid motions, which are the
/// symmetries of a cluster energy. Sorting is what supplies permutation
/// invariance and is also why the descriptor is cheap.
///
/// The invariance is incomplete, and known to be: a multiset of distances has
/// thrown away which of them share a vertex, so homometric point sets share it
/// without being congruent.
/// [`crate::tensor_id::TripletSpectrum`] carries these distances unchanged and
/// appends the part a multiset cannot hold.
#[derive(Clone, Copy, Debug)]
pub struct SortedPairs {
    /// Points per state; the state length must be `3 * n_points`.
    pub n_points: usize,
}

impl SortedPairs {
    /// A spectrum over `n_points` points.
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] below two points, which have no pair.
    pub fn try_new(n_points: usize) -> Result<Self, InputError> {
        input::at_least("n_points", n_points, 2)?;
        Ok(Self { n_points })
    }

    /// Checked form of [`Fingerprint::describe`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] for an `x` that is not `3 * n_points` long or
    /// not finite, and [`InputError::Memory`] for a spectrum that the
    /// allocator cannot hold.
    pub fn try_describe(&self, x: ArrayView1<f64>) -> Result<Array1<f64>, InputError> {
        if self.n_points.checked_mul(3) != Some(x.len()) {
            return Err(input::argument(format!(
                "x has length {} but {} points need three values each",
                x.len(),
                self.n_points
            )));
        }
        input::finite_values("x", x)?;
        let pairs = crate::memory::pair_count(self.n_points).ok();
        input::reserve(
            &format!("the pair distances of {} points", self.n_points),
            pairs.and_then(|pairs| pairs.checked_mul(2)),
        )?;
        Ok(self.describe(x))
    }

    /// Lower bound on maximum atomic displacement under any rigid permutation.
    ///
    /// A match moving each atom by at most `r` changes each corresponding
    /// pair distance by at most `2r`. Sorting minimizes the bottleneck error
    /// over pair assignments, so half the largest sorted-pair discrepancy is
    /// a necessary lower bound. A zero bound does not establish identity:
    /// homometric structures still require an exact witness.
    ///
    /// Invalid dimensions or nonfinite arithmetic return no certificate.
    pub fn bottleneck_lower_bound(
        &self,
        left: ArrayView1<f64>,
        right: ArrayView1<f64>,
    ) -> Option<f64> {
        self.prepare(left)?
            .bottleneck_lower_bound(&self.prepare(right)?)
    }

    /// Whether the conservative displacement bound strictly exceeds `radius`.
    /// Invalid inputs provide no certificate, regardless of the radius.
    #[cfg(any(feature = "ira", test))]
    pub(crate) fn bottleneck_exceeds(
        &self,
        left: ArrayView1<f64>,
        right: ArrayView1<f64>,
        radius: f64,
    ) -> Option<bool> {
        self.prepare(left)?
            .bottleneck_exceeds(&self.prepare(right)?, radius)
    }

    pub(crate) fn prepare(&self, coordinates: ArrayView1<f64>) -> Option<PreparedPairSpectrum> {
        #[cfg(test)]
        PAIR_SPECTRUM_PREPARATIONS.with(|count| count.set(count.get() + 1));
        let dimension = self.n_points.checked_mul(3)?;
        if self.n_points == 0
            || coordinates.len() != dimension
            || coordinates.iter().any(|value| !value.is_finite())
        {
            return None;
        }
        let distances = self.describe(coordinates);
        if distances.iter().any(|value| !value.is_finite()) {
            return None;
        }
        Some(PreparedPairSpectrum {
            n_points: self.n_points,
            distances,
            coordinate_scale: coordinates
                .iter()
                .map(|value| value.abs())
                .fold(1.0, f64::max),
        })
    }
}

/// Validated immutable geometry for a conservative rigid-match rejection.
pub(crate) struct PreparedPairSpectrum {
    n_points: usize,
    distances: Array1<f64>,
    coordinate_scale: f64,
}

impl PreparedPairSpectrum {
    /// Reject as soon as one sorted-pair discrepancy proves the radius exceeded.
    #[cfg(any(feature = "ira", test))]
    pub(crate) fn bottleneck_exceeds(&self, right: &Self, radius: f64) -> Option<bool> {
        if self.n_points != right.n_points {
            return None;
        }
        let roundoff = 64.0 * f64::EPSILON * self.coordinate_scale.max(right.coordinate_scale);
        // The zero clamp also applies to a one-atom spectrum with no pairs.
        // Preserve the bound's rounded expression at every radius boundary.
        Some(
            0.0 > radius
                || self
                    .distances
                    .iter()
                    .zip(&right.distances)
                    .any(|(left, right)| (0.5 * (left - right).abs() - roundoff).max(0.0) > radius),
        )
    }

    #[cfg(feature = "ira")]
    pub(crate) fn payload_bytes(&self) -> usize {
        self.distances.len() * std::mem::size_of::<f64>()
    }

    pub(crate) fn bottleneck_lower_bound(&self, right: &Self) -> Option<f64> {
        if self.n_points != right.n_points {
            return None;
        }
        let discrepancy = self
            .distances
            .iter()
            .zip(&right.distances)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0, f64::max);
        // Subtraction, three-dimensional norms, and the final difference all
        // contribute roundoff. The allowance weakens rejection near the radius.
        let roundoff = 64.0 * f64::EPSILON * self.coordinate_scale.max(right.coordinate_scale);
        Some((0.5 * discrepancy - roundoff).max(0.0))
    }
}

/// Sorted per-point pair energies of a flattened `(n, 3)` point set.
///
/// `E(i) = sum_{j != i} 4 [ (1/r_ij)^12 - (1/r_ij)^6 ]`, sorted. Invariant to
/// permutation by the sort, and to rigid motions because it is built from
/// distances, so it has the same symmetries as [`SortedPairs`] and the same
/// cost, one pass over the pairs.
///
/// What it adds is that it is energetic. A sorted distance spectrum says how
/// far apart the points are; this says how well each one is bound, so two
/// structures with similar distance statistics and different coordination
/// separate. That matters because basin identity is what the merge radius is
/// measuring, and the radius is sharply sensitive: at 75 points, 0.7 in the
/// distance spectrum gives 13 seeds in 24 while 0.95 gives 0 in 8. A
/// descriptor whose distances between genuinely different structures are
/// better separated is what would widen that band.
///
/// A richer alternative was measured and rejected on cost. The eigenvalue
/// spectrum of the pairwise distance matrix is a stronger invariant, and it
/// needs an order `n^3` decomposition per hop against the order `n^2` of the
/// thirty energy evaluations a hop already spends, so it would cut the hop
/// count roughly threefold. Hops are the scarce resource in this search.
pub struct SiteEnergies {
    /// Points per state; the state length must be `3 * n_points`.
    pub n_points: usize,
}

fn sort_site_energies(values: &mut [f64]) {
    for value in values.iter_mut() {
        if *value == 0.0 {
            *value = 0.0;
        }
    }
    values.sort_unstable_by(f64::total_cmp);
}

impl Fingerprint for SiteEnergies {
    fn describe(&self, x: ArrayView1<f64>) -> Array1<f64> {
        let n = self.n_points;
        let mut e = vec![0.0_f64; n];
        for i in 0..n {
            for j in (i + 1)..n {
                let dx = x[3 * i] - x[3 * j];
                let dy = x[3 * i + 1] - x[3 * j + 1];
                let dz = x[3 * i + 2] - x[3 * j + 2];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 <= 0.0 {
                    continue;
                }
                let s6 = 1.0 / (r2 * r2 * r2);
                let v = 4.0 * (s6 * s6 - s6);
                e[i] += v;
                e[j] += v;
            }
        }
        sort_site_energies(&mut e);
        Array1::from(e)
    }
}

struct PairSlot {
    n_points: usize,
    hash: u64,
    bits: Vec<u64>,
    /// Pair distances in `(i, j)` loop order, `i < j`, before sorting.
    unsorted: Vec<f64>,
    sorted: Vec<f64>,
}

struct SortedPairCache {
    slots: Vec<PairSlot>,
    next: usize,
}

/// Spectra the thread-local table keeps, each with the unsorted pair
/// distances, the sorted ones and the coordinates they came from.
pub(crate) const PAIR_SLOTS: usize = 8;

/// Bytes of one slot's header, before the three vectors it owns.
pub(crate) const PAIR_SLOT_BYTES: usize = std::mem::size_of::<PairSlot>();

fn pair_hash(x: ArrayView1<f64>) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for value in x.iter() {
        hash ^= value.to_bits();
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn pair_index(n: usize, i: usize, j: usize) -> usize {
    debug_assert!(i < j && j < n);
    i * (2 * n - i - 1) / 2 + (j - i - 1)
}

fn pair_distance(x: ArrayView1<f64>, i: usize, j: usize) -> f64 {
    let dx = x[3 * i] - x[3 * j];
    let dy = x[3 * i + 1] - x[3 * j + 1];
    let dz = x[3 * i + 2] - x[3 * j + 2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn same_bits(bits: &[u64], x: ArrayView1<f64>) -> bool {
    bits.len() == x.len()
        && bits
            .iter()
            .zip(x.iter())
            .all(|(bit, value)| *bit == value.to_bits())
}

/// The single atom whose three coordinates differ, when every other atom matches.
fn moved_atom(bits: &[u64], x: ArrayView1<f64>) -> Option<usize> {
    if bits.len() != x.len() || !x.len().is_multiple_of(3) {
        return None;
    }
    let n = x.len() / 3;
    let mut moved = None;
    for i in 0..n {
        let changed = bits[3 * i] != x[3 * i].to_bits()
            || bits[3 * i + 1] != x[3 * i + 1].to_bits()
            || bits[3 * i + 2] != x[3 * i + 2].to_bits();
        if changed {
            if moved.is_some() {
                return None;
            }
            moved = Some(i);
        }
    }
    moved
}

std::thread_local! {
    static SORTED_PAIR_CACHE: std::cell::RefCell<SortedPairCache> = const {
        std::cell::RefCell::new(SortedPairCache {
            slots: Vec::new(),
            next: 0,
        })
    };
}

fn fresh_pairs(n: usize, x: ArrayView1<f64>) -> Vec<f64> {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return unsafe { fresh_pairs_avx2(n, x) };
    }
    fresh_pairs_scalar(n, x)
}

fn fresh_pairs_scalar(n: usize, x: ArrayView1<f64>) -> Vec<f64> {
    let mut d = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        for j in (i + 1)..n {
            d.push(pair_distance(x, i, j));
        }
    }
    d
}

/// Four pair lengths at a time. Each length is `sqrt(dx² + dy² + dz²)`
/// with the scalar association, so the sorted spectrum is unchanged.
///
/// # Safety
///
/// AVX2 must be enabled. `x` holds `3 * n` finite coordinates.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fresh_pairs_avx2(n: usize, x: ArrayView1<f64>) -> Vec<f64> {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_sqrt_pd,
        _mm256_storeu_pd, _mm256_sub_pd,
    };
    let mut distances = Vec::with_capacity(n * (n - 1) / 2);
    let coords = x.as_ptr();
    for i in 0..n {
        let (xi, yi, zi) = unsafe {
            (
                *coords.add(3 * i),
                *coords.add(3 * i + 1),
                *coords.add(3 * i + 2),
            )
        };
        let mut j = i + 1;
        while j + 4 <= n {
            let mut xs = [0.0; 4];
            let mut ys = [0.0; 4];
            let mut zs = [0.0; 4];
            for lane in 0..4 {
                let at = 3 * (j + lane);
                unsafe {
                    xs[lane] = *coords.add(at);
                    ys[lane] = *coords.add(at + 1);
                    zs[lane] = *coords.add(at + 2);
                }
            }
            let mut packed = [0.0; 4];
            unsafe {
                let dx = _mm256_sub_pd(_mm256_set1_pd(xi), _mm256_loadu_pd(xs.as_ptr()));
                let dy = _mm256_sub_pd(_mm256_set1_pd(yi), _mm256_loadu_pd(ys.as_ptr()));
                let dz = _mm256_sub_pd(_mm256_set1_pd(zi), _mm256_loadu_pd(zs.as_ptr()));
                let squared = _mm256_add_pd(
                    _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                    _mm256_mul_pd(dz, dz),
                );
                _mm256_storeu_pd(packed.as_mut_ptr(), _mm256_sqrt_pd(squared));
            }
            distances.extend_from_slice(&packed);
            j += 4;
        }
        while j < n {
            distances.push(pair_distance(x, i, j));
            j += 1;
        }
    }
    distances
}

fn store_pairs(n: usize, x: ArrayView1<f64>, unsorted: Vec<f64>, sorted: Vec<f64>) {
    SORTED_PAIR_CACHE.with(|slot| {
        let mut cache = slot.borrow_mut();
        if cache.slots.len() < PAIR_SLOTS {
            cache.slots.push(PairSlot {
                n_points: n,
                hash: pair_hash(x),
                bits: x.iter().map(|value| value.to_bits()).collect(),
                unsorted,
                sorted,
            });
            return;
        }
        let index = cache.next % cache.slots.len();
        cache.next = cache.next.wrapping_add(1);
        let entry = &mut cache.slots[index];
        entry.n_points = n;
        entry.hash = pair_hash(x);
        entry.bits.clear();
        entry.bits.extend(x.iter().map(|value| value.to_bits()));
        entry.unsorted = unsorted;
        entry.sorted = sorted;
    });
}

impl Fingerprint for SortedPairs {
    fn describe(&self, x: ArrayView1<f64>) -> Array1<f64> {
        let n = self.n_points;
        let hash = pair_hash(x);
        let hit = SORTED_PAIR_CACHE.with(|slot| {
            let cache = slot.borrow();
            cache.slots.iter().find_map(|entry| {
                if entry.n_points == n && entry.hash == hash && same_bits(&entry.bits, x) {
                    Some(Array1::from(entry.sorted.clone()))
                } else {
                    None
                }
            })
        });
        if let Some(hit) = hit {
            return hit;
        }
        // One atom moved: rewrite only the pairs that touch it. The unsorted
        // sequence is the one a full pair loop would have pushed, so the
        // unstable sort sees the same input.
        let edited = SORTED_PAIR_CACHE.with(|slot| {
            let cache = slot.borrow();
            cache.slots.iter().rev().find_map(|entry| {
                if entry.n_points != n || entry.unsorted.len() != n * (n - 1) / 2 {
                    return None;
                }
                let atom = moved_atom(&entry.bits, x)?;
                let mut distances = entry.unsorted.clone();
                for other in 0..n {
                    if other == atom {
                        continue;
                    }
                    let (left, right) = if atom < other {
                        (atom, other)
                    } else {
                        (other, atom)
                    };
                    distances[pair_index(n, left, right)] = pair_distance(x, left, right);
                }
                Some(distances)
            })
        });
        let unsorted = edited.unwrap_or_else(|| fresh_pairs(n, x));
        let mut sorted = unsorted.clone();
        // The spectrum is a multiset of lengths. `total_cmp` ties are the
        // same bits, so a stable sort and an unstable sort print the same
        // vector. The stable sort is the one that finishes a nearly ordered
        // spectrum, which is what a one-atom edit leaves.
        sorted.sort_by(f64::total_cmp);
        let out = Array1::from(sorted.clone());
        store_pairs(n, x, unsorted, sorted);
        out
    }
}

impl<F: Fingerprint> BasinBias<F> {
    /// Requires `gamma > 1`, `w0 >= 0` and `merge_radius > 0`.
    /// A zero height retains the region index without the fixed-height penalty.
    pub fn new(fingerprint: F, merge_radius: f64, w0: f64, gamma: f64) -> Self {
        assert!(gamma > 1.0, "gamma must be > 1");
        assert!(w0.is_finite() && w0 >= 0.0, "w0 must be finite and >= 0");
        Self {
            index: BasinIndex::new(fingerprint, merge_radius),
            w0,
            gamma,
            v: Vec::new(),
            deposit_counts: Vec::new(),
            // Off by default: a fixed height is what every measurement in
            // this crate was taken against, and the entropic term changes
            // the deposit on every basin.
            entropic: std::env::var("CATALOG_ENTROPIC_BIAS").is_ok_and(|value| value == "1"),
        }
    }

    /// Checked form of [`Self::new`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] unless `gamma` is finite and greater than
    /// one, `w0` finite and non-negative, and `merge_radius` finite and
    /// positive.
    pub fn try_new(
        fingerprint: F,
        merge_radius: f64,
        w0: f64,
        gamma: f64,
    ) -> Result<Self, InputError> {
        input::positive("merge_radius", merge_radius)?;
        input::non_negative("w0", w0)?;
        input::above_one("gamma", gamma)?;
        Ok(Self::new(fingerprint, merge_radius, w0, gamma))
    }

    /// Checked form of [`Self::set_merge_radius`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] unless `radius` is finite and positive.
    pub fn try_set_merge_radius(&mut self, radius: f64) -> Result<(), InputError> {
        input::positive("merge_radius", radius)?;
        self.set_merge_radius(radius);
        Ok(())
    }

    /// Checked form of [`Self::set_height`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] unless `w0` is finite and non-negative.
    pub fn try_set_height(&mut self, w0: f64) -> Result<(), InputError> {
        input::non_negative("height", w0)?;
        self.set_height(w0);
        Ok(())
    }

    /// Checked form of [`Bias::deposit`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] unless `temp` is finite and positive.
    pub fn try_deposit(&mut self, s: ArrayView1<f64>, temp: f64) -> Result<(), InputError> {
        input::positive("temp", temp)?;
        self.deposit(s, temp);
        Ok(())
    }

    /// Sets the distance below which two descriptors are one basin.
    ///
    /// Exposed because this is a schedule rather than a setting. Lee, Lee and
    /// Lee show the threshold plays the role of a temperature and is
    /// annealed from wide to narrow, and their method solves the cluster sizes
    /// a fixed threshold does not. See [`crate::diversity`].
    pub fn set_merge_radius(&mut self, radius: f64) {
        self.index.set_merge_radius(radius);
    }

    /// Current merge radius.
    pub fn merge_radius(&self) -> f64 {
        self.index.merge_radius()
    }

    /// The descriptor index and this owner's local arrival counts.
    ///
    /// Imported wells participate in lookup, but imported deposits do not
    /// increment these counts or become publishable local search effort.
    pub fn index(&self) -> &BasinIndex<F> {
        &self.index
    }

    /// Sets the height deposited per revisit.
    ///
    /// Exposed because the right value is a property of the landscape rather
    /// than of this type: it has to be commensurate with the energy cost of
    /// leaving a basin, and a height above that cost empties a basin on a
    /// single revisit instead of filling it.
    pub fn set_height(&mut self, w0: f64) {
        self.w0 = w0;
    }

    /// Current deposit height.
    pub fn height(&self) -> f64 {
        self.w0
    }

    /// Replaces how sameness is measured.
    ///
    /// The descriptor and the notion of sameness are separate choices. Keying
    /// on a sorted distance spectrum compared by Euclidean distance needs a
    /// threshold with no physical meaning: measured on this crate's cluster
    /// driver, LJ38 solves 1 seed in 8 that way. Comparing the same structures
    /// by optimal-permutation shape distance makes the threshold a length.
    pub fn with_metric(mut self, metric: Box<dyn BasinMetric>) -> Self {
        self.index = self.index.with_metric(metric);
        self
    }

    /// Chatterjee–Voter AS-KMC: an intra-well hop after the well has
    /// been seen N_f times is a frequent superbasin process. Its rate
    /// is what gets lowered. `nf_height` is N_f times the deposit
    /// increment (the same number as recommended `height_revisits * w0`).
    pub fn frequent_superbasin(
        &self,
        s_old: ArrayView1<f64>,
        s_new: ArrayView1<f64>,
        nf_height: f64,
    ) -> bool {
        match (self.lookup(s_old), self.lookup(s_new)) {
            (Some(i), Some(j)) if i == j => self.v.get(i).copied().unwrap_or(0.0) >= nf_height,
            _ => false,
        }
    }

    /// Index of the nearest registered basin within `merge_radius`.
    fn lookup(&self, d: ArrayView1<f64>) -> Option<usize> {
        self.index.lookup(d)
    }

    /// Number of distinct basins registered so far.
    pub fn n_basins(&self) -> usize {
        self.index.n_basins()
    }

    /// Good-Turing missing mass: the share of basins seen exactly once, which
    /// estimates the probability that the next visit opens a new one.
    pub fn missing_mass(&self) -> f64 {
        let total: u64 = self.index.visits.iter().sum();
        if total == 0 {
            return 1.0;
        }
        let singletons = self.index.visits.iter().filter(|&&c| c == 1).count() as f64;
        singletons / total as f64
    }

    /// Deepest accumulated bias over all basins.
    pub fn deepest(&self) -> f64 {
        self.v.iter().copied().fold(0.0, f64::max)
    }

    /// Accumulated well-tempered depth of basin `i`.
    pub fn well_depth(&self, i: usize) -> f64 {
        self.v[i]
    }

    /// Every well as `(centre, depth)`, the state a gossip round exchanges.
    pub fn wells(&self) -> Vec<(Array1<f64>, f64)> {
        (0..self.n_basins())
            .map(|i| (self.index.centre(i).to_owned(), self.v[i]))
            .collect()
    }

    /// The `count` deepest wells, deepest first.
    ///
    /// Sparsified gossip: what another walker needs to know is where the
    /// bias has accumulated, which is a few wells out of hundreds. Sending
    /// the whole table makes every receiver's index the union of every
    /// walker's basins and slows each of its own lookups by that factor.
    pub fn deepest_wells(&self, count: usize) -> Vec<(Array1<f64>, f64)> {
        let mut order: Vec<usize> = (0..self.n_basins()).collect();
        order.sort_by(|a, b| self.v[*b].total_cmp(&self.v[*a]));
        order
            .into_iter()
            .take(count)
            .map(|i| (self.index.centre(i).to_owned(), self.v[i]))
            .collect()
    }

    /// Caps the basin index this bias deposits into.
    pub fn cap_basins(&mut self, cap: usize) {
        self.index.set_cap(cap);
    }

    /// DeGroot step toward another walker's wells.
    ///
    /// Every depth becomes `(1 - weight) * own + weight * theirs`, with a
    /// missing well counted as zero on either side, so the two walkers'
    /// biases move toward their average; a well only they hold opens here
    /// at `weight` times their depth. Repeated over a connected graph this
    /// converges to the population average at the rate of the weight
    /// matrix's spectral gap (Xiao and Boyd 2004); at `weight` below one
    /// half a walker keeps part of its own view, the stubborn agent of
    /// Friedkin and Johnsen, and disagreement between walkers persists.
    /// Visit counts are not merged: they are this walker's own arrivals.
    ///
    /// `complete` says `theirs` is the peer's whole table, so a local well
    /// absent from it is one the peer holds at zero and decays toward it.
    /// A sparsified table ([`BasinBias::deepest_wells`]) is not complete:
    /// absence says nothing, and only the wells sent are averaged.
    pub fn merge_wells(&mut self, theirs: &[(Array1<f64>, f64)], weight: f64, complete: bool) {
        if !(0.0..=1.0).contains(&weight) || weight == 0.0 {
            return;
        }
        let mut matched = vec![false; self.v.len()];
        let mut opened = Vec::new();
        for (centre, depth) in theirs {
            if !depth.is_finite() || *depth < 0.0 || centre.is_empty() {
                continue;
            }
            match self.lookup(centre.view()) {
                Some(i) => {
                    if i < matched.len() {
                        matched[i] = true;
                    }
                    self.v[i] = (1.0 - weight) * self.v[i] + weight * depth;
                }
                None => opened.push((centre.clone(), weight * depth)),
            }
        }
        if complete {
            for (i, was_matched) in matched.iter().enumerate() {
                if !was_matched {
                    self.v[i] *= 1.0 - weight;
                }
            }
        }
        for (centre, depth) in opened {
            // Opened after the scan so a foreign well cannot match itself.
            if self.lookup(centre.view()).is_none() && !self.index.seats_full() {
                self.index.push(centre);
                self.v.push(depth);
                self.deposit_counts.push(0);
            }
        }
    }

    /// Merge a packing well found by another chain.
    ///
    /// The descriptor is already a fingerprint (unit mean SOAP), not raw
    /// coordinates. Height is kept if this well is new, or raised to the
    /// remote value if the same packing is already local.
    pub fn import_well(&mut self, descriptor: Array1<f64>, height: f64) {
        if !height.is_finite() || height < 0.0 || descriptor.is_empty() {
            return;
        }
        match self.lookup(descriptor.view()) {
            Some(i) if height > self.v[i] => {
                self.v[i] = height;
            }
            None if !self.index.seats_full() => {
                self.index.push(descriptor);
                self.v.push(height);
                self.deposit_counts.push(0);
            }
            Some(_) | None => {}
        }
    }
}

impl<F: Fingerprint> Bias for BasinBias<F> {
    /// The complete fingerprint is the collective variable; its geometry
    /// determines coverage lookup without proving minimum identity.
    fn cv(&self, x: ArrayView1<f64>) -> Array1<f64> {
        self.index.describe(x)
    }

    fn potential(&self, s: ArrayView1<f64>) -> f64 {
        self.lookup(s).map(|i| self.v[i]).unwrap_or(0.0)
    }

    fn deposit(&mut self, s: ArrayView1<f64>, temp: f64) {
        self.deposit_scaled(s, temp, 1.0);
    }
}

impl<F: Fingerprint> BasinBias<F> {
    /// One local arrival at `scale` times the configured height.
    ///
    /// This visit enters the owner's publishable history. Imported visits
    /// use [`Self::deposit_scaled_n`] so communication cannot echo them as
    /// fresh local exploration.
    pub fn deposit_scaled(&mut self, s: ArrayView1<f64>, temp: f64, scale: f64) {
        self.deposit_counted(s, temp, scale, 1, true);
    }

    /// `count` scaled deposits at `s` with one basin lookup.
    ///
    /// A batch of foreign visits lands on one centre; looking the centre
    /// up once and applying the well-tempered increment `count` times is
    /// the same sequence of deposits at a fraction of the metric work.
    /// The visits raise repulsion, including the visit-dependent height,
    /// without incrementing this owner's local arrival counts.
    pub fn deposit_scaled_n(&mut self, s: ArrayView1<f64>, temp: f64, scale: f64, count: u64) {
        self.deposit_counted(s, temp, scale, count, false);
    }

    /// Height of `s` and the seat that holds it, with one scan.
    ///
    /// `None` means the descriptor is not inside the radius. The caller
    /// can deposit on that seat without scanning again.
    pub fn locate(&self, s: ArrayView1<f64>) -> (f64, Option<usize>) {
        match self.lookup(s) {
            Some(i) => (self.height_at(i), Some(i)),
            None => (0.0, None),
        }
    }

    /// Deposit height of seat `i`, or zero if the seat is absent.
    pub fn height_at(&self, i: usize) -> f64 {
        self.v.get(i).copied().unwrap_or(0.0)
    }

    /// One local deposit on a seat [`Self::locate`] already returned.
    ///
    /// A known seat is incremented in place. An unknown descriptor is
    /// opened without a second scan. The seat after the deposit is what
    /// the next lookup of this descriptor returns, until another seat
    /// is opened. Past the cap an unknown descriptor reuses the latest seat.
    pub fn deposit_at(&mut self, s: ArrayView1<f64>, known: Option<usize>, temp: f64) -> usize {
        let denom = (self.gamma - 1.0) * temp;
        if let Some(i) = known {
            self.increment(i, denom, temp, 1.0, true);
            return i;
        }
        if self.index.seats_full() {
            let i = self.index.n_basins().saturating_sub(1);
            self.increment(i, denom, temp, 1.0, true);
            return i;
        }
        self.index.push(s.to_owned());
        self.v.push(self.w0);
        self.deposit_counts.push(1);
        let i = self.index.n_basins() - 1;
        self.index.bump(i);
        i
    }

    fn deposit_counted(
        &mut self,
        s: ArrayView1<f64>,
        temp: f64,
        scale: f64,
        count: u64,
        local: bool,
    ) {
        if count == 0 {
            return;
        }
        let denom = (self.gamma - 1.0) * temp;
        let i = match self.lookup(s) {
            Some(i) => i,
            None if self.index.seats_full() => self.index.n_basins().saturating_sub(1),
            None => {
                self.index.push(s.to_owned());
                self.v.push(scale * self.w0);
                self.deposit_counts.push(1);
                let i = self.index.n_basins() - 1;
                if local {
                    self.index.bump(i);
                }
                if count == 1 {
                    return;
                }
                for _ in 1..count {
                    self.increment(i, denom, temp, scale, local);
                }
                return;
            }
        };
        for _ in 0..count {
            self.increment(i, denom, temp, scale, local);
        }
    }

    /// One well-tempered increment on basin `i`.
    fn increment(&mut self, i: usize, denom: f64, temp: f64, scale: f64, local: bool) {
        let arrivals = self.deposit_counts[i].max(1);
        let entropy = if self.entropic && temp > 0.0 {
            temp * libm::log(arrivals as f64)
        } else {
            0.0
        };
        let w = scale * (self.w0 + entropy) * libm::exp(-self.v[i] / denom);
        self.v[i] += w;
        self.deposit_counts[i] += 1;
        if local {
            self.index.bump(i);
        }
    }
}

/// Deposit height estimated from the escape gaps a chain actually sees.
///
/// A per-basin bias only moves a chain once the bias in the occupied basin
/// exceeds the energy cost of leaving it, so the deposit height and that cost
/// have to be commensurate. Setting the height by hand does not survive contact
/// with a real landscape: on a 75-point Lennard-Jones cluster the cheapest
/// escape from the structure basin hopping plateaus at costs 0.0906 and the
/// tenth percentile costs 0.1831, against a hand-set default of 0.25, so one
/// deposit clears both and the chain abandons a basin after a single revisit
/// rather than filling what it is sitting in. The same default at a different
/// size, or on a different potential, is wrong in whichever direction that
/// landscape happens to run.
///
/// The gaps are observable: every rejected uphill proposal is a sample from the
/// escape distribution. This tracks a low quantile of those samples and sets
/// the height so that a chosen number of revisits clears it, which makes the
/// bias self-scaling in the units of the landscape rather than of the author.
///
/// The estimate is a P-square style quantile tracker rather than a stored
/// history, so the cost does not grow with the run.
pub struct AdaptiveHeight {
    /// Quantile of the escape gap the bias aims to clear, in [0, 1).
    pub quantile: f64,
    /// Revisits a basin should take before that gap is cleared.
    pub revisits: f64,
    /// Current quantile estimate.
    estimate: f64,
    /// Samples seen, which sets the step size and the warm-up.
    count: u64,
    /// Height used until enough samples have arrived.
    prior: f64,
    /// Samples required before the estimate replaces the prior.
    warmup: u64,
    /// Running mean gap, used only to scale the update step.
    scale: f64,
}

impl AdaptiveHeight {
    /// Tracker aiming at `quantile`, clearing it in `revisits` deposits.
    pub fn new(quantile: f64, revisits: f64, prior: f64) -> Self {
        assert!(
            (0.0..1.0).contains(&quantile),
            "quantile must lie in [0, 1), got {quantile}"
        );
        assert!(revisits > 0.0, "revisits must be positive, got {revisits}");
        Self {
            quantile,
            revisits,
            estimate: prior * revisits,
            count: 0,
            prior,
            warmup: 32,
            scale: prior * revisits,
        }
    }

    /// Records one observed escape gap, which must be positive.
    ///
    /// A non-positive gap is a downhill move and says nothing about the cost of
    /// leaving, so it is ignored rather than dragging the estimate to zero.
    pub fn observe(&mut self, gap: f64) {
        if !(gap > 0.0) || !gap.is_finite() {
            return;
        }
        self.count += 1;
        let n = self.count as f64;
        self.scale += (gap - self.scale) / n;
        // Robbins-Monro stochastic approximation of the quantile. The step is
        // up by `q` when the sample lies above the estimate and down by
        // `1 - q` when it lies below, which is the pairing that puts the fixed
        // point at the quantile: there a fraction `1 - q` of samples lies above
        // and `q` below, so the expected drift is `(1 - q) q - q (1 - q) = 0`.
        // Weighting the other way round leaves a drift of `0.81` against `0.01`
        // at the tenth percentile and the estimate climbs away from it.
        let step = self.scale.max(1e-12) / n.sqrt();
        if gap > self.estimate {
            self.estimate += step * self.quantile;
        } else {
            self.estimate -= step * (1.0 - self.quantile);
        }
        self.estimate = self.estimate.max(0.0);
    }

    /// Height to deposit per revisit.
    pub fn height(&self) -> f64 {
        if self.count < self.warmup {
            return self.prior;
        }
        (self.estimate / self.revisits).max(1e-12)
    }

    /// Current estimate of the targeted escape-gap quantile.
    pub fn gap_estimate(&self) -> f64 {
        self.estimate
    }

    /// Samples recorded.
    pub fn samples(&self) -> u64 {
        self.count
    }
}

#[cfg(test)]
mod basin_bias_tests {
    use super::*;
    use ndarray::array;

    fn tetra(scale: f64) -> Array1<f64> {
        array![
            0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, scale
        ]
    }

    #[test]
    fn sorted_pairs_is_permutation_invariant() {
        let fp = SortedPairs { n_points: 4 };
        let a = tetra(1.0);
        // Same point set, atoms 0 and 2 exchanged.
        let b = array![0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let da = fp.describe(a.view());
        let db = fp.describe(b.view());
        for k in 0..da.len() {
            assert!((da[k] - db[k]).abs() < 1e-12, "component {k} differs");
        }
    }

    #[test]
    fn a_repeated_distance_spectrum_keeps_the_same_values() {
        let fp = SortedPairs { n_points: 4 };
        let a = tetra(1.2);
        let first = fp.describe(a.view());
        assert_eq!(fp.describe(a.view()), first);
        let mut moved = a.clone();
        moved[0] += 0.3;
        assert_ne!(fp.describe(moved.view()), first);
        assert_eq!(fp.describe(a.view()), first);
    }

    #[test]
    fn zero_height_bias_tracks_basin_identity_without_changing_the_energy() {
        let fingerprint = SortedPairs { n_points: 4 };
        let point = tetra(1.0);
        let mut bias = BasinBias::new(fingerprint, 1e-6, 0.0, 5.0);
        let descriptor = bias.cv(point.view());

        bias.deposit(descriptor.view(), 1.0);
        bias.deposit(descriptor.view(), 1.0);

        assert_eq!(bias.n_basins(), 1);
        assert_eq!(bias.potential(descriptor.view()), 0.0);
    }

    #[test]
    fn site_energies_are_permutation_invariant() {
        let f = SiteEnergies { n_points: 4 };
        let a = tetra(1.1);
        let mut b = Array1::zeros(12);
        // Relabeled: 0 -> 2, 1 -> 0, 2 -> 3, 3 -> 1.
        let perm = [2usize, 0, 3, 1];
        for (i, p) in perm.iter().enumerate() {
            for k in 0..3 {
                b[3 * p + k] = a[3 * i + k];
            }
        }
        let da = f.describe(a.view());
        let db = f.describe(b.view());
        for (p, q) in da.iter().zip(db.iter()) {
            assert!((p - q).abs() < 1e-12, "{p} against {q}");
        }
    }

    #[test]
    fn site_energy_sort_canonicalises_signed_zero() {
        let mut values = [1.0, -0.0, -1.0, 0.0];
        sort_site_energies(&mut values);
        assert_eq!(values, [-1.0, 0.0, 0.0, 1.0]);
        assert!(values[1].is_sign_positive());
        assert!(values[2].is_sign_positive());
    }

    #[test]
    fn site_energies_are_invariant_to_rigid_motions() {
        let f = SiteEnergies { n_points: 4 };
        let a = tetra(1.1);
        let da = f.describe(a.view());
        // Translate, then rotate a quarter turn about z.
        let mut b = a.clone();
        for i in 0..4 {
            b[3 * i] += 3.0;
            b[3 * i + 1] -= 1.5;
            b[3 * i + 2] += 0.25;
        }
        let mut c = Array1::zeros(12);
        for i in 0..4 {
            c[3 * i] = -b[3 * i + 1];
            c[3 * i + 1] = b[3 * i];
            c[3 * i + 2] = b[3 * i + 2];
        }
        let dc = f.describe(c.view());
        for (p, q) in da.iter().zip(dc.iter()) {
            assert!((p - q).abs() < 1e-10, "{p} against {q}");
        }
    }

    /// The reason to have it: it reports how well each point is bound, so
    /// structures that differ in coordination separate even when their distance
    /// statistics are close.
    #[test]
    fn site_energies_separate_structures_by_coordination() {
        let n = 5;
        let pairs = SortedPairs { n_points: n };
        let sites = SiteEnergies { n_points: n };
        // A square with a point at its centre, against the same square with the
        // fifth point outside. The pair distances overlap heavily; the
        // coordination does not.
        let mut a = Array1::<f64>::zeros(3 * n);
        let mut b = Array1::<f64>::zeros(3 * n);
        for (i, (px, py)) in [(0.0, 0.0), (1.1, 0.0), (1.1, 1.1), (0.0, 1.1)]
            .iter()
            .enumerate()
        {
            for (t, v) in [(&mut a, 0), (&mut b, 0)] {
                let _ = v;
                t[3 * i] = *px;
                t[3 * i + 1] = *py;
            }
        }
        a[3 * 4] = 0.55;
        a[3 * 4 + 1] = 0.55;
        b[3 * 4] = 2.2;
        b[3 * 4 + 1] = 0.55;

        let dp: f64 = pairs
            .describe(a.view())
            .iter()
            .zip(pairs.describe(b.view()).iter())
            .map(|(p, q)| (p - q) * (p - q))
            .sum::<f64>()
            .sqrt();
        let ds: f64 = sites
            .describe(a.view())
            .iter()
            .zip(sites.describe(b.view()).iter())
            .map(|(p, q)| (p - q) * (p - q))
            .sum::<f64>()
            .sqrt();
        assert!(
            ds > dp,
            "site energies separated the two by {ds} where distances gave {dp}"
        );
    }

    #[test]
    fn sorted_pairs_is_translation_invariant() {
        let fp = SortedPairs { n_points: 4 };
        let a = tetra(1.0);
        let mut b = a.clone();
        for i in 0..4 {
            b[3 * i] += 7.5;
            b[3 * i + 1] -= 2.25;
        }
        let da = fp.describe(a.view());
        let db = fp.describe(b.view());
        for k in 0..da.len() {
            assert!((da[k] - db[k]).abs() < 1e-12);
        }
    }

    #[test]
    fn revisiting_a_basin_raises_only_that_basin() {
        let mut bias = BasinBias::new(SortedPairs { n_points: 4 }, 1e-6, 0.5, 5.0);
        let a = tetra(1.0);
        let b = tetra(2.0);
        let sa = bias.cv(a.view());
        let sb = bias.cv(b.view());

        bias.deposit(sa.view(), 1.0);
        assert_eq!(bias.n_basins(), 1);
        assert!(bias.potential(sa.view()) > 0.0);
        assert_eq!(bias.potential(sb.view()), 0.0, "unrelated basin untouched");

        bias.deposit(sb.view(), 1.0);
        assert_eq!(bias.n_basins(), 2);
    }

    #[test]
    fn well_tempered_deposits_shrink() {
        let mut bias = BasinBias::new(SortedPairs { n_points: 4 }, 1e-6, 1.0, 2.0);
        let a = tetra(1.0);
        let s = bias.cv(a.view());
        let mut last = 0.0;
        let mut increments = Vec::new();
        for _ in 0..6 {
            bias.deposit(s.view(), 1.0);
            let now = bias.potential(s.view());
            increments.push(now - last);
            last = now;
        }
        for w in increments.windows(2) {
            assert!(
                w[1] < w[0],
                "well-tempered weights must decrease: {increments:?}"
            );
        }
    }

    /// The reason this type exists. A grid bias keyed on one projection cannot
    /// distinguish two structures whose separation along that axis is below the
    /// deposition width, so biasing one also biases the other. Keyed on
    /// identity they stay separate however close the projection puts them.
    #[test]
    fn separates_basins_a_narrow_projection_would_merge() {
        let fp = SortedPairs { n_points: 4 };
        // Two genuinely different point sets whose mean pair distance, a
        // one-dimensional projection, is nearly identical.
        let a = tetra(1.0);
        let b = array![0.0, 0.0, 0.0, 1.02, 0.0, 0.0, 0.0, 0.98, 0.0, 0.0, 0.0, 1.0];
        let da = fp.describe(a.view());
        let db = fp.describe(b.view());
        let mean = |v: &Array1<f64>| v.iter().sum::<f64>() / v.len() as f64;
        assert!(
            (mean(&da) - mean(&db)).abs() < 1e-2,
            "the scalar projection should barely separate these"
        );

        let mut bias = BasinBias::new(SortedPairs { n_points: 4 }, 1e-3, 0.5, 5.0);
        bias.deposit(da.view(), 1.0);
        assert_eq!(bias.n_basins(), 1);
        assert_eq!(
            bias.potential(db.view()),
            0.0,
            "identity keying must leave the neighbouring basin unbiased"
        );
        bias.deposit(db.view(), 1.0);
        assert_eq!(bias.n_basins(), 2, "these are two basins, not one");
    }

    #[test]
    fn missing_mass_tracks_singletons() {
        let mut bias = BasinBias::new(SortedPairs { n_points: 4 }, 1e-6, 0.5, 5.0);
        assert_eq!(bias.missing_mass(), 1.0, "no visits yet");
        let a = bias.cv(tetra(1.0).view());
        let b = bias.cv(tetra(2.0).view());
        bias.deposit(a.view(), 1.0);
        bias.deposit(b.view(), 1.0);
        assert!((bias.missing_mass() - 1.0).abs() < 1e-12, "both seen once");
        bias.deposit(a.view(), 1.0);
        assert!(
            bias.missing_mass() < 1.0,
            "a repeat lowers the missing mass"
        );
    }
}

#[cfg(test)]
mod adaptive_tests {
    use super::AdaptiveHeight;

    /// Deterministic exponential-ish stream, avoiding a dependency on an rng.
    fn gaps(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let u = ((i * 7919 + 13) % 1000) as f64 / 1000.0;
                -(1.0 - u).ln() * 2.5
            })
            .collect()
    }

    #[test]
    fn tracks_a_low_quantile_of_the_observed_gaps() {
        let mut h = AdaptiveHeight::new(0.1, 4.0, 0.25);
        let sample = gaps(4000);
        for g in &sample {
            h.observe(*g);
        }
        let mut sorted = sample.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let truth = sorted[(0.1 * sorted.len() as f64) as usize];
        let est = h.gap_estimate();
        assert!(
            (est - truth).abs() < 0.5 * truth.max(0.2),
            "estimate {est} far from the tenth percentile {truth}"
        );
    }

    #[test]
    fn holds_the_prior_until_warmed_up() {
        let mut h = AdaptiveHeight::new(0.1, 4.0, 0.25);
        h.observe(3.0);
        assert_eq!(h.height(), 0.25, "an estimate from one sample is noise");
    }

    #[test]
    fn clears_the_estimated_gap_in_the_requested_revisits() {
        let mut h = AdaptiveHeight::new(0.1, 5.0, 0.25);
        for g in gaps(2000) {
            h.observe(g);
        }
        let total = h.height() * 5.0;
        assert!(
            (total - h.gap_estimate()).abs() < 1e-9,
            "five deposits of {} should reach {}",
            h.height(),
            h.gap_estimate()
        );
    }

    #[test]
    fn ignores_downhill_and_non_finite_samples() {
        let mut h = AdaptiveHeight::new(0.1, 4.0, 0.25);
        for _ in 0..100 {
            h.observe(-1.0);
            h.observe(0.0);
            h.observe(f64::NAN);
        }
        assert_eq!(h.samples(), 0);
        assert_eq!(h.height(), 0.25);
    }
}

#[cfg(test)]
mod pair_cache_tests {
    use super::*;
    use ndarray::Array1;

    fn cluster(n: usize, salt: u64) -> Array1<f64> {
        let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ salt;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / ((1u64 << 53) as f64) - 0.5
        };
        let radius = 1.15 * (n as f64).cbrt();
        Array1::from(
            (0..3 * n)
                .map(|_| 2.0 * radius * next())
                .collect::<Vec<_>>(),
        )
    }

    fn reference(x: ArrayView1<f64>, n: usize) -> Vec<f64> {
        let mut d = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                d.push(pair_distance(x, i, j));
            }
        }
        d.sort_unstable_by(f64::total_cmp);
        d
    }

    #[test]
    fn the_cached_spectrum_matches_a_fresh_sort_including_one_moved_atom() {
        let pairs = SortedPairs { n_points: 80 };
        for salt in 0..6 {
            let x = cluster(80, salt);
            let fresh = reference(x.view(), 80);
            let described = pairs.describe(x.view());
            assert_eq!(described.as_slice().unwrap(), fresh.as_slice());
            assert_eq!(
                pairs.describe(x.view()).as_slice().unwrap(),
                fresh.as_slice(),
                "a repeated geometry left the cache"
            );
            let mut moved = x.clone();
            moved[3 * 7] += 0.05;
            moved[3 * 7 + 1] -= 0.02;
            let fresh_moved = reference(moved.view(), 80);
            assert_eq!(
                pairs.describe(moved.view()).as_slice().unwrap(),
                fresh_moved.as_slice(),
                "a one-atom edit disagreed with a full pair loop"
            );
        }
    }

    #[test]
    fn vector_pair_lengths_match_the_scalar_loop_bit_for_bit() {
        for (n, salt) in [(7usize, 1u64), (55, 2), (98, 3), (150, 4)] {
            let x = cluster(n, salt);
            let scalar = fresh_pairs_scalar(n, x.view());
            let wide = fresh_pairs(n, x.view());
            assert_eq!(scalar.len(), wide.len());
            for (index, (left, right)) in scalar.iter().zip(&wide).enumerate() {
                assert_eq!(left.to_bits(), right.to_bits(), "n={n} pair {index}");
            }
        }
    }
}
