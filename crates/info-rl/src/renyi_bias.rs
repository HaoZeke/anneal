//! Rényi-2 descriptor repulsion, Good--Turing novelty, and GP-MI archive control.
//!
//! Maintains an archive of distinct relaxed basins indexed by scale-free
//! invariant descriptors `phi(x)`. Computes:
//!
//! 1. Online median-heuristic RBF bandwidth `ell_t` (strictly scale-invariant:
//!    `proofs/lean/info_rl/InfoRL/DescriptorMI.lean::renyi_repulsion_scale_invariant`).
//! 2. Unit-free Rényi-2 quadratic-entropy repulsion
//!    `V_Renyi(phi) = eta * T* * ln(1 + sum_j n_j^{1/2} * k_{ell_t}(phi, phi_j))`.
//! 3. Good--Turing unseen probability mass `p0_hat = (f_1 + 1) / (N_visits + 1)`.
//! 4. Schur-complement GP conditional variance and marginal mutual information
//!    `0.5 * ln(1 + sigma^2(phi | A) / sigma_n^2)` over the archive (or through
//!    `gpr_optim`'s `GprScalarSurrogate` when the `gpr` feature is active).

use ndarray::Array1;
use rand::Rng;

/// One distinct basin stored in the information-theoretic archive.
#[derive(Debug, Clone)]
pub struct ArchiveBasin {
    /// Invariant descriptor vector `phi(x)`.
    pub phi: Vec<f64>,
    /// Physical quenched energy `E(x)`.
    pub energy: f64,
    /// Relaxed configuration coordinates.
    pub state: Array1<f64>,
    /// Total visits matched to this basin.
    pub visits: usize,
    /// Most recent hop index visiting this basin.
    pub last_hop: usize,
}

/// Classification of a newly quenched structure against the archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisitKind {
    /// Returned to the basin the hop started from.
    Return,
    /// Visited a distinct, previously archived basin.
    Known(usize),
    /// Discovered a genuinely new basin.
    Novel(usize),
}

/// Squared Euclidean distance between equal-length slices.
#[inline]
pub fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        s += d * d;
    }
    s
}

/// Rényi-2 descriptor archive, repulsive potential, and GP-MI partner selector.
pub struct RenyiDescriptorArchive {
    /// Whether Rényi repulsion is added to the acceptance energy.
    pub bias_enabled: bool,
    /// Base dimensionless repulsion weight `eta_0`.
    pub eta_base: f64,
    /// Maximum archive entries retained (diverse + elite pruning beyond this).
    pub max_basins: usize,
    /// Stored distinct basins.
    basins: Vec<ArchiveBasin>,
    /// Total basin visits recorded.
    total_visits: usize,
    /// Online median-heuristic RBF bandwidth `ell_t`.
    bandwidth: f64,
    /// Last archive size at which `bandwidth` was recomputed.
    bw_last_n: usize,
    /// Optional descriptor-space `gpr_optim` scalar GP (`gpr_bq_t`) on quenched minima.
    #[cfg(feature = "gpr")]
    gpr_model: Option<gpr_surrogate::gpr::GprScalarSurrogate>,
    #[cfg(feature = "gpr")]
    use_gpr: bool,
    #[cfg(feature = "gpr")]
    gpr_last_train_n: usize,
    #[cfg(feature = "gpr")]
    gpr_y_mean: f64,
    #[cfg(feature = "gpr")]
    gpr_y_std: f64,
    #[cfg(feature = "gpr")]
    gpr_x_mean: Vec<f64>,
    #[cfg(feature = "gpr")]
    gpr_x_std: Vec<f64>,
    /// Dedicated trial-to-minimum `gpr_bq_t` surrogate trained strictly on
    /// `(phi_trial, E_final)` pairs (stratified elite + recent buffer) so
    /// zero-call candidate pre-selection and partial-quench VoI fusion incur
    /// zero quenched-vs-trial domain shift and never stall after buffer fill.
    #[cfg(feature = "gpr")]
    trial_recent: Vec<(Vec<f64>, f64)>,
    #[cfg(feature = "gpr")]
    trial_elite: Vec<(Vec<f64>, f64)>,
    #[cfg(feature = "gpr")]
    trial_seen_n: usize,
    #[cfg(feature = "gpr")]
    gpr_trial: Option<gpr_surrogate::gpr::GprScalarSurrogate>,
    #[cfg(feature = "gpr")]
    gpr_trial_last_n: usize,
    #[cfg(feature = "gpr")]
    gpr_trial_y_mean: f64,
    #[cfg(feature = "gpr")]
    gpr_trial_y_std: f64,
    #[cfg(feature = "gpr")]
    gpr_trial_x_mean: Vec<f64>,
    #[cfg(feature = "gpr")]
    gpr_trial_x_std: Vec<f64>,
    /// Affine-invariant online out-of-sample predictive skill tracking (`1 - MSE / Var`).
    #[cfg(feature = "gpr")]
    trial_oof_mse_ema: f64,
    #[cfg(feature = "gpr")]
    trial_oof_var_ema: f64,
    #[cfg(feature = "gpr")]
    trial_oof_n: usize,
}

impl RenyiDescriptorArchive {
    /// Construct an empty Rényi-2 archive.
    pub fn new(bias_enabled: bool, eta_base: f64, max_basins: usize, _use_gpr: bool) -> Self {
        Self {
            bias_enabled,
            eta_base: eta_base.max(0.0),
            max_basins: max_basins.max(16),
            basins: Vec::new(),
            total_visits: 0,
            bandwidth: 0.5,
            bw_last_n: 0,
            #[cfg(feature = "gpr")]
            gpr_model: None,
            #[cfg(feature = "gpr")]
            use_gpr: _use_gpr,
            #[cfg(feature = "gpr")]
            gpr_last_train_n: 0,
            #[cfg(feature = "gpr")]
            gpr_y_mean: 0.0,
            #[cfg(feature = "gpr")]
            gpr_y_std: 1.0,
            #[cfg(feature = "gpr")]
            gpr_x_mean: Vec::new(),
            #[cfg(feature = "gpr")]
            gpr_x_std: Vec::new(),
            #[cfg(feature = "gpr")]
            trial_recent: Vec::new(),
            #[cfg(feature = "gpr")]
            trial_elite: Vec::new(),
            #[cfg(feature = "gpr")]
            trial_seen_n: 0,
            #[cfg(feature = "gpr")]
            gpr_trial: None,
            #[cfg(feature = "gpr")]
            gpr_trial_last_n: 0,
            #[cfg(feature = "gpr")]
            gpr_trial_y_mean: 0.0,
            #[cfg(feature = "gpr")]
            gpr_trial_y_std: 1.0,
            #[cfg(feature = "gpr")]
            gpr_trial_x_mean: Vec::new(),
            #[cfg(feature = "gpr")]
            gpr_trial_x_std: Vec::new(),
            #[cfg(feature = "gpr")]
            trial_oof_mse_ema: 1.0,
            #[cfg(feature = "gpr")]
            trial_oof_var_ema: 1.0,
            #[cfg(feature = "gpr")]
            trial_oof_n: 0,
        }
    }

    /// All stored archive basins.
    pub fn basins(&self) -> &[ArchiveBasin] {
        &self.basins
    }

    /// Physical energies of all distinct archived basins (for affine-invariant Gibbs--KL control).
    pub fn distinct_energies(&self) -> Vec<f64> {
        self.basins.iter().map(|b| b.energy).collect()
    }

    /// Number of distinct basins registered.
    pub fn len(&self) -> usize {
        self.basins.len()
    }

    /// Whether no basins are stored.
    pub fn is_empty(&self) -> bool {
        self.basins.is_empty()
    }

    /// Current median-heuristic bandwidth `ell_t`.
    pub fn bandwidth(&self) -> f64 {
        self.bandwidth
    }

    /// Good--Turing unseen probability mass estimate `(f_1 + 1) / (N_visits + 1)`.
    pub fn good_turing_unseen(&self) -> f64 {
        if self.total_visits == 0 {
            return 1.0;
        }
        let singletons = self.basins.iter().filter(|b| b.visits == 1).count();
        ((singletons + 1) as f64 / (self.total_visits + 1) as f64).clamp(0.01, 1.0)
    }

    /// Refresh the median-heuristic bandwidth `ell_t` from pairwise archive distances.
    fn maybe_refresh_bandwidth(&mut self) {
        let n = self.basins.len();
        if n < 3 {
            return;
        }
        if n < self.bw_last_n + 4 && self.bw_last_n >= 4 {
            return;
        }
        // Sample up to 40 representative basins so median computation stays O(1) microseconds.
        let step = (n / 40).max(1);
        let mut idx = Vec::with_capacity(40);
        let mut k = 0;
        while k < n && idx.len() < 40 {
            idx.push(k);
            k += step;
        }
        let mut dists = Vec::with_capacity(idx.len() * (idx.len() - 1) / 2);
        for a in 0..idx.len() {
            for b in (a + 1)..idx.len() {
                let d2 = sq_dist(&self.basins[idx[a]].phi, &self.basins[idx[b]].phi);
                if d2 > 1e-18 {
                    dists.push(libm::sqrt(d2));
                }
            }
        }
        if !dists.is_empty() {
            dists.sort_by(|a, b| a.total_cmp(b));
            self.bandwidth = dists[dists.len() / 2].max(1e-3);
            self.bw_last_n = n;
        }
    }

    /// RBF similarity kernel `k_{ell}(phi_a, phi_b) = exp(-||phi_a - phi_b||^2 / (2 ell^2))`.
    #[inline]
    pub fn kernel(&self, a: &[f64], b: &[f64]) -> f64 {
        let inv_2l2 = 0.5 / (self.bandwidth * self.bandwidth).max(1e-12);
        libm::exp(-sq_dist(a, b) * inv_2l2)
    }

    /// Novelty score `1 - max_j k_{ell}(phi, phi_j) in [0, 1]`.
    pub fn novelty(&self, phi: &[f64]) -> f64 {
        if self.basins.is_empty() {
            return 1.0;
        }
        let mut max_k = 0.0_f64;
        for b in &self.basins {
            let k = self.kernel(phi, &b.phi);
            if k > max_k {
                max_k = k;
            }
        }
        (1.0 - max_k).clamp(0.0, 1.0)
    }

    /// Unit-free Rényi-2 repulsive potential `V_Renyi(phi)` in physical energy units
    /// (strictly proportional to `t_star`, hence affine-invariant in energy and
    /// scale-invariant in `phi`).
    ///
    /// Uses the cardinality-normalized visit-weighted kernel density estimator
    /// `rho(phi) = (1 / |A|) * sum_j sqrt(n_j) * k_{ell_t}(phi, phi_j)` so the
    /// repulsion amplitude remains strictly `O(T*)` independent of archive size `|A|`
    /// and never boils dense low-energy funnels (verified in
    /// `InfoRL/DescriptorMI.lean::renyi_repulsion_scale_invariant`).
    pub fn repulsion(&self, phi: &[f64], t_star: f64, stag_norm: f64) -> f64 {
        if !self.bias_enabled || self.basins.is_empty() || !t_star.is_finite() || t_star <= 0.0 {
            return 0.0;
        }
        let mut density = 0.0_f64;
        for b in &self.basins {
            density += libm::sqrt(b.visits.max(1) as f64) * self.kernel(phi, &b.phi);
        }
        let kde = density / (self.basins.len().max(1) as f64);
        let eta = self.eta_base * (0.25 + 0.75 * stag_norm.clamp(0.0, 1.0));
        eta * t_star * libm::log1p(kde)
    }

    /// Check whether a candidate descriptor matches an existing basin (scale-free).
    pub fn find_matching_basin(&self, phi: &[f64], energy: f64, t_star: f64) -> Option<usize> {
        if self.basins.is_empty() {
            return None;
        }
        // Strictly scale-free energy and descriptor match tolerances (no absolute energy floor,
        // preserving exact affine invariance under E -> alpha * E + gamma).
        let e_tol = (0.015 * t_star.abs()).max(1e-12 * t_star.abs());
        let d_tol = if self.basins.len() >= 4 {
            (0.12 * self.bandwidth).max(1e-3)
        } else {
            0.06
        };
        let d_tol2 = d_tol * d_tol;
        let mut best: Option<(usize, f64)> = None;
        for (i, b) in self.basins.iter().enumerate() {
            if (b.energy - energy).abs() <= e_tol {
                let d2 = sq_dist(phi, &b.phi);
                if d2 <= d_tol2 && best.is_none_or(|(_, bd2)| d2 < bd2) {
                    best = Some((i, d2));
                }
            }
        }
        best.map(|(i, _)| i)
    }

    /// Register a relaxed minimum into the archive and classify the visit.
    pub fn register(
        &mut self,
        phi: Vec<f64>,
        energy: f64,
        state: Array1<f64>,
        t_star: f64,
        hop: usize,
        origin_basin: Option<usize>,
    ) -> VisitKind {
        self.total_visits += 1;
        if let Some(idx) = self.find_matching_basin(&phi, energy, t_star) {
            let b = &mut self.basins[idx];
            b.visits += 1;
            b.last_hop = hop;
            if energy < b.energy {
                b.energy = energy;
                b.state = state;
                b.phi = phi;
            }
            return if origin_basin == Some(idx) {
                VisitKind::Return
            } else {
                VisitKind::Known(idx)
            };
        }

        // Prune if at capacity: evict the highest-energy redundant entry while
        // preserving the top elite low-energy basins.
        if self.basins.len() >= self.max_basins {
            let mut order: Vec<usize> = (0..self.basins.len()).collect();
            order.sort_by(|&a, &b| self.basins[a].energy.total_cmp(&self.basins[b].energy));
            let e_min = self.basins[order[0]].energy;
            let protect = (self.max_basins / 3).max(8);
            if let Some(&evict) = order.iter().skip(protect).max_by(|&&a, &&b| {
                // Evict the highest-energy entry with smallest nearest-neighbor descriptor distance.
                // Shift by e_min so archive eviction is strictly invariant to E -> alpha * E + gamma.
                let score = |idx: usize| -> f64 {
                    let mut max_k = 0.0_f64;
                    for (j, other) in self.basins.iter().enumerate() {
                        if j != idx {
                            max_k = max_k.max(self.kernel(&self.basins[idx].phi, &other.phi));
                        }
                    }
                    ((self.basins[idx].energy - e_min) / t_star.max(1e-300)) + 2.0 * max_k
                };
                score(a).total_cmp(&score(b))
            }) {
                self.basins.swap_remove(evict);
            }
        }

        let new_idx = self.basins.len();
        self.basins.push(ArchiveBasin {
            phi,
            energy,
            state,
            visits: 1,
            last_hop: hop,
        });
        self.maybe_refresh_bandwidth();
        #[cfg(feature = "gpr")]
        self.maybe_refit_gpr(t_star);
        VisitKind::Novel(new_idx)
    }

    /// Exact Schur-complement GP conditional variance `sigma^2(phi | A)` and
    /// mutual information gain `0.5 * ln(1 + sigma^2 / noise)` over the `m <= 28`
    /// lowest-energy archive landmarks.
    pub fn gp_conditional_mi(&self, phi: &[f64]) -> (f64, f64) {
        if self.basins.is_empty() {
            return (1.0, 0.5 * libm::log1p(1.0 / 0.05));
        }
        #[cfg(feature = "gpr")]
        if self.use_gpr
            && let Some(model) = &self.gpr_model
            && model.trained()
        {
            let q = self.standardize_phi(phi);
            if let Some((_, var)) = model.predict_one(&q) {
                let mi = model.mutual_information_gain(&q).unwrap_or(0.0);
                return (var, mi);
            }
        }

        let mut order: Vec<usize> = (0..self.basins.len()).collect();
        order.sort_by(|&a, &b| self.basins[a].energy.total_cmp(&self.basins[b].energy));
        let m = order.len().min(28);
        let noise = 0.05_f64;

        // Build Cholesky factor L of K_AA + noise * I (`m x m`).
        let mut l = vec![0.0_f64; m * m];
        for i in 0..m {
            for j in 0..=i {
                let k_ij = if i == j {
                    1.0 + noise
                } else {
                    self.kernel(&self.basins[order[i]].phi, &self.basins[order[j]].phi)
                };
                let mut sum = k_ij;
                for p in 0..j {
                    sum -= l[i * m + p] * l[j * m + p];
                }
                if i == j {
                    l[i * m + j] = libm::sqrt(sum.max(1e-12));
                } else {
                    l[i * m + j] = sum / l[j * m + j];
                }
            }
        }
        // Solve L * v = k(phi, A); conditional variance = 1 - ||v||^2.
        let mut v = vec![0.0_f64; m];
        let mut norm2 = 0.0;
        for i in 0..m {
            let mut s = self.kernel(phi, &self.basins[order[i]].phi);
            for p in 0..i {
                s -= l[i * m + p] * v[p];
            }
            v[i] = s / l[i * m + i];
            norm2 += v[i] * v[i];
        }
        let cond_var = (1.0 - norm2).clamp(0.0, 1.0);
        let mi = 0.5 * libm::log1p(cond_var / noise);
        (cond_var, mi)
    }

    /// Select an elite yet structurally distinct archive partner for crossover
    /// (`ArchiveRecombine`) by combining Boltzmann energy rank with descriptor diversity.
    pub fn select_recombine_partner(
        &self,
        current_phi: &[f64],
        t_star: f64,
        rng: &mut impl Rng,
    ) -> Option<&ArchiveBasin> {
        if self.basins.len() < 2 {
            return None;
        }
        let e_min = self
            .basins
            .iter()
            .map(|b| b.energy)
            .fold(f64::INFINITY, f64::min);
        let inv_t = 1.0 / (2.5 * t_star.max(1e-300));

        let mut weights = Vec::with_capacity(self.basins.len());
        let mut sum_w = 0.0;
        for b in &self.basins {
            let sim = self.kernel(current_phi, &b.phi);
            let diversity = (1.0 - sim).max(0.02);
            let e_term = libm::exp(-((b.energy - e_min) * inv_t).clamp(0.0, 20.0));
            // Prefer low-energy basins that are genuinely distinct from current_phi.
            let w = e_term * diversity * diversity;
            weights.push(w);
            sum_w += w;
        }
        if sum_w <= 0.0 || !sum_w.is_finite() {
            let idx = rng.random_range(0..self.basins.len());
            return Some(&self.basins[idx]);
        }
        let mut u = rng.random::<f64>() * sum_w;
        for (b, &w) in self.basins.iter().zip(weights.iter()) {
            u -= w;
            if u <= 0.0 {
                return Some(b);
            }
        }
        self.basins.last()
    }

    /// Select a diverse, under-visited elite basin to escape deep stagnation.
    pub fn select_escape_seed(
        &self,
        current_phi: &[f64],
        t_star: f64,
        rng: &mut impl Rng,
    ) -> Option<(usize, &ArchiveBasin)> {
        if self.basins.len() < 2 {
            return None;
        }
        let e_min = self
            .basins
            .iter()
            .map(|b| b.energy)
            .fold(f64::INFINITY, f64::min);
        let inv_t = 1.0 / (2.0 * t_star.max(1e-300));

        let mut weights = Vec::with_capacity(self.basins.len());
        let mut sum_w = 0.0;
        for b in &self.basins {
            let sim = self.kernel(current_phi, &b.phi);
            let far = (1.0 - sim).max(0.05);
            let e_term = libm::exp(-((b.energy - e_min) * inv_t).clamp(0.0, 20.0));
            let visit_pen = 1.0 / libm::sqrt(b.visits.max(1) as f64);
            #[cfg(feature = "gpr")]
            let mi_mult = if self.gpr_trained() {
                let (_, mi) = self.gp_conditional_mi(&b.phi);
                1.0 + 0.35 * libm::tanh(mi)
            } else {
                1.0
            };
            #[cfg(not(feature = "gpr"))]
            let mi_mult = 1.0;
            let w = e_term * far * visit_pen * mi_mult;
            weights.push(w);
            sum_w += w;
        }
        if sum_w <= 0.0 {
            let idx = rng.random_range(0..self.basins.len());
            return Some((idx, &self.basins[idx]));
        }
        let mut u = rng.random::<f64>() * sum_w;
        for (i, (b, &w)) in self.basins.iter().zip(weights.iter()).enumerate() {
            u -= w;
            if u <= 0.0 {
                return Some((i, b));
            }
        }
        let last = self.basins.len() - 1;
        Some((last, &self.basins[last]))
    }

    /// Return the lowest-energy `k` distinct archived basins (for final tight polish).
    pub fn top_elites(&self, k: usize) -> Vec<(f64, Array1<f64>)> {
        let mut order: Vec<usize> = (0..self.basins.len()).collect();
        order.sort_by(|&a, &b| self.basins[a].energy.total_cmp(&self.basins[b].energy));
        order
            .into_iter()
            .take(k)
            .map(|i| (self.basins[i].energy, self.basins[i].state.clone()))
            .collect()
    }

    /// Whether the descriptor-space `GprScalarSurrogate` is active and trained.
    #[cfg(feature = "gpr")]
    pub fn gpr_trained(&self) -> bool {
        self.use_gpr && self.gpr_model.as_ref().is_some_and(|m| m.trained())
    }

    #[cfg(feature = "gpr")]
    fn standardize_phi(&self, phi: &[f64]) -> Vec<f64> {
        phi.iter()
            .enumerate()
            .map(|(k, &v)| {
                let mu = self.gpr_x_mean.get(k).copied().unwrap_or(0.0);
                let sd = self.gpr_x_std.get(k).copied().unwrap_or(1.0);
                (v - mu) / sd
            })
            .collect()
    }

    /// Predict `(mean, std)` of a candidate descriptor using the standardized,
    /// strictly affine-invariant `gpr_optim` scalar GP when enabled and trained.
    #[cfg(feature = "gpr")]
    pub fn gpr_predict(&self, phi: &[f64]) -> Option<(f64, f64)> {
        if !self.use_gpr {
            return None;
        }
        let model = self.gpr_model.as_ref()?;
        let q = self.standardize_phi(phi);
        let (mean_norm, var_norm) = model.predict_one(&q)?;
        Some((
            self.gpr_y_mean + self.gpr_y_std * mean_norm,
            self.gpr_y_std * libm::sqrt(var_norm.max(0.0)),
        ))
    }

    /// Batch-predict `(mean, std)` for multiple candidate descriptors in one C API call.
    #[cfg(feature = "gpr")]
    pub fn gpr_predict_batch(&self, phis: &[&[f64]]) -> Option<Vec<(f64, f64)>> {
        if !self.use_gpr || phis.is_empty() {
            return None;
        }
        let model = self.gpr_model.as_ref()?;
        let norm_vecs: Vec<Vec<f64>> = phis.iter().map(|p| self.standardize_phi(p)).collect();
        let refs: Vec<&[f64]> = norm_vecs.iter().map(|v| v.as_slice()).collect();
        let (means, vars) = model.predict_batch(&refs)?;
        Some(
            means
                .into_iter()
                .zip(vars)
                .map(|(m, v)| {
                    (
                        self.gpr_y_mean + self.gpr_y_std * m,
                        self.gpr_y_std * libm::sqrt(v.max(0.0)),
                    )
                })
                .collect(),
        )
    }

    /// Refit the descriptor-space `GprScalarSurrogate` (`gpr_bq_t`) on a cadence
    /// using standardized descriptors and energies `(E - mean) / std` so hyperparameter
    /// fitting is strictly invariant under positive affine energy transformations.
    #[cfg(feature = "gpr")]
    fn maybe_refit_gpr(&mut self, _t_star: f64) {
        if !self.use_gpr || self.basins.len() < 14 {
            return;
        }
        let n = self.basins.len();
        if n < self.gpr_last_train_n + 20 && self.gpr_last_train_n >= 14 {
            return;
        }
        let dim = self.basins[0].phi.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| self.basins[a].energy.total_cmp(&self.basins[b].energy));
        let keep = order.len().min(64);
        let y_mean = order
            .iter()
            .take(keep)
            .map(|&i| self.basins[i].energy)
            .sum::<f64>()
            / keep as f64;
        let y_var = order
            .iter()
            .take(keep)
            .map(|&i| {
                let d = self.basins[i].energy - y_mean;
                d * d
            })
            .sum::<f64>()
            / keep as f64;
        let y_std = libm::sqrt(y_var).max(1e-30);

        // Per-channel descriptor standardization (commutes with positive descriptor scaling).
        let mut x_mean = vec![0.0_f64; dim];
        for &i in order.iter().take(keep) {
            for k in 0..dim {
                x_mean[k] += self.basins[i].phi[k];
            }
        }
        for v in &mut x_mean {
            *v /= keep as f64;
        }
        let mut x_std = vec![0.0_f64; dim];
        for &i in order.iter().take(keep) {
            for k in 0..dim {
                let d = self.basins[i].phi[k] - x_mean[k];
                x_std[k] += d * d;
            }
        }
        let bw_floor = (1e-3 * self.bandwidth).max(1e-6);
        for v in &mut x_std {
            *v = libm::sqrt(*v / keep as f64).max(bw_floor);
        }

        let mut cfg = gpr_surrogate::gpr::BqConfig::for_descriptors(dim);
        cfg.extra_sigma2 = 0.02;
        cfg.max_iter = 20;
        let Some(mut model) = gpr_surrogate::gpr::GprScalarSurrogate::new(dim, 64, &cfg) else {
            return;
        };
        for &i in order.iter().take(keep) {
            let x_norm: Vec<f64> = (0..dim)
                .map(|k| (self.basins[i].phi[k] - x_mean[k]) / x_std[k])
                .collect();
            let y_norm = (self.basins[i].energy - y_mean) / y_std;
            model.record(&x_norm, y_norm, 0.01);
        }
        if model.train() == 0 {
            self.gpr_model = Some(model);
            self.gpr_y_mean = y_mean;
            self.gpr_y_std = y_std;
            self.gpr_x_mean = x_mean;
            self.gpr_x_std = x_std;
            self.gpr_last_train_n = n;
        }
    }

    /// Whether the trial-to-minimum `GprScalarSurrogate` is active and trained.
    #[cfg(feature = "gpr")]
    pub fn gpr_trial_trained(&self) -> bool {
        self.use_gpr && self.gpr_trial.as_ref().is_some_and(|m| m.trained())
    }

    #[cfg(feature = "gpr")]
    fn standardize_trial_phi(&self, phi: &[f64]) -> Vec<f64> {
        phi.iter()
            .enumerate()
            .map(|(k, &v)| {
                let mu = self.gpr_trial_x_mean.get(k).copied().unwrap_or(0.0);
                let sd = self.gpr_trial_x_std.get(k).copied().unwrap_or(1.0);
                (v - mu) / sd
            })
            .collect()
    }

    /// Online affine-invariant out-of-sample predictive skill `R^2_oof in [0, 1]`
    /// of the trial-to-minimum GPridge surrogate (`0` when uninformative, `1` when exact).
    #[cfg(feature = "gpr")]
    pub fn gpr_trial_skill(&self) -> f64 {
        if !self.gpr_trial_trained() {
            return 0.0;
        }
        if self.trial_oof_n < 8 {
            return 0.5;
        }
        (1.0 - self.trial_oof_mse_ema / self.trial_oof_var_ema.max(1e-6)).clamp(0.0, 1.0)
    }

    /// Record an observed `(phi_trial, e_final)` pair and refit the trial-space
    /// `gpr_bq_t` surrogate on a cadence over a stratified elite+recent buffer
    /// using strictly affine-invariant standardization.
    #[cfg(feature = "gpr")]
    pub fn record_trial_outcome(&mut self, phi_trial: Vec<f64>, e_final: f64) {
        if !self.use_gpr || !e_final.is_finite() || phi_trial.is_empty() {
            return;
        }
        // Track out-of-sample standardized predictive skill BEFORE incorporating this pair.
        if self.gpr_trial_trained()
            && self.gpr_trial_y_std > 1e-30
            && let Some((mu_oof, _)) = self.gpr_trial_predict(&phi_trial)
        {
            let err_z = ((e_final - mu_oof) / self.gpr_trial_y_std).clamp(-5.0, 5.0);
            let dev_z = ((e_final - self.gpr_trial_y_mean) / self.gpr_trial_y_std).clamp(-5.0, 5.0);
            let err2 = err_z * err_z;
            let dev2 = dev_z * dev_z;
            self.trial_oof_n += 1;
            let a = (1.0 / (self.trial_oof_n as f64).min(24.0)).max(0.06);
            self.trial_oof_mse_ema = (1.0 - a) * self.trial_oof_mse_ema + a * err2;
            self.trial_oof_var_ema = (1.0 - a) * self.trial_oof_var_ema + a * dev2;
        }

        // Update elite reservoir (top 32 lowest-energy trials) and recent sliding window (last 48).
        if self.trial_elite.len() < 32 {
            self.trial_elite.push((phi_trial.clone(), e_final));
        } else if let Some((worst_i, &(_, worst_e))) = self
            .trial_elite
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.1.total_cmp(&b.1))
            && e_final < worst_e
        {
            self.trial_elite[worst_i] = (phi_trial.clone(), e_final);
        }
        self.trial_recent.push((phi_trial, e_final));
        if self.trial_recent.len() > 48 {
            self.trial_recent.remove(0);
        }
        self.trial_seen_n += 1;

        if self.trial_seen_n < 20 {
            return;
        }
        if self.trial_seen_n < self.gpr_trial_last_n + 20 && self.gpr_trial_last_n >= 20 {
            return;
        }

        // Combine elite + recent buffer (up to 80 pairs) for well-conditioned global+local fit.
        let mut combined: Vec<&(Vec<f64>, f64)> =
            Vec::with_capacity(self.trial_elite.len() + self.trial_recent.len());
        combined.extend(self.trial_elite.iter());
        combined.extend(self.trial_recent.iter());
        let n = combined.len();
        let dim = combined[0].0.len();

        let y_mean = combined.iter().map(|(_, e)| *e).sum::<f64>() / n as f64;
        let y_var = combined
            .iter()
            .map(|(_, e)| {
                let d = *e - y_mean;
                d * d
            })
            .sum::<f64>()
            / n as f64;
        let y_std = libm::sqrt(y_var).max(1e-30);

        let mut x_mean = vec![0.0_f64; dim];
        for (p, _) in &combined {
            for k in 0..dim {
                x_mean[k] += p[k];
            }
        }
        for v in &mut x_mean {
            *v /= n as f64;
        }
        let mut x_std = vec![0.0_f64; dim];
        for (p, _) in &combined {
            for k in 0..dim {
                let d = p[k] - x_mean[k];
                x_std[k] += d * d;
            }
        }
        let bw_floor = (1e-3 * self.bandwidth).max(1e-6);
        for v in &mut x_std {
            *v = libm::sqrt(*v / n as f64).max(bw_floor);
        }

        let mut cfg = gpr_surrogate::gpr::BqConfig::for_descriptors(dim);
        cfg.extra_sigma2 = 0.08;
        cfg.max_iter = 20;
        let Some(mut model) = gpr_surrogate::gpr::GprScalarSurrogate::new(dim, 84, &cfg) else {
            return;
        };
        for (p, e) in &combined {
            let x_norm: Vec<f64> = (0..dim).map(|k| (p[k] - x_mean[k]) / x_std[k]).collect();
            let y_norm = (*e - y_mean) / y_std;
            model.record(&x_norm, y_norm, 0.04);
        }
        if model.train() == 0 {
            self.gpr_trial = Some(model);
            self.gpr_trial_y_mean = y_mean;
            self.gpr_trial_y_std = y_std;
            self.gpr_trial_x_mean = x_mean;
            self.gpr_trial_x_std = x_std;
            self.gpr_trial_last_n = self.trial_seen_n;
        }
    }

    /// Predict `(mean, std)` of realized quenched energy `E_final` from an unquenched
    /// trial descriptor `phi_trial` (zero domain shift).
    #[cfg(feature = "gpr")]
    pub fn gpr_trial_predict(&self, phi_trial: &[f64]) -> Option<(f64, f64)> {
        if !self.use_gpr {
            return None;
        }
        let model = self.gpr_trial.as_ref()?;
        let q = self.standardize_trial_phi(phi_trial);
        let (mean_norm, var_norm) = model.predict_one(&q)?;
        Some((
            self.gpr_trial_y_mean + self.gpr_trial_y_std * mean_norm,
            self.gpr_trial_y_std * libm::sqrt(var_norm.max(0.0)),
        ))
    }

    /// Batch-predict `(mean, std)` of realized quenched energy `E_final` for multiple
    /// unquenched trial descriptors in one C API call (zero domain shift).
    #[cfg(feature = "gpr")]
    pub fn gpr_trial_predict_batch(&self, phis: &[&[f64]]) -> Option<Vec<(f64, f64)>> {
        if !self.use_gpr || phis.is_empty() {
            return None;
        }
        let model = self.gpr_trial.as_ref()?;
        let norm_vecs: Vec<Vec<f64>> = phis.iter().map(|p| self.standardize_trial_phi(p)).collect();
        let refs: Vec<&[f64]> = norm_vecs.iter().map(|v| v.as_slice()).collect();
        let (means, vars) = model.predict_batch(&refs)?;
        Some(
            means
                .into_iter()
                .zip(vars)
                .map(|(m, v)| {
                    (
                        self.gpr_trial_y_mean + self.gpr_trial_y_std * m,
                        self.gpr_trial_y_std * libm::sqrt(v.max(0.0)),
                    )
                })
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renyi_repulsion_is_scale_invariant_in_descriptors_and_affine_in_energy() {
        let mut a1 = RenyiDescriptorArchive::new(true, 0.5, 64, false);
        let mut a2 = RenyiDescriptorArchive::new(true, 0.5, 64, false);
        let pts = [
            vec![0.0, 0.0, 0.0],
            vec![1.0, 0.2, 0.1],
            vec![0.1, 1.3, 0.4],
            vec![1.5, 1.1, 0.9],
            vec![0.4, 0.6, 1.8],
        ];
        let alpha_phi = 17.3;
        let alpha_e = 42.0;
        let shift_e = 5000.0;
        for (i, p) in pts.iter().enumerate() {
            let e = -10.0 + i as f64;
            a1.register(p.clone(), e, Array1::zeros(3), 1.0, i, None);
            let ps: Vec<f64> = p.iter().map(|&v| v * alpha_phi).collect();
            a2.register(
                ps,
                alpha_e * e + shift_e,
                Array1::zeros(3),
                alpha_e,
                i,
                None,
            );
        }
        let q = vec![0.5, 0.5, 0.5];
        let qs: Vec<f64> = q.iter().map(|&v| v * alpha_phi).collect();
        let v1 = a1.repulsion(&q, 1.0, 0.5);
        let v2 = a2.repulsion(&qs, alpha_e, 0.5);
        assert!(
            (v2 / alpha_e - v1).abs() < 1e-10,
            "v1={v1}, v2/a={}",
            v2 / alpha_e
        );
    }

    #[test]
    fn schur_conditional_variance_is_monotone_in_archive_size() {
        let mut arch = RenyiDescriptorArchive::new(true, 0.5, 64, false);
        let q = vec![0.5, 0.5, 0.2];
        let (v0, _) = arch.gp_conditional_mi(&q);
        arch.register(vec![0.0, 0.0, 0.0], -5.0, Array1::zeros(3), 1.0, 0, None);
        let (v1, _) = arch.gp_conditional_mi(&q);
        arch.register(vec![0.6, 0.4, 0.2], -6.0, Array1::zeros(3), 1.0, 1, None);
        let (v2, _) = arch.gp_conditional_mi(&q);
        assert!(
            v0 >= v1 - 1e-12 && v1 >= v2 - 1e-12,
            "v0={v0}, v1={v1}, v2={v2}"
        );
    }
}
