//! Contextual Cost-Aware Information-Directed Sampling (C-IDS).
//!
//! Selects among `K` move arms by minimizing the exact cost-weighted
//! information ratio
//!
//! `Psi(pi) = (E_pi[Delta_t(a)])^2 / (E_pi[c_t(a)] * E_pi[g_t(a)])`
//!
//! over distributions `pi` supported on at most two arms, using the exact
//! closed-form rational interior critical point whose quadratic term cancels
//! identically (formally verified in `proofs/lean/info_rl/InfoRL/CostIds.lean`).
//! Per-arm contextual rewards are modeled by discounted Bayesian linear
//! regression updated in `O(d^2)` via Sherman--Morrison rank-1 updates.

use rand::Rng;

/// Arm-selection policy mode (enables exact paired knockout ablations).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ArmSelectionMode {
    /// Contextual Cost-Aware Information-Directed Sampling (C-IDS).
    #[default]
    CostIds,
    /// Uniform random arm selection over the exact same move library.
    Uniform,
    /// Cost-weighted contextual Thompson sampling (`argmax mu_sample / cost`).
    CostThompson,
}

/// Exact solution of the 2-arm cost-weighted information ratio minimization
///
/// `min_{p in [0, 1]} (p * d1 + (1 - p) * d2)^2 / ((p * c1 + (1 - p) * c2) * (p * g1 + (1 - p) * g2))`.
///
/// Returns `(p_star, psi_star)` where `p_star in [0, 1]` is the probability of arm 1.
pub fn solve_two_arm_cids(d1: f64, d2: f64, c1: f64, c2: f64, g1: f64, g2: f64) -> (f64, f64) {
    let eval = |p: f64| -> f64 {
        let num = p * d1 + (1.0 - p) * d2;
        let c = p * c1 + (1.0 - p) * c2;
        let g = p * g1 + (1.0 - p) * g2;
        if c <= 0.0 || g <= 0.0 {
            return f64::INFINITY;
        }
        (num * num) / (c * g)
    };

    let mut best_p = 0.0;
    let mut best_psi = eval(0.0);

    let psi1 = eval(1.0);
    if psi1 < best_psi {
        best_p = 1.0;
        best_psi = psi1;
    }

    // Exact rational interior critical point: the quadratic p^2 coefficient in
    // d/dp Psi(p) = 0 cancels identically (2*delta*gc*gg - 2*delta*gc*gg = 0).
    let delta = d1 - d2;
    let gc = c1 - c2;
    let gg = g1 - g2;
    let denom = delta * (gc * g2 + gg * c2) - 2.0 * d2 * gc * gg;
    if denom.abs() > 1e-18 {
        let numer = d2 * (gc * g2 + gg * c2) - 2.0 * delta * c2 * g2;
        let p_crit = numer / denom;
        if p_crit.is_finite() && p_crit > 0.0 && p_crit < 1.0 {
            let psi_c = eval(p_crit);
            if psi_c < best_psi {
                best_p = p_crit;
                best_psi = psi_c;
            }
        }
    }

    // Also check zero-regret point if d1 and d2 have opposite signs (normally d >= 0).
    if delta.abs() > 1e-18 {
        let p_zero = -d2 / delta;
        if p_zero > 0.0 && p_zero < 1.0 {
            let psi_z = eval(p_zero);
            if psi_z < best_psi {
                best_p = p_zero;
                best_psi = psi_z;
            }
        }
    }

    (best_p, best_psi)
}

/// Exact `O(K^2)` C-IDS solver returning the optimal 2-arm mixture `(a, b, p_a, psi)`.
pub fn solve_cids_distribution(
    regrets: &[f64],
    costs: &[f64],
    gains: &[f64],
) -> (usize, usize, f64, f64) {
    let k = regrets.len();
    assert!(k > 0 && costs.len() == k && gains.len() == k);
    let mut best = (0usize, 0usize, 1.0_f64, f64::INFINITY);

    for i in 0..k {
        let psi_i = if costs[i] > 0.0 && gains[i] > 0.0 {
            (regrets[i] * regrets[i]) / (costs[i] * gains[i])
        } else {
            f64::INFINITY
        };
        if psi_i < best.3 {
            best = (i, i, 1.0, psi_i);
        }
    }
    for i in 0..k {
        for j in (i + 1)..k {
            let (p_i, psi) = solve_two_arm_cids(
                regrets[i], regrets[j], costs[i], costs[j], gains[i], gains[j],
            );
            if psi < best.3 {
                best = (i, j, p_i, psi);
            }
        }
    }
    best
}

/// Discounted Bayesian linear posterior over `D` context features for one arm.
#[derive(Debug, Clone)]
struct ArmPosterior {
    dim: usize,
    /// Posterior covariance `Sigma = Lambda^{-1}` (row-major `dim x dim`).
    cov: Vec<f64>,
    /// Posterior mean `theta_hat` (`dim`).
    mean: Vec<f64>,
    /// Natural parameter `b = Lambda * theta_hat` (`dim`) kept for stability.
    nat_b: Vec<f64>,
    /// Precision matrix `Lambda` (row-major `dim x dim`).
    prec: Vec<f64>,
    /// Online EMA of evaluation cost per pull.
    cost_ema: f64,
    /// Total pulls recorded for this arm.
    pulls: usize,
}

impl ArmPosterior {
    fn new(dim: usize, prior_prec: f64, prior_mean0: f64) -> Self {
        let mut prec = vec![0.0; dim * dim];
        let mut cov = vec![0.0; dim * dim];
        let mut mean = vec![0.0; dim];
        let mut nat_b = vec![0.0; dim];
        let inv_p = 1.0 / prior_prec.max(1e-6);
        for i in 0..dim {
            prec[i * dim + i] = prior_prec;
            cov[i * dim + i] = inv_p;
        }
        mean[0] = prior_mean0;
        nat_b[0] = prior_prec * prior_mean0;
        Self {
            dim,
            cov,
            mean,
            nat_b,
            prec,
            cost_ema: 1.0,
            pulls: 0,
        }
    }

    fn predict(&self, z: &[f64]) -> (f64, f64) {
        let d = self.dim;
        let mut mu = 0.0;
        let mut var = 0.0;
        for i in 0..d {
            mu += self.mean[i] * z[i];
            let mut row = 0.0;
            for j in 0..d {
                row += self.cov[i * d + j] * z[j];
            }
            var += z[i] * row;
        }
        (mu, var.max(1e-9))
    }

    fn refactor_from_precision(&mut self) {
        let d = self.dim;
        // Cholesky factorize `prec = L L^T` (`d = 6`, tiny 6x6 solve) to obtain
        // exact `mean = prec^{-1} nat_b` and `cov = prec^{-1}` with zero drift.
        let mut l = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..=i {
                let mut sum = self.prec[i * d + j];
                for k in 0..j {
                    sum -= l[i * d + k] * l[j * d + k];
                }
                if i == j {
                    l[i * d + j] = libm::sqrt(sum.max(1e-9));
                } else {
                    l[i * d + j] = sum / l[j * d + j];
                }
            }
        }
        // Solve L * y = nat_b, then L^T * mean = y.
        let mut y = vec![0.0; d];
        for i in 0..d {
            let mut s = self.nat_b[i];
            for k in 0..i {
                s -= l[i * d + k] * y[k];
            }
            y[i] = s / l[i * d + i];
        }
        for i in (0..d).rev() {
            let mut s = y[i];
            for k in (i + 1)..d {
                s -= l[k * d + i] * self.mean[k];
            }
            self.mean[i] = s / l[i * d + i];
        }
        // Invert L^T L column by column for exact symmetric posterior covariance.
        for col in 0..d {
            let mut e = vec![0.0; d];
            for i in col..d {
                let mut s = if i == col { 1.0 } else { 0.0 };
                for k in col..i {
                    s -= l[i * d + k] * e[k];
                }
                e[i] = s / l[i * d + i];
            }
            for i in (0..d).rev() {
                let mut s = e[i];
                for k in (i + 1)..d {
                    s -= l[k * d + i] * self.cov[k * d + col];
                }
                self.cov[i * d + col] = s / l[i * d + i];
            }
        }
        // Symmetrize numerically.
        for i in 0..d {
            for j in (i + 1)..d {
                let avg = 0.5 * (self.cov[i * d + j] + self.cov[j * d + i]);
                self.cov[i * d + j] = avg;
                self.cov[j * d + i] = avg;
            }
        }
    }

    fn decay_only(&mut self, discount: f64, prior_prec: f64, prior_mean0: f64) {
        let d = self.dim;
        let pull = (1.0 - discount) * prior_prec;
        for i in 0..d {
            self.nat_b[i] = discount * self.nat_b[i] + if i == 0 { pull * prior_mean0 } else { 0.0 };
            for j in 0..d {
                let diag = if i == j { pull } else { 0.0 };
                self.prec[i * d + j] = discount * self.prec[i * d + j] + diag;
            }
        }
        self.refactor_from_precision();
    }

    fn update(&mut self, z: &[f64], reward: f64, cost: f64, obs_var: f64, discount: f64) {
        let d = self.dim;
        let inv_obs = 1.0 / obs_var.max(1e-6);
        // Apply gentle exponential forgetting toward the isotropic prior so
        // covariance stays bounded and tracks non-stationary search regimes.
        let prior_pull = (1.0 - discount) * 0.8;
        for i in 0..d {
            self.nat_b[i] = discount * self.nat_b[i]
                + if i == 0 { prior_pull * 0.25 } else { 0.0 }
                + inv_obs * reward * z[i];
            for j in 0..d {
                let diag = if i == j { prior_pull } else { 0.0 };
                self.prec[i * d + j] = discount * self.prec[i * d + j] + diag + inv_obs * z[i] * z[j];
            }
        }
        self.refactor_from_precision();

        self.pulls += 1;
        let c = cost.clamp(0.05, 50.0);
        if self.pulls == 1 {
            self.cost_ema = c;
        } else {
            let alpha = (1.0 / (self.pulls as f64).min(20.0)).max(0.08);
            self.cost_ema = (1.0 - alpha) * self.cost_ema + alpha * c;
        }
    }
}

/// Deterministic Box--Muller standard normal draw from any `Rng`.
fn std_normal(rng: &mut impl Rng) -> f64 {
    let u1 = rng.random::<f64>().clamp(1e-12, 1.0 - 1e-12);
    let u2 = rng.random::<f64>();
    libm::sqrt(-2.0 * libm::log(u1)) * libm::cos(std::f64::consts::TAU * u2)
}

/// Contextual Cost-Aware Information-Directed Sampling policy over `K` arms.
#[derive(Debug, Clone)]
pub struct CostIdsPolicy {
    mode: ArmSelectionMode,
    arms: Vec<ArmPosterior>,
    obs_var: f64,
    discount: f64,
    mc_samples: usize,
    total_pulls: usize,
    /// Last selected information ratio `Psi(pi*)` for diagnostics.
    pub last_psi: f64,
    /// Running median cost used to normalize costs to dimensionless O(1).
    median_cost_ema: f64,
}

impl CostIdsPolicy {
    /// Construct a C-IDS policy over `n_arms` arms and `context_dim` features.
    pub fn new(n_arms: usize, context_dim: usize, mode: ArmSelectionMode) -> Self {
        assert!(n_arms > 0 && context_dim > 0);
        let arms = (0..n_arms)
            .map(|_| ArmPosterior::new(context_dim, 0.8, 0.25))
            .collect();
        Self {
            mode,
            arms,
            obs_var: 0.08,
            discount: 0.992,
            mc_samples: 64,
            total_pulls: 0,
            last_psi: 0.0,
            median_cost_ema: 60.0,
        }
    }

    /// Running average full-pull evaluation cost used to normalize costs.
    pub fn median_cost(&self) -> f64 {
        self.median_cost_ema
    }

    /// Number of arms managed by this policy.
    pub fn n_arms(&self) -> usize {
        self.arms.len()
    }

    /// Active selection mode.
    pub fn mode(&self) -> ArmSelectionMode {
        self.mode
    }

    /// Per-arm pull counts.
    pub fn pulls(&self) -> Vec<usize> {
        self.arms.iter().map(|a| a.pulls).collect()
    }

    /// Per-arm normalized cost estimates.
    pub fn cost_estimates(&self) -> Vec<f64> {
        self.arms.iter().map(|a| a.cost_ema).collect()
    }

    /// Select an arm given context `z` and an availability mask `allowed`.
    pub fn select(&mut self, z: &[f64], allowed: &[bool], rng: &mut impl Rng) -> usize {
        let k = self.arms.len();
        let active: Vec<usize> = (0..k).filter(|&i| allowed.get(i).copied().unwrap_or(true)).collect();
        if active.is_empty() {
            return 0;
        }
        if active.len() == 1 {
            return active[0];
        }

        if self.mode == ArmSelectionMode::Uniform {
            let idx = rng.random_range(0..active.len());
            return active[idx];
        }

        // Round-robin warm start so every active arm gets at least one real
        // cost and reward measurement before C-IDS compares rates.
        for &a in &active {
            if self.arms[a].pulls == 0 {
                return a;
            }
        }

        let m_act = active.len();
        let mut means = vec![0.0; m_act];
        let mut stds = vec![0.0; m_act];
        let mut costs = vec![1.0; m_act];
        for (idx, &a) in active.iter().enumerate() {
            let (mu, var) = self.arms[a].predict(z);
            means[idx] = mu;
            stds[idx] = libm::sqrt(var);
            costs[idx] = self.arms[a].cost_ema.max(0.1);
        }

        if self.mode == ArmSelectionMode::CostThompson {
            let mut best_idx = 0;
            let mut best_rate = f64::NEG_INFINITY;
            for idx in 0..m_act {
                let sample = means[idx] + stds[idx] * std_normal(rng);
                let rate = sample / costs[idx];
                if rate > best_rate {
                    best_rate = rate;
                    best_idx = idx;
                }
            }
            return active[best_idx];
        }

        // Monte Carlo Bayesian budget-rate regrets and mutual information gains
        // `I_t(A*; Y_{t,a})` over `mc_samples` posterior draws.
        let s_mc = self.mc_samples;
        let mut draws = vec![0.0; s_mc * m_act];
        let mut star_arm = vec![0usize; s_mc];
        let mut star_rate = vec![0.0_f64; s_mc];
        let mut star_counts = vec![0usize; m_act];

        for s in 0..s_mc {
            let mut best_idx = 0;
            let mut best_rate = f64::NEG_INFINITY;
            for idx in 0..m_act {
                let val = means[idx] + stds[idx] * std_normal(rng);
                draws[s * m_act + idx] = val;
                let rate = val / costs[idx];
                if rate > best_rate {
                    best_rate = rate;
                    best_idx = idx;
                }
            }
            star_arm[s] = best_idx;
            star_rate[s] = best_rate;
            star_counts[best_idx] += 1;
        }

        let mut regrets = vec![0.0; m_act];
        let mut gains = vec![0.0; m_act];
        for idx in 0..m_act {
            // Expected budget-rate regret Delta_t(a) = E[c_a * rho* - Y_a] >= 0.
            let mut reg_sum = 0.0;
            for s in 0..s_mc {
                reg_sum += (costs[idx] * star_rate[s] - draws[s * m_act + idx]).max(0.0);
            }
            regrets[idx] = reg_sum / s_mc as f64;

            // Exact zero-bias conditional-mean variance term for independent arm
            // posteriors: Y_a informs A* strictly through the event {A* = a} vs {A* != a},
            // eliminating finite-sample Monte Carlo variance inflation on dead arms.
            let cnt_win = star_counts[idx];
            let cond_var_info = if cnt_win > 0 && cnt_win < s_mc {
                let p_win = cnt_win as f64 / s_mc as f64;
                let mut sum_win = 0.0;
                let mut sum_lose = 0.0;
                for s in 0..s_mc {
                    let y = draws[s * m_act + idx];
                    if star_arm[s] == idx {
                        sum_win += y;
                    } else {
                        sum_lose += y;
                    }
                }
                let mu_win = sum_win / cnt_win as f64;
                let mu_lose = sum_lose / (s_mc - cnt_win) as f64;
                let diff = mu_win - mu_lose;
                p_win * (1.0 - p_win) * (diff * diff) / (2.0 * self.obs_var)
            } else {
                0.0
            };
            let epistemic = 0.5 * libm::log1p((stds[idx] * stds[idx]) / self.obs_var);
            gains[idx] = (cond_var_info + 0.02 * epistemic).max(1e-6);
        }

        let (i, j, p_i, psi) = solve_cids_distribution(&regrets, &costs, &gains);
        self.last_psi = psi;
        let pick_local = if i == j || rng.random::<f64>() < p_i { i } else { j };
        active[pick_local]
    }

    /// Record the observed dimensionless reward and raw force-evaluation cost for `arm`.
    pub fn update(&mut self, arm: usize, z: &[f64], reward: f64, raw_evals: usize) {
        if arm >= self.arms.len() || !reward.is_finite() {
            return;
        }
        let raw_c = (raw_evals.max(1)) as f64;
        self.total_pulls += 1;
        if self.total_pulls == 1 {
            self.median_cost_ema = raw_c;
        } else {
            let alpha = (1.0 / self.total_pulls as f64).max(0.03);
            self.median_cost_ema = (1.0 - alpha) * self.median_cost_ema + alpha * raw_c;
        }
        let norm_cost = (raw_c / self.median_cost_ema.max(1.0)).clamp(0.1, 20.0);
        // Apply uniform non-stationary discounting across all arms so unplayed
        // escape operators naturally regain epistemic uncertainty when the chain
        // moves into a new region of the energy landscape.
        for (idx, posterior) in self.arms.iter_mut().enumerate() {
            if idx == arm {
                posterior.update(z, reward, norm_cost, self.obs_var, self.discount);
            } else {
                posterior.decay_only(self.discount, 0.8, 0.25);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn two_arm_closed_form_matches_dense_grid_search() {
        let mut rng = StdRng::seed_from_u64(42);
        for _ in 0..200 {
            let d1 = rng.random_range(0.01..3.0);
            let d2 = rng.random_range(0.01..3.0);
            let c1 = rng.random_range(0.2..5.0);
            let c2 = rng.random_range(0.2..5.0);
            let g1 = rng.random_range(0.05..2.5);
            let g2 = rng.random_range(0.05..2.5);
            let (p_star, psi_star) = solve_two_arm_cids(d1, d2, c1, c2, g1, g2);
            assert!((0.0..=1.0).contains(&p_star));
            let mut grid_best = f64::INFINITY;
            for k in 0..=2000 {
                let p = k as f64 / 2000.0;
                let num = p * d1 + (1.0 - p) * d2;
                let den = (p * c1 + (1.0 - p) * c2) * (p * g1 + (1.0 - p) * g2);
                grid_best = grid_best.min((num * num) / den);
            }
            assert!(
                psi_star <= grid_best + 1e-8,
                "closed form {psi_star} exceeded grid {grid_best}"
            );
        }
    }

    #[test]
    fn cids_is_invariant_under_positive_cost_and_regret_rescaling() {
        let d = [0.4, 1.1, 0.7, 0.25];
        let c = [1.0, 0.4, 2.5, 1.8];
        let g = [0.3, 0.8, 1.2, 0.15];
        let (a0, b0, p0, _) = solve_cids_distribution(&d, &c, &g);
        let d_scaled: Vec<f64> = d.iter().map(|&v| v * 73.5).collect();
        let c_scaled: Vec<f64> = c.iter().map(|&v| v * 0.019).collect();
        let (a1, b1, p1, _) = solve_cids_distribution(&d_scaled, &c_scaled, &g);
        assert_eq!((a0, b0), (a1, b1));
        assert!((p0 - p1).abs() < 1e-11);
    }

    #[test]
    fn cids_outperforms_uniform_in_contextual_cost_heterogeneous_bandit() {
        // 3 arms, 2 contexts:
        // Context [1, 0]: arm 0 gives reward 0.8 at cost 10 (rate 0.08), arm 1 gives 0.9 at cost 90 (rate 0.01), arm 2 gives 0.1 at cost 20.
        // Context [1, 1]: arm 0 gives 0.05 at cost 10, arm 1 gives 1.2 at cost 30 (rate 0.04), arm 2 gives 0.9 at cost 10 (rate 0.09).
        let run = |mode: ArmSelectionMode| -> f64 {
            let mut rng = StdRng::seed_from_u64(1337);
            let mut pol = CostIdsPolicy::new(3, 2, mode);
            let mut total_reward = 0.0;
            let mut total_cost = 0usize;
            for step in 0..300 {
                let ctx = if step % 2 == 0 { [1.0, 0.0] } else { [1.0, 1.0] };
                let a = pol.select(&ctx, &[true, true, true], &mut rng);
                let (r_mean, cost) = if step % 2 == 0 {
                    match a {
                        0 => (0.80, 10usize),
                        1 => (0.90, 90usize),
                        _ => (0.10, 20usize),
                    }
                } else {
                    match a {
                        0 => (0.05, 10usize),
                        1 => (1.20, 30usize),
                        _ => (0.90, 10usize),
                    }
                };
                let noise = 0.05 * std_normal(&mut rng);
                let r = (r_mean + noise).max(0.0);
                pol.update(a, &ctx, r, cost);
                total_reward += r;
                total_cost += cost;
            }
            total_reward / total_cost as f64
        };

        let rate_cids = run(ArmSelectionMode::CostIds);
        let rate_unif = run(ArmSelectionMode::Uniform);
        assert!(
            rate_cids > 1.8 * rate_unif,
            "C-IDS rate {rate_cids:.4} did not decisively beat Uniform {rate_unif:.4}"
        );
    }
}
