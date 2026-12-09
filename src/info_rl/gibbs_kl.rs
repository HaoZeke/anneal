//! Unit-free Gibbs--KL variational temperature controller.
//!
//! Given a finite window of observed quenched energies `e_1, ..., e_m`, this
//! controller finds the unique inverse temperature `beta* > 0` whose Gibbs tilt
//!
//! `q_beta(i) = exp(-beta * e_i) / sum_j exp(-beta * e_j)`
//!
//! satisfies the KL divergence budget `D_KL(q_beta || p_0) = eps_kl`, where
//! `p_0` is the uniform reference over the window. Because `q_beta` depends
//! only on differences `beta * (e_i - e_min)`, any positive affine rescaling
//! `e_i -> alpha * e_i + gamma` (`alpha > 0`) scales `beta* -> beta* / alpha`
//! and `T* = 1 / beta* -> alpha * T*` identically, eliminating energy units
//! from acceptance tests, repulsion amplitudes, and screening thresholds.

use std::collections::VecDeque;

/// Result of solving the Gibbs--KL equation on an energy window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GibbsSolution {
    /// Inverse temperature `beta* > 0`.
    pub beta: f64,
    /// Effective temperature `T* = 1 / beta* > 0`.
    pub temperature: f64,
    /// Achieved KL divergence `D_KL(q_{beta*} || p_0)`.
    pub kl: f64,
    /// Empirical energy standard deviation across the window.
    pub energy_std: f64,
}

/// Evaluate `D_KL(q_beta || p_0)` and its exact derivative `d/dbeta D_KL = beta * Var_{q_beta}(E)`
/// using log-sum-exp stabilization against the shifted energies `e_i - e_min`.
pub fn gibbs_kl_and_deriv(energies: &[f64], beta: f64) -> (f64, f64) {
    let m = energies.len();
    if m <= 1 || !beta.is_finite() || beta <= 0.0 {
        return (0.0, 0.0);
    }
    let e_min = energies.iter().copied().fold(f64::INFINITY, f64::min);
    // Shift by e_min so every exponent `-beta * (e_i - e_min)` is <= 0.
    let mut sum_w = 0.0_f64;
    let mut sum_wd = 0.0_f64;
    let mut sum_wd2 = 0.0_f64;
    for &e in energies {
        let d = e - e_min;
        let arg = -beta * d;
        let w = if arg < -700.0 { 0.0 } else { libm::exp(arg) };
        sum_w += w;
        sum_wd += w * d;
        sum_wd2 += w * d * d;
    }
    if sum_w <= 0.0 || !sum_w.is_finite() {
        return (libm::log(m as f64), 0.0);
    }
    let mean_d = sum_wd / sum_w;
    let var_d = (sum_wd2 / sum_w - mean_d * mean_d).max(0.0);
    // D_KL(q_beta || uniform) = ln(m) - ln(sum_w) - beta * mean_d.
    let kl = (libm::log(m as f64) - libm::log(sum_w) - beta * mean_d).max(0.0);
    let deriv = beta * var_d;
    (kl, deriv)
}

/// Solve `D_KL(q_beta || p_0) = target_kl` for `beta > 0` via safeguarded
/// Newton--bisection on the strictly monotone function `beta -> D_KL(q_beta || p_0)`.
///
/// Returns `None` when fewer than two distinct finite energies are present.
pub fn solve_gibbs_kl(energies: &[f64], target_kl: f64) -> Option<GibbsSolution> {
    let finite: Vec<f64> = energies.iter().copied().filter(|e| e.is_finite()).collect();
    let m = finite.len();
    if m < 2 {
        return None;
    }
    let e_min = finite.iter().copied().fold(f64::INFINITY, f64::min);
    let e_max = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = e_max - e_min;
    if span <= 0.0 || !span.is_finite() {
        return None;
    }
    // Compute dispersion on shifted energies `d_i = e_i - e_min` to eliminate
    // catastrophic cancellation under large constant offsets `gamma`.
    let mean_d = finite.iter().map(|&e| e - e_min).sum::<f64>() / m as f64;
    let var = finite
        .iter()
        .map(|&e| {
            let d = (e - e_min) - mean_d;
            d * d
        })
        .sum::<f64>()
        / m as f64;
    let std = libm::sqrt(var.max(0.0));
    if std <= 1e-15 * span {
        return None;
    }

    // Count ties at the minimum: maximum achievable KL is ln(m / m_min).
    let tie_tol = 1e-12 * span;
    let m_min = finite
        .iter()
        .filter(|&&e| e - e_min <= tie_tol)
        .count()
        .max(1);
    let kl_max = libm::log(m as f64 / m_min as f64);
    if kl_max <= 1e-9 {
        return None;
    }
    let eps = target_kl.clamp(1e-4, 0.85 * kl_max);

    // Work in dimensionless units `u = beta * std`, which makes bracketing
    // and convergence strictly invariant to affine energy rescalings.
    let eval_u = |u: f64| -> (f64, f64) {
        let beta = u / std;
        let (kl, dkl_dbeta) = gibbs_kl_and_deriv(&finite, beta);
        (kl, dkl_dbeta / std)
    };

    let mut lo = 0.0_f64;
    let mut hi = libm::sqrt(2.0 * eps).max(0.5);
    for _ in 0..80 {
        let (kl_hi, _) = eval_u(hi);
        if kl_hi >= eps {
            break;
        }
        hi *= 2.0;
        if hi > 1e12 {
            break;
        }
    }

    let mut u = 0.5 * (lo + hi);
    for _ in 0..64 {
        let (kl, dkl) = eval_u(u);
        let diff = kl - eps;
        if diff.abs() <= 1e-11 * eps.max(1.0) {
            break;
        }
        if diff < 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        let next = if dkl > 1e-18 {
            u - diff / dkl
        } else {
            0.5 * (lo + hi)
        };
        if next > lo && next < hi {
            u = next;
        } else {
            u = 0.5 * (lo + hi);
        }
        if (hi - lo) <= 1e-13 * (1.0 + u) {
            break;
        }
    }

    let beta = (u / std).max(1e-300);
    let (kl, _) = gibbs_kl_and_deriv(&finite, beta);
    Some(GibbsSolution {
        beta,
        temperature: 1.0 / beta,
        kl,
        energy_std: std,
    })
}

/// Sliding-window Gibbs--KL temperature controller modulated by search state.
#[derive(Debug, Clone)]
pub struct GibbsKlController {
    window: VecDeque<f64>,
    capacity: usize,
    /// Target KL when exploring smoothly (cooler temperature).
    pub kl_exploit: f64,
    /// Target KL when stagnating / revisiting (hotter temperature).
    pub kl_explore: f64,
    last_temperature: f64,
    last_std: f64,
}

impl GibbsKlController {
    /// Construct a controller with a sliding energy window of `capacity` minima.
    pub fn new(capacity: usize, kl_exploit: f64, kl_explore: f64) -> Self {
        Self {
            window: VecDeque::with_capacity(capacity.max(4)),
            capacity: capacity.max(4),
            kl_exploit: kl_exploit.max(0.05),
            kl_explore: kl_explore.clamp(0.02, kl_exploit.max(0.05)),
            last_temperature: 1.0,
            last_std: 1.0,
        }
    }

    /// Record a freshly quenched physical energy into the sliding window.
    pub fn observe(&mut self, energy: f64) {
        if !energy.is_finite() {
            return;
        }
        if self.window.len() >= self.capacity {
            self.window.pop_front();
        }
        self.window.push_back(energy);
    }

    /// Number of energies currently in the sliding window.
    pub fn len(&self) -> usize {
        self.window.len()
    }

    /// Whether the sliding window is empty.
    pub fn is_empty(&self) -> bool {
        self.window.is_empty()
    }

    /// Compute the target KL budget `eps_kl(s_t)` from normalized stagnation
    /// `stag_norm in [0, 1]`, Good--Turing unseen mass `unseen_mass in [0, 1]`,
    /// and optional dimensionless acceptance-rate multiplier `kl_scale`.
    pub fn target_kl(&self, stag_norm: f64, unseen_mass: f64) -> f64 {
        let pressure = (0.65 * stag_norm.clamp(0.0, 1.0)
            + 0.35 * (1.0 - unseen_mass.clamp(0.0, 1.0)))
        .clamp(0.0, 1.0);
        // Linear interpolation in log-KL space smoothly raises T* under stall.
        let log_hi = libm::log(self.kl_exploit);
        let log_lo = libm::log(self.kl_explore);
        libm::exp(log_hi * (1.0 - pressure) + log_lo * pressure)
    }

    /// Seed the shift-invariant bootstrap energy scale (e.g. initial quench drop)
    /// used only on the very first hop before two distinct minima exist.
    pub fn set_bootstrap_scale(&mut self, scale: f64) {
        if scale.is_finite() && scale > 0.0 {
            self.last_temperature = scale;
            self.last_std = scale;
        }
    }

    /// Solve the Gibbs--KL variational equation on the low-energy elite frontier
    /// of distinct archived basin energies, modulated by `stag_norm`, `unseen_mass`,
    /// and a dimensionless KL multiplier `kl_mult` (Robbins--Monro acceptance control).
    ///
    /// Strictly affine-invariant under `E -> alpha * E + gamma` (`alpha > 0`):
    /// sorting and retaining the lowest-energy `k` order statistics commute with
    /// positive affine maps, and `solve_gibbs_kl` scales `beta* -> beta* / alpha`,
    /// `T* -> alpha * T*`.
    pub fn current_from_energies(
        &mut self,
        energies: &[f64],
        stag_norm: f64,
        unseen_mass: f64,
        kl_mult: f64,
    ) -> GibbsSolution {
        let eps =
            (self.target_kl(stag_norm, unseen_mass) * kl_mult.clamp(0.35, 1.80)).clamp(0.06, 1.35);
        let mut slice: Vec<f64> = energies.iter().copied().filter(|e| e.is_finite()).collect();
        if slice.len() >= 6 {
            slice.sort_by(|a, b| a.total_cmp(b));
            // Calibrate T* on the lower-70% quantile of distinct archived basins
            // (order statistics commute with positive affine maps) so extreme
            // melted/amorphous outliers cannot overheat T* while preserving the
            // inter-funnel energy spread needed to cross double-funnel barriers.
            let keep = ((slice.len() * 7) / 10).max(4).min(slice.len());
            slice.truncate(keep);
        }
        if let Some(sol) = solve_gibbs_kl(&slice, eps) {
            self.last_temperature = sol.temperature;
            self.last_std = sol.energy_std;
            return sol;
        }
        let full: Vec<f64> = energies.iter().copied().filter(|e| e.is_finite()).collect();
        if let Some(sol) = solve_gibbs_kl(&full, eps) {
            self.last_temperature = sol.temperature;
            self.last_std = sol.energy_std;
            return sol;
        }
        let t = self.last_temperature.max(1e-300);
        GibbsSolution {
            beta: 1.0 / t,
            temperature: t,
            kl: 0.0,
            energy_std: self.last_std,
        }
    }

    /// Solve for the current unit-free temperature `T*` from the internal sliding window.
    pub fn current(&mut self, stag_norm: f64, unseen_mass: f64) -> GibbsSolution {
        let win: Vec<f64> = self.window.iter().copied().collect();
        self.current_from_energies(&win, stag_norm, unseen_mass, 1.0)
    }

    /// Most recently computed temperature `T*`.
    pub fn last_temperature(&self) -> f64 {
        self.last_temperature
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gibbs_kl_is_exactly_affine_scale_invariant() {
        let base = vec![
            -173.92, -173.25, -172.88, -171.90, -170.50, -169.10, -168.40, -165.00,
        ];
        let target_kl = 0.45;
        let sol0 = solve_gibbs_kl(&base, target_kl).expect("base solution");
        assert!((sol0.kl - target_kl).abs() < 1e-10);

        let base_span = base.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - base.iter().copied().fold(f64::INFINITY, f64::min);
        for &alpha in &[1e-5, 1e-2, 0.37, 17.5, 1e4, 1e5] {
            for &gamma in &[-1e6, -42.3, 0.0, 1e6] {
                let scaled: Vec<f64> = base.iter().map(|&e| alpha * e + gamma).collect();
                let sol = solve_gibbs_kl(&scaled, target_kl).expect("scaled solution");
                let rel_beta = (sol.beta * alpha - sol0.beta).abs() / sol0.beta;
                let rel_temp =
                    (sol.temperature / alpha - sol0.temperature).abs() / sol0.temperature;
                // Account for float64 input rounding when |gamma| >> alpha * span.
                let cond = (gamma.abs() / (alpha * base_span)).max(1.0);
                let tol = (1e-10 * cond).min(1e-5);
                assert!(
                    rel_beta < tol && rel_temp < tol,
                    "affine invariance violated at alpha={alpha}, gamma={gamma}: rel_beta={rel_beta:.3e}, rel_temp={rel_temp:.3e} (tol={tol:.3e})"
                );
                assert!((sol.kl - target_kl).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn higher_target_kl_yields_cooler_temperature() {
        let e = vec![-10.0, -9.5, -9.1, -8.4, -7.2, -6.0, -5.1, -3.0];
        let hot = solve_gibbs_kl(&e, 0.15).unwrap();
        let cool = solve_gibbs_kl(&e, 0.80).unwrap();
        assert!(cool.beta > hot.beta);
        assert!(cool.temperature < hot.temperature);
    }
}
