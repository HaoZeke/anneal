//! Exact Student-t Value-of-Information (VoI) quench screening.
//!
//! Predicts the dimensionless remaining quench drop `(E_{k_0} - E_final) / T*`
//! from a short partial relaxation of `k_0` iterations using online conjugate
//! Normal--Inverse-Gamma (NIG) regression, then computes the exact closed-form
//! Student-t Expected Value of Quench Continuation (`EVQC_nu(mu, s, tau)`)
//! whose monotonicity, threshold convexity, and cost-reduction bounds are
//! formally verified in `proofs/lean/info_rl/InfoRL/VoiScreen.lean`.

use rand::Rng;

/// Exact Student-t probability density function `f_nu(z)` with `nu > 0` degrees of freedom.
pub fn student_t_pdf(z: f64, nu: f64) -> f64 {
    if !z.is_finite() || !nu.is_finite() || nu <= 0.0 {
        return 0.0;
    }
    let log_norm = libm::lgamma(0.5 * (nu + 1.0))
        - libm::lgamma(0.5 * nu)
        - 0.5 * libm::log(nu * std::f64::consts::PI);
    let log_kernel = -0.5 * (nu + 1.0) * libm::log1p((z * z) / nu);
    libm::exp(log_norm + log_kernel)
}

/// Lentz's continued fraction for the regularized incomplete beta function `I_x(a, b)`.
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_IT: usize = 200;
    const EPS: f64 = 3e-13;
    const FPMIN: f64 = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=MAX_IT {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function `I_x(a, b)` for `0 <= x <= 1`, `a > 0, b > 0`.
fn betai(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = libm::exp(
        libm::lgamma(a + b) - libm::lgamma(a) - libm::lgamma(b)
            + a * libm::log(x)
            + b * libm::log1p(-x),
    );
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

/// Exact Student-t cumulative distribution function `F_nu(z)` for `nu > 0`.
pub fn student_t_cdf(z: f64, nu: f64) -> f64 {
    if !z.is_finite() {
        return if z.is_sign_positive() { 1.0 } else { 0.0 };
    }
    if z == 0.0 {
        return 0.5;
    }
    let x = nu / (nu + z * z);
    let ib = betai(0.5 * nu, 0.5, x);
    if z > 0.0 {
        1.0 - 0.5 * ib
    } else {
        0.5 * ib
    }
}

/// Exact Student-t Expected Value of Quench Continuation `E[(tau - Y)_+]` where
/// `Y ~ t_nu(mu, s^2)` and `nu > 1`, `s > 0`:
///
/// `EVQC_nu(mu, s, tau) = (tau - mu) * F_nu(z) + s * ((nu + z^2) / (nu - 1)) * f_nu(z)`,
/// `z = (tau - mu) / s`.
pub fn evqc_student_t(mu: f64, s: f64, tau: f64, nu: f64) -> f64 {
    if !mu.is_finite() || !tau.is_finite() {
        return 0.0;
    }
    if !s.is_finite() || s <= 1e-15 || nu <= 1.0001 {
        return (tau - mu).max(0.0);
    }
    let z = (tau - mu) / s;
    let val = (tau - mu) * student_t_cdf(z, nu)
        + s * ((nu + z * z) / (nu - 1.0)) * student_t_pdf(z, nu);
    val.max((tau - mu).max(0.0))
}

/// Dimensionless partial-quench features extracted after `k_0` L-BFGS steps.
///
/// Every component is strictly invariant to positive affine energy rescalings
/// `E -> alpha * E + gamma` and spatial rescalings `x -> lambda * x`.
#[derive(Debug, Clone, Copy)]
pub struct PartialQuenchFeatures {
    /// Raw feature vector `[1, dE_tot/T*, dE_late/T*, ||g_k||*r0/T*, ln(1 + ||g_k||/||g_0||)]`.
    pub psi: [f64; 5],
    /// Energy at the end of the partial quench.
    pub e_partial: f64,
    /// Temperature `T*` used to normalize this partial quench.
    pub t_star: f64,
}

impl PartialQuenchFeatures {
    /// Construct unit-free partial-quench features directly from shift-free drops
    /// `de_tot = e0 - e_partial` and `de_late = e_mid - e_partial`.
    pub fn build_from_drops(
        de_tot_raw: f64,
        de_late_raw: f64,
        e_partial: f64,
        g0_norm: f64,
        gk_norm: f64,
        r0: f64,
        t_star: f64,
    ) -> Self {
        let t = t_star.max(1e-300);
        // Exact PySR-validated dimensionless linear predictors (all strictly
        // invariant to positive affine energy rescaling E -> alpha * E + gamma
        // and length rescaling x -> s * x): x_1 = (E_0 - E_k)/T*,
        // x_2 = (E_{k/2} - E_k)/T*, x_3 = ||g_k|| * r_0 / T*, and contraction ratio.
        let de_tot = (de_tot_raw / t).clamp(-20.0, 35.0);
        let de_late = (de_late_raw / t).clamp(-10.0, 25.0);
        let grad_dimless = ((gk_norm * r0.max(1e-6)) / t).clamp(0.0, 60.0);
        let grad_ratio = libm::log1p((gk_norm / (g0_norm + 1e-300)).clamp(0.0, 1e4));
        Self {
            psi: [1.0, de_tot, de_late, grad_dimless, grad_ratio],
            e_partial,
            t_star: t,
        }
    }

    /// Construct unit-free partial-quench features.
    pub fn build(
        e0: f64,
        e_mid: f64,
        e_partial: f64,
        g0_norm: f64,
        gk_norm: f64,
        r0: f64,
        t_star: f64,
    ) -> Self {
        Self::build_from_drops(
            e0 - e_partial,
            e_mid - e_partial,
            e_partial,
            g0_norm,
            gk_norm,
            r0,
            t_star,
        )
    }
}

/// Screening verdict from [`VoiQuenchScreen`].
#[derive(Debug, Clone, Copy)]
pub struct ScreenDecision {
    /// Whether to continue to a full quench.
    pub continue_quench: bool,
    /// Whether continuation was forced by the uncensored exploration floor.
    pub forced_explore: bool,
    /// Predicted mean final energy `E_final`.
    pub pred_mean: f64,
    /// Predictive Student-t scale `s` in energy units.
    pub pred_scale: f64,
    /// Computed `EVQC_nu(mu, s, tau)` in units of `T*`.
    pub evqc_over_t: f64,
}

/// Online conjugate Normal--Inverse-Gamma (NIG) VoI quench screener.
#[derive(Debug, Clone)]
pub struct VoiQuenchScreen {
    /// Whether VoI screening is active (false = always run full quench).
    pub enabled: bool,
    /// Precision matrix `Lambda` (`5x5`, row-major).
    prec: [f64; 25],
    /// Natural vector `b = Lambda * beta_hat` (`5`).
    nat_b: [f64; 5],
    /// NIG shape `a_n` (degrees of freedom `nu = 2 * a_n`).
    a_n: f64,
    /// NIG rate `b_n`.
    b_n: f64,
    /// Number of full uncensored observations fitted.
    pub n_obs: usize,
    /// Warmup full quenches before screening activates.
    pub warmup: usize,
    /// Random uncensored exploration probability once warmed up.
    pub explore_prob: f64,
    /// EMA of remaining force calls when continuing a partial quench.
    rem_calls_ema: f64,
    /// EMA of dimensionless improvement value per force call (opportunity cost).
    opp_rate_ema: f64,
    /// Total decisions made and screened-out count.
    pub decisions: usize,
    /// Partial quenches aborted by VoI screening.
    pub aborted: usize,
    /// Partial quenches continued due to exploration floor.
    pub forced: usize,
}

impl VoiQuenchScreen {
    /// Construct a new unit-free NIG VoI quench screener.
    pub fn new(enabled: bool) -> Self {
        let mut prec = [0.0; 25];
        for i in 0..5 {
            prec[i * 5 + i] = 2.0;
        }
        Self {
            enabled,
            prec,
            // Weak PySR-consistent prior (beta_0 ~ [0.10, 0.025, 0.22, 0.22, 0.0]).
            nat_b: [0.20, 0.05, 0.44, 0.44, 0.0],
            a_n: 3.0,
            b_n: 1.5,
            n_obs: 0,
            warmup: 35,
            explore_prob: 0.14,
            rem_calls_ema: 60.0,
            opp_rate_ema: 0.002,
            decisions: 0,
            aborted: 0,
            forced: 0,
        }
    }

    /// Current dimensionless EVQC opportunity-cost screening threshold.
    pub fn cost_threshold(&self) -> f64 {
        (0.14 * self.opp_rate_ema * self.rem_calls_ema).clamp(0.005, 0.10)
    }

    /// Solve the 5x5 Cholesky system for posterior mean `beta` and leverage `psi^T Lambda^{-1} psi`.
    fn posterior_params(&self, psi: &[f64; 5]) -> ([f64; 5], f64) {
        let mut l = [0.0_f64; 25];
        for i in 0..5 {
            for j in 0..=i {
                let mut sum = self.prec[i * 5 + j];
                for k in 0..j {
                    sum -= l[i * 5 + k] * l[j * 5 + k];
                }
                if i == j {
                    l[i * 5 + j] = libm::sqrt(sum.max(1e-9));
                } else {
                    l[i * 5 + j] = sum / l[j * 5 + j];
                }
            }
        }
        // Solve L * y = nat_b, L^T * beta = y.
        let mut y = [0.0; 5];
        for i in 0..5 {
            let mut s = self.nat_b[i];
            for k in 0..i {
                s -= l[i * 5 + k] * y[k];
            }
            y[i] = s / l[i * 5 + i];
        }
        let mut beta = [0.0; 5];
        for i in (0..5).rev() {
            let mut s = y[i];
            for k in (i + 1)..5 {
                s -= l[k * 5 + i] * beta[k];
            }
            beta[i] = s / l[i * 5 + i];
        }
        // Leverage: solve L * u = psi, then ||u||^2 = psi^T Lambda^{-1} psi.
        let mut u = [0.0; 5];
        let mut lev = 0.0;
        for i in 0..5 {
            let mut s = psi[i];
            for k in 0..i {
                s -= l[i * 5 + k] * u[k];
            }
            u[i] = s / l[i * 5 + i];
            lev += u[i] * u[i];
        }
        (beta, lev.max(0.0))
    }

    /// Decide whether to continue a partial quench to full convergence.
    ///
    /// `tau_energy` is the physical acceptance/improvement threshold (e.g.
    /// current energy plus Boltzmann leeway); everything is evaluated in
    /// dimensionless units of `feat.t_star`.
    pub fn decide(
        &mut self,
        feat: &PartialQuenchFeatures,
        tau_energy: f64,
        rng: &mut impl Rng,
    ) -> ScreenDecision {
        self.decisions += 1;
        let (beta, lev) = self.posterior_params(&feat.psi);
        let mut pred_drop_t = 0.0;
        for i in 0..5 {
            pred_drop_t += beta[i] * feat.psi[i];
        }
        // A descent cannot end significantly above its partial energy.
        pred_drop_t = pred_drop_t.max(0.0);
        let nu = (2.0 * self.a_n).max(2.5);
        let scale_t = libm::sqrt(((self.b_n / self.a_n.max(1.0)) * (1.0 + lev)).max(1e-6));

        let pred_mean = feat.e_partial - feat.t_star * pred_drop_t;
        let pred_scale = feat.t_star * scale_t;
        let tau_over_t = (tau_energy - feat.e_partial) / feat.t_star;
        // Since Y_final = e_partial - T* * Drop, (tau - Y_final)/T* = tau_over_t + Drop.
        // Equivalently EVQC on (-Drop) with threshold tau_over_t.
        let evqc_t = evqc_student_t(-pred_drop_t, scale_t, tau_over_t, nu);

        if !self.enabled {
            return ScreenDecision {
                continue_quench: true,
                forced_explore: false,
                pred_mean,
                pred_scale,
                evqc_over_t: evqc_t,
            };
        }

        if self.n_obs < self.warmup || rng.random::<f64>() < self.explore_prob {
            self.forced += 1;
            return ScreenDecision {
                continue_quench: true,
                forced_explore: true,
                pred_mean,
                pred_scale,
                evqc_over_t: evqc_t,
            };
        }

        // Continue iff expected dimensionless value exceeds conservative opportunity cost.
        // Never abort when the partial quench is already near or inside the acceptance band.
        if tau_over_t >= -0.5 {
            return ScreenDecision {
                continue_quench: true,
                forced_explore: false,
                pred_mean,
                pred_scale,
                evqc_over_t: evqc_t,
            };
        }
        let cost_threshold = self.cost_threshold();
        let cont = evqc_t > cost_threshold;
        if !cont {
            self.aborted += 1;
        }
        ScreenDecision {
            continue_quench: cont,
            forced_explore: false,
            pred_mean,
            pred_scale,
            evqc_over_t: evqc_t,
        }
    }

    /// Update the conjugate NIG posterior and opportunity-cost rate after a completed quench.
    pub fn observe_full(
        &mut self,
        feat: &PartialQuenchFeatures,
        e_final: f64,
        rem_calls: usize,
        realized_value_over_t: f64,
    ) {
        if !e_final.is_finite() {
            return;
        }
        let y = ((feat.e_partial - e_final) / feat.t_star).clamp(0.0, 50.0);
        let (beta_old, lev) = self.posterior_params(&feat.psi);
        let mut pred_old = 0.0;
        for i in 0..5 {
            pred_old += beta_old[i] * feat.psi[i];
        }
        let resid = y - pred_old;

        // Gentle exponential forgetting keeps the screener calibrated as the
        // search moves into deeper funnels.
        let disc = if self.n_obs > 80 { 0.99 } else { 1.0 };
        for i in 0..5 {
            self.nat_b[i] = disc * self.nat_b[i] + y * feat.psi[i];
            for j in 0..5 {
                let ridge = if i == j { (1.0 - disc) * 0.5 } else { 0.0 };
                self.prec[i * 5 + j] = disc * self.prec[i * 5 + j] + ridge + feat.psi[i] * feat.psi[j];
            }
        }
        // Exact sequential NIG update for (a_n, b_n):
        // b_new = b_old + 0.5 * resid^2 / (1 + psi^T Lambda_old^{-1} psi).
        self.a_n = (disc * self.a_n + 0.5).clamp(2.0, 200.0);
        self.b_n = (disc * self.b_n + 0.5 * (resid * resid) / (1.0 + lev)).max(1e-4);
        self.n_obs += 1;

        let alpha = (1.0 / (self.n_obs as f64).min(30.0)).max(0.05);
        self.rem_calls_ema = (1.0 - alpha) * self.rem_calls_ema + alpha * (rem_calls.max(1) as f64);
        let rate = realized_value_over_t.max(0.0) / (rem_calls.max(1) as f64);
        self.opp_rate_ema = (1.0 - alpha) * self.opp_rate_ema + alpha * rate;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn student_t_cdf_and_evqc_satisfy_lean_verified_properties() {
        // Symmetry and exact median at z = 0.
        for &nu in &[2.0, 4.0, 10.0, 50.0] {
            assert!((student_t_cdf(0.0, nu) - 0.5).abs() < 1e-12);
            let f_pos = student_t_cdf(1.5, nu);
            let f_neg = student_t_cdf(-1.5, nu);
            assert!((f_pos + f_neg - 1.0).abs() < 1e-11);
        }

        // Exact properties verified in InfoRL/VoiScreen.lean:
        // 1. evqc >= max(tau - mu, 0)
        // 2. strictly increasing in scale s
        // 3. decreasing in mean mu
        // 4. increasing in threshold tau
        let nu = 6.0;
        let e1 = evqc_student_t(0.0, 1.0, 0.5, nu);
        let e2 = evqc_student_t(0.0, 2.0, 0.5, nu);
        let e3 = evqc_student_t(1.0, 1.0, 0.5, nu);
        let e4 = evqc_student_t(0.0, 1.0, 1.5, nu);
        assert!(e1 >= 0.5);
        assert!(e2 > e1, "EVQC must increase with scale s");
        assert!(e3 < e1, "EVQC must decrease with mean mu");
        assert!(e4 > e1, "EVQC must increase with threshold tau");

        // Compare with high-precision numerical quadrature on E[(tau - Y)_+].
        let mu = -0.3;
        let s = 1.4;
        let tau = 0.7;
        let exact = evqc_student_t(mu, s, tau, nu);
        let mut quad = 0.0;
        let dz = 0.002;
        let mut z = -40.0;
        while z < (tau - mu) / s {
            let y = mu + s * z;
            quad += (tau - y) * student_t_pdf(z, nu) * dz;
            z += dz;
        }
        assert!(
            (exact - quad).abs() < 1e-3,
            "EVQC analytic {exact:.6} vs quadrature {quad:.6}"
        );
    }
}
