#!/usr/bin/env python3
# Copyright (c) anneal developers
"""Exact SymPy verification of Gibbs-KL variational duality, convexity, and affine invariance."""

import numpy as np
import sympy as sp


def verify_symbolic():
    beta, eps = sp.symbols("beta eps", positive=True)
    alpha = sp.Symbol("alpha", positive=True)
    gamma = sp.Symbol("gamma", real=True)
    e1, e2, e3 = sp.symbols("e1 e2 e3", real=True)
    p1, p2, p3 = sp.symbols("p1 p2 p3", positive=True)
    es = [e1, e2, e3]
    ps = [p1, p2, p3]

    Z = sum(p * sp.exp(-beta * e) for p, e in zip(ps, es))
    Lambda = sp.log(Z)
    qs = [p * sp.exp(-beta * e) / Z for p, e in zip(ps, es)]

    # 1. Cumulant derivatives: Lambda' = -E_q[E], Lambda'' = Var_q(E)
    E_q = sum(q * e for q, e in zip(qs, es))
    Var_q = sum(q * (e - E_q) ** 2 for q, e in zip(qs, es))
    assert sp.simplify(sp.diff(Lambda, beta) + E_q) == 0
    assert sp.simplify(sp.diff(Lambda, beta, 2) - Var_q) == 0

    # 2. KL identity and exact derivative d/dbeta D_KL(q_beta || p) = beta * Var_q(E) >= 0
    D_KL = sum(q * sp.log(q / p) for q, p in zip(qs, ps))
    D_KL_cumulant = -beta * E_q - Lambda
    assert sp.simplify(sp.expand_log(D_KL - D_KL_cumulant, force=True)) == 0
    assert sp.simplify(sp.diff(D_KL_cumulant, beta) - beta * Var_q) == 0

    # 3. Variational dual F(beta) = (eps + Lambda(beta)) / beta
    F = (eps + Lambda) / beta
    dF = sp.simplify(sp.diff(F, beta))
    assert sp.simplify(dF - (D_KL_cumulant - eps) / beta**2) == 0

    # At stationary point D_KL = eps, F''(beta*) = Var_q(E) / beta* > 0
    d2F = sp.simplify(sp.diff(F, beta, 2).subs(Lambda, -beta * E_q - eps))
    assert sp.simplify(d2F - Var_q / beta) == 0

    # 4. Affine scale invariance: q_{beta/alpha}(alpha*e + gamma) == q_beta(e)
    Z_aff = sum(p * sp.exp(-(beta / alpha) * (alpha * e + gamma)) for p, e in zip(ps, es))
    qs_aff = [p * sp.exp(-(beta / alpha) * (alpha * e + gamma)) / Z_aff for p, e in zip(ps, es)]
    for q, qa in zip(qs, qs_aff):
        assert sp.simplify(q - qa) == 0

    print("SYMPY PASS: Gibbs-KL cumulant derivatives, dual convexity, and exact affine invariance verified")


def solve_gibbs_kl(energies, target_kl):
    e = np.asarray(energies, dtype=np.float64)
    std = float(np.std(e))
    e_min = float(np.min(e))
    m = len(e)

    def kl_and_du(u):
        beta = u / std
        d = e - e_min
        w = np.exp(np.clip(-beta * d, -700.0, 0.0))
        sw = float(np.sum(w))
        md = float(np.sum(w * d) / sw)
        vd = max(0.0, float(np.sum(w * d * d) / sw) - md * md)
        kl = max(0.0, np.log(m) - np.log(sw) - beta * md)
        return kl, (beta * vd) / std

    lo, hi = 0.0, max(0.5, np.sqrt(2.0 * target_kl))
    while kl_and_du(hi)[0] < target_kl and hi < 1e10:
        hi *= 2.0
    u = 0.5 * (lo + hi)
    for _ in range(50):
        kl, dkl = kl_and_du(u)
        diff = kl - target_kl
        if abs(diff) <= 1e-13:
            break
        if diff < 0:
            lo = u
        else:
            hi = u
        cand = u - diff / dkl if dkl > 1e-18 else 0.5 * (lo + hi)
        u = cand if lo < cand < hi else 0.5 * (lo + hi)
    return u / std, kl_and_du(u)[0]


def verify_numerical():
    rng = np.random.default_rng(7)
    base = np.array([-173.92, -173.25, -172.88, -171.90, -170.50, -169.10, -168.40, -165.00])
    target_kl = 0.50
    beta0, kl0 = solve_gibbs_kl(base, target_kl)
    max_rel_beta_exact = 0.0
    max_rel_beta_extreme_shift = 0.0
    max_kl_err = abs(kl0 - target_kl)
    for exp_a in np.linspace(-5, 5, 200):
        alpha = 10.0**exp_a
        # Well-conditioned shift proportional to scale: full float64 precision.
        gamma_rel = alpha * float(rng.uniform(-1e4, 1e4))
        beta_r, kl_r = solve_gibbs_kl(alpha * base + gamma_rel, target_kl)
        max_rel_beta_exact = max(max_rel_beta_exact, abs(beta_r * alpha - beta0) / beta0)
        max_kl_err = max(max_kl_err, abs(kl_r - target_kl))

        # Extreme unscaled shift (1e6 added to 1e-5-scale deltas -> 11 digits lost in input floats).
        gamma_abs = float(rng.uniform(-1e6, 1e6))
        beta_a, kl_a = solve_gibbs_kl(alpha * base + gamma_abs, target_kl)
        max_rel_beta_extreme_shift = max(max_rel_beta_extreme_shift, abs(beta_a * alpha - beta0) / beta0)
        max_kl_err = max(max_kl_err, abs(kl_a - target_kl))
    print(
        f"NUMERICAL PASS: 200 scales [1e-5, 1e5], "
        f"max rel beta err (scaled shift) = {max_rel_beta_exact:.3e}, "
        f"(extreme 1e6 shift) = {max_rel_beta_extreme_shift:.3e}, "
        f"max KL err = {max_kl_err:.3e}"
    )
    assert max_rel_beta_exact < 1e-11
    assert max_rel_beta_extreme_shift < 1e-5
    assert max_kl_err < 1e-12


if __name__ == "__main__":
    verify_symbolic()
    verify_numerical()
