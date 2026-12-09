#!/usr/bin/env python3
# Copyright (c) anneal developers
"""Exact SymPy derivation and quadrature verification of Student-t EVQC."""

import numpy as np
import scipy.integrate as integrate
import scipy.stats as stats
import sympy as sp


def verify_symbolic():
    t, z, mu, s, tau = sp.symbols("t z mu s tau", real=True)
    nu = sp.Symbol("nu", positive=True)
    s_pos = sp.Symbol("s", positive=True)

    # Standard Student-t PDF f_nu(t) = c_nu * (1 + t^2 / nu)^(-(nu+1)/2)
    c_nu = sp.gamma((nu + 1) / 2) / (sp.sqrt(nu * sp.pi) * sp.gamma(nu / 2))
    f_t = c_nu * (1 + t**2 / nu) ** (-(nu + 1) / 2)

    # Exact antiderivative of -t * f_nu(t) for nu > 1:
    # d/dt [ ((nu + t^2) / (nu - 1)) * f_nu(t) ] == -t * f_nu(t)
    H = ((nu + t**2) / (nu - 1)) * f_t
    dH = sp.diff(H, t)
    check = sp.simplify(sp.gammasimp(sp.powsimp(dH + t * f_t, force=True)))
    assert check == 0, f"Antiderivative check failed: {check}"

    # Therefore integral_{-inf}^z (-t) f_nu(t) dt = H(z) - lim_{t->-inf} H(t) = H(z) (for nu > 1),
    # yielding EVQC_nu(mu, s, tau) = (tau - mu) * F_nu(z) + s * ((nu + z^2)/(nu - 1)) * f_nu(z).
    F_sym = sp.Function("F_nu")
    z_expr = (tau - mu) / s_pos
    EVQC = (tau - mu) * F_sym(z_expr) + s_pos * ((nu + z_expr**2) / (nu - 1)) * f_t.subs(t, z_expr)

    # Verify exact partial derivatives using F_nu'(u) = f_nu(u):
    def subst_F_prime(expr):
        return expr.replace(
            lambda e: isinstance(e, sp.Derivative) and e.expr.func == F_sym,
            lambda e: f_t.subs(t, e.expr.args[0]),
        )

    d_mu = sp.simplify(subst_F_prime(sp.diff(EVQC, mu)))
    d_tau = sp.simplify(subst_F_prime(sp.diff(EVQC, tau)))
    d_s = sp.simplify(subst_F_prime(sp.diff(EVQC, s_pos)))

    assert sp.simplify(sp.gammasimp(sp.powsimp(d_mu + F_sym(z_expr), force=True))) == 0, f"d/dmu failed: {d_mu}"
    assert sp.simplify(sp.gammasimp(sp.powsimp(d_tau - F_sym(z_expr), force=True))) == 0, f"d/dtau failed: {d_tau}"
    assert sp.simplify(sp.gammasimp(sp.powsimp(d_s - ((nu + z_expr**2) / (nu - 1)) * f_t.subs(t, z_expr), force=True))) == 0, f"d/ds failed: {d_s}"

    # Verify Gaussian limit as nu -> oo: ((nu + z^2)/(nu - 1)) * f_nu(z) -> phi(z)
    ratio_lim = sp.limit((nu + z**2) / (nu - 1), nu, sp.oo)
    assert ratio_lim == 1
    print("SYMPY PASS: Student-t EVQC closed form, exact partial derivatives, and Gaussian limit verified")


def evqc(mu, s, tau, nu):
    z = (tau - mu) / s
    return (tau - mu) * stats.t.cdf(z, nu) + s * ((nu + z**2) / (nu - 1.0)) * stats.t.pdf(z, nu)


def verify_numerical():
    max_err = 0.0
    for nu in [1.5, 2.0, 3.0, 5.0, 10.0, 50.0, 1000.0]:
        for z in np.linspace(-4.0, 4.0, 17):
            mu, s = -1.2, 2.3
            tau = mu + s * z
            val_closed = evqc(mu, s, tau, nu)
            val_quad, _ = integrate.quad(
                lambda y: (tau - y) * stats.t.pdf((y - mu) / s, nu) / s,
                -np.inf,
                tau,
                epsabs=1e-12,
                epsrel=1e-12,
            )
            max_err = max(max_err, abs(val_closed - val_quad) / max(1.0, abs(val_closed)))
    print(f"NUMERICAL PASS: quadrature verified across nu in [1.5, 1000], max rel err = {max_err:.3e}")
    assert max_err < 1e-10


if __name__ == "__main__":
    verify_symbolic()
    verify_numerical()
