#!/usr/bin/env python3
# Copyright (c) anneal developers
"""Exact SymPy derivation and numerical verification of 2-arm C-IDS closed form."""

import numpy as np
import scipy.optimize as opt
import sympy as sp


def verify_symbolic():
    p = sp.Symbol("p", real=True)
    d1, d2, c1, c2, g1, g2 = sp.symbols("d1 d2 c1 c2 g1 g2", positive=True)

    D = p * d1 + (1 - p) * d2
    C = p * c1 + (1 - p) * c2
    G = p * g1 + (1 - p) * g2
    Psi = D**2 / (C * G)

    dPsi = sp.together(sp.diff(Psi, p))
    num, den = sp.fraction(dPsi)

    # Factor out D(p): num / D(p) is strictly linear in p (quadratic term vanishes identically!).
    quotient = sp.simplify(num / D)
    poly = sp.Poly(sp.expand(quotient), p)
    assert poly.degree() <= 1, f"Expected degree <= 1, got degree {poly.degree()}: {poly}"

    A_quad = sp.simplify(poly.nth(2))
    assert A_quad == 0, f"Quadratic coefficient did not cancel: {A_quad}"

    B = sp.simplify(poly.nth(1))
    C0 = sp.simplify(poly.nth(0))
    p_crit = sp.simplify(-C0 / B)

    # Check equivalence with Rust implementation formula in src/info_rl/cids.rs:
    delta = d1 - d2
    gc = c1 - c2
    gg = g1 - g2
    p_rust = (d2 * (gc * g2 + gg * c2) - 2 * delta * c2 * g2) / (
        delta * (gc * g2 + gg * c2) - 2 * d2 * gc * gg
    )
    assert sp.simplify(p_crit - p_rust) == 0, "Rust formula differs from SymPy exact root!"

    # Check Russo-Van Roy special case c1 = c2:
    p_rvr = sp.simplify(p_crit.subs(c1, c2))
    expected_rvr = sp.simplify((d2 * (g1 - g2) - 2 * (d1 - d2) * g2) / ((d1 - d2) * (g1 - g2)))
    assert sp.simplify(p_rvr - expected_rvr) == 0, "Equal-cost reduction failed!"

    print("SYMPY PASS: quadratic term A == 0 identically")
    print("  B      =", sp.factor(B))
    print("  C      =", sp.factor(C0))
    print("  p_crit =", p_crit)
    print("  c1=c2  =", p_rvr)


def solve_two_arm(d1, d2, c1, c2, g1, g2):
    def psi(p):
        return (p * d1 + (1 - p) * d2) ** 2 / ((p * c1 + (1 - p) * c2) * (p * g1 + (1 - p) * g2))

    cands = [0.0, 1.0]
    delta = d1 - d2
    gc = c1 - c2
    gg = g1 - g2
    denom = delta * (gc * g2 + gg * c2) - 2 * d2 * gc * gg
    if abs(denom) > 1e-18:
        numer = d2 * (gc * g2 + gg * c2) - 2 * delta * c2 * g2
        pc = numer / denom
        if 0.0 < pc < 1.0:
            cands.append(pc)
    vals = [psi(p) for p in cands]
    idx = int(np.argmin(vals))
    return cands[idx], vals[idx]


def verify_numerical(n_trials=10000):
    rng = np.random.default_rng(2026)
    max_err = 0.0
    interior_count = 0
    for _ in range(n_trials):
        d1, d2 = rng.uniform(0.01, 5.0, 2)
        c1, c2 = rng.uniform(0.1, 10.0, 2)
        g1, g2 = rng.uniform(0.05, 5.0, 2)
        p_exact, psi_exact = solve_two_arm(d1, d2, c1, c2, g1, g2)
        if 0.0 < p_exact < 1.0:
            interior_count += 1
        res = opt.minimize_scalar(
            lambda p: (p * d1 + (1 - p) * d2) ** 2
            / ((p * c1 + (1 - p) * c2) * (p * g1 + (1 - p) * g2)),
            bounds=(0.0, 1.0),
            method="bounded",
            options={"xatol": 1e-13},
        )
        # Closed form must never be worse than numerical optimizer.
        err = max(0.0, psi_exact - res.fun)
        max_err = max(max_err, err)
    print(f"NUMERICAL PASS: {n_trials} trials ({interior_count} interior), max excess = {max_err:.3e}")
    assert max_err < 1e-12


if __name__ == "__main__":
    verify_symbolic()
    verify_numerical()
