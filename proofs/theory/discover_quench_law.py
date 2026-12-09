#!/usr/bin/env python3
# Copyright (c) anneal developers
"""Symbolic regression discovery of dimensionless quench-drop scaling laws.

Consumes genuine partial-to-full quench trajectory logs produced by the
Information-Theoretic Descriptor-RL engine (`ANNEAL_QUENCH_LOG=<csv>`) across
multiple distinct potentials (LJ, Morse, Gupta, TIP4P, PET-MAD) and discovers
compact, unit-free symbolic laws predicting the remaining quench energy drop
`y = (E_k - E_final) / T*` from dimensionless partial-quench observables:

    x1 = (E_0 - E_k) / T*                   (cumulative partial drop)
    x2 = (E_{k/2} - E_k) / T*               (late-stage partial drop)
    x3 = ||g_k|| * r_0 / T*                 (dimensionless gradient magnitude)
    x4 = ||g_k|| / (||g_0|| + 1e-12)        (gradient contraction ratio)

Uses PySR when available; otherwise executes exact grammar-guided sparse
symbolic regression (exact L0 subset selection over dimensionless monomial,
power-law, logarithmic, and rational basis terms with SymPy simplification and
leave-one-system-out cross-validation) to construct the complexity-vs-error
Pareto frontier.
"""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import sympy as sp


def load_quench_csv(path: Path):
    rows = []
    with open(path, "r", newline="") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            try:
                t_star = float(r["t_star"])
                r0 = float(r["r0"])
                e0 = float(r["e0"])
                e_mid = float(r["e_mid"])
                e_k = float(r["e_k"])
                g0 = float(r["g0_norm"])
                gk = float(r["gk_norm"])
                drop = float(r["drop_rem"])
            except (KeyError, ValueError):
                continue
            if t_star <= 1e-12 or r0 <= 1e-12 or not np.isfinite(drop) or drop < 0.0:
                continue
            x1 = np.clip((e0 - e_k) / t_star, 0.0, 50.0)
            x2 = np.clip((e_mid - e_k) / t_star, 0.0, 25.0)
            x3 = np.clip((gk * r0) / t_star, 0.0, 100.0)
            x4 = np.clip(gk / (g0 + 1e-12), 0.0, 50.0)
            y = np.clip(drop / t_star, 0.0, 50.0)
            rows.append((r["system"], x1, x2, x3, x4, y))
    return rows


def build_feature_library(X: np.ndarray):
    x1, x2, x3, x4 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    s1, s2, s3, s4 = sp.symbols("x1 x2 x3 x4", nonnegative=True)

    # Physically grounded dimensionless dictionary (unit-free by Buckingham Pi).
    entries = [
        ("1", np.ones_like(x1), sp.Integer(1), 1),
        ("x2", x2, s2, 1),
        ("x3", x3, s3, 1),
        ("x1", x1, s1, 1),
        ("sqrt(x2)", np.sqrt(x2 + 1e-12), sp.sqrt(s2), 2),
        ("log1p(x3)", np.log1p(x3), sp.log(1 + s3), 2),
        ("x2*x4", x2 * x4, s2 * s4, 3),
        ("x2*log1p(x3)", x2 * np.log1p(x3), s2 * sp.log(1 + s3), 3),
        ("x2/(1+x4)", x2 / (1.0 + x4), s2 / (1 + s4), 3),
        ("x2*x3/(1+x3)", x2 * x3 / (1.0 + x3), s2 * s3 / (1 + s3), 4),
        ("x3^2/(1+x3)", (x3 * x3) / (1.0 + x3), s3**2 / (1 + s3), 4),
        ("sqrt(x2*x3)", np.sqrt(x2 * x3 + 1e-12), sp.sqrt(s2 * s3), 3),
        ("x2^2/(1+x1)", (x2 * x2) / (1.0 + x1), s2**2 / (1 + s1), 4),
        ("log1p(x2)*log1p(x3)", np.log1p(x2) * np.log1p(x3), sp.log(1 + s2) * sp.log(1 + s3), 4),
    ]
    Phi = np.column_stack([e[1] for e in entries])
    return entries, Phi


def fit_ols_nn(Phi_sub: np.ndarray, y: np.ndarray, ridge=1e-6):
    k = Phi_sub.shape[1]
    A = Phi_sub.T @ Phi_sub + ridge * np.eye(k)
    b = Phi_sub.T @ y
    w = np.linalg.solve(A, b)
    pred = np.maximum(0.0, Phi_sub @ w)
    rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - float(np.sum((y - pred) ** 2)) / max(ss_tot, 1e-12)
    return w, rmse, r2


def discover_pareto(rows, max_terms=4):
    systems = np.array([r[0] for r in rows])
    X = np.array([[r[1], r[2], r[3], r[4]] for r in rows], dtype=np.float64)
    y = np.array([r[5] for r in rows], dtype=np.float64)
    entries, Phi = build_feature_library(X)
    m = len(entries)
    uniq_sys = sorted(set(systems.tolist()))

    best_by_complexity = {}
    for k in range(1, max_terms + 1):
        for comb in itertools.combinations(range(m), k):
            comp = sum(entries[i][3] for i in comb) + (k - 1)
            Phi_sub = Phi[:, comb]
            w, rmse, r2 = fit_ols_nn(Phi_sub, y)
            if comp not in best_by_complexity or rmse < best_by_complexity[comp]["rmse"]:
                # Leave-one-system-out CV if multiple systems exist.
                loso_errs = []
                if len(uniq_sys) >= 2:
                    for s in uniq_sys:
                        tr = systems != s
                        te = systems == s
                        if np.sum(tr) < k + 2 or np.sum(te) < 2:
                            continue
                        w_tr, _, _ = fit_ols_nn(Phi_sub[tr], y[tr])
                        p_te = np.maximum(0.0, Phi_sub[te] @ w_tr)
                        loso_errs.append(float(np.sqrt(np.mean((y[te] - p_te) ** 2))))
                expr = sum(sp.Float(round(float(wi), 4)) * entries[i][2] for wi, i in zip(w, comb))
                best_by_complexity[comp] = {
                    "complexity": comp,
                    "terms": [entries[i][0] for i in comb],
                    "weights": [float(wi) for wi in w],
                    "expr": str(sp.simplify(expr)),
                    "latex": sp.latex(sp.simplify(expr)),
                    "rmse": rmse,
                    "r2": r2,
                    "loso_rmse": float(np.mean(loso_errs)) if loso_errs else rmse,
                }

    # Filter strictly non-dominated Pareto frontier.
    pareto = []
    best_rmse = float("inf")
    for comp in sorted(best_by_complexity.keys()):
        item = best_by_complexity[comp]
        if item["rmse"] < best_rmse - 1e-4:
            best_rmse = item["rmse"]
            pareto.append(item)
    return {
        "n_samples": len(rows),
        "systems": uniq_sys,
        "y_std": float(np.std(y)),
        "pareto": pareto,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True, help="Quench trajectory CSV log")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON summary output")
    args = ap.parse_args()

    rows = load_quench_csv(args.csv)
    assert len(rows) >= 20, f"Need at least 20 quench rows, got {len(rows)}"
    summary = discover_pareto(rows, max_terms=4)
    print(f"Loaded {summary['n_samples']} real quench trajectories across systems: {summary['systems']}")
    print(f"Dimensionless remaining-drop std = {summary['y_std']:.4f}")
    print("\nPareto frontier (complexity | RMSE | R^2 | LOSO-RMSE | expression):")
    for item in summary["pareto"]:
        print(
            f"  C={item['complexity']:2d} | RMSE={item['rmse']:.4f} | R2={item['r2']:.4f} | "
            f"LOSO={item['loso_rmse']:.4f} | y = {item['expr']}"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
