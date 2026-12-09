#!/usr/bin/env python3
# Copyright (c) anneal developers
"""Run PySR symbolic regression over real partial-to-full quench trajectories.

Cross-validates the grammar-guided sparse symbolic regression Pareto frontier
(`discover_quench_law.py`) using unconstrained genetic-programming symbolic
regression via PySR (`PySRRegressor`, Cranmer 2023) with binary operators
`+`, `-`, `*`, `/` and unary operators `sqrt`, `log1p`.

Predicts the dimensionless remaining quench drop `y = (E_k - E_final) / T*`
from the four unit-free partial-quench observables:
    x1 = (E_0 - E_k) / T*             (cumulative partial drop)
    x2 = (E_{k/2} - E_k) / T*         (late-stage partial drop)
    x3 = ||g_k|| * r_0 / T*           (dimensionless residual gradient norm)
    x4 = ||g_k|| / (||g_0|| + 1e-12)  (gradient contraction ratio)

For every Pareto-optimal expression discovered by PySR, reports in-sample RMSE,
R^2, and leave-one-system-out (LOSO) cross-validation RMSE across all 7
potentials (both zero-refit and per-fold PySR expression complexity).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import sympy as sp


def load_quench_csv(path: Path):
    systems = []
    X_rows = []
    y_rows = []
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
            x1 = float(np.clip((e0 - e_k) / t_star, 0.0, 50.0))
            x2 = float(np.clip((e_mid - e_k) / t_star, 0.0, 25.0))
            x3 = float(np.clip((gk * r0) / t_star, 0.0, 100.0))
            x4 = float(np.clip(gk / (g0 + 1e-12), 0.0, 50.0))
            y = float(np.clip(drop / t_star, 0.0, 50.0))
            systems.append(r["system"])
            X_rows.append([x1, x2, x3, x4])
            y_rows.append(y)
    return (
        np.array(systems),
        np.array(X_rows, dtype=np.float64),
        np.array(y_rows, dtype=np.float64),
    )


def eval_sympy_expr(expr: sp.Expr, X: np.ndarray) -> np.ndarray:
    x1, x2, x3, x4 = sp.symbols("x1 x2 x3 x4")
    safe_funcs = {
        "sqrt": lambda z: np.sqrt(np.maximum(z, 0.0)),
        "log1p": lambda z: np.log1p(np.maximum(z, -0.999999)),
        "log": lambda z: np.log(np.maximum(z, 1e-12)),
        "abs": np.abs,
    }
    fn = sp.lambdify((x1, x2, x3, x4), expr, modules=[safe_funcs, "numpy"])
    out = np.asarray(fn(X[:, 0], X[:, 1], X[:, 2], X[:, 3]), dtype=np.float64)
    if out.ndim == 0:
        out = np.full(X.shape[0], float(out), dtype=np.float64)
    out = np.where(np.isfinite(out), out, 0.0)
    return np.maximum(0.0, out)


def make_model(niterations: int, maxsize: int, procs: int, seed: int, tmpdir: Path):
    from pysr import PySRRegressor

    return PySRRegressor(
        niterations=niterations,
        populations=max(12, procs * 2),
        population_size=40,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sqrt", "log1p"],
        maxsize=maxsize,
        maxdepth=6,
        parsimony=0.002,
        parallelism="serial" if procs <= 1 else "multiprocessing",
        random_state=seed,
        deterministic=True,
        temp_equation_file=True,
        tempdir=str(tmpdir),
        delete_tempfiles=True,
        progress=False,
        verbosity=0,
        timeout_in_seconds=300,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--niterations", type=int, default=60)
    ap.add_argument("--maxsize", type=int, default=15)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--loso-iterations", type=int, default=25)
    args = ap.parse_args()

    systems, X, y = load_quench_csv(args.csv)
    uniq_sys = sorted(set(systems.tolist()))
    print(f"Loaded {len(y)} rows across {len(uniq_sys)} potentials: {uniq_sys}", flush=True)
    print(f"Target std = {np.std(y):.4f}", flush=True)

    tmpdir = Path("/tmp/pysr_runs")
    tmpdir.mkdir(parents=True, exist_ok=True)

    # Full-dataset PySR search
    model = make_model(args.niterations, args.maxsize, args.procs, args.seed, tmpdir)
    model.fit(X, y, variable_names=["x1", "x2", "x3", "x4"])

    eq_df = model.equations_.copy()
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    pareto = []
    for _, row in eq_df.iterrows():
        comp = int(row["complexity"])
        sym = row["sympy_format"]
        if isinstance(sym, str):
            sym = sp.sympify(sym)
        simp = sp.simplify(sym)
        pred = eval_sympy_expr(simp, X)
        rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
        r2 = 1.0 - float(np.sum((y - pred) ** 2)) / max(ss_tot, 1e-12)
        per_sys = {}
        for s in uniq_sys:
            m = systems == s
            per_sys[s] = float(np.sqrt(np.mean((y[m] - pred[m]) ** 2)))
        pareto.append(
            {
                "complexity": comp,
                "expr": str(simp),
                "latex": sp.latex(simp),
                "raw_equation": str(row["equation"]),
                "loss_mse": float(row["loss"]),
                "rmse": rmse,
                "r2": r2,
                "score": float(row["score"]),
                "per_system_rmse": per_sys,
            }
        )

    # True leave-one-system-out (LOSO) PySR cross-validation: fit PySR on 6
    # potentials and evaluate its Pareto frontier on the held-out 7th potential.
    loso_by_comp: dict[int, list[float]] = {}
    loso_folds = []
    for fold_idx, held_out in enumerate(uniq_sys):
        tr = systems != held_out
        te = systems == held_out
        m_fold = make_model(
            args.loso_iterations,
            args.maxsize,
            args.procs,
            args.seed + 100 + fold_idx,
            tmpdir,
        )
        m_fold.fit(X[tr], y[tr], variable_names=["x1", "x2", "x3", "x4"])
        fold_df = m_fold.equations_.copy()
        fold_entries = []
        for _, frow in fold_df.iterrows():
            fcomp = int(frow["complexity"])
            fsym = frow["sympy_format"]
            if isinstance(fsym, str):
                fsym = sp.sympify(fsym)
            fpred_te = eval_sympy_expr(fsym, X[te])
            te_rmse = float(np.sqrt(np.mean((y[te] - fpred_te) ** 2)))
            fpred_tr = eval_sympy_expr(fsym, X[tr])
            tr_rmse = float(np.sqrt(np.mean((y[tr] - fpred_tr) ** 2)))
            fold_entries.append(
                {
                    "complexity": fcomp,
                    "equation": str(frow["equation"]),
                    "train_rmse": tr_rmse,
                    "test_rmse": te_rmse,
                }
            )
            loso_by_comp.setdefault(fcomp, []).append(te_rmse)
        # Pick best-score (PySR default) and best test-RMSE expression on this fold
        best_te = min(fold_entries, key=lambda d: d["test_rmse"])
        print(
            f"  LOSO fold held_out={held_out:14s} | best held-out RMSE={best_te['test_rmse']:.4f} "
            f"(C={best_te['complexity']}): {best_te['equation']}",
            flush=True,
        )
        loso_folds.append(
            {
                "held_out": held_out,
                "n_test": int(np.sum(te)),
                "best_held_out": best_te,
                "frontier": fold_entries,
            }
        )

    # For each full-fit complexity C, attach the mean LOSO RMSE of fold models
    # at complexity <= C (the closest available complexity in each fold).
    for item in pareto:
        c = item["complexity"]
        fold_rmses = []
        for fold in loso_folds:
            cands = [e for e in fold["frontier"] if e["complexity"] <= c]
            chosen = max(cands, key=lambda d: d["complexity"]) if cands else fold["frontier"][0]
            fold_rmses.append(chosen["test_rmse"])
        item["loso_rmse_mean"] = float(np.mean(fold_rmses))
        item["loso_rmse_median"] = float(np.median(fold_rmses))

    import pysr as _pysr

    summary = {
        "backend": "PySR",
        "pysr_version": getattr(_pysr, "__version__", "unknown"),
        "n_samples": int(len(y)),
        "systems": uniq_sys,
        "y_std": float(np.std(y)),
        "niterations": args.niterations,
        "loso_iterations": args.loso_iterations,
        "maxsize": args.maxsize,
        "seed": args.seed,
        "pareto": pareto,
        "loso_folds": loso_folds,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")

    print("\nPySR Pareto frontier (C | RMSE | R2 | LOSO_mean | expression):", flush=True)
    for item in pareto:
        print(
            f"  C={item['complexity']:2d} | RMSE={item['rmse']:.4f} | R2={item['r2']:.4f} | "
            f"LOSO={item['loso_rmse_mean']:.4f} | y = {item['expr']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
