#!/usr/bin/env python3
# Copyright (c) anneal developers
"""Draw Gibbs-KL affine-invariance verification and multi-potential quench-law Pareto frontier.

Usage: fig_gibbs_pysr.py OUT.pdf
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle

ROOT = Path(__file__).resolve().parents[3]
PARETO_JSON = ROOT / "paper/jctc/data/info_rl/quench_pareto.json"


def solve_gibbs_kl(energies, target_kl: float) -> tuple[float, float]:
    import numpy as np

    e = np.asarray(energies, dtype=np.float64)
    std = float(np.std(e))
    e_min = float(np.min(e))
    m = len(e)

    def kl_and_du(u: float) -> tuple[float, float]:
        beta = u / std
        d = e - e_min
        w = np.exp(np.clip(-beta * d, -700.0, 0.0))
        sw = float(np.sum(w))
        md = float(np.sum(w * d) / sw)
        vd = max(0.0, float(np.sum(w * d * d) / sw) - md * md)
        kl = max(0.0, float(np.log(m)) - float(np.log(sw)) - beta * md)
        return kl, (beta * vd) / std

    lo, hi = 0.0, max(0.5, float(np.sqrt(2.0 * target_kl)))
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


def draw(out: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    figstyle.setup()
    pareto_data = json.loads(PARETO_JSON.read_text())
    pareto = pareto_data["pareto"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(figstyle.DOUBLE, 2.80))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.86, bottom=0.19, wspace=0.30)

    # Panel (a): Exact numerical verification of Theorem 2 across 10 decades
    rng = np.random.default_rng(7)
    base = np.array([-173.92, -173.25, -172.88, -171.90, -170.50, -169.10, -168.40, -165.00])
    target_kl = 0.50
    beta0, _ = solve_gibbs_kl(base, target_kl)

    alphas = np.logspace(-5, 5, 101)
    err_scaled = []
    err_extreme = []
    kl_err = []
    for alpha in alphas:
        g_rel = alpha * float(rng.uniform(-1e4, 1e4))
        b_r, k_r = solve_gibbs_kl(alpha * base + g_rel, target_kl)
        err_scaled.append(max(1e-16, abs(b_r * alpha - beta0) / beta0))
        kl_err.append(max(1e-16, abs(k_r - target_kl)))

        g_abs = float(rng.uniform(-1e6, 1e6))
        b_a, _ = solve_gibbs_kl(alpha * base + g_abs, target_kl)
        err_extreme.append(max(1e-16, abs(b_a * alpha - beta0) / beta0))

    ax_a.loglog(
        alphas,
        err_scaled,
        color=figstyle.TEAL,
        linewidth=1.3,
        label=r"$|\alpha\beta^*(\alpha E+\gamma)-\beta^*|/\beta^*$ (scaled $\gamma$)",
    )
    ax_a.loglog(
        alphas,
        err_extreme,
        color=figstyle.CORAL,
        linewidth=1.1,
        linestyle="--",
        label=r"Fixed shift $|\gamma|\leq 10^6$ (float64 cancellation)",
    )
    ax_a.loglog(
        alphas,
        kl_err,
        color=figstyle.SKY,
        linewidth=1.0,
        linestyle=":",
        label=r"Newton residual $|D_{\mathrm{KL}}(q_{\beta^*}\|u)-\kappa|$",
    )
    ax_a.set_ylim(3e-17, 3e-3)
    ax_a.set_xlim(1e-5, 1e5)
    ax_a.set_xticks([1e-5, 1e-2, 1e0, 1e2, 1e5])
    ax_a.set_xlabel(r"Affine energy scale $\alpha$", fontsize=figstyle.BASE)
    ax_a.set_ylabel("Relative error", fontsize=figstyle.BASE)
    ax_a.grid(True, which="major", color="#E5E5E5", linewidth=0.5)
    ax_a.legend(
        loc="upper right",
        fontsize=figstyle.SMALLEST,
        handlelength=1.4,
    )
    figstyle.label(ax_a, "a")

    # Panel (b): Multi-potential symbolic regression Pareto frontier (in-sample vs LOSO CV)
    comps = [item["complexity"] for item in pareto]
    rmses = [item["rmse"] for item in pareto]
    losos = [item["loso_rmse"] for item in pareto]

    best_loso_idx = int(np.argmin(losos))
    best_c = comps[best_loso_idx]
    best_l = losos[best_loso_idx]

    ax_b.plot(
        comps,
        rmses,
        color=figstyle.TEAL,
        marker="o",
        markersize=4.5,
        linewidth=1.3,
        label="In-sample RMSE",
        zorder=4,
    )
    ax_b.plot(
        comps,
        losos,
        color=figstyle.CORAL,
        marker="s",
        markersize=4.5,
        linestyle="--",
        linewidth=1.3,
        label="Leave-one-system-out RMSE",
        zorder=4,
    )
    ax_b.scatter(
        [best_c],
        [best_l],
        s=55,
        facecolor="none",
        edgecolor=figstyle.BLACK,
        linewidth=1.1,
        zorder=5,
    )

    # Annotate Occam knee and C=1 single-term law in open central band (zero legend overlap)
    ax_b.annotate(
        f"LOSO min ($C={best_c}$)\nRMSE = {best_l:.2f}",
        xy=(best_c, best_l - 0.04),
        xytext=(5.4, 5.26),
        fontsize=figstyle.SMALLEST,
        arrowprops={"arrowstyle": "-|>", "color": figstyle.BLACK, "lw": 0.6},
    )
    ax_b.annotate(
        f"$C=1$: $y\\propto x_3$\n($R^2={pareto[0]['r2']:.2f}$)",
        xy=(comps[0] + 0.08, rmses[0] + 0.03),
        xytext=(1.6, 5.36),
        fontsize=figstyle.SMALLEST,
        arrowprops={"arrowstyle": "-|>", "color": figstyle.TEAL, "lw": 0.6},
    )

    n_samp = pareto_data["n_samples"]
    n_sys = len(pareto_data["systems"])
    ax_b.text(
        0.98,
        0.03,
        f"{n_samp:,} quenches, {n_sys} potentials",
        transform=ax_b.transAxes,
        ha="right",
        va="bottom",
        fontsize=figstyle.SMALLEST,
        color=figstyle.GREY,
    )

    ax_b.set_xlabel("Symbolic expression complexity $C$", fontsize=figstyle.BASE)
    ax_b.set_ylabel(r"RMSE of $(E_k - E_{\mathrm{final}})/T^*$", fontsize=figstyle.BASE)
    ax_b.set_xlim(0, max(comps) + 1.2)
    lo_y = 4.52
    hi_y = 6.72
    ax_b.set_ylim(lo_y, hi_y)
    ax_b.grid(True, color="#E5E5E5", linewidth=0.5)
    ax_b.legend(loc="upper left", fontsize=figstyle.SMALLEST, handlelength=1.4)
    figstyle.label(ax_b, "b")

    figstyle.save(fig, out)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    draw(parser.parse_args(argv).out)


if __name__ == "__main__":
    main(sys.argv[1:])
