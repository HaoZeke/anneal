#!/usr/bin/env python3
# Copyright (c) anneal developers
"""Draw Suite A InfoRL-BH ablations and Suite B 8-decade affine scale invariance.

Usage: fig_cids_knockout.py OUT.pdf
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle

ROOT = Path(__file__).resolve().parents[3]
DATA_A = ROOT / "paper/jctc/data/info_rl/suite_a_ablations.csv"
DATA_B = ROOT / "paper/jctc/data/info_rl/suite_b_scale_invariance.csv"


def wilson(hits: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    p = hits / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def draw(out: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    figstyle.setup()
    rows_a = list(csv.DictReader(DATA_A.open(newline="")))
    rows_b = list(csv.DictReader(DATA_B.open(newline="")))

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(figstyle.DOUBLE, 2.95),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.84, bottom=0.22, wspace=0.26)

    # Panel (a): Suite A hit rates across multi-class systems (n = 24 paired seeds)
    systems_a = [
        ("LJ38", r"LJ$_{38}$"),
        ("LJ55", r"LJ$_{55}$"),
        ("M55_r14", "M$_{55}$\n($\\rho$=14)"),
        ("TIP4P_8", r"(H$_2$O)$_8$"),
        ("TIP4P_12", r"(H$_2$O)$_{12}$"),
        ("TIP4P_15", r"(H$_2$O)$_{15}$"),
    ]
    arms_a = [
        ("info_rl", "InfoRL-BH", figstyle.TEAL),
        ("info_rl_gpr", "InfoRL + GPridge", figstyle.SKY),
        ("info_rl_uniform", "Uniform arms", figstyle.GREY),
        ("recommended", "Preset (cluster/water)", figstyle.CORAL),
    ]

    xs = np.arange(len(systems_a), dtype=float)
    width = 0.19
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

    for off, (arm_key, arm_lbl, colour) in zip(offsets, arms_a):
        rates, err_lo, err_hi = [], [], []
        for sys_key, _ in systems_a:
            sub = [r for r in rows_a if r["system"] == sys_key and r["arm"] == arm_key]
            h = sum(int(r["hit"]) for r in sub)
            n = len(sub)
            p, lo, hi = wilson(h, n)
            rates.append(100.0 * p)
            err_lo.append(100.0 * max(0.0, p - lo))
            err_hi.append(100.0 * max(0.0, hi - p))
        ax_a.bar(
            xs + off,
            rates,
            width=width * 0.92,
            color=colour,
            edgecolor=figstyle.BLACK,
            linewidth=0.4,
            label=arm_lbl,
            zorder=3,
        )
        ax_a.errorbar(
            xs + off,
            rates,
            yerr=[err_lo, err_hi],
            fmt="none",
            ecolor=figstyle.BLACK,
            elinewidth=0.6,
            capsize=1.5,
            capthick=0.5,
            zorder=4,
        )

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([lbl for _, lbl in systems_a], fontsize=figstyle.SMALLEST)
    ax_a.set_ylim(0, 114)
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_ylabel("Hit rate (%, 95% Wilson CI)", fontsize=figstyle.BASE)
    ax_a.grid(axis="y", color="#E5E5E5", linewidth=0.5, zorder=0)
    ax_a.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.19),
        ncol=2,
        fontsize=figstyle.SMALLEST,
        columnspacing=0.9,
        handlelength=1.1,
    )
    figstyle.label(ax_a, "a")

    # Panel (b): Suite B 8-decade affine energy scale invariance (LJ38, n = 12)
    scales = [
        ("scale_1e-4", r"$10^{-4}$"),
        ("scale_1e-2", r"$10^{-2}$"),
        ("scale_1", r"$1$"),
        ("scale_1e4", r"$10^{4}$"),
    ]
    arms_b = [
        ("info_rl", "InfoRL-BH (Gibbs\u2013KL)", figstyle.TEAL, "o", "-"),
        ("info_rl_fixed_t", "InfoRL (fixed $T=1$)", figstyle.MAGENTA, "s", "--"),
        ("recommended", "Cluster preset", figstyle.CORAL, "^", ":"),
    ]
    xb = np.arange(len(scales), dtype=float)
    jitter = [-0.08, 0.0, 0.08]

    for j_off, (arm_key, arm_lbl, colour, marker, ls) in zip(jitter, arms_b):
        ys, lo_e, hi_e = [], [], []
        for sc_tag, _ in scales:
            sub = [r for r in rows_b if r["scale_tag"] == sc_tag and r["arm"] == arm_key]
            h = sum(int(r["hit"]) for r in sub)
            n = len(sub)
            p, lo, hi = wilson(h, n)
            ys.append(100.0 * p)
            lo_e.append(100.0 * max(0.0, p - lo))
            hi_e.append(100.0 * max(0.0, hi - p))
        ax_b.errorbar(
            xb + j_off,
            ys,
            yerr=[lo_e, hi_e],
            color=colour,
            marker=marker,
            markersize=4.5,
            linestyle=ls,
            linewidth=1.2,
            elinewidth=0.7,
            capsize=2.0,
            capthick=0.6,
            label=arm_lbl,
            zorder=4,
        )

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in scales], fontsize=figstyle.SMALLEST)
    ax_b.set_xlabel(r"Energy rescaling factor $\alpha$ ($E' = \alpha E + \gamma$)", fontsize=figstyle.BASE)
    ax_b.set_ylim(-5, 114)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_xlim(-0.45, 3.45)
    ax_b.grid(axis="y", color="#E5E5E5", linewidth=0.5, zorder=0)
    ax_b.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.19),
        ncol=1,
        fontsize=figstyle.SMALLEST,
        handlelength=1.8,
    )
    figstyle.label(ax_b, "b")

    figstyle.save(fig, out)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    draw(parser.parse_args(argv).out)


if __name__ == "__main__":
    main(sys.argv[1:])
