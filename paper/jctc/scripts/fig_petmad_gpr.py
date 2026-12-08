#!/usr/bin/env python3
# Copyright (c) anneal developers
"""Draw paired 12-seed PET-MAD 1.0.2 + GPridge energy distributions across Au13, Si10, and (H2O)6.

Usage: fig_petmad_gpr.py OUT.pdf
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
DATA = ROOT / "paper/jctc/data/info_rl/petmad_gpr_n12.csv"


def type7(vals: list[float], p: float) -> float:
    xs = sorted(float(v) for v in vals)
    h = (len(xs) - 1) * p
    lo = math.floor(h)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (h - lo) * (xs[hi] - xs[lo])


def wilcoxon_exact(diffs: list[float]) -> float:
    nz = sorted((abs(d), d > 0) for d in diffs if abs(d) > 1e-12)
    m = len(nz)
    if m == 0:
        return 1.0
    doubled: list[int] = []
    i = 0
    while i < m:
        j = i
        while j + 1 < m and abs(nz[j + 1][0] - nz[i][0]) <= 1e-12:
            j += 1
        doubled += [i + j + 2] * (j - i + 1)
        i = j + 1
    t_plus = sum(r for r, (_, pos) in zip(doubled, nz) if pos) / 2.0
    counts = {0: 1}
    for r in doubled:
        nxt = dict(counts)
        for tot, ways in counts.items():
            nxt[tot + r] = nxt.get(tot + r, 0) + ways
        counts = nxt
    center = m * (m + 1) / 4.0
    seen = abs(t_plus - center)
    far = sum(ways for tot, ways in counts.items() if abs(tot / 2.0 - center) >= seen - 1e-9)
    return min(1.0, far / (2.0**m))


def draw(out: Path) -> None:
    import matplotlib.pyplot as plt

    figstyle.setup()
    rows = list(csv.DictReader(DATA.open(newline="")))

    systems = [
        ("Au13", r"Au$_{13}$ (metallic)", "a"),
        ("Si10", r"Si$_{10}$ (covalent)", "b"),
        ("H2O_6", r"(H$_2$O)$_6$ (H-bonded)", "c"),
    ]
    arms = [
        ("plain_bh", "Plain BH", figstyle.GREY),
        ("info_rl_geom", "InfoRL\n(geom.)", figstyle.SKY),
        ("info_rl_petmad_gpr", "InfoRL +\nPET-MAD\n+ GPridge", figstyle.TEAL),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(figstyle.DOUBLE, 2.75))
    fig.subplots_adjust(left=0.095, right=0.985, top=0.87, bottom=0.23, wspace=0.34)

    for ax, (sys_key, sys_label, letter) in zip(axes, systems):
        by_arm = {
            arm_key: {int(r["seed"]): r for r in rows if r["system"] == sys_key and r["arm"] == arm_key}
            for arm_key, _, _ in arms
        }
        seeds = sorted(by_arm["plain_bh"])

        # Paired seed trajectories in light grey
        for s in seeds:
            ys = [float(by_arm[k][s]["best_e_ev"]) for k, _, _ in arms]
            ax.plot([0, 1, 2], ys, color="#CCCCCC", linewidth=0.55, zorder=1)

        all_vals: list[float] = []
        for idx, (arm_key, _, colour) in enumerate(arms):
            es = [float(by_arm[arm_key][s]["best_e_ev"]) for s in seeds]
            all_vals.extend(es)
            q25, med, q75 = type7(es, 0.25), type7(es, 0.5), type7(es, 0.75)
            # Deterministic small horizontal offsets for seeds
            offsets = [((i % 5) - 2) * 0.032 for i in range(len(seeds))]
            ax.scatter(
                [idx + o for o in offsets],
                es,
                s=14,
                color=colour,
                edgecolor="white",
                linewidth=0.35,
                zorder=3,
            )
            # IQR box + bold median bar
            ax.plot([idx, idx], [q25, q75], color=figstyle.BLACK, linewidth=1.6, zorder=4)
            ax.plot([idx - 0.19, idx + 0.19], [med, med], color=figstyle.CORAL if idx == 2 else figstyle.BLACK, linewidth=2.0, zorder=5)

        # Wilcoxon p-value annotation (PET-MAD+GPridge vs Plain BH)
        diffs = [
            float(by_arm["info_rl_petmad_gpr"][s]["best_e_ev"]) - float(by_arm["plain_bh"][s]["best_e_ev"])
            for s in seeds
        ]
        p_val = wilcoxon_exact(diffs)
        scr_med = type7([float(by_arm["info_rl_petmad_gpr"][s]["screened_out"]) for s in seeds], 0.5)
        lo, hi = min(all_vals), max(all_vals)
        span = max(hi - lo, 0.2)
        ax.set_ylim(lo - 0.22 * span, hi + 0.24 * span)

        # Significance bracket between Plain BH (0) and PET-MAD+GPridge (2)
        y_br = hi + 0.08 * span
        ax.plot([0, 0, 2, 2], [y_br - 0.03 * span, y_br, y_br, y_br - 0.03 * span], color=figstyle.BLACK, linewidth=0.65)
        p_str = f"$p = {p_val:.4f}$" if p_val < 0.01 else f"$p = {p_val:.3f}$"
        ax.text(1.0, y_br + 0.025 * span, p_str, ha="center", va="bottom", fontsize=figstyle.SMALLEST)

        # Screened-out callout near bottom right
        ax.text(
            0.98,
            0.03,
            f"VoI aborts: {scr_med:.1f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=figstyle.SMALLEST,
            color=figstyle.TEAL,
        )

        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([lbl for _, lbl, _ in arms], fontsize=figstyle.SMALLEST)
        ax.set_xlim(-0.42, 2.42)
        ax.tick_params(axis="y", labelsize=figstyle.SMALLEST)
        ax.text(0.5, 1.02, sys_label, transform=ax.transAxes, ha="center", va="bottom", fontsize=figstyle.BASE)
        figstyle.label(ax, letter)

    axes[0].set_ylabel("Lowest energy reached (eV)", fontsize=figstyle.BASE)
    figstyle.save(fig, out)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    draw(parser.parse_args(argv).out)


if __name__ == "__main__":
    main(sys.argv[1:])
