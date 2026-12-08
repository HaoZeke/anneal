#!/usr/bin/env python3
# Copyright (c) anneal developers
"""Draw the unified Information-Theoretic Descriptor-RL (InfoRL-BH) architecture.

Usage: fig_info_rl_architecture.py OUT.pdf
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import figstyle

WIDTH = figstyle.DOUBLE
HEIGHT = 4.05


def draw(out: Path) -> None:
    import matplotlib.pyplot as plt

    figstyle.setup()
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    ax = figstyle.canvas(fig)

    # Three architectural bands with clean header/footer lanes (no arrow-text collisions)
    figstyle.box(ax, 0.05, 2.82, WIDTH - 0.1, 1.18, fill=figstyle.SKY + "1F", edge=figstyle.SKY)
    ax.text(
        0.14,
        3.94,
        "Scale-invariant state & information-theoretic laws",
        ha="left",
        va="top",
        fontsize=figstyle.BASE,
        weight="bold",
    )
    ax.text(
        0.14,
        3.75,
        "23 Lean 4 + Mathlib theorems (zero sorry) & SymPy receipts; invariant to $E \\mapsto \\alpha E + \\gamma$ and $x \\mapsto s x$",
        ha="left",
        va="top",
        fontsize=figstyle.SMALLEST,
    )

    figstyle.box(ax, 0.05, 1.10, WIDTH - 0.1, 1.56, fill=figstyle.CORAL + "1F", edge=figstyle.CORAL)
    ax.text(
        WIDTH - 0.14,
        1.40,
        "One unit-free InfoRL-BH hop\n(3N atomic or 6M rigid)",
        ha="right",
        va="center",
        fontsize=figstyle.BASE,
        weight="bold",
        linespacing=1.18,
    )

    figstyle.box(ax, 0.05, 0.06, WIDTH - 0.1, 0.90, fill=figstyle.TEAL + "1F", edge=figstyle.TEAL)
    ax.text(
        0.14,
        0.11,
        "Potential, surrogate & neural-representation layer",
        ha="left",
        va="bottom",
        fontsize=figstyle.BASE,
        weight="bold",
    )

    # Top band: 4 formally verified pillars ordered left-to-right to match active hop steps (zero arrow crossings)
    state = (
        (0.14, 1.44, "C-IDS arm beliefs\n$\\Psi(\\pi)=\\rho(\\pi)^2 / g(\\pi)$\n(Thm. 1)"),
        (1.70, 1.44, "Student-$t$ VoI\nEVQC calibrator\n(Thm. 4)"),
        (3.26, 1.48, "Gibbs\u2013KL scale $T^*$\n$D_{\\mathrm{KL}}(q_\\beta\\|u)=\\kappa$\n(Thm. 2)"),
        (4.86, 1.46, "R\u00e9nyi-2 / GP-MI\ndescriptor archive $\\mathcal{A}$\n(Thm. 3)"),
    )
    pillar_boxes = [
        figstyle.box(ax, x, 2.94, width, 0.60, text, size=figstyle.SMALLEST)
        for x, width, text in state
    ]

    # Middle band: hop pipeline with clear feedback channel below title
    row, tall = 1.72, 0.48
    flow = [
        (0.14, 1.12, "1. C-IDS draw\nover 5 generic\noperators"),
        (1.42, 1.12, "2. Scale-free\nproposal\n($r_0$-normalized)"),
        (2.70, 1.18, "3. Partial quench\n& VoI / EVQC\nscreen"),
        (4.04, 1.10, "4. Full quench\n& Gibbs\u2013KL\naccept at $T^*$"),
        (5.30, 1.02, "5. Archive,\nbelief & VoI\nupdate"),
    ]
    boxes = [figstyle.box(ax, x, row, w, tall, text, size=figstyle.SMALLEST) for x, w, text in flow]
    for (x0, _, w0, _), (x1, _, _, _) in itertools.pairwise(boxes):
        figstyle.arrow(ax, (x0 + w0, row + tall / 2), (x1, row + tall / 2))

    # Feedback arc from step 5 to step 1 kept strictly below middle-band title (y <= 2.40)
    last, first = boxes[-1], boxes[0]
    figstyle.arrow(
        ax,
        (last[0] + last[2] * 0.35, row + tall),
        (first[0] + first[2] * 0.75, row + tall),
        colour=figstyle.MAGENTA,
        rad=0.055,
    )

    # Sub-box inside middle band linking VoI screening & bottom layer
    screen_fuse = figstyle.box(
        ax,
        2.36,
        1.18,
        1.88,
        0.38,
        "Bayesian fusion: Student-$t$ VoI\n+ GPridge & LLPR uncertainty",
        fill=figstyle.SUNSHINE + "33",
        edge=figstyle.BLACK,
        size=figstyle.SMALLEST,
    )
    figstyle.arrow(
        ax,
        (screen_fuse[0] + screen_fuse[2] / 2, screen_fuse[1] + screen_fuse[3]),
        (boxes[2][0] + boxes[2][2] / 2, row),
    )

    # Non-crossing downward arrows from the 4 pillars to Steps 1, 3, 4, 5
    targets = [
        (pillar_boxes[0], boxes[0], 0.40, 0.35, 0.0),
        (pillar_boxes[1], boxes[2], 0.55, 0.45, -0.04),
        (pillar_boxes[2], boxes[3], 0.55, 0.50, -0.03),
        (pillar_boxes[3], boxes[4], 0.60, 0.65, 0.0),
    ]
    for pbox, sbox, pf, sf, rad in targets:
        figstyle.arrow(
            ax,
            (pbox[0] + pbox[2] * pf, pbox[1]),
            (sbox[0] + sbox[2] * sf, row + tall),
            colour=figstyle.SKY,
            rad=rad,
        )

    # Bottom band: 3 decoupled backends sitting cleanly above the footer title
    b1 = figstyle.box(
        ax,
        0.14,
        0.32,
        1.92,
        0.54,
        "Analytical PES backends\nrgpot (LJ, Morse, Gupta)\n& native rigid TIP4P",
        size=figstyle.SMALLEST,
    )
    b2 = figstyle.box(
        ax,
        2.24,
        0.32,
        1.98,
        0.54,
        "GPridge surrogate (FFI)\nlibgpr_optim v0.7 (gpr_bq_t)\nstandardized descriptor GP",
        size=figstyle.SMALLEST,
    )
    b3 = figstyle.box(
        ax,
        4.40,
        0.32,
        1.92,
        0.54,
        "PET-MAD 1.0.2 MLIP\nenergy_last_layer_features\n& native LLPR variance",
        size=figstyle.SMALLEST,
    )

    # Upward routes from bottom layer to pipeline (no text collisions)
    figstyle.arrow(
        ax,
        (b1[0] + b1[2] * 0.55, b1[1] + b1[3]),
        (boxes[2][0] + 0.14, row),
        both=True,
        colour=figstyle.TEAL,
        rad=-0.08,
    )
    figstyle.arrow(
        ax,
        (b2[0] + b2[2] * 0.50, b2[1] + b2[3]),
        (screen_fuse[0] + screen_fuse[2] * 0.46, screen_fuse[1]),
        both=True,
        colour=figstyle.TEAL,
    )
    figstyle.arrow(
        ax,
        (b3[0] + b3[2] * 0.45, b3[1] + b3[3]),
        (screen_fuse[0] + screen_fuse[2] * 0.85, screen_fuse[1]),
        both=True,
        colour=figstyle.TEAL,
        rad=0.08,
    )

    figstyle.save(fig, out)


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    draw(parser.parse_args(argv).out)


if __name__ == "__main__":
    main(sys.argv[1:])
