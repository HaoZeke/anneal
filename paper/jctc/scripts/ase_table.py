#!/usr/bin/env python3
# Copyright (c) anneal developers
"""Write the two ASE tables of the manuscript from the imported rerun rows.

Every row file under paper/jctc/data/ase_panel is copied unchanged from the
record its PROVENANCE file names, and every row of this code is a revision
that is an ancestor of HEAD. Hits, stops, caps and median walls are
recomputed here from the rows; nothing is read from a summary.

    python3 paper/jctc/scripts/ase_table.py            # rewrite both blocks
    python3 paper/jctc/scripts/ase_table.py --check    # exit 1 if either is stale
"""

from __future__ import annotations

import csv
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from target_tol import DEFAULT_HIT_TOL, energy_hits  # noqa: E402

MANUSCRIPT = ROOT / "paper" / "jctc" / "manuscript.tex"
DATA = ROOT / "paper" / "jctc" / "data" / "ase_panel"
SEEDS = tuple(range(2000, 2012))
ASE_VERSION = "3.29.0"
ASE_ARMS = ("ase_bh", "ase_mh")
LJ_REVISION = "61fa67cf380e46876b569da45e7cc091647a775b"
MORSE_REVISION = "5eb79cdcb0a986984dc7b487e5a3cc93224246f9"
LJ = {
    "lj38": ("lj38", 400_000, -173.928427, "LJ\\(_{38}\\)"),
    "lj55": ("lj55", 1_000_000, -279.248470, "LJ\\(_{55}\\)"),
    "lj98": ("lj98", 4_000_000, -543.665361, "LJ\\(_{98}\\)"),
    "lj104": ("lj104", 4_000_000, -582.086642, "LJ\\(_{104}\\)"),
    "au55": ("au55", 1_000_000, -191.03085280, "Au\\(_{55}\\)"),
}
MORSE = {
    "m38r6": ("morse", 400_000, -157.477108, "M\\(_{38}\\), \\(\\rho=6\\)"),
    "m38r14": ("morse", 400_000, -144.321054, "M\\(_{38}\\), \\(\\rho=14\\)"),
    "m55r6": ("morse", 1_000_000, -250.286609, "M\\(_{55}\\), \\(\\rho=6\\)"),
    "m55r14": ("morse", 1_000_000, -220.646208, "M\\(_{55}\\), \\(\\rho=14\\)"),
}
LJ_ARMS = ("anneal", "recommended", *ASE_ARMS)
MORSE_ARMS = ("for_cluster", "recommended", *ASE_ARMS)
MARKS = {
    "ase": ("% ase-panel table: start", "% ase-panel table: end"),
    "ase-morse": ("% ase-nonlj table: start", "% ase-nonlj table: end"),
}


def provenance(folder: str) -> dict[str, str]:
    fields = {}
    for line in (DATA / folder / "PROVENANCE").read_text().splitlines():
        key, value = line.split(" ", 1)
        fields[key] = value
    return fields


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


def rows_of(folder: str, revision: str) -> list[dict[str, str]]:
    path = DATA / folder / "rows.csv"
    stated = provenance(folder)
    if git("hash-object", str(path)).stdout.strip() != stated["blob"]:
        raise SystemExit(f"ase_table: {path} is not the blob its PROVENANCE names")
    if stated["ancestor"] != revision or git("merge-base", "--is-ancestor", revision, "HEAD").returncode:
        raise SystemExit(f"ase_table: {revision[:8]} is not an ancestor of HEAD")
    rows = list(csv.DictReader(path.open(newline="")))
    if any(row["code_revision"] != revision for row in rows):
        raise SystemExit(f"ase_table: {path} has a row of another revision")
    return rows


def group(rows: list[dict[str, str]], system: str, spec: tuple, arms: tuple[str, ...]) -> dict[str, list[dict[str, str]]]:
    _, budget, reference, _ = spec
    out = {}
    for arm in arms:
        picked = sorted((r for r in rows if r["system"] == system and r["arm"] == arm), key=lambda r: int(r["seed"]))
        if tuple(int(r["seed"]) for r in picked) != SEEDS:
            raise SystemExit(f"ase_table: {system} {arm} does not hold seeds 2000-2011 once each")
        for row in picked:
            charged = int(row["charged"])
            hit = row["hit"] == "1"
            if row["budget"] != str(budget) or not 0 < charged <= budget or hit != bool(row["evals_to_hit"]):
                raise SystemExit(f"ase_table: invalid row {row}")
            if hit != energy_hits(float(row["best"]), reference, DEFAULT_HIT_TOL + 5.0e-9):
                raise SystemExit(f"ase_table: hit flag disagrees with the reference {row}")
            stop = {"1": "hit"}.get(row["hit"], "budget" if charged == budget else "wall")
            if row["stop"] != stop or (stop == "wall" and not row["cap_s"]):
                raise SystemExit(f"ase_table: stop disagrees with the calls {row}")
            if arm in ASE_ARMS and row.get("ase_version", ASE_VERSION) != ASE_VERSION:
                raise SystemExit(f"ase_table: ASE version {row}")
        out[arm] = picked
    return out


def summary(system: str, arms: dict[str, list[dict[str, str]]], preset: str) -> dict:
    caps = {r["cap_s"] for arm in ("recommended", *ASE_ARMS) for r in arms[arm]}
    slowest = max(float(r["wall_s"]) for r in arms[preset])
    if len(caps) != 1 or abs(float(next(iter(caps))) - 3.0 * slowest) > 1.0e-5:
        raise SystemExit(f"ase_table: {system} cap is not three times the slowest {preset} wall")
    hits = {arm: sum(r["hit"] == "1" for r in rows) for arm, rows in arms.items()}
    stops = {arm: sum(r["stop"] == "wall" for r in rows) for arm, rows in arms.items()}
    mix = {arm: stop_mix(rows) for arm, rows in arms.items()}
    if stops["recommended"]:
        raise SystemExit(f"ase_table: {system} a run of this code stopped at the cap")
    return {
        "cap": float(next(iter(caps))),
        "hits": hits,
        "stops": stops,
        "mix": mix,
        "wall": {arm: statistics.median(float(r["wall_s"]) for r in rows) for arm, rows in arms.items()},
        "calls": {arm: (min(int(r["charged"]) for r in rows), max(int(r["charged"]) for r in rows))
                  for arm, rows in arms.items()},
    }


def lj_panel() -> dict[str, dict]:
    out = {}
    for system, spec in LJ.items():
        out[system] = summary(system, group(rows_of(spec[0], LJ_REVISION), system, spec, LJ_ARMS), "anneal")
    return out


def morse_panel() -> dict[str, dict]:
    rows = rows_of("morse", MORSE_REVISION)
    if {r["system"] for r in rows} != set(MORSE):
        raise SystemExit("ase_table: the Morse rows do not cover the four clusters")
    return {system: summary(system, group(rows, system, spec, MORSE_ARMS), "for_cluster")
            for system, spec in MORSE.items()}


def show_budget(budget: int) -> str:
    mantissa, exponent = f"{budget:.0e}".split("e")
    return f"\\({mantissa}\\times 10^{{{int(exponent)}}}\\)"


def show_wall(value: float) -> str:
    return f"{value:.3f}" if value < 100.0 else f"{value:.1f}"


def stop_mix(rows: list[dict[str, str]]) -> str:
    """How many runs ended at a hit, at the budget, and at the wall cap."""
    hit = sum(r["stop"] == "hit" for r in rows)
    budget = sum(r["stop"] == "budget" for r in rows)
    wall = sum(r["stop"] == "wall" for r in rows)
    if hit + budget + wall != len(rows):
        raise SystemExit("ase_table: a row stop is not hit, budget, or wall")
    return f"{hit}/{budget}/{wall}"


def body(specs: dict[str, tuple], panel: dict[str, dict]) -> list[str]:
    """One row per arm, so one wall is not a cell beside the other arms' walls."""
    lines = []
    names = {"recommended": "This code", "ase_bh": "BH", "ase_mh": "MH"}
    for system, (_, budget, _, label) in specs.items():
        s = panel[system]
        for index, arm in enumerate(("recommended", *ASE_ARMS)):
            lines.append(" & ".join([
                label if index == 0 else "",
                show_budget(budget) if index == 0 else "",
                show_wall(s["cap"]) if index == 0 else "",
                names[arm],
                s["mix"][arm],
                f"{s['hits'][arm]}/12",
                show_wall(s["wall"][arm]),
            ]) + " \\\\")
    return lines


def table(caption: list[str], label: str, rows: list[str]) -> str:
    return "\n".join([
        "\\begin{table}",
        *caption,
        f"\\label{{{label}}}",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\setlength{\\arraystretch}{0.92}",
        "\\begin{tabular}{@{}llrllll@{}}",
        "\\toprule",
        "Cluster & Budget & Cap & Arm & Stop & Hits & Wall (s) \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])


COMMON_BEFORE = [
    "The budget of this code counts one call per combined energy and gradient pass.",
]
COMMON_AFTER = [
    "Stop counts the runs that ended at a hit, at the budget, and at the wall cap, in that order.",
    "A wall count is a miss still under the budget. A budget count used the full call budget and missed.",
    "No run of this code ended at the wall cap.",
    "Wall is the median over the 12 runs of the seconds that arm took;",
    "a BH or MH run that ended at the cap is counted at its wall.",
    "Starts differ. Every arm has the same numeric call ceiling and wall cap for that cluster.",
    "A run that reaches the wall cap stops at that cap.",
]


def cap_sentence(kind: str) -> list[str]:
    """The wall cap is three times the slowest wall of the arm that sets it."""
    head = "Cap is the wall in seconds after which a run stops at its next check, three times"
    if kind == "lj":
        return [
            head,
            "the slowest wall of \\texttt{Config::for\\_cluster} on a Lennard-Jones cluster and of",
            "\\texttt{Config::for\\_cluster\\_with\\_scales} on Au\\(_{55}\\).",
        ]
    return [
        head,
        "the slowest wall of \\texttt{Config::with\\_scales} at the Morse length with the Bayes",
        "screen of \\texttt{Config::for\\_cluster} on that cluster.",
    ]


def ase_block() -> str:
    caption = [
        "\\caption{The submitted search against the basin hopping (BH) and minima hopping",
        f"(MH) of ASE {ASE_VERSION} at its constructor defaults, at the effort each run reports.",
        "This code uses its recommended atomic preset on",
        "Lennard-Jones and \\texttt{Config::recommended\\_with\\_scales} at the Gupta length and well depth",
        "on Au\\(_{55}\\), with no species labels, which is not the Au\\(_{55}\\) preset of Table~\\ref{tab:gmin}.",
        "Seeds 2000--2011.",
        *COMMON_BEFORE,
        *cap_sentence("lj"),
        *COMMON_AFTER,
        "The Supporting Information gives the revisions, drivers, and row records.}",
    ]
    return table(caption, "tab:ase", body(LJ, lj_panel()))


def morse_block() -> str:
    caption = [
        "\\caption{This code, \\texttt{Config::recommended\\_with\\_scales} at the length scale",
        "of the Morse pair at an ancestor of the submitted revision, against the basin hopping",
        f"(BH) and minima hopping (MH) of ASE {ASE_VERSION} on Morse clusters, at the effort each run reports.",
        "Seeds 2000--2011.",
        *COMMON_BEFORE,
        *cap_sentence("morse"),
        *COMMON_AFTER,
        "The Supporting Information gives the revision, driver, and row record.}",
    ]
    return table(caption, "tab:ase-morse", body(MORSE, morse_panel()))


def splice(text: str, marks: tuple[str, str], block: str) -> str:
    start, end = marks
    if text.count(start) != 1 or text.count(end) != 1:
        raise SystemExit(f"ase_table: {MANUSCRIPT} needs one '{start}' and one '{end}'")
    head, rest = text.split(start, 1)
    return f"{head}{start}\n{block}\n{end}{rest.split(end, 1)[1]}"


def main() -> None:
    flags = sys.argv[1:]
    if flags not in ([], ["--check"]):
        raise SystemExit("usage: ase_table.py [--check]")
    text = MANUSCRIPT.read_text()
    new = splice(splice(text, MARKS["ase"], ase_block()), MARKS["ase-morse"], morse_block())
    if flags:
        if new != text:
            raise SystemExit("ase_table: the ASE tables are stale")
    else:
        MANUSCRIPT.write_text(new)


if __name__ == "__main__":
    main()
