#!/usr/bin/env python3
# Copyright (c) anneal developers
"""Write the knockout table and the TIP4P table of the manuscript from imported rows.

Each knockout is one switch of the search, run with and without it on the same seeds
from the same starts. Its rows are copied unchanged from the record named in the
PROVENANCE file beside them, and the blob of the copy is that of the record. The arms
pair by seed: the paired outcome table, the exact McNemar test and the 95% interval of
method 10 of Newcombe, all from scripts/paired_stats.py. Each block is one Holm
family, and the table prints the raw McNemar p and the Holm-adjusted p. The TIP4P table pairs this
code with GMIN by seed in the same way and adds the exact Wilcoxon test on calls and wall.
Both arms of the template block are revisions that are ancestors of HEAD. The length-unit
block and the move-choice block ran the tree their rows name. That tree is the submitted
revision's search source plus the knockout switches, and each driver blob is that tree's.

    python3 paper/jctc/scripts/knockout_tables.py            # rewrite both blocks
    python3 paper/jctc/scripts/knockout_tables.py --check    # exit 1 if either is stale
"""

from __future__ import annotations

import csv
import importlib.util
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import paired_stats  # noqa: E402

_SPEC = importlib.util.spec_from_file_location("run_panel", ROOT / "scripts" / "gmin_panel" / "run_panel.py")
PANEL = importlib.util.module_from_spec(_SPEC)
sys.modules["run_panel"] = PANEL
_SPEC.loader.exec_module(PANEL)

MANUSCRIPT = ROOT / "paper" / "jctc" / "manuscript.tex"
DATA = ROOT / "paper" / "jctc" / "data"
KNOCKOUT_MARKS = ("% knockout table: start", "% knockout table: end")
TIP4P_MARKS = ("% tip4p-gmin table: start", "% tip4p-gmin table: end")
TRUE = {"1", "true", "True"}


@dataclass(frozen=True)
class Knockout:
    key: str
    title: str
    column: str
    with_arm: str
    without_arm: str
    keep: Callable[[dict], bool]
    hit: str = "hit"
    systems: tuple[str, ...] = ()
    omitted: tuple[str, ...] = ()
    ancestors: tuple[str, ...] = ()
    tree: str = ""
    driver: str = ""


KNOCKOUTS = (
    Knockout("templates", "Former structure templates against the template-free child", "revision",
             "628773d6837ea2d959a27256ff4163b21162fd4d", "1c1b12384683485cf820d3a244151b48973dc0f7",
             lambda r: r["pair"] == "release", "hit", ("m38r6", "m38r14", "sc126-38", "sc108-38"),
             ancestors=("628773d6837ea2d959a27256ff4163b21162fd4d", "1c1b12384683485cf820d3a244151b48973dc0f7")),
    Knockout("pairscale", "Length unit, the Lennard-Jones diameter against the Morse minimum",
             "arm", "stock", "H2H_PAIR_SCALE=1", lambda r: r["pair"] == "pairscale-length-unit", "hit",
             ("m55r6", "m55r14", "m80r6", "m80r14"), ancestors=("dd6ff9273be30ab317bfd5508596f4beb19cb3a4",),
             tree="b12293b9d637dd32417be3aa482302e0f30dd594", driver="examples/h2h_morse.rs"),
    Knockout("move-a", "Choice among the moves, equation~\\ref{eq:thompson} against equation~\\ref{eq:uniform}",
             "arm", "stock", "H2H_KNOCKOUT=move_choice", lambda r: r["pair"] == "move-a",
             "hit", ("lj38", "lj55", "lj75", "au55", "m55r6", "m55r14", "m80r6", "m80r14"),
             ancestors=("dd6ff9273be30ab317bfd5508596f4beb19cb3a4",), tree="b12293b9d637dd32417be3aa482302e0f30dd594",
             driver="drivers"),
)
# The driver of each system in the blocks that run more than one.
DRIVERS = {"lj38": "examples/h2h_gmin_proof.rs", "lj55": "examples/h2h_gmin_proof.rs",
           "lj75": "examples/h2h_gmin_proof.rs", "au55": "examples/h2h_metal.rs"}
# The search source of the tree the rows name, compared with the submitted revision.
SEARCH_SOURCE = ("src", "examples", "Cargo.toml", "Cargo.lock")
SUBMITTED = "61fa67cf380e46876b569da45e7cc091647a775b"
KNOCKOUT_SWITCH_FILES = (
    "examples/h2h_gmin_proof.rs",
    "examples/h2h_metal.rs",
    "examples/h2h_morse.rs",
    "src/methods/cluster_hopping.rs",
    "src/methods/cluster_hopping/config.rs",
)

NAMES = {
    "au55": "Au\\(_{55}\\)", "cu6au32": "Cu\\(_{6}\\)Au\\(_{32}\\)", "cu19au19": "Cu\\(_{19}\\)Au\\(_{19}\\)",
    "cu27au28": "Cu\\(_{27}\\)Au\\(_{28}\\)", "cu10au45": "Cu\\(_{10}\\)Au\\(_{45}\\)",
    "cu30au8": "Cu\\(_{30}\\)Au\\(_{8}\\)", "cu12au26": "Cu\\(_{12}\\)Au\\(_{26}\\)",
    "pt12cu11": "Pt\\(_{12}\\)Cu\\(_{11}\\)", "sc126-38": "SC 12-6, \\(N=38\\)", "sc108-38": "SC 10-8, \\(N=38\\)",
}


def name(system: str) -> str:
    if system in NAMES:
        return NAMES[system]
    if system.startswith("lj"):
        return f"LJ\\(_{{{system[2:]}}}\\)"
    if system.startswith("tip4p"):
        return f"(H\\(_2\\)O)\\(_{{{system[5:]}}}\\)"
    size, rho = system[1:].split("r")
    return f"M\\(_{{{size}}}\\), \\(\\rho={rho}\\)"


def budget(value: str) -> str:
    number = int(float(value))
    exponent = len(str(number)) - 1
    mantissa = number // 10**exponent
    if mantissa * 10**exponent != number:
        raise SystemExit(f"knockout_tables: budget {value}")
    return f"\\({mantissa}\\times 10^{{{exponent}}}\\)"


def show_p(p: float) -> str:
    return PANEL.show_exact_p(p, True)


def show_interval(low: float, high: float) -> str:
    return PANEL.show_interval(low, high)


def energy(value: float) -> str:
    return f"\\({value:.3f}\\)"


def read(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def provenance(folder: Path) -> dict[str, str]:
    return dict(line.split(" ", 1) for line in (folder / "PROVENANCE").read_text().splitlines())


def check_blob(folder: Path) -> None:
    blob = subprocess.run(["git", "hash-object", str(folder / "rows.csv")], capture_output=True, text=True,
                          check=True, cwd=ROOT).stdout.strip()
    if blob != provenance(folder)["blob"]:
        raise SystemExit(f"knockout_tables: {folder} is not the record's blob")


def is_ancestor(revision: str) -> bool:
    return subprocess.run(["git", "merge-base", "--is-ancestor", revision, "HEAD"], capture_output=True,
                          cwd=ROOT).returncode == 0


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT)


def check_source(knockout: Knockout, rows: list[dict]) -> None:
    """The rows name the block's tree.

    That tree is the submitted revision's search source plus the knockout
    switches, and the driver blob is that tree's. Later commits may change
    the search source of HEAD. The rows still name the tree they ran.
    """
    if {r["revision"] for r in rows} != {knockout.tree}:
        raise SystemExit(f"knockout_tables: {knockout.key} rows do not all name {knockout.tree[:8]}")
    changed = git("diff", "--name-only", SUBMITTED, knockout.tree, "--", *SEARCH_SOURCE).stdout.split()
    if sorted(changed) != sorted(KNOCKOUT_SWITCH_FILES):
        raise SystemExit(f"knockout_tables: {knockout.tree[:8]} is not the submitted revision's "
                         f"search source plus the knockout switches")
    for row in rows:
        driver = DRIVERS.get(row["system"], "examples/h2h_morse.rs") if knockout.driver == "drivers" else knockout.driver
        if row["driver_blob"] != git("rev-parse", f"{knockout.tree}:{driver}").stdout.strip():
            raise SystemExit(f"knockout_tables: {knockout.key} {row['system']} ran another {driver}")


def check_order(knockout: Knockout, rows: list[dict]) -> None:
    """Even seeds run the With arm first and odd seeds the Without arm first."""
    first: dict[tuple[str, str], str] = {}
    for row in rows:
        first.setdefault((row["system"], row["seed"]), row[knockout.column])
    for (system, seed), arm in first.items():
        if arm != (knockout.with_arm if int(seed) % 2 == 0 else knockout.without_arm):
            raise SystemExit(f"knockout_tables: {knockout.key} {system} seed {seed} out of alternating order")


def pairs(knockout: Knockout) -> dict[str, list[tuple[dict, dict]]]:
    folder = DATA / "knockouts" / knockout.key
    check_blob(folder)
    for revision in knockout.ancestors:
        if not is_ancestor(revision):
            raise SystemExit(f"knockout_tables: {revision[:8]} is not an ancestor of HEAD")
    kept = [row for row in read(folder / "rows.csv") if knockout.keep(row)]
    if knockout.tree:
        check_source(knockout, kept)
        check_order(knockout, kept)
    arms: dict[tuple[str, str], dict[str, dict]] = {}
    for row in kept:
        if row[knockout.column] not in (knockout.with_arm, knockout.without_arm):
            continue
        seeds = arms.setdefault((row["system"], row[knockout.column]), {})
        if row["seed"] in seeds:
            raise SystemExit(f"knockout_tables: {knockout.key} {row['system']} seed {row['seed']} twice")
        seeds[row["seed"]] = row
    out = {}
    for system in knockout.systems:
        first, second = arms[(system, knockout.with_arm)], arms[(system, knockout.without_arm)]
        if sorted(first) != sorted(second):
            raise SystemExit(f"knockout_tables: {knockout.key} {system} arms ran different seeds")
        out[system] = [(first[s], second[s]) for s in sorted(first, key=int)]
    both = {s for s, arm in arms if arm == knockout.with_arm} & {s for s, arm in arms if arm == knockout.without_arm}
    if both != set(knockout.systems) | set(knockout.omitted):
        raise SystemExit(f"knockout_tables: {knockout.key} systems {sorted(both)}")
    return out


def knockout_summary(knockout: Knockout) -> dict[str, dict]:
    out = {}
    for system, rows in pairs(knockout).items():
        table = paired_stats.outcome_table([a[knockout.hit] in TRUE for a, _ in rows],
                                           [b[knockout.hit] in TRUE for _, b in rows])
        out[system] = {
            "budget": rows[0][0]["budget"], "n": len(rows), "table": table,
            "p": paired_stats.mcnemar_exact(table[1], table[2]),
            "interval": paired_stats.newcombe_paired(*table),
        }
    return out


def knockout_table() -> str:
    lines = [
        "\\begin{table*}",
        "\\caption{Three parts of the search run with and without them on the same seeds.",
        "The structure-template pair uses the earlier template-assisted search and its template-free child;",
        "its With arm is not the method of this article.",
        "For the length-unit pair, With uses the recommended preset in the Lennard-Jones diameter and Without",
        "rescales every preset length to the Morse pair minimum.",
        "For move choice, With uses the depth-adaptive draw of equation~\\ref{eq:thompson} and Without uses",
        "the uniform draw of equation~\\ref{eq:uniform}.",
        "The Supporting Information gives the provenance, drivers, switches, and row records.",
        "With and Without are the hits of the two arms, Only with and Only without the seeds that",
        "one arm alone hits.",
        "\\(p_\\mathrm{M}\\) is the raw two-sided exact McNemar \\(p\\) on those seeds.",
        "\\(p_\\mathrm{H}\\) is the Holm-adjusted \\(p\\) of that block, one family of the rows that share its stopping rule.",
        "\\(\\Delta\\) is the 95\\% interval of Newcombe's method 10 for paired data, for the hit rate of With less that of Without.",
        "A budget counts one call per combined energy and gradient pass.}",
        "\\label{tab:knockouts}",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{5.5pt}",
        "\\begin{tabular}{@{}lrrrrrrrrc@{}}",
        "\\toprule",
        "System & Budget & Seeds & With & Without & Only with & Only without & \\(p_\\mathrm{M}\\) & "
        "\\(p_\\mathrm{H}\\) & \\(\\Delta\\), 95\\% \\\\",
    ]
    for knockout in KNOCKOUTS:
        lines += ["\\midrule", f"\\multicolumn{{10}}{{@{{}}l}}{{\\emph{{{knockout.title}}}}} \\\\"]
        summary = knockout_summary(knockout)
        adjusted = paired_stats.holm([(system, cell["p"]) for system, cell in summary.items()])
        for system, cell in summary.items():
            both, only_with, only_without, _ = cell["table"]
            n = cell["n"]
            lines.append(
                f"{name(system)} & {budget(cell['budget'])} & {n} & {both + only_with}/{n} & "
                f"{both + only_without}/{n} & {only_with} & {only_without} & {show_p(cell['p'])} & "
                f"{show_p(adjusted[system])} & {show_interval(*cell['interval'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines)


TIP4P_SIZES = (8, 15, 20, 21)


def tip4p_pairs() -> dict[int, list[tuple[dict, dict]]]:
    folder = DATA / "tip4p_gmin"
    check_blob(folder)
    arms: dict[tuple[int, str], dict[str, dict]] = {}
    for row in read(folder / "rows.csv"):
        seeds = arms.setdefault((int(row["molecules"]), row["arm"]), {})
        if row["seed"] in seeds:
            raise SystemExit(f"knockout_tables: TIP4P {row['molecules']} seed {row['seed']} twice")
        seeds[row["seed"]] = row
    out = {}
    for size in sorted({s for s, _ in arms}):
        a, g = arms[(size, "anneal")], arms[(size, "gmin")]
        if sorted(a) != sorted(g) or any(a[s]["start_id"] != g[s]["start_id"] for s in a):
            raise SystemExit(f"knockout_tables: TIP4P {size} arms do not share starts")
        out[size] = [(a[s], g[s]) for s in sorted(a, key=int)]
    return out


def tip4p_summary() -> dict[int, dict]:
    out = {}
    for size, rows in tip4p_pairs().items():
        cell = {"n": len(rows),
                "best": [statistics.median(float(r[i]["best_energy"]) for r in rows) for i in (0, 1)],
                "low": [min(float(r[i]["best_energy"]) for r in rows) for i in (0, 1)],
                "wall": [statistics.median(float(r[i]["wall_s"]) for r in rows) for i in (0, 1)]}
        if size in TIP4P_SIZES:
            table = paired_stats.outcome_table([a["hit"] == "1" for a, _ in rows], [g["hit"] == "1" for _, g in rows])
            cell.update(table=table, p=paired_stats.mcnemar_exact(table[1], table[2]),
                        interval=paired_stats.newcombe_paired(*table),
                        calls=paired_stats.wilcoxon_exact([float(a["calls"]) - float(g["calls"]) for a, g in rows]),
                        walls=paired_stats.wilcoxon_exact([float(a["wall_s"]) - float(g["wall_s"]) for a, g in rows]))
        out[size] = cell
    return out


def tip4p_table() -> str:
    summary = tip4p_summary()
    g20 = summary[20]["table"]
    lines = [
        "\\begin{table}",
        "\\caption{This code and GMIN on rigid TIP4P water clusters, each at its own numeric ceiling.",
        "This code uses its recommended template-free rigid-water preset.",
        "Seeds 2000--2011, \\(2\\times 10^{6}\\) arm-specific evaluations, both arms from the same start on each",
        "seed, in alternating order.",
        f"GMIN's hit count is {g20[0] + g20[2]} of {sum(g20)} on (H\\(_2\\)O)\\(_{{20}}\\).",
        "The budget of this code counts one call per combined energy and gradient pass, and GMIN's budget counts",
        "every \\texttt{POTENTIAL} entry, including \\texttt{GRADT=false}.",
        "The numeric ceiling is applied separately in each arm's unit.",
        "(H\\(_2\\)O)\\(_{25}\\) is outside the Wales and Hodges set (\\(n \\le 21\\)) and is not scored.",
        "Takeuchi reports new TIP4P global minima at \\(n = 25\\), 28, 29, and 30",
        "\\cite{takeuchiWaterClusters2008}.",
        "The rows give the lowest and the median best energy of each arm in kJ/mol.",
        "The Supporting Information gives the input, revision,",
        "host, driver, and row record.}",
        "\\label{tab:tip4p-gmin}",
        "\\centering",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{@{}llr@{}}",
        "\\toprule",
        "Cluster & Arm & Result \\\\",
        "\\midrule",
    ]
    for size, cell in summary.items():
        if size not in TIP4P_SIZES:
            continue
        both, only_a, only_g, _ = cell["table"]
        n = cell["n"]
        lines.append(f"(H\\(_2\\)O)\\(_{{{size}}}\\) & this work & {both + only_a}/{n} \\\\")
        lines.append(f" & GMIN & {both + only_g}/{n} \\\\")
    for size, cell in summary.items():
        if size in TIP4P_SIZES:
            continue
        lines.append(
            f"(H\\(_2\\)O)\\(_{{{size}}}\\) & this work & lowest {energy(cell['low'][0])}, "
            f"median {energy(cell['best'][0])} \\\\")
        lines.append(
            f" & GMIN & lowest {energy(cell['low'][1])}, median {energy(cell['best'][1])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def splice(text: str, marks: tuple[str, str], block: str) -> str:
    start, end = text.index(marks[0]), text.index(marks[1])
    return text[: start + len(marks[0])] + "\n" + block + "\n" + text[end:]


def main(argv: list[str]) -> int:
    text = MANUSCRIPT.read_text()
    new = splice(splice(text, KNOCKOUT_MARKS, knockout_table()), TIP4P_MARKS, tip4p_table())
    if argv == ["--check"]:
        if new != text:
            print("knockout_tables: manuscript tables are stale", file=sys.stderr)
            return 1
        return 0
    MANUSCRIPT.write_text(new)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
