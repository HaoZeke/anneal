#!/usr/bin/env python3
# Copyright (c) anneal developers
"""M70 and M80 at rho 3, 6, 10 and 14, plus M55 at rho 6 and 14.

Twelve seeds, paper budgets, one core. GMIN rows already stored at the
same seed and budget are copied. Anneal is this tree's recommended preset.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import socket
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

for _candidate in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):
    if (_candidate / "target_tol.py").is_file() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))
        break
from target_tol import DEFAULT_HIT_TOL  # noqa: E402
from gmin_pin import read_svnrev  # noqa: E402
from machine_provenance import (  # noqa: E402
    aggregate_machine_columns,
    gmin_row_key,
    host_label,
    machine_columns,
    machine_fieldnames,
    read_built_gmin_provenance,
    require_csv_schema,
    require_gmin_build_key,
    validate_saved_gmin_provenance,
)

SYSTEMS = (
    ("m55r6", 55, 6.0, 1_000_000, -250.286609),
    ("m55r14", 55, 14.0, 1_000_000, -220.646208),
    ("m70r3", 70, 3.0, 1_000_000, -577.739782),
    ("m70r6", 70, 6.0, 1_000_000, -325.887749),
    ("m70r10", 70, 10.0, 1_000_000, -296.412149),
    ("m70r14", 70, 14.0, 1_000_000, -292.462856),
    ("m80r3", 80, 3.0, 4_000_000, -690.577890),
    ("m80r6", 80, 6.0, 4_000_000, -378.333471),
    ("m80r10", 80, 10.0, 4_000_000, -344.911381),
    ("m80r14", 80, 14.0, 4_000_000, -340.811371),
)
SEEDS = tuple(range(2000, 2012))
FIELDS = [
    "system",
    "code",
    "seed",
    "budget",
    "hit",
    "evals_to_hit",
    "charged",
    "wall_s",
    "best",
    "pot_s",
    "outside_s",
]
ROW_FIELDS = FIELDS + [
    "code_revision",
    "gmin_build_key",
    "host",
    "machine_id",
    "cpu_model",
]
SUMMARY_FIELDS = [
    "system",
    "anneal_hits",
    "anneal_n",
    "gmin_hits",
    "gmin_n",
    "fisher_p",
    "mannwhitney_p_evals",
    "mannwhitney_p_wall",
    "mannwhitney_p_pot",
    "mannwhitney_p_outside",
    "anneal_evals_median",
    "gmin_evals_median",
    "anneal_wall_median_s",
    "gmin_wall_median_s",
    "anneal_pot_median_s",
    "gmin_pot_median_s",
    "anneal_outside_median_s",
    "gmin_outside_median_s",
    "gmin_reused",
    "host",
]


def type7(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 1:
        return ordered[0]
    h = 1.0 + (n - 1) * 0.5
    lower = int(h)
    frac = h - lower
    index = lower - 1
    if frac == 0.0:
        return ordered[index]
    return ordered[index] * (1.0 - frac) + ordered[index + 1] * frac


def fisher(h1: int, n1: int, h2: int, n2: int) -> float:
    try:
        from scipy.stats import fisher_exact
    except ModuleNotFoundError:
        fisher_exact = None
    if fisher_exact is not None:
        table = [[h1, n1 - h1], [h2, n2 - h2]]
        return float(fisher_exact(table, alternative="two-sided").pvalue)
    hits = h1 + h2
    ways = math.comb(n1 + n2, hits)

    def prob(k: int) -> float:
        return math.comb(n1, k) * math.comb(n2, hits - k) / ways

    observed = prob(h1)
    lo, hi = max(0, hits - n2), min(n1, hits)
    return min(
        1.0,
        sum(prob(k) for k in range(lo, hi + 1) if prob(k) <= observed * (1 + 1e-7)),
    )


def mannwhitney(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return float("nan")
    try:
        from scipy.stats import mannwhitneyu
    except ModuleNotFoundError:
        mannwhitneyu = None
    if mannwhitneyu is not None:
        return float(
            mannwhitneyu(
                left,
                right,
                alternative="two-sided",
                method="asymptotic",
                use_continuity=True,
            ).pvalue
        )
    n1, n2 = len(left), len(right)
    pooled = sorted(left + right)
    n = n1 + n2
    rank: dict[float, float] = {}
    ties = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pooled[j + 1] == pooled[i]:
            j += 1
        rank[pooled[i]] = (i + j + 2) / 2.0
        t = j - i + 1
        ties += t**3 - t
        i = j + 1
    u = sum(rank[v] for v in left) - n1 * (n1 + 1) / 2.0
    var = n1 * n2 / 12.0 * ((n + 1) - ties / (n * (n - 1)))
    if var <= 0.0:
        return 1.0
    dev = max(abs(u - n1 * n2 / 2.0) - 0.5, 0.0)
    return min(1.0, math.erfc(dev / math.sqrt(var) / math.sqrt(2.0)))


def load_rows(path: Path, *, strict_schema: bool = True) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    if strict_schema:
        require_csv_schema(path, ROW_FIELDS)
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if strict_schema:
        for row in rows:
            if not (row.get("machine_id") or "").strip() or not (row.get("cpu_model") or "").strip():
                raise RuntimeError(f"{path} has a row missing machine_id or cpu_model")
    return rows


def have(
    rows: list[dict[str, str]],
    system: str,
    code: str,
    seed: int,
    revision: str | None = None,
    gmin_build_key: str | None = None,
) -> bool:
    return any(
        row["system"] == system
        and row["code"] == code
        and int(row["seed"]) == seed
        and (revision is None or row.get("code_revision") == revision)
        and (
            gmin_build_key is None
            or (row.get("gmin_build_key") or "").strip() == gmin_build_key
        )
        for row in rows
    )


def canonical(row: dict[str, str]) -> dict[str, str]:
    machine_id = str(row.get("machine_id", "")).strip()
    cpu_model = str(row.get("cpu_model", "")).strip()
    if not machine_id or not cpu_model:
        raise ValueError("row is missing machine_id or cpu_model")
    code_rev, build_key = gmin_row_key(row)
    out = {key: row[key] for key in FIELDS}
    out["hit"] = "1" if str(row["hit"]) in ("1", "true") else "0"
    out["code_revision"] = code_rev
    out["gmin_build_key"] = build_key
    out["host"] = row.get("host", "")
    out["machine_id"] = machine_id
    out["cpu_model"] = cpu_model
    return out


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        (canonical(row) for row in rows),
        key=lambda row: (row["system"], row["code"], int(row["seed"])),
    )
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ROW_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(ordered)


def reuse_gmin(
    root: Path,
    revision: str,
    gmin_build_key: str,
) -> list[dict[str, str]]:
    expected_key = require_gmin_build_key(gmin_build_key, "expected gmin_build_key")
    wanted = {name: budget for name, _n, _rho, budget, _ref in SYSTEMS}
    found = []
    for path in (
        root / "bench/morse14-h2h/seeds.csv",
        root / "bench/morse-h2h/seeds.csv",
    ):
        for row in load_rows(path, strict_schema=False):
            if row.get("code") != "gmin":
                continue
            if not (row.get("machine_id") or "").strip() or not (row.get("cpu_model") or "").strip():
                continue
            budget = wanted.get(row["system"])
            if budget is None or int(row["budget"]) != budget:
                continue
            if int(row["seed"]) not in SEEDS:
                continue
            validate_saved_gmin_provenance(
                row,
                path=path,
                revision=revision,
                build_key=expected_key,
            )
            found.append(
                {
                    **{key: row[key] for key in ROW_FIELDS if key in row},
                    "code_revision": revision,
                    "gmin_build_key": expected_key,
                }
            )
    # First file wins on a duplicate.
    kept = []
    seen = set()
    for row in found:
        key = (row["system"], int(row["seed"]))
        if key in seen:
            continue
        seen.add(key)
        kept.append(row)
    return kept


def anneal_line(text: str) -> dict[str, str]:
    data = [line for line in text.splitlines() if ",anneal," in line]
    if len(data) != 1:
        raise RuntimeError(f"no anneal row in {text[-300:]!r}")
    header = ",".join(FIELDS)
    return next(csv.DictReader([header, data[0]]))


def gmin_line(text: str) -> dict[str, str]:
    fields = {}
    for part in text.split()[1:]:
        key, value = part.split("=", 1)
        fields[key] = value
    wall = float(fields["wall_s"])
    pot = float(fields.get("pot_s") or 0.0)
    return {
        "system": fields["system"],
        "code": "gmin",
        "seed": fields["seed"],
        "budget": fields["budget"],
        "hit": "1" if fields["hit"] in ("1", "true") else "0",
        "evals_to_hit": fields["evals_to_hit"],
        "charged": fields.get("charged") or fields["evals_to_hit"],
        "wall_s": f"{wall:.6f}",
        "best": fields["best"],
        "pot_s": f"{pot:.6f}",
        "outside_s": f"{max(wall - pot, 0.0):.6f}",
    }


def run_env(budget: int) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "H2H_BUDGET": str(budget),
            "OMP_NUM_THREADS": "1",
            "RAYON_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMBA_NUM_THREADS": "1",
        }
    )
    return env


def run_anneal(binary: Path, name: str, seed: int, budget: int) -> dict[str, str]:
    proc = subprocess.run(
        ["taskset", "-c", "0", str(binary), "run", name, str(seed)],
        check=False,
        capture_output=True,
        text=True,
        env=run_env(budget),
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr[-400:] or proc.stdout[-400:])
    return anneal_line(proc.stdout)


def run_gmin(
    binary: Path,
    gmin: Path,
    data: str,
    name: str,
    rho: float,
    seed: int,
    budget: int,
    target: float,
    work: Path,
) -> dict[str, str]:
    work.mkdir(parents=True, exist_ok=True)
    coords = work / "coords"
    subprocess.run(
        [str(binary), "coords", name, str(seed), str(coords)],
        check=True,
        env=run_env(budget),
    )
    (work / "data").write_text(data + f"MORSE {rho:.1f}\nRANSEED {seed}\n")
    env = run_env(budget)
    env.update(
        {
            "H2H_SYSTEM": name,
            "H2H_SEED": str(seed),
            "H2H_TARGET": f"{target:.10f}",
            "H2H_TOL": f"{DEFAULT_HIT_TOL}",
            "H2H_ROW": str(work / "row.txt"),
        }
    )
    proc = subprocess.run(
        ["taskset", "-c", "0", str(gmin)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        cwd=work,
    )
    row_path = work / "row.txt"
    if not row_path.is_file():
        raise RuntimeError(
            f"gmin {name} {seed} exited {proc.returncode}\n{(proc.stdout or '')[-400:]}"
        )
    return gmin_line(row_path.read_text())


def summarise(rows: list[dict[str, str]], reused: set[tuple[str, int]]) -> list[dict[str, str]]:
    latest: dict[tuple[str, str, int], dict[str, str]] = {}
    for row in rows:
        latest[(row["system"], row["code"], int(row["seed"]))] = row
    rows = list(latest.values())
    out = []
    for name, _n, _rho, _budget, _ref in SYSTEMS:
        anneal = [row for row in rows if row["system"] == name and row["code"] == "anneal"]
        gmin = [row for row in rows if row["system"] == name and row["code"] == "gmin"]
        if len(anneal) != 12 or len(gmin) != 12:
            continue

        def col(group, key):
            return [float(row[key]) for row in group]

        ah = sum(row["hit"] in ("1", "true") for row in anneal)
        gh = sum(row["hit"] in ("1", "true") for row in gmin)
        reused_seeds = " ".join(str(seed) for seed in SEEDS if (name, seed) in reused)
        both = anneal + gmin
        hosts = sorted({row.get("host", "") for row in both if row.get("host", "")})
        out.append(
            {
                "system": name,
                "anneal_hits": ah,
                "anneal_n": 12,
                "gmin_hits": gh,
                "gmin_n": 12,
                "fisher_p": f"{fisher(ah, 12, gh, 12):.6g}",
                "mannwhitney_p_evals": f"{mannwhitney(col(anneal, 'evals_to_hit'), col(gmin, 'evals_to_hit')):.6g}",
                "mannwhitney_p_wall": f"{mannwhitney(col(anneal, 'wall_s'), col(gmin, 'wall_s')):.6g}",
                "mannwhitney_p_pot": f"{mannwhitney(col(anneal, 'pot_s'), col(gmin, 'pot_s')):.6g}",
                "mannwhitney_p_outside": f"{mannwhitney(col(anneal, 'outside_s'), col(gmin, 'outside_s')):.6g}",
                "anneal_evals_median": f"{type7(col(anneal, 'evals_to_hit')):.3f}",
                "gmin_evals_median": f"{type7(col(gmin, 'evals_to_hit')):.3f}",
                "anneal_wall_median_s": f"{type7(col(anneal, 'wall_s')):.6f}",
                "gmin_wall_median_s": f"{type7(col(gmin, 'wall_s')):.6f}",
                "anneal_pot_median_s": f"{type7(col(anneal, 'pot_s')):.6f}",
                "gmin_pot_median_s": f"{type7(col(gmin, 'pot_s')):.6f}",
                "anneal_outside_median_s": f"{type7(col(anneal, 'outside_s')):.6f}",
                "gmin_outside_median_s": f"{type7(col(gmin, 'outside_s')):.6f}",
                "gmin_reused": reused_seeds,
                "host": " ".join(hosts),
                **aggregate_machine_columns(both),
            }
        )
    return out


def _parse_argv(argv: Sequence[str] | None) -> list[str] | None:
    if argv is None:
        return None
    items = list(argv)
    if items and not items[0].startswith("-"):
        return items[1:]
    return items


def main(
    argv: Sequence[str] | None = None,
    *,
    out_dir: Path | None = None,
    overwrite_legacy: bool = False,
) -> int:
    if host_label(socket.gethostname()) != "bench":
        raise SystemExit("hostname must be bench")
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--overwrite-legacy", action="store_true")
    parser.add_argument("--work", type=Path, default=Path("/work/morse-panel"))
    parser.add_argument("--gmin", type=Path, default=Path("/work/morse-h2h/bin/GMIN"))
    parser.add_argument(
        "--svnrev",
        type=Path,
        default=Path("/work/gmin-h2h/src/wales/GMIN/source/SVNREV"),
    )
    parser.add_argument(
        "--gmin-source",
        type=Path,
        default=Path(os.environ.get("GMIN_SOURCE_FILE", "/work/gmin-h2h/gmin-source.txt")),
    )
    parser.add_argument("--system", action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--arm", choices=("anneal", "gmin", "both"), default="both")
    args = parser.parse_args(_parse_argv(argv))
    systems = [row for row in SYSTEMS if not args.system or row[0] in args.system]
    seeds = tuple(args.seed) if args.seed else SEEDS
    root = args.root
    resolved_out = (
        out_dir if out_dir is not None else (args.out or (root / "bench/morse-panel"))
    ).resolve()
    allow_overwrite = bool(overwrite_legacy or args.overwrite_legacy)
    if not args.system and not args.seed and args.arm == "both" and not allow_overwrite:
        require_csv_schema(resolved_out / "seeds.csv", ROW_FIELDS)
        require_csv_schema(
            resolved_out / "summary.csv", machine_fieldnames(SUMMARY_FIELDS)
        )
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    seeds_path = work / "seeds.csv"
    rows = load_rows(seeds_path)
    gmin_revision, gmin_build_key = read_built_gmin_provenance(
        args.svnrev, args.gmin_source
    )
    for existing in rows:
        if existing.get("code") == "gmin":
            validate_saved_gmin_provenance(
                existing,
                path=seeds_path,
                revision=gmin_revision,
                build_key=gmin_build_key,
            )
    reused_gmin = reuse_gmin(root, gmin_revision, gmin_build_key)
    reused_keys = {(row["system"], int(row["seed"])) for row in reused_gmin}
    for row in reused_gmin:
        if not have(
            rows,
            row["system"],
            "gmin",
            int(row["seed"]),
            gmin_revision,
            gmin_build_key,
        ):
            rows.append(row)
    write_rows(seeds_path, rows)

    rust = subprocess.check_output(
        ["bash", root / "scripts/rust-version.sh"], text=True
    ).strip()
    toolchain = f"/usr/local/rustup/toolchains/{rust}-x86_64-unknown-linux-gnu/bin"
    target = work / "target"
    env = os.environ.copy()
    env["PATH"] = toolchain + os.pathsep + env.get("PATH", "")
    env["CARGO_HOME"] = env.get("CARGO_HOME", "/usr/local/cargo")
    env["CARGO_TARGET_DIR"] = str(target)
    env["TMPDIR"] = str(work / "rustc-tmp")
    (work / "rustc-tmp").mkdir(parents=True, exist_ok=True)
    cargo = env.get("CARGO", f"{toolchain}/cargo")
    subprocess.run(
        [
            cargo,
            "build",
            "--release",
            "--locked",
            "--offline",
            "-j",
            "1",
            "--example",
            "h2h_morse",
        ],
        cwd=root,
        check=True,
        env=env,
    )
    binary = target / "release" / "examples" / "h2h_morse"
    data = (root / "examples/h2h_gmin_morse.data").read_text()
    head = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    host = host_label(socket.gethostname())
    machine = machine_columns()
    for name, _n, rho, budget, ref in systems:
        for seed in seeds:
            if args.arm in ("anneal", "both") and not have(rows, name, "anneal", seed):
                print(f"anneal {name} {seed}", file=sys.stderr, flush=True)
                rows.append(
                    {
                        **run_anneal(binary, name, seed, budget),
                        "code_revision": head,
                        "gmin_build_key": "",
                        "host": host,
                        **machine,
                    }
                )
                write_rows(seeds_path, rows)
            if args.arm == "anneal":
                continue
            if not have(rows, name, "gmin", seed, gmin_revision, gmin_build_key):
                print(f"gmin {name} {seed}", file=sys.stderr, flush=True)
                rows.append(
                    {
                        **run_gmin(
                            binary,
                            args.gmin,
                            data,
                            name,
                            rho,
                            seed,
                            budget,
                            ref,
                            work / "gmin" / name / str(seed),
                        ),
                        "code_revision": gmin_revision,
                        "gmin_build_key": gmin_build_key,
                        "host": host,
                        **machine,
                    }
                )
                write_rows(seeds_path, rows)

    summary = summarise(rows, reused_keys)
    # A one-seed timing must not replace the stored panel.
    full = (
        not args.system
        and not args.seed
        and args.arm == "both"
        and len(summary) == len(SYSTEMS)
    )
    if not full:
        print(
            f"panel incomplete ({len(summary)}/{len(SYSTEMS)}); bench rows left as they are",
            file=sys.stderr,
        )
        return 0
    summary_fields = (
        machine_fieldnames(SUMMARY_FIELDS)
        if not summary or "machine_id" in summary[0]
        else SUMMARY_FIELDS
    )
    if not allow_overwrite:
        require_csv_schema(resolved_out / "seeds.csv", ROW_FIELDS)
        require_csv_schema(resolved_out / "summary.csv", summary_fields)
    resolved_out.mkdir(parents=True, exist_ok=True)
    write_rows(resolved_out / "seeds.csv", rows)
    with (resolved_out / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    print(f"wrote {resolved_out / 'summary.csv'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
