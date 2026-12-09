#!/usr/bin/env python3
# Copyright (c) anneal developers
"""Run InfoRL-BH Suite A (multi-potential ablations) and Suite B (8-decade affine invariance).

Invokes the compiled release `h2h_seed` binary in parallel across seeds and writes
CSV tables matching `paper/jctc/data/info_rl/suite_a_ablations.csv` and
`paper/jctc/data/info_rl/suite_b_scale_invariance.csv`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HIT_TOL = 1.0e-3

# (system, tag, kind, n, rho, budget, ref_energy, arms, default_n_seeds)
SUITE_A_SPECS = [
    (
        "LJ38",
        "lj38",
        "lj",
        38,
        6.0,
        400000,
        -173.928427,
        [
            "info_rl",
            "info_rl_uniform",
            "info_rl_thompson",
            "info_rl_fixed_t",
            "info_rl_no_renyi",
            "info_rl_no_voi",
            "info_rl_gpr",
            "recommended",
        ],
        24,
    ),
    (
        "LJ55",
        "lj55",
        "lj",
        55,
        6.0,
        250000,
        -279.248470,
        ["info_rl", "info_rl_uniform", "info_rl_gpr", "recommended"],
        24,
    ),
    (
        "M55_r14",
        "m55r14",
        "morse",
        55,
        14.0,
        400000,
        -220.646208,
        [
            "info_rl",
            "info_rl_uniform",
            "info_rl_gpr",
            "info_rl_no_voi",
            "info_rl_no_renyi",
            "recommended",
        ],
        24,
    ),
    (
        "Au55",
        "au55",
        "gupta_au",
        55,
        6.0,
        400000,
        -191.030853,
        ["info_rl", "info_rl_uniform", "info_rl_gpr", "recommended"],
        24,
    ),
    (
        "TIP4P_8",
        "tip4p8",
        "tip4p",
        8,
        6.0,
        150000,
        -305.5183,
        ["info_rl", "info_rl_uniform", "info_rl_gpr", "info_rl_fixed_t", "recommended"],
        24,
    ),
    (
        "TIP4P_12",
        "tip4p12",
        "tip4p",
        12,
        6.0,
        400000,
        -492.9082,
        ["info_rl", "info_rl_uniform", "info_rl_gpr", "info_rl_fixed_t", "recommended"],
        24,
    ),
    (
        "TIP4P_15",
        "tip4p15",
        "tip4p",
        15,
        6.0,
        600000,
        -628.3722525077,
        ["info_rl", "info_rl_uniform", "info_rl_gpr", "recommended"],
        24,
    ),
    (
        "LJ75",
        "lj75",
        "lj",
        75,
        6.0,
        1000000,
        -397.492331,
        ["info_rl", "info_rl_uniform", "info_rl_gpr"],
        12,
    ),
]

# (scale_tag, alpha, gamma)
SUITE_B_SCALES = [
    ("scale_1", 1.0, 0.0),
    ("scale_1e-4", 1.0e-4, 1000.0),
    ("scale_1e-2", 1.0e-2, -5000.0),
    ("scale_1e4", 1.0e4, -100000.0),
]
SUITE_B_ARMS = ["info_rl", "info_rl_fixed_t", "recommended"]
LJ38_REF = -173.928427


def host_metadata() -> tuple[str, str]:
    host_hash = hashlib.sha256(platform.node().encode()).hexdigest()
    cpu_model = platform.processor() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    return host_hash, cpu_model


def parse_h2h_output(text: str) -> dict[str, str]:
    kv: dict[str, str] = {}
    for line in text.splitlines():
        if ":" in line and not line.startswith("h2h_row") and not line.startswith("arm "):
            k, v = line.split(":", 1)
            kv[k.strip()] = v.strip()
        elif line.startswith("h2h_row "):
            for tok in line.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv["row_" + k] = v
    return kv


def run_one(
    binary: str,
    kind: str,
    n: int,
    rho: float,
    budget: int,
    seed: int,
    arm: str,
    stop: float,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    with tempfile.TemporaryDirectory(prefix="h2h_") as td:
        prefix = os.path.join(td, "run")
        cmd = [
            binary,
            kind,
            str(n),
            repr(rho),
            str(budget),
            str(seed),
            arm,
            f"{stop:.12g}",
            prefix,
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        return parse_h2h_output(res.stdout)


def run_suite_a(
    binary: str,
    out_csv: Path,
    systems_filter: set[str] | None,
    arms_filter: set[str] | None,
    max_seeds: int | None,
    workers: int,
) -> None:
    host_hash, cpu_model = host_metadata()
    jobs = []
    for sys_name, tag, kind, n, rho, budget, ref_e, arms, default_n in SUITE_A_SPECS:
        if systems_filter and sys_name not in systems_filter:
            continue
        n_seeds = min(default_n, max_seeds) if max_seeds else default_n
        stop = ref_e + HIT_TOL
        for arm in arms:
            if arms_filter and arm not in arms_filter:
                continue
            for seed in range(2000, 2000 + n_seeds):
                jobs.append((sys_name, tag, kind, n, rho, budget, ref_e, arm, seed, stop))

    results: list[dict[str, object]] = [None] * len(jobs)  # type: ignore[list-item]

    def _task(idx_job):
        idx, (sys_name, tag, kind, n, rho, budget, ref_e, arm, seed, stop) = idx_job
        kv = run_one(binary, kind, n, rho, budget, seed, arm, stop)
        return idx, {
            "system": sys_name,
            "tag": tag,
            "arm": arm,
            "seed": seed,
            "budget": budget,
            "ref_energy": f"{ref_e:.10g}",
            "hit": int(kv["row_hit"]),
            "best_energy": f"{float(kv['lowest']):.10f}",
            "calls": int(kv["calls"]),
            "hops": int(kv["hops"]),
            "basins": int(kv["basins"]),
            "wall_s": f"{float(kv['wall_seconds']):.6f}",
            "pot_s": f"{float(kv['pot_s']):.6f}",
            "host": host_hash,
            "cpu_model": cpu_model,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_task, (i, j)) for i, j in enumerate(jobs)]
        done = 0
        for f in concurrent.futures.as_completed(futs):
            idx, row = f.result()
            results[idx] = row
            done += 1
            if done % 24 == 0 or done == len(jobs):
                print(f"[Suite A] {done}/{len(jobs)} completed", flush=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "system",
        "tag",
        "arm",
        "seed",
        "budget",
        "ref_energy",
        "hit",
        "best_energy",
        "calls",
        "hops",
        "basins",
        "wall_s",
        "pot_s",
        "host",
        "cpu_model",
    ]
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(results)

    # Print summary
    by_key: dict[tuple[str, str], list[dict[str, object]]] = {}
    for r in results:
        by_key.setdefault((str(r["system"]), str(r["arm"])), []).append(r)
    print("\n=== SUITE A SUMMARY ===", flush=True)
    for (sys_name, arm), rows in by_key.items():
        hits = sum(int(r["hit"]) for r in rows)
        n = len(rows)
        calls = sorted(int(r["calls"]) for r in rows)
        med_calls = calls[n // 2]
        es = sorted(float(r["best_energy"]) for r in rows)
        med_e = es[n // 2]
        print(f"  {sys_name:10s} {arm:18s} {hits:2d}/{n:2d} ({100*hits/n:5.1f}%) med_calls={med_calls:7d} med_E={med_e:.4f}", flush=True)


def run_suite_b(
    binary: str,
    out_csv: Path,
    scales_filter: set[str] | None,
    arms_filter: set[str] | None,
    n_seeds: int,
    workers: int,
) -> None:
    host_hash, cpu_model = host_metadata()
    budget = 400000
    jobs = []
    for scale_tag, alpha, gamma in SUITE_B_SCALES:
        if scales_filter and scale_tag not in scales_filter:
            continue
        stop = alpha * (LJ38_REF + HIT_TOL) + gamma
        for arm in SUITE_B_ARMS:
            if arms_filter and arm not in arms_filter:
                continue
            for seed in range(2000, 2000 + n_seeds):
                jobs.append((scale_tag, alpha, gamma, arm, seed, stop))

    results: list[dict[str, object]] = [None] * len(jobs)  # type: ignore[list-item]

    def _task(idx_job):
        idx, (scale_tag, alpha, gamma, arm, seed, stop) = idx_job
        kv = run_one(
            binary,
            "lj_scaled",
            38,
            alpha,
            budget,
            seed,
            arm,
            stop,
            extra_env={"H2H_SCALE_GAMMA": repr(gamma)},
        )
        raw_e = float(kv["lowest"])
        unscaled_e = (raw_e - gamma) / alpha
        return idx, {
            "system": "LJ38",
            "scale_tag": scale_tag,
            "alpha": repr(alpha),
            "gamma": repr(gamma),
            "arm": arm,
            "seed": seed,
            "budget": budget,
            "ref_energy": f"{LJ38_REF:.10g}",
            "hit": int(kv["row_hit"]),
            "raw_energy": f"{raw_e:.10f}",
            "unscaled_energy": f"{unscaled_e:.10f}",
            "calls": int(kv["calls"]),
            "hops": int(kv["hops"]),
            "basins": int(kv["basins"]),
            "wall_s": f"{float(kv['wall_seconds']):.6f}",
            "pot_s": f"{float(kv['pot_s']):.6f}",
            "host": host_hash,
            "cpu_model": cpu_model,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_task, (i, j)) for i, j in enumerate(jobs)]
        done = 0
        for f in concurrent.futures.as_completed(futs):
            idx, row = f.result()
            results[idx] = row
            done += 1
            if done % 12 == 0 or done == len(jobs):
                print(f"[Suite B] {done}/{len(jobs)} completed", flush=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "system",
        "scale_tag",
        "alpha",
        "gamma",
        "arm",
        "seed",
        "budget",
        "ref_energy",
        "hit",
        "raw_energy",
        "unscaled_energy",
        "calls",
        "hops",
        "basins",
        "wall_s",
        "pot_s",
        "host",
        "cpu_model",
    ]
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(results)

    by_key: dict[tuple[str, str], list[dict[str, object]]] = {}
    for r in results:
        by_key.setdefault((str(r["scale_tag"]), str(r["arm"])), []).append(r)
    print("\n=== SUITE B SUMMARY ===", flush=True)
    for (sc, arm), rows in by_key.items():
        hits = sum(int(r["hit"]) for r in rows)
        n = len(rows)
        calls = sorted(int(r["calls"]) for r in rows)
        med_calls = calls[n // 2]
        print(f"  {sc:12s} {arm:18s} {hits:2d}/{n:2d} ({100*hits/n:5.1f}%) med_calls={med_calls:7d}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--suite-a-out", type=Path)
    ap.add_argument("--suite-b-out", type=Path)
    ap.add_argument("--systems", default="")
    ap.add_argument("--scales", default="")
    ap.add_argument("--arms", default="")
    ap.add_argument("--max-seeds", type=int, default=0)
    ap.add_argument("--suite-b-seeds", type=int, default=12)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    sys_filter = {s for s in args.systems.split(",") if s} or None
    sc_filter = {s for s in args.scales.split(",") if s} or None
    arm_filter = {s for s in args.arms.split(",") if s} or None

    if args.suite_a_out:
        run_suite_a(
            args.binary,
            args.suite_a_out,
            sys_filter,
            arm_filter,
            args.max_seeds or None,
            args.workers,
        )
    if args.suite_b_out:
        run_suite_b(
            args.binary,
            args.suite_b_out,
            sc_filter,
            arm_filter,
            args.suite_b_seeds,
            args.workers,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
