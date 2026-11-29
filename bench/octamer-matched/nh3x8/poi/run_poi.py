#!/usr/bin/env python3
"""Polish-on-improve rows for the NH3 octamer.

The search is engine b35601b7. Cargo is the NH3 harness build:
``--release --locked --features rgpot-ex --example gfn2_mol_h2h``.
``H2H_POLISH_ON_IMPROVE=1`` turns the option on. ``cfg.target_energy`` is
the harness target, ``(ref + tol) * AUTOEV`` from ``run_campaign.py``.
The invocation is that harness: ``taskset -c 0``, ``nh3-8``, the budget,
one seed, one core, one thread.

``calls_to_hit`` is ``Ledger::spent`` at the first finite objective
evaluation at or below that target. ``Ledger::charge`` stores the new
``spent`` in ``LAST_LEDGER_SPENT``, and the objective reads it on that
evaluation. ``recommended_molecular`` installs a molecular library, so
``CallWall::of`` is Covalent. Polish-on-improve evaluations charge
through ``polish_answer_walled_at``: ``polish_improved_answer`` matches
the wall at b35601b7 ``src/methods/cluster_search.rs:2016``, and
``led.charge`` is at ``src/methods/cluster_search.rs:600``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import os
import resource
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from target_tol import energy_hits  # noqa: E402

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent / "run_campaign.py"
REPO = HERE.parents[3]
ENGINE = "b35601b7b7b2325c28f20ac604d267965cd64648"
ENGINE_SHORT = ENGINE[:8]

spec = importlib.util.spec_from_file_location("nh3_campaign", CAMPAIGN)
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)

BUDGET = campaign.BUDGET
MISS_CALLS = campaign.MISS_CALLS
TARGET_EV = campaign.TARGET_EV
AUTOEV = campaign.AUTOEV
FEATURES = campaign.FEATURES

FIELDS = (
    "seed",
    "hit",
    "calls_to_hit",
    "charged",
    "polish_calls",
    "triggers",
    "best_Eh",
    "best_eV",
    "wall_s",
    "cpu_s",
    "engine_sha",
    "harness_sha",
    "config_sha256",
    "first_hit_objective",
    "objective_calls",
    "answer_polish_calls",
    "timed_calls",
    "intact",
    "stop",
    "poi",
)


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()


def field(path: Path, name: str) -> str | None:
    prefix = name + ":"
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith(prefix):
            return line.split(":", 1)[1].strip()
    return None


def require_once(text: str, old: str, label: str) -> None:
    if text.count(old) != 1:
        raise SystemExit(f"{label} matched {text.count(old)} times")


def patch_library(root: Path) -> None:
    path = root / "src/methods/cluster_hopping.rs"
    text = path.read_text()
    search = (root / "src/methods/cluster_search.rs").read_text()
    walled = (
        "    match CallWall::of(cfg) {\n"
        "        CallWall::Open => {\n"
        "            polish_answer_at::<O, true>(objective, ledger, start, tolerance, max_iter)\n"
        "        }\n"
        "        wall => polish_answer_walled_at::<O, true>(\n"
    )
    require_once(search, walled, "walled polish path")
    if "LAST_LEDGER_SPENT" in text:
        return
    anchor = (
        "use rand::Rng;\n"
        "use rand::SeedableRng;\n"
        "use rand::rngs::StdRng;\n"
    )
    require_once(text, anchor, "rng import")
    statics = (
        anchor
        + "\n"
        + "pub static LAST_LEDGER_SPENT: std::sync::atomic::AtomicUsize =\n"
        + "    std::sync::atomic::AtomicUsize::new(0);\n"
        + "pub static POI_TRIGGERS: std::sync::atomic::AtomicUsize =\n"
        + "    std::sync::atomic::AtomicUsize::new(0);\n"
        + "pub static POI_CHARGES: std::sync::atomic::AtomicUsize =\n"
        + "    std::sync::atomic::AtomicUsize::new(0);\n"
    )
    text = text.replace(anchor, statics, 1)
    charge = "        self.spent += 1;\n        true\n"
    require_once(text, charge, "charge increment")
    text = text.replace(
        charge,
        "        self.spent += 1;\n"
        "        LAST_LEDGER_SPENT.store(self.spent, std::sync::atomic::Ordering::Relaxed);\n"
        "        true\n",
        1,
    )
    call = "    let Some((energy, point)) = polish(ledger, state.view()) else {\n        return;\n    };\n"
    require_once(text, call, "polish call")
    text = text.replace(
        call,
        "    let poi_before = ledger.spent();\n"
        "    POI_TRIGGERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);\n"
        "    let polished = polish(ledger, state.view());\n"
        "    POI_CHARGES.fetch_add(\n"
        "        ledger.spent().saturating_sub(poi_before),\n"
        "        std::sync::atomic::Ordering::Relaxed,\n"
        "    );\n"
        "    let Some((energy, point)) = polished else {\n"
        "        return;\n"
        "    };\n",
        1,
    )
    path.write_text(text)


def patch_example(root: Path) -> None:
    path = root / "examples/gfn2_mol_h2h.rs"
    text = path.read_text()
    if "FIRST_HIT_LEDGER" in text:
        return
    anchor = "type ForceEval = Box<dyn FnMut(&[f64]) -> (f64, Vec<f64>) + Send>;\n"
    require_once(text, anchor, "ForceEval")
    text = text.replace(
        anchor,
        "static OBJECTIVE_CALLS: AtomicU64 = AtomicU64::new(0);\n"
        "static FIRST_HIT_LEDGER: AtomicU64 = AtomicU64::new(0);\n"
        "static FIRST_HIT_OBJECTIVE: AtomicU64 = AtomicU64::new(0);\n\n"
        + anchor,
        1,
    )
    old_struct = """struct ForceObjective {
    bounds: Bounds<f64>,
    dim: usize,
    eval: Mutex<ForceEval>,
}

impl ForceObjective {
    fn new(dim: usize, eval: impl FnMut(&[f64]) -> (f64, Vec<f64>) + Send + 'static) -> Self {
        Self {
            bounds: Bounds::new(
                Array1::from_elem(dim, -80.0),
                Array1::from_elem(dim, 80.0),
                0.0,
            ),
            dim,
            eval: Mutex::new(Box::new(eval)),
        }
    }

    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let owned;
        let coordinates: &[f64] = if let Some(slice) = x.as_slice() {
            slice
        } else {
            owned = x.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let (energy, gradient) = (self.eval.lock().expect("engine lock").as_mut())(coordinates);
        if gradient.len() != self.dim || !energy.is_finite() {
            return (f64::NAN, Array1::from_elem(self.dim, f64::NAN));
        }
        (energy, Array1::from_vec(gradient))
    }
}
"""
    require_once(text, old_struct, "ForceObjective")
    new_struct = """struct ForceObjective {
    bounds: Bounds<f64>,
    dim: usize,
    target: Option<f64>,
    eval: Mutex<ForceEval>,
}

impl ForceObjective {
    fn new(
        dim: usize,
        target: Option<f64>,
        eval: impl FnMut(&[f64]) -> (f64, Vec<f64>) + Send + 'static,
    ) -> Self {
        Self {
            bounds: Bounds::new(
                Array1::from_elem(dim, -80.0),
                Array1::from_elem(dim, 80.0),
                0.0,
            ),
            dim,
            target,
            eval: Mutex::new(Box::new(eval)),
        }
    }

    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let owned;
        let coordinates: &[f64] = if let Some(slice) = x.as_slice() {
            slice
        } else {
            owned = x.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let (energy, gradient) = (self.eval.lock().expect("engine lock").as_mut())(coordinates);
        if gradient.len() != self.dim || !energy.is_finite() {
            return (f64::NAN, Array1::from_elem(self.dim, f64::NAN));
        }
        let call = OBJECTIVE_CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        if self
            .target
            .is_some_and(|target| anneal_core::energy_hits(energy, target, 0.0))
        {
            let spent = anneal_core::methods::cluster_hopping::LAST_LEDGER_SPENT
                .load(Ordering::Relaxed) as u64;
            let stored = if spent == 0 { u64::MAX } else { spent };
            let _ = FIRST_HIT_LEDGER.compare_exchange(0, stored, Ordering::Relaxed, Ordering::Relaxed);
            let _ = FIRST_HIT_OBJECTIVE.compare_exchange(0, call, Ordering::Relaxed, Ordering::Relaxed);
        }
        (energy, Array1::from_vec(gradient))
    }
}
"""
    text = text.replace(old_struct, new_struct, 1)
    flag = (
        '    if std::env::var("H2H_POLISH_ON_IMPROVE").ok().as_deref() == Some("1") {\n'
        "        cfg.polish_on_improve = true;\n"
        "    }\n"
    )
    require_once(text, flag, "polish flag")
    literal = f"{TARGET_EV:.15}"
    text = text.replace(
        flag,
        flag + f"    cfg.target_energy = Some({literal});\n",
        1,
    )
    new_call = "    let objective = ForceObjective::new(3 * atmnrs.len(), move |coordinates| {"
    old_call = "    let objective = ForceObjective::new(3 * atmnrs.len(), move |coordinates| {"
    # The original call has no target argument. After the struct edit the
    # call site is still the original line.
    require_once(text, old_call, "objective new")
    text = text.replace(
        old_call,
        "    let objective = ForceObjective::new(3 * atmnrs.len(), cfg.target_energy, move |coordinates| {",
        1,
    )
    budget_line = '    writeln!(meta, "polish_on_improve: {}", cfg.polish_on_improve).ok();\n'
    require_once(text, budget_line, "polish meta")
    text = text.replace(
        budget_line,
        budget_line
        + '    match cfg.target_energy {\n'
        + '        Some(energy) => writeln!(meta, "target_energy_eV: {energy:.12}").ok(),\n'
        + '        None => writeln!(meta, "target_energy_eV: off").ok(),\n'
        + "    };\n",
        1,
    )
    timed = '    writeln!(meta, "timed_calls: {calls_timed}").ok();\n'
    require_once(text, timed, "timed meta")
    text = text.replace(
        timed,
        "    let objective_calls = OBJECTIVE_CALLS.load(Ordering::Relaxed);\n"
        "    let first_hit_ledger = FIRST_HIT_LEDGER.load(Ordering::Relaxed);\n"
        "    let first_hit_objective = FIRST_HIT_OBJECTIVE.load(Ordering::Relaxed);\n"
        "    let poi_triggers = anneal_core::methods::cluster_hopping::POI_TRIGGERS.load(Ordering::Relaxed);\n"
        "    let poi_charges = anneal_core::methods::cluster_hopping::POI_CHARGES.load(Ordering::Relaxed);\n"
        + timed
        + '    writeln!(meta, "objective_calls: {objective_calls}").ok();\n'
        + '    writeln!(meta, "first_hit_ledger: {first_hit_ledger}").ok();\n'
        + '    writeln!(meta, "first_hit_objective: {first_hit_objective}").ok();\n'
        + '    writeln!(meta, "poi_triggers: {poi_triggers}").ok();\n'
        + '    writeln!(meta, "poi_charges: {poi_charges}").ok();\n',
        1,
    )
    hops = '    writeln!(meta, "hops: {}", outcome.hops).ok();\n'
    require_once(text, hops, "hops meta")
    text = text.replace(
        hops,
        hops
        + '    writeln!(meta, "stop: {:?}", outcome.stop).ok();\n'
        + "    for &(spent, energy) in ledger.encounters() {\n"
        + '        writeln!(meta, "encounter: {spent} {energy:.12}").ok();\n'
        + "    }\n"
        + "    for &(hop, spent, basins, energy) in &outcome.improvements {\n"
        + '        writeln!(meta, "improvement: {hop} {spent} {basins} {energy:.12}").ok();\n'
        + "    }\n",
        1,
    )
    path.write_text(text)
    del new_call


def ensure_worktree(path: Path) -> None:
    if (path / "Cargo.toml").is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        ["git", "worktree", "add", "--detach", str(path), ENGINE],
        cwd=REPO,
    )


def build(root: Path, target: Path, jobs: str) -> Path:
    patch_library(root)
    patch_example(root)
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(target)
    env["CARGO_BUILD_JOBS"] = jobs
    env["RUSTUP_TOOLCHAIN"] = "1.88.0"
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--features",
            FEATURES,
            "--example",
            "gfn2_mol_h2h",
        ],
        cwd=root,
        env=env,
        check=True,
    )
    binary = target / "release" / "examples" / "gfn2_mol_h2h"
    if not binary.is_file():
        raise SystemExit(f"missing binary {binary}")
    return binary


def load_rows(path: Path) -> dict[int, dict[str, str]]:
    if not path.is_file():
        return {}
    with path.open(newline="") as handle:
        return {int(row["seed"]): row for row in csv.DictReader(handle)}


def write_rows(path: Path, rows: dict[int, dict[str, str]]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for seed in sorted(rows):
            writer.writerow(rows[seed])
    temporary.replace(path)


def row_from_run(
    meta: Path,
    seed: int,
    cpu_s: float,
    harness: str,
    poi: str,
) -> dict[str, str]:
    best_ev = float(field(meta, "objective_best_eV") or "nan")
    intact = field(meta, "best_intact") == "true"
    ledger = int(field(meta, "first_hit_ledger") or "0")
    objective = int(field(meta, "first_hit_objective") or "0")
    charged = int(field(meta, "energy_calls") or "0")
    energy_hit = energy_hits(best_ev, TARGET_EV, 0.0)
    hit = intact and energy_hit and ledger > 0 and ledger != 2**64 - 1
    calls = ledger if hit else MISS_CALLS
    best_eh = best_ev / AUTOEV
    return {
        "seed": str(seed),
        "hit": "1" if hit else "0",
        "calls_to_hit": str(calls),
        "charged": str(charged),
        "polish_calls": field(meta, "poi_charges") or "0",
        "triggers": field(meta, "poi_triggers") or "0",
        "best_Eh": f"{best_eh:.12f}",
        "best_eV": f"{best_ev:.10f}",
        "wall_s": field(meta, "wall_s") or "nan",
        "cpu_s": f"{cpu_s:.6f}",
        "engine_sha": ENGINE_SHORT,
        "harness_sha": harness,
        "config_sha256": field(meta, "config_sha256") or "",
        "first_hit_objective": str(objective),
        "objective_calls": field(meta, "objective_calls") or "",
        "answer_polish_calls": field(meta, "polish_calls") or "",
        "timed_calls": field(meta, "timed_calls") or "",
        "intact": "true" if intact else "false",
        "stop": field(meta, "stop") or "",
        "poi": poi,
    }


def run_seed(
    binary: Path,
    engine_so: Path,
    lib_dir: Path,
    seed: int,
    runs: Path,
    harness: str,
    tree: str,
    poi_on: bool,
) -> dict[str, str]:
    rundir = runs / str(seed)
    if rundir.exists():
        shutil.rmtree(rundir)
    rundir.mkdir(parents=True)
    env = os.environ.copy()
    env["RGPOT_XTB_ENGINE"] = str(engine_so)
    env["LD_LIBRARY_PATH"] = str(lib_dir) + (
        ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
    )
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["RAYON_NUM_THREADS"] = "1"
    env["ANNEAL_SOURCE_COMMIT"] = ENGINE
    env["ANNEAL_SOURCE_TREE"] = tree
    if poi_on:
        env["H2H_POLISH_ON_IMPROVE"] = "1"
    else:
        env.pop("H2H_POLISH_ON_IMPROVE", None)
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    with (rundir / "stdout.txt").open("w") as stdout, (rundir / "stderr.txt").open("w") as stderr:
        completed = subprocess.run(
            [
                "taskset",
                "-c",
                "0",
                str(binary),
                "nh3-8",
                str(BUDGET),
                str(seed),
                str(rundir),
            ],
            cwd=REPO,
            env=env,
            stdout=stdout,
            stderr=stderr,
        )
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    meta = rundir / "run.txt"
    if completed.returncode != 0 or not meta.is_file() or field(meta, "wall_s") is None:
        raise SystemExit(f"seed {seed} exited {completed.returncode}")
    return row_from_run(meta, seed, cpu_s, harness, "1" if poi_on else "0")


def required_path(value: Path | None, env_name: str) -> Path:
    if value is not None:
        return value
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        raise SystemExit(f"set {env_name} or pass the matching argument")
    return Path(raw)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine-src", type=Path, default=None)
    parser.add_argument("--target-dir", type=Path, default=None)
    parser.add_argument("--engine-so", type=Path, default=None)
    parser.add_argument("--lib-dir", type=Path, default=None)
    parser.add_argument("--jobs", default=os.environ.get("CARGO_BUILD_JOBS", "4"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(2000, 2012)))
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--flag-off", action="store_true")
    args = parser.parse_args()
    args.engine_src = required_path(args.engine_src, "NH3_ENGINE_SRC")
    args.target_dir = required_path(args.target_dir, "NH3_TARGET_DIR")
    args.engine_so = required_path(args.engine_so, "NH3_ENGINE_SO")
    args.lib_dir = required_path(args.lib_dir, "NH3_LIB_DIR")
    if not args.engine_so.is_file():
        raise SystemExit("missing xtb engine library")
    ensure_worktree(args.engine_src)
    head = git(args.engine_src, "rev-parse", "HEAD")
    if head != ENGINE:
        raise SystemExit(f"engine worktree HEAD {head} is not {ENGINE}")
    binary = args.binary.resolve() if args.binary else build(args.engine_src, args.target_dir, args.jobs)
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    print(f"binary {binary} sha256 {digest}", flush=True)
    if args.prepare_only:
        return
    harness = git(REPO, "rev-parse", "HEAD")[:8]
    tree = git(REPO, "rev-parse", f"{ENGINE}^{{tree}}")
    rows_path = HERE / "results.csv"
    rows = load_rows(rows_path)
    runs = HERE / "runs"
    runs.mkdir(exist_ok=True)
    poi_on = not args.flag_off
    for seed in args.seeds:
        if seed in rows and rows[seed].get("poi") == ("1" if poi_on else "0"):
            print(f"seed {seed}: already recorded", flush=True)
            continue
        print(f"seed {seed}: start poi={int(poi_on)}", flush=True)
        rows[seed] = run_seed(
            binary,
            args.engine_so,
            args.lib_dir,
            seed,
            runs,
            harness,
            tree,
            poi_on,
        )
        write_rows(rows_path, rows)
        row = rows[seed]
        print(
            f"seed {seed}: hit {row['hit']} calls_to_hit {row['calls_to_hit']} "
            f"charged {row['charged']} triggers {row['triggers']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
