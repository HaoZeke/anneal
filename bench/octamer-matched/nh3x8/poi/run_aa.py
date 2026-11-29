#!/usr/bin/env python3
"""Flag-off A/A for the NH3 octamer, seeds 2000 and 2001, ABBA order.

A is ade36267. B is b35601b7 with H2H_POLISH_ON_IMPROVE unset. Both
binaries get the same ledger snapshot in Ledger::charge and the same
objective counter, and both install the harness target on
cfg.target_energy. The polish-on-improve call site is left unchanged.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import resource
import shutil
import subprocess
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
from target_tol import energy_hits  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
CAMPAIGN = HERE.parent / "run_campaign.py"

spec = importlib.util.spec_from_file_location("nh3_campaign", CAMPAIGN)
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)

BUDGET = campaign.BUDGET
MISS_CALLS = campaign.MISS_CALLS
TARGET_EV = campaign.TARGET_EV
AUTOEV = campaign.AUTOEV
FEATURES = campaign.FEATURES
TARGET_LITERAL = f"{TARGET_EV:.15}"

A_SHA = "ade362677c8dcca837b7ef58a6b4f38430bea829"
B_SHA = "b35601b7b7b2325c28f20ac604d267965cd64648"
ENGINES = {"A": A_SHA, "B": B_SHA}
ORDER = ("A", "B", "B", "A")
SEEDS = (2000, 2001)

FIELDS = (
    "engine",
    "seed",
    "slot",
    "hit",
    "calls_to_hit",
    "total_calls",
    "polish_calls",
    "best_eV",
    "best_Eh",
    "best_bits",
    "cpu_s",
    "wall_s",
    "config_sha256",
)


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()


def field(path: Path, name: str) -> str | None:
    prefix = name + ":"
    for line in path.read_text().splitlines():
        if line.startswith(prefix):
            return line[len(prefix) :].strip()
    return None


def require_once(text: str, old: str, label: str) -> None:
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"{label} matched {count} times")


def patch_library(root: Path) -> None:
    path = root / "src/methods/cluster_hopping.rs"
    text = path.read_text()
    if "LAST_LEDGER_SPENT" in text:
        return
    anchor = (
        "use rand::Rng;\n"
        "use rand::SeedableRng;\n"
        "use rand::rngs::StdRng;\n"
    )
    require_once(text, anchor, f"{root} rng import")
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
    require_once(text, charge, f"{root} charge increment")
    text = text.replace(
        charge,
        "        self.spent += 1;\n"
        "        LAST_LEDGER_SPENT.store(self.spent, std::sync::atomic::Ordering::Relaxed);\n"
        "        true\n",
        1,
    )
    path.write_text(text)


def patch_example(root: Path) -> None:
    path = root / "examples/gfn2_mol_h2h.rs"
    text = path.read_text()
    if "FIRST_HIT_LEDGER" in text:
        return
    anchor = "type ForceEval = Box<dyn FnMut(&[f64]) -> (f64, Vec<f64>) + Send>;\n"
    require_once(text, anchor, f"{root} ForceEval")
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
    require_once(text, old_struct, f"{root} ForceObjective")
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
    plain = "    let cfg = Config::recommended_molecular(built.species.clone(), built.groups.clone(), 1.0);\n"
    target_line = f"    cfg.target_energy = Some({TARGET_LITERAL});\n"
    if flag in text:
        require_once(text, flag, f"{root} polish flag")
        text = text.replace(flag, flag + target_line, 1)
    else:
        require_once(text, plain, f"{root} recommended_molecular")
        text = text.replace(plain, plain.replace("let cfg =", "let mut cfg =", 1) + target_line, 1)
    old_call = "    let objective = ForceObjective::new(3 * atmnrs.len(), move |coordinates| {"
    require_once(text, old_call, f"{root} objective new")
    text = text.replace(
        old_call,
        "    let objective = ForceObjective::new(3 * atmnrs.len(), cfg.target_energy, move |coordinates| {",
        1,
    )
    budget_line = '    writeln!(meta, "budget: {budget}").ok();\n'
    require_once(text, budget_line, f"{root} budget meta")
    text = text.replace(
        budget_line,
        budget_line
        + "    match cfg.target_energy {\n"
        + '        Some(energy) => writeln!(meta, "target_energy_eV: {energy:.12}").ok(),\n'
        + '        None => writeln!(meta, "target_energy_eV: off").ok(),\n'
        + "    };\n",
        1,
    )
    timed = '    writeln!(meta, "timed_calls: {calls_timed}").ok();\n'
    require_once(text, timed, f"{root} timed meta")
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
    require_once(text, hops, f"{root} hops meta")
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
    best = '    writeln!(meta, "objective_best_eV: {:.10}", outcome.best).ok();\n'
    require_once(text, best, f"{root} best meta")
    text = text.replace(
        best,
        best + '    writeln!(meta, "objective_best_bits: {:016x}", outcome.best.to_bits()).ok();\n',
        1,
    )
    path.write_text(text)


def ensure_worktree(path: Path, sha: str) -> None:
    if (path / "Cargo.toml").is_file():
        head = git(path, "rev-parse", "HEAD")
        if head != sha:
            raise SystemExit(f"{path} HEAD {head} is not {sha}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["git", "worktree", "add", "--detach", str(path), sha], cwd=REPO)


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


def row_from_run(meta: Path, engine: str, seed: int, slot: int, cpu_s: float) -> dict[str, str]:
    best_ev = float(field(meta, "objective_best_eV") or "nan")
    intact = field(meta, "best_intact") == "true"
    ledger = int(field(meta, "first_hit_ledger") or "0")
    charged = int(field(meta, "energy_calls") or "0")
    hit = intact and energy_hits(best_ev, TARGET_EV, 0.0) and ledger > 0 and ledger != 2**64 - 1
    bits = field(meta, "objective_best_bits") or ""
    return {
        "engine": engine,
        "seed": str(seed),
        "slot": str(slot),
        "hit": "1" if hit else "0",
        "calls_to_hit": str(ledger if hit else MISS_CALLS),
        "total_calls": str(charged),
        "polish_calls": field(meta, "polish_calls") or "",
        "best_eV": field(meta, "objective_best_eV") or "",
        "best_Eh": f"{best_ev / AUTOEV:.12f}",
        "best_bits": bits,
        "cpu_s": f"{cpu_s:.6f}",
        "wall_s": field(meta, "wall_s") or "",
        "config_sha256": field(meta, "config_sha256") or "",
    }


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\r\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    temporary.replace(path)


def run_slot(
    binary: Path,
    engine: str,
    sha: str,
    seed: int,
    slot: int,
    rundir: Path,
    engine_so: Path,
    lib_dir: Path,
    tree: str,
) -> dict[str, str]:
    meta = rundir / "run.txt"
    if meta.is_file() and field(meta, "wall_s"):
        print(f"{engine} seed {seed} slot {slot}: already recorded", flush=True)
        return row_from_run(meta, engine, seed, slot, float(field(meta, "wall_s") or "nan"))
    if rundir.exists():
        shutil.rmtree(rundir)
    rundir.mkdir(parents=True)
    env = os.environ.copy()
    env.pop("H2H_POLISH_ON_IMPROVE", None)
    env["RGPOT_XTB_ENGINE"] = str(engine_so)
    env["LD_LIBRARY_PATH"] = str(lib_dir) + (
        ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
    )
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["RAYON_NUM_THREADS"] = "1"
    env["ANNEAL_SOURCE_COMMIT"] = sha
    env["ANNEAL_SOURCE_TREE"] = tree
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    with (rundir / "stdout.txt").open("w") as stdout, (rundir / "stderr.txt").open("w") as stderr:
        completed = subprocess.run(
            ["taskset", "-c", "0", str(binary), "nh3-8", str(BUDGET), str(seed), str(rundir)],
            cwd=REPO,
            env=env,
            stdout=stdout,
            stderr=stderr,
        )
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_s = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    if completed.returncode != 0 or not meta.is_file() or field(meta, "wall_s") is None:
        raise SystemExit(f"{engine} seed {seed} slot {slot} exited {completed.returncode}")
    row = row_from_run(meta, engine, seed, slot, cpu_s)
    print(
        f"{engine} seed {seed} slot {slot}: hit {row['hit']} calls_to_hit {row['calls_to_hit']} "
        f"total {row['total_calls']} polish {row['polish_calls']} bits {row['best_bits']}",
        flush=True,
    )
    return row


def identical(rows: list[dict[str, str]]) -> None:
    keys = ("hit", "calls_to_hit", "total_calls", "polish_calls", "best_eV", "best_bits", "config_sha256")
    for seed in SEEDS:
        group = [row for row in rows if int(row["seed"]) == seed]
        if len(group) != 4:
            print(f"seed {seed}: incomplete {len(group)}", flush=True)
            continue
        same = all(tuple(row[key] for key in keys) == tuple(group[0][key] for key in keys) for row in group)
        print(
            f"seed {seed}: {'BIT_IDENTICAL' if same else 'NOT_BIT_IDENTICAL'} "
            + " ".join(f"{row['engine']}{row['slot']}={row['best_bits']}" for row in group),
            flush=True,
        )


def required_path(value: Path | None, env_name: str) -> Path:
    if value is not None:
        return value
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        raise SystemExit(f"set {env_name} or pass the matching argument")
    return Path(raw)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", default=os.environ.get("CARGO_BUILD_JOBS", "4"))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--engine-so", type=Path, default=None)
    parser.add_argument("--lib-dir", type=Path, default=None)
    parser.add_argument("--engine-a", type=Path, default=None)
    parser.add_argument("--engine-b", type=Path, default=None)
    parser.add_argument("--target-a", type=Path, default=None)
    parser.add_argument("--target-b", type=Path, default=None)
    args = parser.parse_args()
    if TARGET_LITERAL != "-965.208734903136":
        raise SystemExit(f"target literal {TARGET_LITERAL}")
    engine_so = required_path(args.engine_so, "NH3_ENGINE_SO")
    lib_dir = required_path(args.lib_dir, "NH3_LIB_DIR")
    roots = {
        "A": required_path(args.engine_a, "NH3_ENGINE_A"),
        "B": required_path(args.engine_b, "NH3_ENGINE_B"),
    }
    targets = {
        "A": required_path(args.target_a, "NH3_TARGET_A"),
        "B": required_path(args.target_b, "NH3_TARGET_B"),
    }
    if not engine_so.is_file():
        raise SystemExit("missing xtb engine library")
    trees = {}
    binaries = {}
    for name, sha in ENGINES.items():
        root = roots[name]
        target = targets[name]
        ensure_worktree(root, sha)
        trees[name] = git(REPO, "rev-parse", f"{sha}^{{tree}}")
        binary = build(root, target, args.jobs)
        digest = hashlib.sha256(binary.read_bytes()).hexdigest()
        print(f"binary {name} {binary} sha256 {digest}", flush=True)
        binaries[name] = binary
    if args.prepare_only:
        return
    rows_path = HERE / "aa-flag-off.csv"
    runs = HERE / "aa-runs"
    rows: list[dict[str, str]] = []
    for seed in SEEDS:
        for slot, name in enumerate(ORDER, start=1):
            rundir = runs / name / str(seed) / f"slot{slot}"
            row = run_slot(
                binaries[name],
                name,
                ENGINES[name],
                seed,
                slot,
                rundir,
                engine_so,
                lib_dir,
                trees[name],
            )
            rows.append(row)
            write_rows(rows_path, rows)
    identical(rows)


if __name__ == "__main__":
    main()
