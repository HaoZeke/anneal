# Run the single-seed panel examples

Each example below runs one seed of the cluster search and prints one result line. A panel is a set of such runs over systems and seeds, scored against a reference energy. A hit is `energy_hits` of the recorded energy against the reference, with tolerance `DEFAULT_HIT_TOL` (1e-3) unless the example names another window. `gfn2_water_h2h` and `gfn2_water_crest_driver` score a hit at tolerance 0.0.

## Lennard-Jones and gold clusters

`ase_panel` runs one seed of `Config::for_cluster` or `Config::recommended`.

``` bash
cargo run --release --example ase_panel -- <system> <budget> <seed> [for_cluster|recommended] [wall_cap_s]
```

`system` is `lj38`, `lj55`, `lj98`, `lj104`, `lj150` or `au55`. Lennard-Jones uses `PairPotential::lennard_jones`. `lj38` through `lj150` use `Config::for_cluster` or `Config::recommended`. Gold uses `Gupta::copper_gold` and `Config::for_cluster_with_scales` or `Config::recommended_with_scales` at that pair's length and well depth. `for_cluster` is the plain basin hop and `recommended` is the default preset. The optional wall cap, in seconds, stops the walk.

The run prints one line with `system`, `arm`, `seed`, `budget`, `hit`, `best`, `first_calls`, `charged`, `wall_s`, `inside_s`, `outside_s`, `reference`, `tol` and `stop`. `hit` is 1 when the best energy is at or below `reference` plus `tol`, and `first_calls` is then the charged call that first reached it, or `-`. `stop` is `hit`, `budget` or `wall`. `inside_s` is the time inside the potential and `outside_s` is the rest of the wall time.

## Morse clusters

`ase_nonlj` does the same on the Cambridge Morse clusters.

``` bash
cargo run --release --example ase_nonlj -- run <system> <budget> <seed> [for_cluster|recommended] [wall_cap_s]
cargo run --release --example ase_nonlj -- eval <system> <seed>
```

`system` is one of `m38r3`, `m38r6`, `m38r10`, `m38r14`, `m55r3`, `m55r6`, `m55r10`, `m55r14`, `m75r6`, `m75r14`, `m80r6` and `m80r14`: the size, then the range `rho`. Both presets scale lengths by `PairKind::length_scale`, so the steps, the neighbour cutoffs and the starting sphere match the Morse pair minimum at 1. `run` prints the same line as `ase_panel`. `eval` prints the energy, coordinates and gradient of the seed's start and exits.

## GFN2 silicon and carbon clusters

The GFN2 examples below need the `rgpot-ex` feature and an xtb engine library, which this repository does not bundle.

`gfn2_covalent_h2h` runs one seed on a GFN2-xTB cluster of silicon or carbon. `RGPOT_XTB_ENGINE` names the engine library.

``` bash
RGPOT_XTB_ENGINE=/path/to/libxtb_engine.so \
cargo run --release --features rgpot-ex --example gfn2_covalent_h2h -- \
  <si10|si13|si20|c10|c20> <seed> <budget> [target_eV] [best.xyz]
```

The energy and gradient are in eV and A. Silicon clusters have a vanishing gap, so set `RGPOT_XTB_ETEMP` to the electronic temperature the SCC needs. Every call starts from a fresh self-consistent-charge solution. The search uses scales from the potential's own dimer, and the dimer probe is charged to the same ledger. It sets `call_floor` to 0.90 A and `call_floor_elements` for the cluster's element, so a pair at or inside 1.55 A for Si-Si, or 1.06 for C-C, is opened before the objective sees it. A hit is a recorded energy at or below `target_eV` plus 1e-3 eV.

- `H2H_WALL_S` closes the ledger that many seconds after the start, and the search returns its best so far. `charged` is then the number of calls made before it closed.
- `H2H_START_ONLY=1` writes the start geometry to the `best.xyz` path and exits, so another code can be given the same geometry.

The program prints a CSV header and one row: `system`, `code`, `seed`, `budget`, `hit`, `evals_to_hit`, `charged`, `probe_calls`, `wall_s`, `best_eV`, `pot_s`, `outside_s`, `pot_per_eval_s`, `outside_per_eval_s`, `scc_rejected`, `geometry_rejected`.

## GFN2 water clusters

`gfn2_water_h2h` runs one (H2O)m seed on the same engine.

``` bash
cargo run --release --features rgpot-ex --example gfn2_water_h2h -- \
  <m_molecules> <budget> <seed> <outdir> [target_energy]
```

`target_energy`, or `H2O_TARGET_EV` when the argument is omitted, is an optional stop in eV. The objective is the GFN2 handle plus the O-H wall of the hexamer driver, which is zero inside 1.15 A. `run.txt` in `outdir` reports `objective_calls` and `first_hit_call`, the first call that reached the target at tolerance 0.0, or `none`. `H2H_START_ONLY=1` writes the start and exits before any energy call, and `H2H_START_XYZ` names a geometry to start from instead.

`gfn2_water_crest_driver` serves that water objective to `xtb --driver` through a Unix socket. The driver refuses pairs inside its overlap separation, which is not the search call floor of 0.90 A. A failed SCC is still a failed call.

``` bash
cargo build --release --features rgpot-ex --example gfn2_water_crest_driver
driver=target/release/examples/gfn2_water_crest_driver
$driver serve <socket> <rundir> <m_molecules> <budget> <target_eV>
$driver call <socket>
$driver stop <socket>
```

`serve` keeps one GFN2 handle and counts every request as one energy and gradient call. It writes `<rundir>/stop` after the call that reaches the target at tolerance 0.0 or spends the budget, and refuses every later request. `call` is the program xtb runs for `--driver`, and `stop` ends the server and writes `<rundir>/driver.txt` and `<rundir>/best.xyz`.
