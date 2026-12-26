# Find a water cluster minimum

In this tutorial you run the rigid basin-hopping search on twelve water molecules. The water model is the transferable intermolecular potential with four points (TIP4P). You read its summary, plot its trace, and check the result against the published minimum.

To run the search and plot its trace you need Rust 1.89 or newer, a C compiler and CMake, which this crate requires, and Python with matplotlib. Everything runs from the repository root.

## Build the driver

`examples/h2h_seed` runs one seed of one search and writes its results. Build it in release mode.

``` bash
cargo build --release --locked --example h2h_seed
```

Cargo puts the binary in the target directory that `.cargo/config.toml` names, so the next step runs it through `cargo run`.

## Run one search

Run twelve molecules on seed 100 with 500,000 calls into the potential. The fifth argument to the driver, `100`, is the seed. `recommended` picks `Config::recommended_tip4p`. The `-` says not to stop early. The last argument is the prefix of the output files.

``` bash
cargo run --release --locked --example h2h_seed -- tip4p 12 0 500000 100 recommended - tip4p_n12_s100
```

The run prints one summary. The fixed lines are `system`, `n`, `rho`, `seed`, `arm`, `budget`, `calls`, `charged`, `lowest`, `geometry_energy`, `best`, `hops`, `basins`, and `visits`. It then prints `wall_seconds`, `pot_s`, `outside_s`, one line per arm, and an `h2h_row`. `wall_seconds`, `pot_s`, and `outside_s` depend on the machine. On a fixed seed and build, `h2h_seed` repeats the search counters, the trace, and `lowest`; see `bench/generic-alloy/trace-identity.txt` for tip4p trace hashes pinned across builds. `geometry_energy` is a GMIN-style recheck on the written O, H, H sites and can differ slightly from `lowest` even on one run (`docs/orgmode/reference/rigid-water-moves.org`).

`lowest` is the lowest energy in kJ/mol over the budget. The Cambridge Cluster Database header is -492.9082357122 kJ/mol for twelve TIP4P molecules (`scripts/tip4p_h2h/run_water_gmin.py`, `bench/water-gmin/verify.csv`). A hit is within 0.001 kJ/mol of that value. Read the trace for whether this seed hit. The summary above is not a record of one run.

## Read the trace

The run also wrote two files.

`tip4p_n12_s100.trace.csv`  
one row per new lowest energy, with the call at which it appeared.

`tip4p_n12_s100.xyz`  
the lowest geometry, as O, H and H per molecule.

Plot the trace against the Cambridge value. Save this as `plot_trace.py` and run it.

``` python
import csv

import matplotlib.pyplot as plt

cambridge = -492.9082357122
calls, gap = [], []
with open("tip4p_n12_s100.trace.csv") as f:
    for row in csv.DictReader(f):
        calls.append(int(row["calls"]))
        gap.append(float(row["energy"]) - cambridge)

hits = [c for c, g in zip(calls, gap) if g <= 0.001]
print("first hit:", hits[0] if hits else "none")
print(f"last new lowest: call {calls[-1]}, {gap[-1]:.6f} above")

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.step(calls + [500000], gap + [gap[-1]], where="post")
ax.axhline(0.001, color="black", lw=0.8, ls="--", label="Cambridge value plus 0.001")
ax.set_xscale("log")
ax.set_yscale("symlog", linthresh=0.001)
ax.set_ylim(bottom=-0.002)
ax.set_xlabel("calls")
ax.set_ylabel("lowest energy minus Cambridge, kJ/mol")
ax.legend()
fig.tight_layout()
fig.savefig("tip4p_n12_s100.png", dpi=150)
```

The script prints the first call that reached the hit level, or `none`, and the last new lowest energy. The plot carries the last value on to the end of the budget. The trace file from the command above is the input. It is not stored in the repository.

[Hydrogen-bond cycle reversal](../explanation/water-cycle-reversal.md) describes the moves and the cycle reversal.

## What you did

You ran the TIP4P search on one seed, read its summary, and plotted its trace against the Cambridge value.

## Next steps

- [Turn hydrogen-bond cycle reversal off](../howto/tip4p-cycle-reversal.md) shows how to switch one move off and count what each move did.
- [Hydrogen-bond cycle reversal](../explanation/water-cycle-reversal.md) explains the moves the search makes and what the cycle reversal changes.
- [Rigid water moves](../reference/rigid-water-moves.md) lists the moves, their settings and the driver's outputs.
