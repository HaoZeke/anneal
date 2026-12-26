# Cluster Search

Install the package, then run a 38-point Lennard-Jones search with the measured configuration.

``` bash
pip install anneal
```

``` python
import numpy as np
from anneal import Config, cluster_search

def lj(x):
    p = x.reshape(-1, 3)
    d = p[:, None] - p
    r2 = (d * d).sum(-1)
    iu = np.triu_indices(len(p), 1)
    inv6 = (1.0 / r2[iu]) ** 3
    return float(4.0 * np.sum(inv6 * inv6 - inv6))

def lj_g(x):
    p = x.reshape(-1, 3)
    d = p[:, None] - p
    r2 = (d * d).sum(-1)
    np.fill_diagonal(r2, np.inf)
    inv2 = 1.0 / r2
    inv6 = inv2 ** 3
    c = 24.0 * inv2 * (2.0 * inv6 * inv6 - inv6)
    return np.einsum("ij,ijk->ik", c, d).ravel()

cfg = Config.recommended(38)
out = cluster_search(lj, lj_g, cfg.n_points, 4000, seed=0, recommended=True)
print(out["hops"], round(out["best_energy"], 3), len(out["best"]))
# derived=True selects Config.derived(n). ras=True is residual archive search.
# communicating=True selects Config.communicating(n).
# species and sigmas add a diameter-aware swap. rigid=True is a 6N chart.
```

A binary cluster passes one species label and one diameter per atom. `sigmas` must be the same length as `species`. `target` ends the search when a recorded energy reaches it. A wide diameter ratio also draws one unlike pair on a side generator and keeps the exchange only when the quench is downhill. The microcanonical step and the inner-outer exchange still run.

``` python
binary = cluster_search(
    lj, lj_g, 13, 6000, seed=0, recommended=True,
    species=[1] * 6 + [2] * 7,
    sigmas=[1.0] * 6 + [1.3] * 7,
)
```

A rigid chart uses centre and Rodrigues coordinates. `n` is the number of bodies. `layout="block"` stores every centre, then every rotation. `layout="interleaved"` is centre then rotation vector per body, with the same rotation vectors as the block. The orientation step turns every body and leaves the centres where they are. On a chart of more than ten bodies the acceptance factor stays at 4. Its orientation amplitude is scaled toward an acceptance ratio of one half. A ten-body chart may still climb to 24 and does not scale the amplitude. The rigid quench is the same L-BFGS descent as a Cartesian quench. It returns when the energy crosses the run target. A rigid record accepts the root-mean-square force. The chain keeps the eight lowest distinct minima of its quenched start, accepted quenches and lowest recorded minimum. Each stall follows 1000 hops with no new lowest minimum. At each stall the walker moves to the lowest kept minimum that is neither its own nor one of the last four stall destinations. When no kept minimum qualifies, the walker stays put. Nothing is drawn, the run target is not read, and the lowest minimum is kept. Preset temperature, screen length, relax length, and record gradient are unchanged.

`energy` and `gradient` are the caller's. The square below only exercises the call. It is not a water model.

``` python
def energy(x):
    x = np.asarray(x, dtype=float)
    return float(np.dot(x, x))

def gradient(x):
    return 2.0 * np.asarray(x, dtype=float)

water = cluster_search(
    energy, gradient, 10, 40, seed=0, recommended=True,
    rigid=True, layout="block", target=-391.0216842125,
)
```

A caller body frame is a different chart. `water_sites` is the O, H, H positions of one rigid water, and `n` counts molecules. The state is centres then exponential-map rotations. The preset is `Config.communicating_tip4p`, `Config.recommended_tip4p`, or `Config.for_tip4p`. It needs a start and does not combine with `rigid`, `species`, `sigmas`, `ras`, `derived`, or `length_scale`.

``` python
sites = np.array(
    [[0.0, 0.0, -0.0656], [0.0, 0.757, 0.5205], [0.0, -0.757, 0.5205]]
)
start = np.concatenate([np.zeros(3 * 4), np.full(3 * 4, 0.1)])
placed = cluster_search(
    energy, gradient, 4, 40, seed=0, recommended=True,
    start=start, water_sites=sites,
)
```

A design box is [box search](box-search.md), not this page.

The Rust `Config` also takes a per-element call floor, a stall branch, and a stall-source rule. They are off by default and are described under [cluster search options](../reference/presets-and-advanced.md).

Molecular clusters with declared rigid groups use `groups`, `local_step` (`lbfgs`, `tric`, or `auto`), `ring_moves`, `hold_stereocentres`, and `measured_energy_scale`. See [presets and advanced drivers](../reference/presets-and-advanced.md). To check a finished energy against a reference with the shared one-sided cluster tolerance, use `energy_hits(energy, target, tol=SEARCH_HIT_TOL)`.

A force-call cap or a target hit should raise `BaseException` rather than `Exception`. The search then returns at once with the best geometry found. A binary chart, a rigid chart, and a water-site chart do the same.

## Where the budget went

The result of `cluster_search` carries `ledger`, a dict of counts. One charge is one oracle evaluation. An energy and a gradient returned together count as one charge. A separate energy call and a separate gradient call are two. `spent` equals the sum of the named counters `screen`, `full`, `check`, `closure`, `quench`, `settle`, `lattice`, `reoccupy` and `probe`.

``` python
split = out["ledger"]
print(split["spent"], split["screen"], split["full"], split["check"])
print(split["closure"], split["quench"], split["settle"])
print(split["lattice"], split["reoccupy"], split["probe"])
print(split["probe_unbacked"], split["callbacks"], split["split_extras"])
print(split["quenches"], split["converged"], split["capped"])
print(split["branch_draws"], split["branch_spent"])
```

- `spent` is every evaluation the search charged. It equals `screen` + `full` + `check` + `closure` + `quench` + `settle` + `lattice` + `reoccupy` + `probe`.
- `screen`, `full` and `check` are screening passes, full relaxations and confirming convergence.
- `closure` is an energy and a gradient returned together outside those three counters.
- `quench`, `settle`, `lattice`, `reoccupy` and `probe` are the other named charges.
- `callbacks` counts raw Python callbacks. `split_extras` counts evaluations that returned energy and gradient together. `probe` is one charge per callback the orientation probe made. `probe_unbacked` is the probe charges that had no callback. An early return charges only the callbacks that ran, so `probe_unbacked` is zero for that probe. Each is counted on its own. `callbacks` plus the internal charges plus `probe_unbacked` equals `spent` plus `split_extras`.
- `quenches` is the number of relaxations run. It equals `converged` plus `capped`: the relaxations that reached a small gradient and those that stopped at their step cap.
- `screened_out` counts the trials the screening pass dropped before a full relaxation. `returned` counts the trials abandoned because their partial relaxation was going home, back to the basin the hop left.
- `branch_draws` counts fresh-start branches actually run by `branch_on_stall`. `branch_spent` is the charged evaluations spent inside those branches. Both stay zero when the resolved configuration disables that path.
- `overlap_rejected` counts line-search geometries inside a relaxation that were closer than the overlap rule. Each was refused before the potential was called, so it is not in `spent`.
- `basins` is the number of distinct basins registered.

## Direct quantum-chemistry profiles

`molecular_cluster` evaluates (H2O)m with GFN2-xTB. It opens `libxtb_engine.so` from `RGPOT_XTB_ENGINE`, or `./libxtb_engine.so` when that variable is unset. The arguments are the number of molecules, the call budget and the number of seeds. A fourth token is a comma-separated option list. `comm` or `communicating` turns on the communicating channel. The example does not read an engine name, `POTENTIAL_CONFIG` or `POTENTIAL_LIBRARY`.

``` bash
RGPOT_XTB_ENGINE=/path/to/libxtb_engine.so \
cargo run --locked --release \
  --features rgpot-ex,featomic,bank-rpc \
  --example molecular_cluster -- 6 1200 8
```

The handle lives in `examples/common/rgpot_eindir.rs`. `slab_adsorption` is a separate example. It evaluates a slab with the CuH2 library `librgpot_cuh2.so`, from `RGPOT_CUH2_LIBRARY` or from `./librgpot_cuh2.so`.
