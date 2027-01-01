# Presets and Advanced Drivers

## Rust cluster presets

Each listed constructor is `anneal_core::methods::cluster_hopping::Config`. The block under the constructor is the example `cargo test --doc` runs.

`recommended(n)`  
LeanBurst at every size, a 1000-step quench, and one lattice-site exchange. The lattice exchange is `energy_lattice`. It also turns on the generic packing probe for atomic, non-rigid, non-frozen searches. The probe is offered at hop 36 of the walk (`packing_deferral` of four, times nine), not before it, and its calls are charged to the budget.

``` rust
use anneal_core::methods::cluster_hopping::Config;
let cfg = Config::recommended(13);
assert_eq!(cfg.n_points, 13);
assert_eq!(cfg.relax_steps, 1000);
assert!(cfg.energy_lattice);
```

`recommended_for_pair(n, kind)`  
`recommended` in the pair's own length, at energy scale 1. Lennard-Jones is the same preset. Morse moves every length onto its pair minimum.

`recommended_adaptive(n)`  
`recommended` with the opt-in population search. `adaptive_search` adds a return move and follows the acceptance rate. `stream_hold` keeps the opening calls on the single-chain proposal stream.

``` rust
use anneal_core::methods::cluster_hopping::Config;
use anneal_core::potentials::PairKind;
let lj = Config::recommended_for_pair(13, PairKind::LennardJones);
assert_eq!(lj.length_scale, Config::recommended(13).length_scale);
```

`recommended_with_scales(n, length, energy)`  
the same preset in declared units.

``` rust
use anneal_core::methods::cluster_hopping::Config;
let cfg = Config::recommended_with_scales(13, 1.0, 2.0);
assert_eq!((cfg.length_scale, cfg.energy_scale), (1.0, 2.0));
assert_eq!(cfg.relax_steps, 1000);
```

`communicating(n)`  
orbit completion, Thompson allocation, the return screen, and Recognition.

``` rust
use anneal_core::methods::cluster_hopping::Config;
let cfg = Config::communicating(38);
assert!(cfg.allocate_moves && cfg.return_screen);
assert_eq!(cfg.shared_deposits, 0);
assert!(cfg.orbit_complete_on_new);
```

`packing_superbasin(n)`  
the LeanBurst stack with adaptive height.

``` rust
use anneal_core::methods::cluster_hopping::Config;
let cfg = Config::packing_superbasin(38);
assert!(cfg.adaptive_height);
assert_eq!(cfg.height_revisits, 20.0);
```

`derived(n)`  
`recommended` plus the budget-window temperature and the Bayes screen.

``` rust
use anneal_core::methods::cluster_hopping::Config;
let cfg = Config::derived(38);
assert!(cfg.budget_window && cfg.bayes_screen);
assert_eq!(cfg.relax_steps, 1000);
```

`for_cluster(n)`  
screened basin hopping. The Bayes screen is on.

``` rust
use anneal_core::methods::cluster_hopping::Config;
let cfg = Config::for_cluster(13);
assert_eq!(cfg.n_points, 13);
assert!(cfg.bayes_screen);
```

`for_cluster_with_scales(n, length, energy)`  
`for_cluster` at those scales. Orbit completion, when it runs, offers the shell core and the fraction core.

`for_cluster_dual_core(n)`  
`for_cluster` with orbit completion on two cores and a restart after a stall.

``` rust
use anneal_core::methods::cluster_hopping::Config;
let cfg = Config::for_cluster_dual_core(13);
assert!(cfg.orbit_complete_on_new && cfg.restart_on_stall);
assert_eq!(cfg.restart_patience, 4_000);
```

`with_scales(n, length, energy)`  
the Lennard-Jones preset in declared units, before the recommended flags.

``` rust
use anneal_core::methods::cluster_hopping::Config;
let cfg = Config::with_scales(13, 1.5, 0.5);
assert_eq!(cfg.n_points, 13);
assert_eq!((cfg.length_scale, cfg.energy_scale), (1.5, 0.5));
```

`for_tip4p(n_molecules)`  
rigid TIP4P. `n_molecules` is at least 2.

``` rust
use anneal_core::methods::cluster_hopping::Config;
let cfg = Config::for_tip4p(6);
assert_eq!(cfg.n_points, 6);
assert_eq!(cfg.temperature, 2.0);
```

`communicating_tip4p(n_molecules)`  
the communicating controls on `for_tip4p`.

``` rust
use anneal_core::methods::cluster_hopping::Config;
let cfg = Config::communicating_tip4p(6);
assert!(cfg.return_screen);
assert_eq!(cfg.shared_deposits, 0);
```

`recommended_tip4p(n_molecules)`  
Thompson allocation on `for_tip4p`, without the atomic depth reward.

``` rust
use anneal_core::methods::cluster_hopping::Config;
let cfg = Config::recommended_tip4p(6);
assert!(cfg.allocate_moves);
assert!(!cfg.depth_reward && !cfg.return_screen);
```

`for_molecular(species, groups, energy)`  
one rigid group per molecule. This example defines one water molecule.

``` rust
use anneal_core::methods::cluster_hopping::Config;
let cfg = Config::for_molecular(vec![8, 1, 1], vec![vec![0, 1, 2]], 1.0);
assert_eq!(cfg.n_points, 3);
assert!(!cfg.ring_moves);
```

`recommended_molecular(species, groups, energy)`  
the measured molecular controls, including ring crankshafts, held stereocentres, a measured energy scale, and `LocalStep::Auto`.

``` rust
use anneal_core::methods::cluster_hopping::Config;
use anneal_core::methods::tric_opt::LocalStep;
let cfg = Config::recommended_molecular(vec![8, 1, 1], vec![vec![0, 1, 2]], 1.0);
assert!(cfg.ring_moves && cfg.hold_stereocentres && cfg.measured_energy_scale);
assert_eq!(cfg.local_step, LocalStep::Auto);
```

## Search surfaces

`cluster_search`  
$`3N`$ point set, or $`6N`$ for `rigid=True` or `water_sites`.

``` python
cluster_search(
    obj, grad, n, budget, seed=0, recommended=True, derived=False,
    communicating=False, *, ras=False, start=None, length_scale=None,
    species=None, sigmas=None, rigid=False, layout="block", target=None,
    water_sites=None, groups=None, local_step=None, ring_moves=None,
    hold_stereocentres=None, measured_energy_scale=None,
)
```

Arguments after `*` are keyword-only. Always needs a gradient or force. `species` is one label per point and `sigmas` is one diameter per point; two or more labels add a swap move. A wide diameter ratio also tries one downhill unlike-pair exchange beside the microcanonical step and the inner-outer exchange. `layout` is `block` or `interleaved`. Once a recorded energy is at or below `target`, the hop stops. Because `species` and `rigid` keep the stock preset, either of them makes the search ignore `length_scale`. Above ten bodies, a rigid chart keeps the acceptance factor at 4. It also scales the orientation amplitude toward an acceptance ratio of one half. Ten bodies or fewer do neither. Rigid quenches use the same limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) descent. A rigid record accepts the root-mean-square force. The chain keeps the eight lowest distinct minima of its quenched start, accepted quenches and lowest recorded minimum. Each stall follows 1000 hops with no new lowest minimum. At each stall the walker moves to the lowest kept minimum that is neither its own nor one of the last four stall destinations. When no kept minimum qualifies, the walker stays put. Nothing is drawn, the run target is not read, and the lowest minimum is kept. `water_sites` gives the body-frame O, H, H positions of one rigid water. With it, `n` counts molecules, and the state is centres, then exponential-map rotations. The preset is then `Config.communicating_tip4p`, `Config.recommended_tip4p` or `Config.for_tip4p`. `water_sites` needs a start. It excludes `ras`, `derived`, `length_scale`, `rigid`, `species`, `sigmas`, and a non-block layout. `groups` is one list of atom indices per rigid group. The preset is then `recommended_molecular`, or `for_molecular` when `recommended` is false, at energy scale one. It needs `species` and `start`. It excludes `ras`, `derived`, `communicating`, `length_scale`, `rigid`, `sigmas`, `water_sites`, and a non-block layout. `local_step` is `lbfgs`, `tric`, or `auto`. Unset, `recommended` keeps `auto` and the other preset keeps L-BFGS. `ring_moves`, `hold_stereocentres`, and `measured_energy_scale` follow the preset when left unset: on for `recommended`, off otherwise. A callback may raise a `BaseException` that is not an `Exception`, such as `KeyboardInterrupt`. The run then stops at the next evaluation, and the exception is re-raised.

`ensemble_optimize`  
design box. A gradient selects hop and quench; without one, the search is values-only.

``` python
ensemble_optimize(obj, low, high, budget, ..., grad_fn=None)
```

`box_ensemble_optimize(...)`  
hop primitive. Requires `grad_fn`.

`global_optimize`  
portfolio arms when the caller does not want hops.

``` python
global_optimize(
    obj, low, high, budget, seed=0, grad_fn=None, noise_sigma=None,
    policy="auto", x0=None, *, replicas=1, coverage_shared=True,
    coverage_radius=0.05, coverage_neighbors=0,
)
```

`replicas`, `coverage_shared`, `coverage_radius`, and `coverage_neighbors` are keyword-only.

A callback that raises `BaseException` other than `Exception` (a harness stop, or `KeyboardInterrupt`) ends the search at once. The best state found is kept, and the exception is re-raised. The same stop closes a Rust `Ledger` built with `with_stop`, including every budget slice, and it closes a stock binary Lennard-Jones search and a rigid TIP4P search. A flag that stays down does not change the number of force calls.

See [choose a driver](../howto/choose-driver.md).

## Classical (values only)

`Boltzmann`  
Logarithmic cooling + Gaussian + Metropolis.

``` python
Boltzmann(t_init=1.0, sigma=0.5)
```

`Fast`  
Reciprocal cooling + Cauchy + Metropolis.

``` python
Fast(t_init=1.0, gamma=0.5)
```

`Gsa`  
`Tsallis` cooling + `Tsallis` visit + `Tsallis` accept.

``` python
Gsa(t_init=1.0, q_v=2.62, q_a=1.7)
```

All classical presets are called via `run`.

``` python
run(
    obj, low, high, preset, n_epochs=100, steps_per_epoch=200,
    seed=42, x0=None, max_evals=None,
)
```

Each move is mirror-reflected into `[low, high]` and the neighbourhood is the box, so `obj` is only evaluated inside it. `x0` starts the walk at a given point; without it the start is a uniform draw. The start costs one evaluation, so a run makes `1 + n_epochs * steps_per_epoch` calls, or `max_evals` when that cap is smaller. `run_qmc` and `global_optimize` take `x0` as well. `low`, `high` and `x0` may be any array-like of one shape, flattened in C order. A coordinate with `low == high` stays fixed. A NaN objective value counts as worse than every number, `+inf` included, so it is never kept as the best.

## Pilot and low-discrepancy

- `pilot_draws_qmc(n, seed)` -\> (n,3) array of (T0, sigma, `q_v`).
- `low_discrepancy_points(low, high, n, skip=1)` .

## Polish

These drivers require gradients. Gradient support is provided by `eindir`; see the [eindir gradients guide](https://eindir.rgoswami.me/howto/gradients.html).

- `polish(obj, grad, low, high, x0, max_fevals=200, ...)`
- `qmc_polish(obj, grad, low, high, n_starts, max_fevals_per_start, ...)`
- `shifted_qmc_polish(..., n_replicates=1, ...)`

## Advanced drivers

- `additive_independence` (values only, rank-1 surrogate).

  ``` python
  additive_independence(
      obj, low, high, max_fevals, seed=0, degree=8, ..., n_pilot=0,
  )
  ```

- `gle_langevin` (gradient, colored noise).

  ``` python
  gle_langevin(
      obj, grad, low, high, max_fevals, seed=0, omega0=None, dt=0.2,
      n_epochs=40, x0=None,
  )
  ```

  Unset, `omega0` is estimated from the local gradient. A number is that frequency.

## Switches left off

`with_scales` is the base the presets copy. These stay off there, and off on every stock preset.

`plateau_heat`  
doubles the Metropolis temperature and the lattice-exchange temperature on each escape plateau, up to four times, and returns to the preset on a new lowest minimum. The proposal step stays put.

`branch_on_stall`  
spends a stalled stretch on fresh random descents. Each branch has its own slice of the remaining ledger and its calls are settled back into the main ledger. The slice keeps its named split when the parent pays the whole slice total. A shorter payment clips the extra, unnamed first, then probe, reoccupy, lattice, settle, quench, closure, check, full and screen. The result ledger reports the number run as `branch_draws` and their charged evaluations as `branch_spent`. Off, the chain is unchanged and both counters are zero.

`align_directed_stall_source`  
starts a call-clock leave from the recorded best instead of the live walker. Off, the leave starts from the live state.

`call_floor`  
a pair at or below this distance is opened before a relaxation, and a zero-step read inside it is refused uncharged. Unset on every stock preset. `call_floor_elements` names an atomic number per point and raises each pair's floor to a fraction of its covalent radii, never below `call_floor`.

`h2h_morse` reads `H2H_PAIR_SCALE=1` and then uses `recommended_for_pair` for Morse. Unset, it keeps `recommended`. `H2H_PLATEAU_HEAT=1` sets `plateau_heat` on `h2h_morse`, `h2h_metal`, and `h2h_gmin_proof`. `H2H_BRANCH=1` sets `branch_on_stall` on those three. The `h2h_morse` harness reads `H2H_PRIORS` when constructing `Config`. `H2H_PRIORS=0` turns off the SOAP proposal, stall symmetrisation, and the continuous-symmetry proposal there; `soap` turns off only the SOAP proposal. The library API does not apply this variable. The `h2h_metal` and `h2h_covalent` binaries read it for their own harness logic (SOAP only on metal, arm selection on covalent). `Config::check_removed_env` rejects removed standalone environment variables (`H2H_HANDOVER`, `PRIOR_RESEED`, `PRIOR_GROWTH`, `PRIOR_CORE`, `PRIOR_HANDOVER`, `PRIOR_MOTIF`) whenever set and non-empty, and rejects removed prior names when `H2H_PRIORS` is set in the process environment.

## Device and ensemble (same kernel)

- `run_device` (single chain, NumPy or CuPy bounds)
- `run_ensemble` (batched, `n_chains`, same kernel)

## Hamiltonian Monte Carlo (HMC) / quasi-Monte Carlo (QMC) variants (also exposed)

- `run_hmc`, `run_qmc` (see `python/anneal/__init__.py` and the tests for the signatures).

All return dicts with `best_pos`, `best_val`, `n_evals` (or the rich `History` / `DeviceHistory` / `EnsembleHistory` objects from `run` / `run_device`).

## Public exports

The listed Python names are `anneal.__all__` plus the `anneal._core` stub list. Every crate-root re-export is on the [Rust API](rust-api.md) page. A name that is not exported is not listed.

### Version, tolerances, and defaults

`__version__`  
installed package version string.

`DEFAULT_HIT_TOL`  
default one-sided target window (1e-3).

`SEARCH_HIT_TOL`  
cluster-search target window (1e-4).

`DEFAULT_TARGET_WALKERS`  
default population size for the diffusion search (24).

`DEFAULT_STEPS_PER_CONTROL`  
diffusion steps between population updates (2).

`DEFAULT_BETA0`  
initial inverse-temperature scale for that population (1).

`IDENTITY_TOL`  
scaled max-norm that treats two quenched box points as one minimum (1e-3 times each coordinate width).

`COPPER_Z`, `GOLD_Z`, `PLATINUM_Z`  
atomic numbers for `Gupta` species labels.

### Presets, bounds, and histories

`Boltzmann`, `Fast`, `Gsa`  
logarithmic, reciprocal, and Tsallis presets.

`Bounds`  
lower and upper box bounds.

`make_bounds`  
checked box builder behind `Bounds`.

`History`, `EpochLine`  
classical-run trace and one epoch row.

`DeviceHistory`, `EnsembleHistory`  
histories from `run_device` and `run_ensemble`.

`run`, `run_qmc`, `run_hmc`  
classical, quasi-Monte Carlo, and Hamiltonian Monte Carlo drivers.

`run_device`, `run_ensemble`  
single-chain and batched device drivers.

`_run_device`, `_run_device_ensemble`  
extension entry points wrapped by `run_device` and `run_ensemble`.

### Objectives and cluster potentials

`PyObjective`  
native objective over a Python callable and an optional gradient.

`BasinBias`  
well-tempered bias keyed by structural basin identity.

`PairPotential`  
Lennard-Jones or Morse pair potential.

`BinaryLennardJones`  
two-species Lennard-Jones potential.

`SuttonChen`  
Sutton-Chen metal potential.

`Gupta`  
Gupta metal potential.

`Tip4pCluster`  
rigid TIP4P cluster potential.

`GminTip4p`  
GMIN rigid TIP4P potential.

`Config`, `Ledger`  
cluster-search configuration and charged-call ledger.

`PotentialCalculator`  
ASE calculator over a built-in potential or objective.

`Anneal`  
ASE optimizer for a local quench or a cluster search.

### Exceptions

`AnnealError`  
base class of every error raised for a rejected input or a failed search.

`InvalidArgumentError`  
an argument has a value, length or combination the call cannot use.

`BoundsError`  
the box is empty, uneven or not finite.

`ConfigError`  
a configuration payload could not be read.

`RemovedConfigKeyError`  
a configuration sets a key that a past release removed.

`NoFiniteStartError`  
no initial quench was finite.

`FeatureUnavailableError`  
the call needs a Cargo feature this build does not include.

### Cluster geometry

`energy_hits`  
one-sided target test. True when the energy is at or below the target plus the tolerance.

`recommend_target_n`  
walker count from an evaluation budget and a dimension.

`rigid_from_ohh`  
Cartesian (O, H, H) triples to block Rodrigues coordinates.

`energy_ohh`  
rigid TIP4P energy of Cartesian (O, H, H) coordinates.

`block_from_interleaved_gmin`  
interleaved GMIN rows to block centres, then rotations.

`interleaved_gmin_from_block`  
block centres and rotations to interleaved GMIN rows.

`gmin_tip4p_sites`  
reference body-frame sites (O, H, H, M).

`osa_acceptance_rate`  
empirical noise-aware acceptance rate for a noisy cost gap.

`quench`  
local relaxation used by a molecular cluster search.

### Search, polish, and sampling

`cluster_search`  
point-set search. The call is under Search surfaces above.

`box_ensemble_optimize`  
design-box hop. Requires a gradient.

`ensemble_optimize`  
design-box search. A gradient selects hop and quench; without one, the search is values-only.

`global_optimize`, `global_optimize_objective`  
portfolio search. The objective form takes `noise_sigma` and `policy`.

`minimize`, `MinimizeResult`  
SciPy-shaped box minimization and its result.

`low_discrepancy_points`, `pilot_draws_qmc`  
low-discrepancy points and pilot parameter draws.

`decaf_atom_classes`  
DECAF classes of the atoms of several frames, pooled so they compare across frames; the rows are anneal's own expansion, and its descriptor key always reads anneal.

`polish`, `qmc_polish`, `qmc_polish_objective`, `shifted_qmc_polish`  
bounded L-BFGS polish from a start or from low-discrepancy starts.

`qmc_best1bin_scout`, `qmc_best1bin_scout_objective`  
best/1/bin differential-evolution scout from low-discrepancy points.

`qmc_gsa_global_search`, `qmc_gsa_global_search_objective`  
generalized simulated annealing from low-discrepancy starts.

`qmc_trust_region_poll`, `qmc_trust_region_poll_objective`  
shifted low-discrepancy poll around a center.

`additive_independence`  
rank-1 separable surrogate sampler.

`estimate_gle_omega0`  
local frequency estimate for colored-noise Langevin.

`gle_langevin`, `gle_langevin_objective`, `gle_langevin_preconditioned`, `gle_langevin_preconditioned_objective`  
colored-noise Langevin drivers. The preconditioned pair adapts a diagonal coordinate scaling.

`dmc_population_optimize`  
population diffusion search. `target_n` defaults through `recommend_target_n`, `steps_per_control` through `DEFAULT_STEPS_PER_CONTROL`, and `beta0` through `DEFAULT_BETA0`.

`gpmd_optimize`, `amsa_optimize`, `bfwt_optimize`  
standalone Metropolis helpers used as portfolio arms.

`open_parameter_store`, `JsonlParameterStore`, `Hdf5ParameterStore`  
JSON-lines and HDF5 parameter archives.

### Landscape maps and tensor exchange

`LandfoldMap`, `landfold`, `landfold_book`  
sketch-map of descriptor rows or of minima books.

`TvmFfiTensorMetadata`, `tvm_ffi_tensor`, `tvm_ffi_tensor_metadata`, `tvm_ffi_tensors_from_history`  
DLPack tensor metadata and conversion.

### ChemFit bridge

`ChemFitVector`  
flat view of nested ChemFit parameters.

`flatten_parameters`, `unflatten_parameters`  
flatten a parameter dictionary and rebuild it.

`chemfit_box`  
finite box from ChemFit bounds.

`fit_anneal`, `fit_chemfit`, `run_fitter`, `run_benchmark`  
gradient-free ChemFit optimization.

## Which call raises which error

Every search checks its box, its start, its numbers and its counts before the first call of the objective. The checks are in the Rust core, where the checked form of a function has the prefix `try_` and returns the refusal as an `InputError`. Python raises it as one of these exceptions, and all of them are an `Exception`:

| Call | Raises |
|----|----|
| `cluster_search` | `InvalidArgumentError`, `MemoryError`, `NoFiniteStartError`, `FeatureUnavailableError` |
| `run` | `BoundsError`, `InvalidArgumentError`, `MemoryError` |
| `run_qmc` | `BoundsError`, `InvalidArgumentError`, `MemoryError` |
| `run_hmc` | `BoundsError`, `InvalidArgumentError`, `MemoryError` |
| `box_ensemble_optimize` | `BoundsError`, `InvalidArgumentError`, `MemoryError` |
| `ensemble_optimize` | `BoundsError`, `InvalidArgumentError`, `MemoryError` |
| `global_optimize` | `BoundsError`, `InvalidArgumentError`, `MemoryError` |
| `qmc_polish` | `BoundsError`, `InvalidArgumentError`, `MemoryError` |
| `qmc_polish_objective` | `BoundsError`, `InvalidArgumentError`, `MemoryError` |
| `shifted_qmc_polish` | `BoundsError`, `InvalidArgumentError`, `MemoryError` |
| `qmc_best1bin_scout` | `BoundsError`, `InvalidArgumentError`, `MemoryError` |
| `qmc_best1bin_scout_objective` | `BoundsError`, `InvalidArgumentError`, `MemoryError` |
| `qmc_gsa_global_search` | `BoundsError`, `InvalidArgumentError`, `MemoryError` |
| `qmc_gsa_global_search_objective` | `BoundsError`, `InvalidArgumentError`, `MemoryError` |
| `qmc_trust_region_poll` | `BoundsError`, `InvalidArgumentError`, `MemoryError` |
| `qmc_trust_region_poll_objective` | `BoundsError`, `InvalidArgumentError`, `MemoryError` |
| `additive_independence` | `BoundsError`, `InvalidArgumentError`, `MemoryError` |
| `amsa_optimize` | `BoundsError`, `InvalidArgumentError`, `MemoryError` |
| `polish` | `BoundsError`, `InvalidArgumentError` |
| `global_optimize_objective` | `BoundsError`, `InvalidArgumentError` |
| `gle_langevin` | `BoundsError`, `InvalidArgumentError` |
| `gle_langevin_objective` | `BoundsError`, `InvalidArgumentError` |
| `gle_langevin_preconditioned` | `BoundsError`, `InvalidArgumentError` |
| `gle_langevin_preconditioned_objective` | `BoundsError`, `InvalidArgumentError` |
| `dmc_population_optimize` | `BoundsError`, `InvalidArgumentError` |
| `gpmd_optimize` | `BoundsError`, `InvalidArgumentError` |
| `bfwt_optimize` | `BoundsError`, `InvalidArgumentError` |
| `low_discrepancy_points` | `BoundsError`, `MemoryError` |
| `pilot_draws_qmc` | `MemoryError` |
| `estimate_gle_omega0` | `BoundsError` |
| `make_bounds` | `BoundsError` |
| `osa_acceptance_rate` | `InvalidArgumentError` |
| `quench` | `InvalidArgumentError`, `RuntimeError` |
| `decaf_atom_classes` | `InvalidArgumentError`, `MemoryError` |
| `landfold` | `InvalidArgumentError` |
| `landfold_book` | `InvalidArgumentError`, `OSError` |
| `energy_ohh` | `InvalidArgumentError` |
| `rigid_from_ohh` | `InvalidArgumentError` |
| `block_from_interleaved_gmin` | `InvalidArgumentError` |
| `interleaved_gmin_from_block` | `InvalidArgumentError` |
| `BasinBias` | `InvalidArgumentError` |
| `BasinBias.potential` | `InvalidArgumentError` |
| `BasinBias.deposit` | `InvalidArgumentError` |
| `Ledger.stop_below` | `InvalidArgumentError` |
| `Config.for_molecular` | `InvalidArgumentError` |
| `Config.recommended_molecular` | `InvalidArgumentError` |
| `BasinBias.well_depth` | `IndexError` |
| `Config.recommended` | `InvalidArgumentError`, `MemoryError` |
| `Config.recommended_adaptive` | `InvalidArgumentError`, `MemoryError` |
| `Config.recommended_with_scales` | `InvalidArgumentError`, `MemoryError` |
| `Config.recommended_for_pair` | `InvalidArgumentError`, `MemoryError` |
| `Config.communicating` | `InvalidArgumentError`, `MemoryError` |
| `Config.derived` | `InvalidArgumentError`, `MemoryError` |
| `Config.for_cluster` | `InvalidArgumentError`, `MemoryError` |
| `Config.for_cluster_with_scales` | `InvalidArgumentError`, `MemoryError` |
| `Config.for_cluster_dual_core` | `InvalidArgumentError`, `MemoryError` |
| `Config.with_scales` | `InvalidArgumentError`, `MemoryError` |
| `Config.packing_superbasin` | `InvalidArgumentError`, `MemoryError` |
| `Config.for_tip4p` | `InvalidArgumentError`, `MemoryError` |
| `Config.communicating_tip4p` | `InvalidArgumentError`, `MemoryError` |
| `Config.recommended_tip4p` | `InvalidArgumentError`, `MemoryError` |
| `Config.validate_json` | `ConfigError`, `RemovedConfigKeyError` |
| `Config.validate_toml` | `ConfigError`, `RemovedConfigKeyError` |

A `BoundsError` is also an `InvalidArgumentError`, and both are a `ValueError`. `MemoryError` is the builtin and no `AnnealError`: the input is valid, and the same call can succeed on a machine with more memory. An argument of the wrong type is a `TypeError`, and an exception that the objective raises passes through unchanged.
