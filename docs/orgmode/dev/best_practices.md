# Working Conventions

## Working Conventions for anneal

### Use the exposed stable surface only

All examples and user code should import from `anneal` (or `anneal._core` for the Rust types when necessary). The symbols listed in `python/anneal/__init__.py` are the contract: `cluster_search` (point set), `ensemble_optimize` (box; hop if `grad_fn`, else portfolio), `box_ensemble_optimize` (hop primitive, requires gradient), `global_optimize` (portfolio arms), `Boltzmann`, `Fast`, `Gsa`, `run`, `run_device`, `run_ensemble`, the polish family, `additive_independence`, `gle_langevin`, and the history containers.

### Prefer the top-level drivers for "no knobs"

Point-set search is `cluster_search`. Box search is `ensemble_optimize` (one call, split on `grad_fn`). `additive_independence` and `gle_langevin` embed pilot logic when you pass `n_pilot > 0`. For automatic allocation across classical or GLE families, use `experiments/scripts/demo_bgsa.py`.

### Composition rules for the five slots

- Only `Obj` may evaluate the true objective (or its gradient).
- Only `Move` may know the shape of the proposal at temperature T (Gaussian scale, Cauchy, `Tsallis` visit, GLE drift matrix, rank-1 product of marginals…).
- `Accept` must implement the finite-precision contract when it claims exactness (see precision how-to).
- A change to any one slot is automatically visible to every driver that uses that slot.

### When to supply a gradient

- Point set ($`3N`$): `cluster_search` (always needs a gradient or force).
- Design box, gradient: `ensemble_optimize(..., grad_fn=...)`.
- Design box, values only: `ensemble_optimize` without `grad_fn`, or `global_optimize`.
- Ill-conditioned spectrum: `gle_langevin`.
- Last-mile accuracy: `polish` / `qmc_polish` (bounded L-BFGS).
- Separable, no gradient: `additive_independence`.

All gradient types, the `Gradient` / `DifferentiableObjective` traits, analytic implementations on the surrogates (`ReducedObjective`, `ChebyshevSurrogate`, `AdditiveSurrogate`), the `AnalyticGradient` / `FiniteDiffGradient` adapters, and Python support (including `grad_fn` on `PyObjective`) live in `eindir`.

See:

- [eindir gradients guide](https://eindir.rgoswami.me/howto/gradients.html)
- [eindir primitives explanation](https://eindir.rgoswami.me/explanation/primitives.html)
- The `eindir_core` gradient module, from the eindir documentation.

### Reproducibility

Always pass an explicit `seed` to the top-level call. The Rust side uses `StdRng` seeded from that value; the quasi-Monte Carlo (QMC) helpers use a derived skip. For cross-language bit-identical runs, the C API and the Python wrappers use the same underlying streams.

### Test against the laws

The `tests/laws_proptest.rs` (and the SymPy witnesses in `proofs/`) encode L1-L4. When you add a new `Cool`, `Neigh`, `Move` or `Accept` implementation, run the `proptest` and the theorem scripts before claiming it composes.

### See also

- [How to choose a driver](../howto/choose-driver.md)
- [The typed algebra and the four laws](../explanation/algebra.md)
- [Specification (Temporal Logic of Actions (TLA+)+ invariants)](../spec.md)
- [Contributing](../contributing.md)
