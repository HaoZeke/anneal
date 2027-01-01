# Quickstart

In this tutorial you minimize a five-dimensional Rastrigin function on a box with `global_optimize`, the budget-only portfolio optimizer. You will read what the run spent, run it again with the same seed, add a gradient, and start from a known point. A tour of the other drivers on the same box follows the lesson.

## Step 1: Install anneal

``` bash
pip install anneal
```

Building from source, with pixi or with maturin, is covered in [Install anneal](howto/install.md).

## Step 2: Minimize with one budget

Rastrigin has a regular grid of local minima and one global minimum, 0 at the origin. `global_optimize` takes the objective, the box, and a budget of evaluations. Objective and gradient calls share the budget, one unit each.

``` python
import numpy as np
from anneal import global_optimize

def rastrigin(x):
    return float(10.0 * len(x) + np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x)))

low = np.full(5, -5.0)
high = np.full(5, 5.0)

out = global_optimize(rastrigin, low, high, budget=4000, seed=0)
print("best value:", round(out["best_val"], 4))
print("best point:", np.round(out["best_pos"], 3) + 0.0)
print("objective calls:", out["n_evals"], "gradient calls:", out["n_grads"])
```

``` example
best value: 0.995
best point: [0.    0.    0.995 0.    0.   ]
objective calls: 4000 gradient calls: 0
```

The run spent the whole budget on objective calls, since no gradient was given. The best value is 0.995 rather than 0: the third coordinate stopped in the neighbouring minimum near 1 while the other four reached 0.

## Step 3: See where the budget went

``` python
print("slices per arm:", out["arm_pulls"])
print("slices that improved:", out["arm_successes"])
```

``` example
slices per arm: {'cma': 17, 'qn': 8, 'gsa': 18, 'de': 1, 'surrogate': 3, 'explore': 2}
slices that improved: {'cma': 11, 'qn': 3, 'gsa': 8, 'de': 0, 'surrogate': 0, 'explore': 0}
```

The portfolio hands the budget out in slices to its building blocks, called arms. Without a gradient the arms are the covariance matrix adaptation evolution strategy (`cma`), a finite-difference quasi-Newton descent (`qn`), generalized simulated annealing (`gsa`), differential evolution (`de`), the additive surrogate (`surrogate`), and quasi-Monte Carlo (QMC) restarts (`explore`). `arm_successes` counts the slices that lowered the best value, and the allocation gives more slices to the arms that do.

## Step 4: Run it again with the same seed

``` python
again = global_optimize(rastrigin, low, high, budget=4000, seed=0)
assert again["best_val"] == out["best_val"]
assert np.array_equal(again["best_pos"], out["best_pos"])
```

The result is the same when the objective, box, budget and seed are the same, so a run can be repeated exactly.

## Step 5: Add a gradient

``` python
def grad_rastrigin(x):
    return 2.0 * x + 20.0 * np.pi * np.sin(2.0 * np.pi * x)

with_grad = global_optimize(
    rastrigin, low, high, budget=4000, seed=0, grad_fn=grad_rastrigin
)
print("best value:", round(with_grad["best_val"], 4))
print("objective calls:", with_grad["n_evals"],
      "gradient calls:", with_grad["n_grads"])
assert with_grad["n_evals"] + with_grad["n_grads"] <= 4000
```

``` example
best value: 0.0
objective calls: 3098 gradient calls: 371
```

`grad_fn` enables the gradient arms and a final polish. This run reached the global minimum, and its objective and gradient calls together stay inside the budget of 4000. The two counts can differ with the NumPy version and the processor.

## Step 6: Start from a known point

``` python
seen = []

def recorded(x):
    seen.append(np.array(x))
    return rastrigin(x)

start = np.full(5, 2.0)
from_start = global_optimize(recorded, low, high, budget=4000, seed=0, x0=start)
print("first point evaluated:", seen[0])
print("best value:", round(from_start["best_val"], 4))
```

``` example
first point evaluated: [2. 2. 2. 2. 2.]
best value: 0.0
```

`x0` is the first point evaluated and the first incumbent, which is how you start from parameters you already have.

## What you did

You minimized a bounded objective with one budget, read how the portfolio spent it, repeated the run exactly, added a gradient, and started from a known point. To pick a driver for your own problem, see [Choose a driver](howto/choose-driver.md). [Presets and advanced drivers](reference/presets-and-advanced.md) lists the entry points, and `help(global_optimize)` prints every argument and returned field.

## Tour of the other drivers

The rest of this page tours the other drivers, with one short example each. Run the blocks in order, since later blocks reuse names that earlier blocks define.

## Runtime Configuration

Anneal configuration is explicit in calls and config objects: temperature, scale, budget, seeds, devices, cache locations, and solver options are passed through API arguments rather than process variables. Reproducibility is obtained by passing `seed`.

## Classical presets

The three presets `Boltzmann`, `Fast`, `Gsa` all obey the same five-component algebra and are invoked identically.

``` python
import numpy as np
from anneal import Boltzmann, Fast, Gsa, run

def rosenbrock(x):
    return (1.0 - x[0])**2 + 100.0 * (x[1] - x[0]**2)**2

low = np.array([-5.0, -5.0])
high = np.array([5.0, 5.0])

# Logarithmic cooling + Gaussian + Metropolis (Boltzmann)
h1 = run(rosenbrock, low, high, Boltzmann(t_init=5.0, sigma=0.5),
         n_epochs=30, steps_per_epoch=80, seed=42)
print("Boltzmann best:", h1.best_pos, h1.best_val)

# Reciprocal cooling + Cauchy + Metropolis (Fast)
h2 = run(rosenbrock, low, high, Fast(t_init=5.0, gamma=0.5),
         n_epochs=30, steps_per_epoch=80, seed=42)
print("Fast best:", h2.best_pos, h2.best_val)

# Tsallis / generalized simulated annealing
h3 = run(rosenbrock, low, high, Gsa(t_init=5.0, q_v=2.5, q_a=1.5),
         n_epochs=30, steps_per_epoch=80, seed=42)
print("Gsa best:", h3.best_pos, h3.best_val)
```

Each returns a `History` with `best_pos`, `best_val`, `epochs` (list of `EpochLine`), etc. The bounds constrain every objective evaluation. Proposals are reflected at the box faces, and an optional `x0` supplies the first point.

### ChemFit

Flatten only at the optimizer boundary, and pass the initial positions as `x0`. `fit_anneal`, `fit_chemfit`, `run_benchmark` and `run_fitter` do that for a fitter. They drive `evaluate` / `step` on current ChemFit and `ask` / `tell` on ChemFit 3.1, and the first exception the fitter raises stops the fit and reaches the caller without `finish`. A positions-only objective is the same loop as their Boltzmann driver:

``` python
import numpy as np
import anneal

def fit_positions(fitter, initial_positions, budget):
    budget = int(budget)
    if budget < 1:
        raise ValueError("budget must include at least the initial evaluation")
    initial = np.asarray(initial_positions, dtype=np.float64)
    n_atoms = initial.shape[0]
    low = np.full(initial.size, -3.0)
    high = np.full(initial.size, 3.0)
    if hasattr(fitter, "evaluate"):
        evaluate, advance = fitter.evaluate, fitter.step
    else:  # ChemFit 3.1
        evaluate, advance = fitter.ask, fitter.tell

    def objective(flat_positions):
        loss = evaluate({
            "positions": np.asarray(flat_positions).reshape(n_atoms, 3).copy()
        })
        advance()
        return float(loss)

    fitter.init()
    history = anneal.run(
        objective,
        low,
        high,
        anneal.Boltzmann(),
        n_epochs=max(1, budget // 100),
        steps_per_epoch=100,
        x0=initial.reshape(-1),
        max_evals=budget,
    )
    return fitter.finish({
        "positions": np.asarray(history.best_pos).reshape(n_atoms, 3)
    })
```

The temperature drops once per epoch, so the loop cools over `budget // 100` epochs of 100 steps, and `max_evals` counts the start and stops the run at the budget. The expression `positions.reshape(...)` does not modify an array in place. In a loop like this one, an exception from `evaluate` is scored as the worst value and reported once as a `RuntimeWarning`; the bridges raise it instead.

## Pilot draws for Bayesian warm-start

`pilot_draws_qmc` returns (n,3) draws of (T0, sigma, q_v) from the Bayesian pilot prior (log-normal on scale quantities, truncated on q_v). These are the "no-tuning" entry point.

``` python
from anneal import pilot_draws_qmc
draws = pilot_draws_qmc(4, seed=0)
print("Pilot (T0, sigma, q_v) draws:\n", draws)
```

See the Bayesian tutorial for feeding these into a short pilot run then the mixer (per-chain Beta posteriors on "produced new global best", Thompson sampling with 0.05 guard).

## Advanced drivers (additive independence, GLE, polish)

Additive independence (rank-1 surrogate, values only):

``` python
from anneal import additive_independence

def rastrigin(x):
    return 10.0 * len(x) + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x))

res = additive_independence(rastrigin, low, high, max_fevals=2000, seed=7,
                            n_epochs=30, n_pilot=0)
print("Additive best:", res["best_pos"], res["best_val"])
```

GLE-Langevin requires a gradient; see the [eindir gradients guide](https://eindir.rgoswami.me/howto/gradients.html) for native gradients from Python, torch/JAX, or analytic code. The colored-noise move uses the eindir thermostat.

``` python
from anneal import gle_langevin

def grad_rastrigin(x):
    return 2.0 * x + 20.0 * np.pi * np.sin(2.0 * np.pi * x)

res_g = gle_langevin(rastrigin, grad_rastrigin, low, high, max_fevals=2000,
                     seed=7, omega0=0.2, dt=0.2, n_epochs=30)
print("GLE best:", res_g["best_pos"], res_g["best_val"])
```

QMC polish (deterministic last mile after any stochastic driver; requires gradient):

``` python
from anneal import qmc_polish

# Assume best_x from a prior stochastic run
best_x = np.array([0.1, -0.2])
out = qmc_polish(rastrigin, grad_rastrigin, low, high,
                 n_starts=32, max_fevals_per_start=40, seed=0, top_k=1)
print("Polish best:", out["best_pos"], out["best_val"])
```

## Device and scale

`run_device` and `run_ensemble` use the identical transition kernel; only the array namespace and leading batch dimension change. The ensemble calls the objective on a `(n_chains, dim)` batch and needs one value per row, so this objective sums the terms within each row.

``` python
import numpy as np
from anneal import Boltzmann, run_device, run_ensemble

def rastrigin_rows(x):
    return 10.0 * x.shape[-1] + np.sum(
        x**2 - 10.0 * np.cos(2.0 * np.pi * x), axis=-1
    )

low = np.full(5, -5.0)
high = np.full(5, 5.0)

# Single chain on host (NumPy)
h_dev = run_device(rastrigin_rows, low, high, Boltzmann(t_init=10.0, sigma=1.0),
                   n_epochs=10, steps_per_epoch=50, seed=1)
print("Device best val:", h_dev.best_val)

# Batched ensemble (still the same kernel)
h_ens = run_ensemble(rastrigin_rows, low, high, Boltzmann(t_init=10.0, sigma=1.0),
                     n_chains=128, n_epochs=5, steps_per_epoch=30, seed=1)
print("Ensemble global best:", h_ens.global_best_val)
```

Pass CuPy arrays instead of NumPy and the kernels stay on GPU (see device.org).

## Next steps

- Tutorials by driver family:
  - [classical presets](tutorials/classical-and-presets.md)
  - [box search](tutorials/box-search.md)
  - [cluster search](tutorials/cluster-search.md)
  - [Bayesian pilot and mixer](tutorials/bayesian-pilot-mixer.md)
  - [generalized Langevin equation colored noise](tutorials/gle-colored-noise.md)
  - [polish, device and scale](tutorials/polish-device-scale.md)
- Why the algebra lets one change serve all drivers: [architecture](architecture.md) and [algebra](explanation/algebra.md) (T4).
- Practical recipes: [faq](faq.md) and how-to guides (T4).
- The typed specification and TLA+ invariants: [spec](spec.md).
- The IISE/INFORMS paper and full reproducibility package: [used_by](used_by.md).

Every example above runs as written after `pip install anneal`, or in the pixi environment after the build in [Install anneal](howto/install.md).
