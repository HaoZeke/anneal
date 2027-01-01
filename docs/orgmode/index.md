# anneal

## Overview

`anneal` is a library of simulated-annealing drivers built on the five typed components (Obj, Cool, Neigh, Move, Accept) and four composition laws (L1 symmetry of neighbors, L2 support of the proposal, L3 downhill moves accepted with probability 1, L4 monotone cooling) defined in the INFORMS Journal on Computing paper (IISE manuscript). Every driver (Boltzmann, Fast, Gsa, GLE-Langevin, additive independence, Bayesian pilot+mixer, parallel tempering, QMC polish, …) is a different filling of those five slots; a change to any shared implementation (e.g. the noise-aware Accept or the batched device kernel) therefore appears in all of them.

Use `anneal` when the problem is bounded, expensive, derivative-free or partly derivative-aware, and the search policy needs to be swapped without changing the objective wrapper. The public search surface splits on geometry and then on gradient: `cluster_search` for a $`3N`$ point set, `ensemble_optimize` for a design box (hop when a gradient is supplied, portfolio otherwise). Classical schedules, GLE proposals, Bayesian pilot allocation, QMC starts, and device batches remain the typed SA algebra on a box.

## Key Features

**Cooperative cluster population**  
Four independently charged replicas share validated basin evidence through a synchronous catalog coordinator.

A target-free Feynman–Kac epoch uses energy, novelty, census scarcity, and GMRF uncertainty to resample a fixed population with capped families and distinct rejuvenation. Private-catalog ensembles preserve the causal control for the value of cross-replica communication.

**Search: cluster or box, then gradient**  
A point set of $`N`$ atoms is `cluster_search`. A design box with a gradient is communicating hop (`ensemble_optimize`). The same box without a gradient is the values-only portfolio. Do not pad a box to $`3N`$.

**Classical presets (Boltzmann, Fast, Gsa)**  
Logarithmic, reciprocal, and Tsallis families.

Identical call site via `run`; only the component objects differ.

**Bayesian pilot + mixer (bGSA auto)**  
QMC pilot draws for (T0, sigma, q_v), short chains, three-term posterior (prior + 0.234 target + improvement), per-chain Beta(4,1) on "produced new global best", Thompson sampling every step with 0.05 incumbent guard.

This spends early evaluations on chains that are both accepting and improving, instead of committing the full budget to one schedule before seeing the landscape. One `max_proposals` knob controls the total budget.

**GLE colored-noise Langevin**  
Optimal-sampling drift matrix from eindir fits the Move slot; BAB propagator + stationary reseed flattens efficiency across a wide frequency band.

On objectives with gradients, this gives larger coherent moves than white-noise Langevin without changing the accept law.

**Rank-1 additive independence**  
Separable Chebyshev surrogate fitted on values only; O(d) per proposal via product of 1D tempered marginals + Metropolis correction.

The surrogate proposes from a cheap approximation and the Metropolis correction keeps the target objective authoritative.

**QMC / shifted-QMC polish**  
Bounded L-BFGS (Armijo backtrack) on low-discrepancy starts. Cluster hops quench through rgmin.

This turns a stochastic incumbent into a reproducible local finish when the objective exposes enough smoothness.

**Device, ensemble, reuse**  
`run_device` (NumPy or CuPy) and `run_ensemble` (batched) execute the identical transition kernel.

The reuse table (dimension scale, rank-1 independence, GLE drift, batched device, noise-aware Accept, QMC polish) shows the direct payoff of the factoring: one implementation change serves every preset and advanced driver.

See the [architecture](architecture.md) page for the five signatures and L1-L4, and the [algebra](explanation/algebra.md) explanation (T4) for the TLA+ invariants they enable.

## What to Read First

- [Quickstart](quickstart.md) shows the smallest Python workflow.
- [Choose a driver](howto/choose-driver.md) maps geometry and gradient to `cluster_search` or `ensemble_optimize`.
- [Presets and advanced drivers](reference/presets-and-advanced.md) gives the parameter surface.
- [Cargo features](reference/features.md) lists every feature flag with the command that compiles it.
- The generated Rust API starts at [Rust API Reference](reference/rust-api.md) and follows the `anneal-core` crate modules.
- [Used by](used_by.md) links the reproducibility harness that regenerates the CUTEst tables and figures.

## Background

`anneal` is implemented in Rust (`anneal-core`) with Python bindings (`anneal`) and a C ABI. It rests on `eindir` for the Objective trait, Bounds clipping, low-discrepancy generators, GLE thermostat matrices, and surrogate primitives. All drivers are expressed through the same `Sampler` trait surface; the IISE paper supplies the mechanized proofs and the TLA+ Workflow specification.

The reproducibility package `anneal_repro` regenerates every number, CUTEst profile, and figure from the paper sources (see [used_by](used_by.md)).
