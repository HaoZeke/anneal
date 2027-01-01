# Rust API Reference

## Rust API Reference

The `anneal-core` crate provides the typed sampler components, preset drivers, Bayesian pilot and mixer machinery, GLE-Langevin moves, surrogate independence proposals, local polish helpers, and the Rust surfaces behind the Python and C bindings. Hopping polish (`methods::warm_lbfgs::WarmLbfgs`) holds an `rgmin::Lbfgs`; the two-loop recursion and strong Wolfe search live in that crate.

The generated API documentation comes from the crate source through `sphinxcontrib_rust` and `sphinx-rustdoc-postprocess`, then links into this site under the same reference tree as the user-facing parameter tables.

## Crate-root re-exports (`anneal_core`)

Every symbol re-exported at `src/lib.rs` is grouped below by role and documented in detail by the generated Rustdoc pages linked at the bottom of this page.

### Typed algebra, exchange, and free energy

`AcceptRule`  
acceptance probability trait `(delta_e, T) -> p`.

`Adapter`, `IdentityAdapter`  
Stan-style windowed step/parameter adaptation trait and no-op adapter.

`Bias`, `WellTemperedBias`  
cost-augmenting bias trait and Gaussian/collective-variable well-tempered bias.

`Cooling`  
temperature schedule trait `epoch -> T`.

`Neighborhood`  
proposal domain symmetry trait.

`MoveKernel`, `Reflected`  
temperature-indexed proposal trait and box-reflection wrapper.

`Sampler`  
single-step Markov transition trait over an objective.

`SaVariant`  
certified L1–L4 simulated-annealing component tuple.

`Exchange`, `MetropolisExchange`, `TsallisExchange`  
replica-exchange swap trait and Boltzmann/Tsallis swap operators.

`BarEstimator`  
Bennett acceptance ratio free-energy estimator.

`LawViolation`  
diagnostic witness returned by algebra law checks.

### Objectives, gradients, history, and noise acceptance

`DifferentiableObjective`, `AnalyticGradient`, `FiniteDiffGradient`, `Gradient`  
first-derivative objective and gradient helpers re-exported with `Error`.

`History`, `State`, `EpochLine`, `trajectory_stationarity_flags`  
per-epoch trace records and stationarity diagnostics.

`OsaAccept`, `OsaResult`  
sequential Ball–Branke–Meisel noise-aware acceptance rule and result.

`DEFAULT_HIT_TOL`, `SEARCH_HIT_TOL`, `energy_hits`  
shared one-sided inclusive target-hit predicate and tolerances.

`ANNEAL_VERSION`  
crate semantic version string.

### HMC and NUTS

`HmcTrajectory`  
a leapfrog, Omelyan or No-U-Turn trajectory with Gaussian or q-Gaussian momentum.

`HmcSaSampler`  
the sampler that runs such a trajectory in `run_rs`, `try_run_rs` and `MultiChainSampler`.

### Drivers, portfolios, and method results

`run_rs`, `run_rs_variant`, `run_rs_variant_at`, `run_rs_variant_start`, `run_rs_variant_from`, `run_rs_variant_from_position`, `run_rs_variant_resumed`  
deterministic Rust SA driver entry points.

`run_rs_qmc_variant`, `run_rs_qmc_variant_start`, `run_rs_qmc_variant_from`, `run_rs_qmc_variant_from_position`, `qmc_skip_from_seed`  
Sobol/QMC-driven SA entry points and seed-to-skip helper.

`portfolio_optimize`, `portfolio_optimize_from`, `portfolio_optimize_seeded`, `portfolio_optimize_with_policy`, `portfolio_ensemble_optimize`, `portfolio_values_ensemble_optimize`  
budget-only and ensemble portfolio drivers (`PortfolioPolicy`, `PortfolioResult`, `PortfolioEnsembleConfig`, `PortfolioEnsembleResult`, `ArmStat`).

`box_ensemble_optimize`, `ensemble_hop_optimize`, `BoxEnsembleConfig`, `BoxEnsembleResult`, `EnsembleHopResult`  
multi-replica box hopping drivers and results.

`amsa_optimize`, `AmsaResult`  
whitened BFWT annealed descent and result.

`dmc_population_optimize`, `run_dmc_population`, `population_control`, `walker_weight`, `diffusion_displace`, `default_sigma`, `Walker`, `Population`, `DmcPopulationResult`, `DEFAULT_BETA0`, `DEFAULT_STEPS_PER_CONTROL`, `DEFAULT_TARGET_WALKERS`  
entropy-controlled population diffusion search.

`gle_langevin_sa`, `gle_langevin_adaptive_sa`, `gle_langevin_preconditioned_sa`, `estimate_gle_omega0`, `estimate_gle_preconditioner`, `GleLangevinResult`, `GlePreconditioner`  
generalized Langevin colored-noise drivers and frequency/diagonal estimators.

`projected_gradient_polish`, `qmc_projected_gradient_polish`, `shifted_qmc_projected_gradient_polish`, `qmc_best1bin_scout`, `qmc_gsa_global_search`, `qmc_gsa_global_search_from`, `qmc_trust_region_poll`, `LocalPolishResult`, `QmcPolishResult`  
projected-gradient local polish and QMC global/local scouts.

`BayesianMixingSampler`, `BayesianMixingResult`, `MultiChainSampler`, `MultiChainState`, `MultiChainResult`, `GelmanRubin`  
multi-chain mixing and Gelman–Rubin convergence diagnostics.

`ParallelTemperingSampler`, `PtChainState`, `PtResult`, `geometric_ladder`  
classical SA parallel tempering sampler and ladder constructor.

`PilotObservation`, `PilotPrior`, `LaplacePosterior`, `fit_laplace`, `pilot_draws`, `pilot_draws_qmc`, `Q_V_MIN`, `Q_V_MAX`, `TARGET_ACCEPT_RATE`  
Bayesian pilot parameter estimation.

`OptimizationRegime`, `ProblemFeatures`, `RegimeError`, `select_regime`, `arm_prior_boost`, `arm_slice_multiplier`, `order_arms`, `preferred_arm_tail`, `regime_exploit_prob`, `regime_exploit_width`, `check_accept_path`, `exact_accept_allowed`, `require_accept_compatible`  
regime classification and portfolio arm priors.

`TpeCategorical`, `TpeContinuous1d`, `DEFAULT_ALPHA`, `DEFAULT_GAMMA`  
tree-structured Parzen estimators.

`ShootDirection`  
transition-path shooting helper.

### Checked forms

A plain driver panics or aborts on a box, a start or a count that it cannot use. Its checked form takes the same arguments and refuses such input with an `InputError` before the first call of the objective.

`InputError`  
the refusal of a box or a start, of another argument, or of a count that no memory holds.

`try_bounds`, `try_search_box`, `try_search_box_with_fixed_axes`, `try_low_discrepancy_points`  
boxes, starts and points. A search box has finite sides with the low bound below the high one, and the fixed-coordinate form also takes equal bounds.

`try_boltzmann_in_box`, `try_fast_in_box`, `try_gsa_in_box`, `try_run_rs`, `try_run_rs_variant_from`, `try_run_rs_qmc_variant_from`, `try_hmc_sa`  
annealing variants and their runs. `try_run_rs` checks no arguments. It returns the error of a sampler that stops the run, which can come after calls of the objective. `try_hmc_sa` can return such an error too.

`try_projected_gradient_polish`, `try_qmc_projected_gradient_polish`, `try_shifted_qmc_projected_gradient_polish`, `try_qmc_best1bin_scout`, `try_qmc_gsa_global_search`, `try_qmc_gsa_global_search_from`, `try_qmc_trust_region_poll`, `try_pilot_draws_qmc`  
polishes, scouts and pilot draws.

`try_estimate_gle_omega0`, `try_gle_langevin_sa`, `try_gle_langevin_adaptive_sa`, `try_gle_langevin_preconditioned_sa`, `try_additive_independence_sa`, `try_dmc_population_optimize`, `try_run_dmc_population_seeded`, `try_gpmd_optimize`, `try_amsa_optimize`, `try_bfwt_optimize`  
single searches.

`try_box_ensemble_optimize`, `try_box_ensemble_optimize_with_coverage`, `try_ensemble_hop_optimize`, `try_ensemble_hop_optimize_with_config`, `try_portfolio_optimize_from`, `try_portfolio_ensemble_optimize`  
ensembles and portfolios.

Constructors and methods have checked forms as well.

`Config::try_for_scales`, `Config::try_for_points`, `Config::try_recommended_for_pair`, `Config::try_for_molecular`, `Config::try_recommended_molecular`, `Config::try_with_species`, `Config::try_with_rigid_bodies`  
presets of a cluster search.

`Config::check_settings`, `Config::try_update`  
the documented range of every setting. `Config::try_update` keeps a change only when the result lies in these ranges.

`PairPotential::try_new`, `BinaryLennardJones::try_new`, `SuttonChen::try_new`, `Gupta::try_zinc`, `Tip4pCluster::try_new`, `GminTip4p::try_new` and the other checked constructors of these types  
potentials of too few points, of more than the memory holds, or with a parameter that is no usable number. For a state of the wrong length each type has a checked evaluation, such as `Gupta::try_value_and_gradient`.

`potentials::try_rigid_from_ohh`, `potentials::try_energy_ohh`, `potentials::try_block_from_interleaved_gmin`, `potentials::try_interleaved_gmin_from_block`  
coordinates that are not whole molecules.

`LogCool::try_new`, `ReciprocalCool::try_new`, `TsallisCool::try_new`, `Gaussian::try_new`, `Cauchy::try_new`, `TsallisVisit::try_new`, `TsallisAccept::try_new`  
schedules, moves and acceptance rules with a parameter that is infinite or NaN.

The cluster searches `cluster_search::search`, `cluster_search::search_from` and their forms with a checkpoint or a history have always returned a result with an error type. They return `SearchError::InvalidConfig` for a setting that they cannot use and `SearchError::InvalidInput` for a start or a potential of another size, before the first call. They still take the values that switch a part off, such as an infinite `Config::screen_margin`.

### Replica-exchange and barrier tempering

`IndexProcess`, `Ladder`, `ReplicaMove`, `ReplicaTarget`, `SwapScheme`, `TARGET_SWAP_ACCEPT`, `beta_step_for_acceptance`, `biased_swap_log_ratio`, `swap_log_ratio`, `swap_probability`  
bias-aware replica exchange, non-reversible sweep indexing, and barrier-calibrated temperature ladders.

``` rust
use anneal_core::{
    ANNEAL_VERSION, DEFAULT_HIT_TOL, Ladder, SwapScheme, TARGET_SWAP_ACCEPT,
    beta_step_for_acceptance, energy_hits, qmc_skip_from_seed,
};

assert!(!ANNEAL_VERSION.is_empty());
let ladder = Ladder::from_temperatures(&[1.0, 2.0, 4.0], SwapScheme::DeterministicEvenOdd);
assert_eq!(ladder.len(), 3);
assert!(energy_hits(-10.0 + DEFAULT_HIT_TOL, -10.0, DEFAULT_HIT_TOL));
assert!(qmc_skip_from_seed(7) > 0);
assert!(beta_step_for_acceptance(2.0, TARGET_SWAP_ACCEPT) > 0.0);
```
