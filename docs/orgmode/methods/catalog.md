# Method Catalog

Every algorithmic mechanism in `anneal-core`, grouped by role. Each entry gives what the mechanism does, its key types and functions with `file:line` references, the constants or defaults it fixes, and what it feeds or consumes elsewhere in the crate. Read alongside [composition.org](composition.md), which walks one cooperative run step by step and names each mechanism as it fires.

## Local search

Mechanisms that operate inside one replica's own perturb-quench chain: deciding whether a trial is worth finishing, which move to try, when the chain is trapped, and how to leave.

### Screening quench predictor

What it is: a running fit to a partial relaxation's energy trace that decides, before the relaxation finishes, whether it can possibly beat the incumbent. It extrapolates the geometric decay of successive energy decrements in log space and reports a verdict once the extrapolated limit is separated from the incumbent by a confidence margin.

Key types and functions: `Prediction`, `Verdict` (`Hopeless` / `Promising` / `Undecided`), `QuenchPredictor` at src/quench.rs:96, its `predict` method (src/quench.rs:159) and `observe` (src/quench.rs:133).

Constants and defaults: `warmup = 4` decrements before any verdict is allowed (three decrements is the minimum to fit a rate and a residual); `confidence = 2.0` standard deviations; `margin = 1e-3` extra separation beyond the fitted uncertainty (src/quench.rs:115-123).

Feeds/consumes: wired into the driver's `adaptive_screen` config flag (src/methods/cluster_hopping/config.rs:640) and the staged/screened relaxation logic inside `run_with_gradient` in src/methods/cluster_hopping.rs. Complementary to, and separately switched from, the Bayesian screen below.

### Bayesian cost-asymmetric screen

What it is: a conjugate Bayesian linear model (Normal-Inverse-Gamma posterior) over the drop between a cheap partial ("screened") relaxation and the full one, used to decide whether a trial deserves the full, charged relaxation. The decision threshold is derived from the relative cost of a wasted full relaxation against a missed improvement, not tuned by hand.

Key types and functions: `Screen` (src/screen.rs:62) with `observe`, `predict`, `decide`, `probability_of_improvement`; `cost_asymmetric_threshold` (src/screen.rs:46); `DropModel` (src/screen.rs:221), the companion model of the remaining energy drop a purchased screen still owes.

Constants and defaults: threshold derivation `p > Q / (Q + R) = (R - S) / (2R - S)` where `S` is screen steps and `R` is full relax steps; for the measured hop (`S=25`, `R=200`) this is `7/15` (src/screen.rs:38-45). Ridge prior precision `1e-3 * I`, inverse-gamma `a0 = b0 = 1e-3` (src/screen.rs:97-99). Config-side knobs: `bayes_screen`, `bayes_exploration`, `bayes_threshold`, `bayes_warmup` (src/methods/cluster_hopping/config.rs:315, 454-460). `Config::derived` sets `bayes_threshold` from `cost_asymmetric_threshold(screen_steps, relax_steps)` (src/methods/cluster_hopping/config.rs:824-831).

Feeds/consumes: controls whether a trial proceeds to full relaxation inside the hop loop; independent of, and switchable alongside, the quench predictor and `return_screen`.

### Return screen

What it is: abandons a trial whose short relaxation is heading straight back into the current basin, before paying for the full relaxation. Near a deep minimum roughly nineteen proposals in twenty return, so most of the budget otherwise goes to relaxations into the basin already occupied.

Key types and functions: config flags `return_screen`, `return_polish`, `return_polish_after` (src/methods/cluster_hopping/config.rs:545-565).

Constants and defaults: measured separation on a shape distance after a partial relaxation, returns vs. escapes: 0.160 vs. 1.846, 97% of pairs ordered correctly at thirty iterations (config.rs:547-549). On by default in `Config::recommended` (src/methods/cluster_hopping/config.rs:768).

Feeds/consumes: complements the Bayesian screen; both exist to spend charged evaluations only where they are likely to pay.

### Calibrated energy screen

What it is: the margin screen refuses a trial whose partial relaxation lands more than `screen_margin` above the incumbent. A partial relaxation still has some way to descend, and how far is a property of the potential and of `screen_steps`, not a constant: a 15-step pass on rigid TIP4P leaves tens of kJ/mol, a 25-step pass on Lennard-Jones a few epsilon. The calibrated screen credits each trial with the upper decile of the descent `partial - full` over the last 256 full relaxations before comparing.

The trials a screen passes are the ones with little left to descend, so a window of those alone underestimates the descent of the ones it refuses, and the screen tightens on itself: on TIP4P20 it refused 99.7 per cent of hops and visited 1377 basins in 1e7 force calls. Every eighth refusal is therefore relaxed in full anyway, and its descent enters the same window.

A full relaxation that ends on its step cap below the incumbent is continued, `relax_steps` at a time and up to eight more times, until it stops descending (`finish_improving`). Only a converged structure is recorded, and on TIP4P20 at 80 steps a 3e5-call run converged 70 of its 13329 relaxations, screens included, so at most 70 of its 832 full ones.

Key types and functions: `ScreenDescent` (src/methods/cluster_hopping.rs:1517) with `observe`, `allowance` and `audit`; `finish_improving` (src/methods/cluster_hopping.rs:1565); config flags `calibrated_screen` and `finish_improving` (src/methods/cluster_hopping/config.rs:862, 871), both on in `Config::with_scales` and so in every preset.

Constants and defaults: window 256, warmup 8 full relaxations (the credit is zero before), quantile 0.9, one audit in 8 refusals, 8 continuations. A drop below zero counts as zero.

Measured on development seeds (seed 1000, not the board's 314159 plus the start index), the stock presets with the fixed 25 kJ/mol margin and with both mechanisms: TIP4P10, 256 starts at 1e6, `Config::for_tip4p` 78681 (255 solved) to 15870 PAR-2 force calls, `communicating_tip4p` 92738 (254) to 16369, `recommended_tip4p` 97903 (255) to 18397, all 256 solved after. On Lennard-Jones, where the fixed margin was already near its best, LJ75 `communicating` on 32 starts at 1e6 went from 83201 to 52960 and LJ38 `communicating` on 100 starts at 2e6 from 5362 to 5860.

Feeds/consumes: reads the incumbent from the ledger, like the margin screen it replaces; the Bayesian screen, when on, decides instead.

### Staged quench

What it is: before the full screening relaxation, settles only the moved atoms (one to three, for the measured-productive moves) in their frozen environment. A k-atom settle costs a fraction of the full `n(n-1)/2` pair evaluation, charged fractionally through `Ledger::charge_frac` (src/methods/cluster_hopping.rs:341).

Key types and functions: config flags `staged_quench`, `settle_iters` (src/methods/cluster_hopping/config.rs:426-428).

Feeds/consumes: cheapens the first stage the screening quench predictor and Bayesian screen both act on.

### Move kernels (classical typed-algebra layer)

What it is: the crate's generic simulated-annealing `MoveKernel` trait and its proposal distributions, shared by the classical SA drivers (portfolio, parallel tempering) rather than specific to cluster search.

Key types and functions: `MoveKernel<T>` trait (src/movekernel.rs:16); `Gaussian` (src/movekernel.rs:32), isotropic normal proposal; `Cauchy` (src/movekernel.rs:64), heavy-tailed symmetric proposal, the `q_v = 2` case of the generalized visiting distribution; `TsallisVisit` (src/movekernel.rs:137), the Tsallis/GSA visiting kernel with tail index `q_v in (1,3)`, sampled by the Schuur/Xiang transform used by GenSA and SciPy `dual_annealing`.

Constants and defaults: `VISIT_TAIL_LIMIT = 1.0e8` (src/movekernel.rs:143), matching SciPy's tail clip. Literature default `q_v = 2.7`.

Feeds/consumes: implements law L2 of the typed algebra (proposal support must lie within the neighborhood); used directly by `ClusterMove::Visit` (below) and by the portfolio's Tsallis-visit arm.

### Cluster proposal library

What it is: the cluster-specific move set and the enum that dispatches among its members. A `MoveLibrary` is one named combination of kernels selected by a preset; `ClusterMove` is the static kernel enum, kept as an enum rather than a trait object so the generic `propose` stays monomorphized per call.

Key types and functions: `MoveLibrary` (src/methods/cluster_hopping/moves.rs:12) with variants `WalesDoye`, `Atomic`, `Lean`, `LeanBurst`, `LeanBurstHollow`, `LeanBurstFill`, `Visit`, `Twin`, `SelfReseed`, `LearnedReseed`, `Reseed`, `GrowthAndTwin`, `Molecular` and `RigidBody`; its `kernels` method (moves.rs:112) composes the move arms. `ClusterMove` enum (moves.rs:431) with variants `AllPoints`, `SinglePoint`, `Visit`, `Burst` (composed surface relocations, one acceptance test per excursion), `GroupRelocate` / `GroupBurst` / `GroupShake` (rigid molecular analogues), `SurfaceRelocate`, `HollowRelocate` / `HollowFill` (dynamic-lattice relocation and sweep), `EnergyLattice` (a Boltzmann-weighted exchange of a high-energy atom), `ShellRotate`, `Symmetrise`, `OrbitComplete` (orbit completion of the incumbent, as a proposal), `PointSymmetrise` (a proposal onto a detected point group), `SoapRepel` (a descriptor-space step away from packings the population already occupies), `Twin` (reflect across a dense plane), `Reseed` (regrow from a named packing or from the structure's own local order, the only kernel that crosses a funnel boundary in one step; see <span class="spurious-link" target="*Descriptors and identity">*descriptors*</span> / `crate::lattice`), `Angular` (Wales-Doye worst-bound-point move), `SpeciesSwap` (exchange coordinates of unlike species), the rigid-body kernels `RigidTranslate`, `RigidKick`, `RigidRotate`, `RigidRelocate`, `RigidTranslateOne`, `RigidRotateOne`, `RigidReorient`, `RigidOrientAll` and `RigidReverseCycle`, the water-network kernels `GroupCycleReverse` and `GroupRewire`, `Plane` (rotate or reflect the atoms on one side of a random plane), `Soap` (descriptor-space pullback step; see the SOAP entry below) and `Torsion` (turn one side of a rotatable covalent bond). `worst_bound` / `worst_bound_scaled` (moves.rs:1247/1258) decide when a point is loose enough for the angular move. `connectivity_groups` (moves.rs:1490) derives rigid molecular groups from the current bonding rather than a fixed declaration.

Constants and defaults: `LennardJonesPreset` and `MolecularPreset` (src/methods/cluster_hopping/preset.rs) fix the dimensionless coefficients (e.g. `MERGE_RADIUS = 0.7`, `TEMPERATURE = 0.8`, `BIAS_HEIGHT = 0.25`, `SOAP_RMSD = 0.35`, `SOAP_CUTOFF = 3.5`, `MIN_SEPARATION = 0.85`) multiplied by declared length/energy scales. `Config::recommended` (src/methods/cluster_hopping/config.rs:1932) selects `MoveLibrary::LeanBurst` at every size, with the SOAP arm and Thompson allocation over the arms. Like `Config::communicating`, it completes the core's orbit on every new basin and, below 98 points, draws between the plain and the two-phase relative 0.7 surface. A stuck chain can complete into the deposited basin of the lowest structure seen (`stalled`, `returns_to_deposit` and `returns_to_best` in src/methods/cluster_hopping.rs). The deposits can then refuse the completion under the same biased Metropolis test as a hop (`biased_metropolis`). Any other completed structure faces the raw energy test. Under a shared minimum history each minimum is completed once, by the chain that claims it first (`claim_completion` in src/methods/minima_hopping/history.rs, asked for by the hop loop in src/methods/cluster_hopping.rs). Every completion product is reported to the history, and a completion skips a candidate that repeats an earlier one.

`Config::surface_hop_on_best` is off by default. The hop loop records the flag and does not quench surface candidates, so a run that sets it still prints a surface-hop count of zero. `packing::surface_hops` lists the candidates. On the 9-6 N=78 shelf fixture, quenching those candidates by hand reaches the global minimum. That check is `tests/surface_hop.rs`, and it is not a search.

Feeds/consumes: selected per-config by `MoveLibrary::kernels`; chosen per-hop by the allocators below (`allocate_moves` / `contextual_moves` / `depth_reward`); the `Soap` variant consumes the descriptor-space pullback machinery.

### Basin-identity and collective-variable bias

What it is: two complementary bias mechanisms. `WellTemperedBias` deposits a Gaussian bump on a hand-chosen low-dimensional collective variable (Barducci-Bussi-Parrinello well-tempered metadynamics). `BasinBias` instead keys deposits on discrete basin identity via a `Fingerprint`, removing the need to choose a CV coordinate; it is the superbasin escape acceleration of Chatterjee and Voter with the well-tempered weight on top. `BasinIndex` splits out the identity-only half (no potential attached) for mechanisms that need "have I been here before" without depositing. Its lookup walks the stored centres newest first and returns the first within the merge radius. A key test and a suffix test drop far centres, and for a Euclidean metric so does a lower bound from sums over 32-entry blocks, which allows for rounding so that the answer is the one the full distance gives.

Key types and functions: `Bias` trait (src/bias.rs:35); `WellTemperedBias` (src/bias.rs:63); `BasinBias<F: Fingerprint>` (src/bias.rs:698); `BasinIndex<F: Fingerprint>` (src/bias.rs:895); `Fingerprint` trait (src/bias.rs:1589); `SortedPairs` (src/bias.rs:1606), the default permutation/translation/rotation-invariant fingerprint for point sets.

Constants and defaults: deposit rule `w_k = w_0 * exp(-V_{k-1}(s_k) / ((gamma - 1) * T))`; config knobs `bias_height`, `bias_gamma`, `merge_radius`, `adaptive_height`, `height_revisits` (config.rs:75-94, 599-601). Measured motivation: at 38 points the ico/decahedral fourth Steinhardt parameter separates by 0.19, at 75 points by only 0.023 (narrower than a sensible deposition width), which motivates keying on identity instead (src/bias.rs:271-291).

Feeds/consumes: consumed by the hop loop's acceptance/tabu logic in `run_with_gradient`; the fingerprint can be `SortedPairs` (descriptor space) or, with the `ira` feature, `IraPassthrough` / `IraMetric` from [the shape module](catalog.md).

### Density-of-states, flat histogram, and energy bias

What it is: three related mechanisms that target the **quenched-energy** coordinate instead of (or on top of) coordinate/descriptor space; a per-basin bias cannot fill a whole funnel of exponentially many basins. `DensityOfStates` builds a Wang-Landau-style posterior over `S = ln g` on a binned energy coordinate. `CutWeight` is a flat-below/suppressed-above target (flat sampling over the whole range wastes budget on the high-energy sea). `EnergyBias` deposits a well-tempered bias directly in quenched energy, filling the funnel floor rather than one basin at a time.

Key types and functions: `DensityOfStates` (src/dos.rs:96); `Weight` (src/dos.rs:539); `CutWeight` (src/dos.rs:617) and `cut_from` (src/dos.rs:640); `EnergyBias` (src/dos.rs:972) and `EnergyBias::from_sample` (src/dos.rs:1006).

Constants and defaults: `BINS = 96` (src/dos.rs:92); `EnergyBias::FILL_DEPOSITS = 100.0`, the number of deposits that fill a one-standard-deviation well (src/dos.rs:993); tempering set by `(gamma - 1) T = sigma` and `w0 = sigma / FILL_DEPOSITS`, so no scale is system-specific. Config knobs: `flat_histogram`, `flat_sweep`, `flat_quantile`, `statistical_temperature`, `energy_bias` (config.rs:321-388). Measured: at 38 points, flat-over-visited-range solved 3/24 seeds vs. 15/24 for plain Metropolis (src/dos.rs:594-616); per-basin bias alone left 12 of 17 failing seeds stuck at exactly the same icosahedral-funnel floor energy (src/dos.rs:947-956).

Feeds/consumes: an alternative/complementary acceptance and deposit target to `BasinBias`, wired into the same hop loop (src/methods/cluster_hopping.rs:2808-2913 region shows the deposit and sweep-refresh logic inline). On a replica ladder under `statistical_temperature` only the rungs at ratio one feed `DensityOfStates`, the coldest rung alone unless the ladder is flat, and with `flat_histogram` on as well the flat-histogram window and its sweeps come from that rung alone too: a hotter rung stands with another weight than the one the estimator fits, and its counts would bias the estimate (measured on LJ13, they heated every rung). That isolation slows learning. On a ladder of R rungs taking turns the density of states records one hop in R, so the estimate learns about R times slower and first takes over after about R times `flat_sweep` hops: at hop 750 rather than 400 on two rungs at the default sweep. The energy bias is one function every rung reads over its own temperature; its tempering factor and its deposits read the temperature the coldest rung would hop at from the state it holds, so neither depends on which rung fills the sample or deposits, and `(gamma - 1) T = sigma` holds at the temperature the sample was filled at.

### Stall escapes

What it is: a family of mechanisms triggered only when the chain has stopped improving, each answering a different way of being stuck.

- Soft-mode climb (`escape_on_stall`, config.rs:196): Lanczos soft-mode estimate, then climbs past the saddle with feedback overshoot. Escalates over `minima_hopping`'s always-on scaled move. Costs ~637 charged evaluations vs. ~30 for a plain hop; run only on stall it costs a few percent of budget (config.rs:187-195).
- Trail-on-stall (`trail_on_stall`, config.rs:205): re-enters the basin's **entry point** (the accepted trial partway down from the ridge) with an outward push, cheaper than re-climbing.
- Tabu quarantine (`tabu_on_stall`): a stalled chain is named, and a later accept of that name is refused, replacing a soft well-tempered penalty that measurably failed to outrun the entropic lockout. Distance keying names the occupied geometry on a bounded shelf. The shelf match is the escape step together with the energy. `stall_count` (`StallCount`) chooses how `Outcome::tabu` counts distance-keyed stalls. `empty_funnel` is the default. Under that default, distance keying leaves the funnel list empty and counts the shelf. That empty list does not refuse a return inside the merge radius. `union` counts the shelf plus any funnel the shelf misses, and both refusal lists stay. A positive infinity radius is an unbounded ball. When a shelf row exists, that ball holds every funnel. A radius that is not a ball holds only an identical fingerprint. `longer` counts the longer of the two lists under distance keying and also keeps both lists. Any other keying adds the two lengths. `step` counts a distinct funnel inside the merge radius when the escape step misses it, and both lists stay. Union treats that funnel as held. An escape step that is not a shelf length holds only an identical fingerprint. Under distance keying with `union`, `longer` or `step`, the funnel list also refuses a return on a skipped basin scan. Other keyings name the funnel fingerprint. They refuse a later accept inside its merge radius. A stall arm that lands back on that shelf is a non-leave. That landing earns no leave depth. `gradient_free_climb` chooses what a climb with no gradient does in a stall draw beside another arm. `fallthrough` is the default. Under Fallthrough, the climb leaves the clock for another ready arm. Fallthrough enters the climb when no other arm can answer. `enter` clears the stall clock when that climb is drawn. `yield` does not enter the climb from a draw among several arms. A lone climb clears the clock under every choice. A directed multi-species seat move clears it under every choice. A climb with a gradient is unchanged. `plateau_climb` chooses whether a call-plateau leave follows `gradient_free_climb`. `directed` is the default and keeps that leave on the climb. Beside an armed cap turn, Directed keeps that climb in the leave draw under every `gradient_free_climb` choice. `follow` uses the climb choice on the call plateau. Under Follow, Yield and Fallthrough hand a gradient-free climb that cannot move a seat to another armed stall arm, such as the cap. Fallthrough enters the climb when every other arm declines. A shelf return leaves a cleared clock as it is. The other arms keep the stall clock they had. `tabu_capacity` of zero holds none.
- Restart-on-stall (`Config::restart_on_stall` in config.rs): restarts the walker from a fresh random configuration but **keeps the bias**, so the landscape memory (not the walker) survives. Off in `Config::recommended` and so in `Config::derived` and the binary and rigid-water stock presets; a caller sets it to opt in.
- Path-on-stall (`path_on_stall`, config.rs:573; src/path.rs): `transverse_path` (src/path.rs:110) relaxes images perpendicular to the path tangent between the current structure and an archive member, so the corridor between funnels is sampled instead of jumped; `interpolate_path` (src/path.rs:188) relaxes interpolated images; `StallDetector` (src/path.rs:246) decides when hopping has stalled enough to justify the expense.
- Symmetrise-on-stall (`symmetrise_on_stall`, config.rs:259; src/symmetrise.rs): `detect` (src/symmetrise.rs:202) finds the best approximate rotational symmetry over directions derived from the inertia tensor and centroid-to-point/pair-midpoint directions; `symmetrise` (src/symmetrise.rs:285) averages each point around its orbit; withheld when the structure is already icosahedrally dominated (`ih_dominated`, src/soap.rs:1088), so the mechanism never invents a packing the observed cloud does not have. The hop passes `SoapSpec::at_length(length_scale)`, so the 555 test bonds the first shell at the preset's own length.
- Cap turn (`Config::cap_twist`, src/cap_twist.rs): turns the cap beyond half a layer from a well-coordinated pivot by $`\pi/k`$ about the pivot's own k-fold rotation line, k from 3 to 6, read off the shell's best rotational self-map. About a five-fold rotation line this is the icosahedral-to-decahedral twist; about a three-fold rotation line the fcc-to-hcp stacking change. A learned allocator draws it against the climb on a call-plateau leave and as one more stall arm. `PlateauClimb::Follow` can move that leave to the stall allocator. Off by default; unlabelled atomic chains only.
- Funnel tracking (`track_funnels`, config.rs:244; src/funnel_spectral.rs): builds a transition graph on accepted hops keyed by basin identity; `Partition` (src/funnel_spectral.rs:43) and `FunnelSpectrum` (src/funnel_spectral.rs:85) compute the Fiedler vector of the normalised Laplacian as a continuous collective variable for an extra well-tempered bias, replacing a hand-chosen order parameter.

Constants and defaults: `escape_stall_patience` is a floor. The chain is stalled once `quiet` reaches the larger of that floor and `escape_stall_factor` times the longest quiet stretch already survived (src/methods/cluster_hopping.rs:5097). Those defaults are 5000 and 2.0 (src/methods/cluster_hopping/config.rs:2331). A fixed patience of 400 scored 2 seeds in 8 against 9 in 16 without it (src/methods/cluster_hopping/config.rs:662). `STALL_LEAVE`-style thresholds recur elsewhere in the crate at value 8 (see [catalog policy](catalog.md) and [swarm role](catalog.md)).

Feeds/consumes: all controlled by the same stall detector state inside `run_with_gradient`; several (path, symmetrise, tabu) read the bias's or the archive's own history rather than any external oracle.

### Calibrated merge radius and diversity annealing

What it is: rather than a hand-set merge radius (which does not transfer between cluster sizes or descriptor metrics), `calibrate_radius` sets the radius from the step length an accepted hop actually reaches. `DiversityAnnealer` separately anneals a **population** diversity threshold from wide to narrow across the budget, for bank-style runs. `StepCalibrator` is the general online-quantile primitive both build on.

Key types and functions: `StepCalibrator` (src/calibrate.rs:34); `DiversityAnnealer` (src/diversity.rs:58) and `DiversityAnnealer::from_population`.

Constants and defaults: config knobs `calibrate_radius`, `calibrate_quantile`, `calibrate_warmup`, `diversity_floor` (config.rs:505-509, 585-593). Measured: annealing 0.7 down to 0.07 took a run from 250 basins at 25 revisits to 4423 basins at 2.6 revisits, and the best found from -396.282 to -394.629 (config.rs:589-592).

Feeds/consumes: sets `merge_radius` consumed by `BasinBias` and by the [CSA bank](catalog.md)'s admission threshold.

### Escape activation (softest-mode climb)

What it is: climbs a structure out of its current basin along the softest curvature direction rather than displacing it randomly. Barkema and Mousseau (Phys. Rev. Lett. 77, 4358, 1996) and Malek and Mousseau (Phys. Rev. E 62, 7723, 2000): push along the mode, relax the perpendicular components to stay on the valley floor, and repeat until the curvature along the mode turns negative, which means the ridge is behind and a quench from there falls into a different basin. Measured on LJ38: 576 of 959 straight-displacement quenches returned to the basin they left and only 10 found anything new, against activation's crossing test (activation.rs:9-11).

Governing stopping rule: climb while $`\lambda_{\min} \geq 0`$ or $`\mathrm{sign}\cdot(g\cdot v) \geq 0`$; stop and overshoot once $`\lambda_{\min} < 0`$ and $`\mathrm{sign}\cdot(g\cdot v) < 0`$ (activation.rs:206-221), where $`\lambda_{\min}`$ is the softest curvature from a Lanczos pass and $`v`$ is the direction of travel along the mode.

Key types and functions: `Activation` config (src/methods/activation.rs:37); `ActivationOutcome` (activation.rs:93); `activate` (activation.rs:114, the climb loop: curvature pass via `crate::curvature::curvature_features`, perpendicular relaxation capped by `perp_max_move`, refresh cadence `refresh`, overshoot past the turning point).

Constants and defaults: `step = 0.2`, `max_steps = 24`, `perp_steps = 3`, `perp_rate = 0.02`, `perp_max_move = 0.05`, `lanczos_steps = 12`, `refresh = 3`, `overshoot = 1.5` (activation.rs:77-88); the `perp_max_move` cap exists because a fixed rate is unsafe on a gradient spanning decades; measured on LJ38, an uncapped perpendicular step reached a minimum in only 6 of 1589 relaxations, returning a structure with gradient 1.0 where a minimum has 1e-6 (activation.rs:52-58).

Feeds/consumes: consumes `crate::curvature::curvature_features` for the Lanczos mode and shares the perpendicular-projection convention with `crate::path` (activation.rs:27-30); called from `cluster_hopping`'s soft-mode-climb stall response (cluster_hopping.rs:40, 3353-3362), documented as a black-box call site under [stall escapes](catalog.md) above ("Soft-mode climb … Escalates over `minima_hopping`'s always-on scaled move"); this section documents the climb mechanism itself. `EscapeFeedback` (below) sets how far to climb; `activate` decides when to stop.

### Minima-hopping escape feedback (`EscapeFeedback`)

What it is: history-conditioned escape feedback after Goedecker's minima hopping (Goedecker, J. Chem. Phys. 120, 9911, 2004), distinct from and complementary to this crate's basin bias. Basin bias raises the **potential** on a revisited basin (Metropolis on $`F+V`$); escape feedback instead scales the **next escape attempt**, growing geometrically on a revisit and shrinking on a discovery, so a chain that keeps returning to one basin escalates until it leaves while a chain finding new structures settles down to explore them. Goedecker argues against flooding transition regions; this crate likewise keeps the two mechanisms separate: the corridor between funnels must stay crossable, so the response to a revisit should be a harder push, not a higher potential where the chain needs to pass (minima_hopping.rs:20-29). Schoenborn, Goedecker, Roy and Oganov (J. Chem. Phys. 130, 144108, 2009) add feedback proportional to visit count and report this finds the LJ75 Marks decahedron where a cut-and-splice evolutionary algorithm does not.

Governing update: on a revisit, escape scale $`s \mathrel{*}= \beta_{same}`$ (same basin) or $`s \mathrel{*}= \beta_{known}(1+c\,v)`$ (a different basin seen $`v`$ times before, the Schoenborn enhancement); on a discovery, $`s \mathrel{*}= \beta_{new} = 1/\beta_{same}`$; $`s`$ is clamped to its floor/ceiling on every update (`observe`, src/methods/minima_hopping.rs:162, defaults $`\beta_{same}=\beta_{known}=1.05`$, $`c=0.1`$). Acceptance of an energy rise $`\delta`$: accept iff $`\delta < \tau`$, then $`\tau \mathrel{*}= \alpha_{accept}=1/1.05`$ on acceptance or $`\tau \mathrel{*}= \alpha_{reject}=1.05`$ on rejection, clamped to $`[10^{-9}, 10^6]`$ (`accept`, minima_hopping.rs:192), an adaptive threshold rather than a Metropolis temperature, since "a temperature cold enough to polish cannot cross and one hot enough to cross cannot polish" (minima_hopping.rs:188-191).

Key types and functions: `Visit` (minima_hopping.rs:42, `Same` / `Known` / `New`); `EscapeFeedback` (minima_hopping.rs:58); `observe` (minima_hopping.rs:162); `accept` (minima_hopping.rs:192); `discovery_rate` (minima_hopping.rs:210).

Constants and defaults: `escape_ceiling = 4x` the starting scale (minima_hopping.rs:89), priced by measurement: at a ceiling of 64 an LJ38 run paid 138 charged evaluations per hop against 39 without the controller, buying 2173 hops instead of 7775 at the same budget and solving 1 seed in 8 where the plain chain solved 8: "escalation that prices itself out of the budget is not escalation" (minima_hopping.rs:84-88).

Feeds/consumes: constructed and driven by `cluster_hopping::run_with_gradient` (`EscapeFeedback::new` at cluster_hopping.rs:1351, `feedback.observe` at 1801/1853/2638/2644/3381, `feedback.escape()` scaling the library move at 2037-2041 and the soft-mode climb's overshoot at 3348-3352, `feedback.accept` deciding uphill trials at 2645), documented as a black-box call site under [stall escapes](catalog.md) above; this section documents the feedback mechanism itself.

### Objective-driven cluster search (`search`)

What it is: the caller-facing entry point that wraps `cluster_hopping::optimize_with_gradient` around any `DifferentiableObjective<f64>`, building the relaxation, charging every evaluation to the ledger, and counting convergence outcomes. Exists so callers stop hand-writing the same relax/charge/count glue: an rgpot potential reaches the driver as an `Objective<f64>` by the same route as one defined in this crate, and neither the driver nor `search` can tell the two apart (cluster_search.rs:9-16).

Key types and functions: `search` (src/methods/cluster_search.rs:116); `RelaxStats` (cluster_search.rs:33, screen/full/check charged splits, `screen_share`); `CONVERGED_GRADIENT = 1e-3` (cluster_search.rs:102, the max-component gradient threshold for calling a relaxation converged).

Feeds/consumes: consumed by `src/potentials.rs`, `src/python.rs`, `src/catalog_rpc/server.rs`, and the `molecular_cluster`, `slab_adsorption` and `cluster_bench` examples as the objective-generic entry to the cluster driver.

## Learned allocation

Mechanisms that decide, from evidence accumulated during the run itself, which move or temperature to use next, without a fixed schedule.

### Budget-window temperature

What it is: a closed-form temperature law clamping the design point into a window where descent and escape are both feasible: `T = clamp(theta * g / d, b / ln(B + e), 2g / d)`. The ceiling is the sphere-model descent boundary; the floor is a birth-death escape requirement (a barrier of depth `b` is not crossed within `B` remaining proposals below it). On a funnelled landscape the window is often empty, which the law reports as escape-forced rather than hiding.

Key types and functions: `BudgetWindowTemperature` (src/allocate.rs:34).

Constants and defaults: config knob `theta` (must lie strictly below 2), `budget_window` toggle (config.rs:94-106). `Config::derived` sets `theta = 0.5`, i.e. the midpoint of the descent window (config.rs:817-831).

Feeds/consumes: replaces the fixed `temperature` field when enabled; the gap is measured against the incumbent and the barrier estimated from uphill steps the chain actually failed to take. On a cluster-hopping replica ladder it sets the coldest rung's temperature, every rung hops at its ladder ratio times it, and a rise a rung declines enters the barrier divided by that rung's ratio.

### Floored Thompson move allocator

What it is: a discounted Beta-Bernoulli bandit over move arms, with a decaying uniform floor `min(1, 1/m)` on round `m` so every arm stays reachable and the divergent-harmonic-mass restart guarantee (Robbins- Monro style) holds. Evidence is discounted so the allocator tracks a landscape whose best move changes as the search moves through it.

Key types and functions: `FlooredThompson` (src/allocate.rs:124); `beta_draw` (src/allocate.rs:437), a Beta draw built from two Gamma draws via Marsaglia-Tsang (src/allocate.rs:447), since the crate carries no dedicated Beta sampler.

Constants and defaults: config knob `allocate_moves` (config.rs:92). Portfolio-side scheduler constants derived from the problem rather than tuned: `SLICE_GRAD_EQUIVALENTS = 4`, `ROUNDS_PER_ARM = 8` (src/methods/portfolio.rs:88-91).

Feeds/consumes: selects among the `MoveLibrary` kernels each hop when `allocate_moves` is set; reused conceptually by the portfolio driver's own arm-selection bandit.

### Depth-reward allocator

What it is: rewards move arms by **how deep** the resulting quench went relative to the run's best known, rather than by acceptance or improvement alone. Beating the run's best is rare (about five events in ten thousand hops at 98 points), so an acceptance-rewarded allocator cannot tell a move that produces deep structures from one that is merely plausible; measured, this is exactly how an unsuited "twin" arm survives under acceptance-only reward. Each arm carries a Normal-Gamma posterior over depth with unknown mean and precision, drawn from via the Student-t posterior predictive.

Key types and functions: `DepthAllocator` (src/allocate.rs:770).

Constants and defaults: config knob `depth_reward` (config.rs:389-392); weakly informative prior `kappa = 1e-6`, `alpha = beta = 1.0` (src/allocate.rs:812-814). On by default in `Config::recommended` (config.rs:759).

Feeds/consumes: alternative reward signal for the same arm-selection slot `FlooredThompson` occupies; selected instead of it when `depth_reward` is set.

### Contextual move allocator

What it is: chooses the move from **where the chain is currently standing** rather than learning one success rate per move averaged over every situation. Built for moves with a precondition rather than a rate (the canonical case: the angular move only applies when a point crosses a pair-energy criterion, and a rate learned across "applicable" and "not applicable" situations describes neither).

Key types and functions: `BayesLinear` (src/contextual.rs:47), a conjugate Bayesian linear model sampled from (distinct from `crate::screen`'s posterior, which is only queried for a tail probability); `ContextualAllocator` (src/contextual.rs:107).

Constants and defaults: config knobs `contextual_moves`, `contextual_floor` (config.rs:304-306).

Feeds/consumes: a third alternative in the same arm-selection slot, context-conditioned rather than global or depth-conditioned.

### Regime selection and arm priors

What it is: classifies a problem's measurable features (box width, geometry) into a named optimization regime and biases the portfolio's arm priors and exploitation probability toward the arms known to suit that regime, without removing exploration. Values-only runs under the Auto policy (no gradient, no declared noise) bypass it for the portfolio's values-only loop, so the driver never runs the `MultimodalNoGrad` arm settings; only the regime functions themselves still read them.

Key types and functions: `ProblemFeatures` (src/methods/regime.rs:16); `OptimizationRegime` enum and `select_regime` (src/methods/regime.rs:70/110); `preferred_arm_tail` (src/methods/regime.rs:135); `arm_prior_boost` (src/methods/regime.rs:242); `regime_exploit_prob` / `regime_exploit_width` (src/methods/regime.rs:260/274); `check_accept_path` / `require_accept_compatible` (src/methods/regime.rs:325/309), which **refuse** exact Metropolis acceptance under `OptimizationRegime::StochasticNoise` (GJQ-style regime check).

Constants and defaults: `MULTIMODAL_MEAN_WIDTH = 9.0` (src/methods/regime.rs:66), the half-width above which a box counts as global multimodal.

Feeds/consumes: consumed only by the budget-only `portfolio` driver (group below), not by cluster hopping.

### Bayesian quench-drop model

What it is: the companion posterior to the cost-asymmetric screen, predicting the **remaining** energy drop still owed by a purchased partial quench, so a caller can refuse a trial whose landing sits on an already- known floor.

Key types and functions: `DropModel` (src/screen.rs:221).

Feeds/consumes: consumed alongside `Screen` in the same screening decision path.

### Delayed acceptance surrogate

What it is: a first stage decides acceptance on a cheap learned surrogate for the quenched energy (one evaluation, no gradient); only survivors are quenched, and a second stage subtracts the surrogate difference back out, making the composite step exactly reversible with respect to the true target for **any** surrogate. A poor surrogate costs acceptance rate, never correctness. It needs a single chain: a cluster-hopping ladder refuses it (see [the parallel tempering entry](catalog.md)).

Key types and functions: `crate::delayed::Surrogate` and its `predict_at` method (src/delayed.rs).

Constants and defaults: config knobs `delayed_acceptance`, `surrogate_tolerance` (config.rs:657-671).

Feeds/consumes: an alternative to the plain screen for the acceptance-uncertainty tradeoff, generalizing what the screen was reaching for.

## Descriptors and identity

The structural-fingerprint layer everything else keys basins, proposals, and catalog identity on.

### SOAP / ACE power spectra and analytic pullback

What it is: the crate's own SOAP (smooth overlap of atomic positions) power-spectrum implementation. It is the one every path uses, DECAF included (`decaf::atom_classes`); featomic only verifies it, under the `featomic` feature, by rebuilding the same rows on its spherical expansion. With analytic Jacobians and a Cartesian pullback (`J^+` via least squares) that turns a desired descriptor-space residual directly into a Cartesian displacement, no finite differences. Also carries the ACE nu=3 (three-body) invariant block and classifier- style diagnostics (never fed to a hop target as an oracle) for packing class.

Key types and functions: `SoapSpec` (src/soap.rs:37); `power_spectrum` (src/soap.rs:118); `local_spectra_z` (src/soap.rs:140), species-aware per-atom spectra; `local_nu3_z` (src/soap.rs:171), SOAP plus the two 4-body triple invariants; `jacobian_z` / `jacobian_nu3` (src/soap.rs:667/638), analytic Jacobians; `pullback_z` (src/soap.rs:794), the Cartesian step realizing a SOAP residual, with frozen-atom and mobile-mask support; `pullback_nu3` (src/soap.rs:861); `mean_residual_rms` (src/soap.rs:959); `prototype_spectrum` (src/soap.rs:982), diagnostic-only ideal-neighbourhood templates (0 = icosahedral, 1 = fcc cuboctahedron, 2 = hcp); `class_masses` (src/soap.rs:1068); `ih_dominated` (src/soap.rs:1088).

Constants and defaults: `SoapSpec` carries `n_max`, `l_max`, `rcut_nn` (cutoff in nearest-neighbour units). `SoapSpec::at_length` writes the default cutoff at another length. `contact_cutoff` is the common-neighbour contact cutoff of the icosahedral test and of the 555, 421 and 422 class masses. It is `CONTACT_CUTOFF = 1.35` at the default and scales with `rcut_nn`. Preset values `SOAP_RMSD = 0.35`, `SOAP_CUTOFF = 3.5` (LennardJonesPreset).

Feeds/consumes: consumed by `ClusterMove::Soap` for the hop proposal, by `DescriptorSpace` (below) for catalog descriptors, and by `boundary_transport` (via `horn_rotation`, src/boundary_transport.rs:197) for rigid alignment.

### featomic leftover hop

What it is: a SOAP-based structural hop using the featomic library's power-spectrum calculator, targeting the **leftover** (residual) of the high-angular-momentum channels rather than the full spectrum, since leftover RMS separates a local defect from packing identity better than a full-spectrum distance.

Key types and functions: `CALCULATOR = "soap_power_spectrum"`, `LMIN = 5` (src/featomic_hop.rs:22-24); `set_packing_archive` (src/featomic_hop.rs:53); `atom_leftover_rms` (src/featomic_hop.rs:321); `soap_cloud_mean` (src/featomic_hop.rs:358), the packing label used cooperatively (see composition doc); `soap_morphology` (src/featomic_hop.rs:368); `soap_bank_distance` / `soap_bank_distance_lmin` (src/featomic_hop.rs:383/395); `leftover_profile_distance` (src/featomic_hop.rs:416, retained only so a regression test can name the failure it replaced; it must not be called by the bank); `leftover_rms` (src/featomic_hop.rs:448).

Constants and defaults: `SOAP_DCUT_FALLBACK = 0.05` (measured: high-l mean SOAP of LJ75 Mackay vs. Marks is 0.163, of a structure to itself is 0; this floor sits below the packing gap and above numerical zero); `SOAP_PACK_MERGE = 0.10` (isomers of one packing sit below 0.4 of the 0.163 packing gap); `SOAP_PACK_GAP = 0.15` (src/featomic_hop.rs:26-44).

Feeds/consumes: consumed by `crate::methods::csa_cluster` (morphology acquisition model) and by the cooperative example's `CATALOG_COOP_WELLS` shared-archive path (see composition doc).

### Descriptor space schema

What it is: a versioned, stable specification of the multiscale invariant descriptor used for catalog identity (SOAP mean, SOAP variance, ACE nu=3 mean blocks), normalized so distances stay comparable across replicas and reproducible across releases.

Key types and functions: `DescriptorBlockKind` (src/descriptor_space.rs:12); `DescriptorBlockSpec` (src/descriptor_space.rs:23); `DescriptorSchema` (src/descriptor_space.rs:75); `DescriptorBlockMetadata` (src/descriptor_space.rs:123); `DescriptorVector` (src/descriptor_space.rs:182); `DescriptorSpace` (src/descriptor_space.rs:296), the evaluator bound to one immutable schema.

Constants and defaults: `NORMALIZATION_SCHEMA = "l2-v1"` (src/descriptor_space.rs:8).

Feeds/consumes: produced per-candidate in the cooperative example (`descriptor_space.describe`, see composition doc) and consumed by the census/catalog admission machinery below; the LJ-specific instance is `crate::catalog::lj::descriptor_space` (src/catalog/lj.rs:138).

### Regularized descriptor-to-Cartesian pullback (D21)

What it is: the general form of the SOAP pullback, solving a Tikhonov-regularized weighted least squares for the Cartesian step that best realizes a desired descriptor increment through a given Jacobian, after projecting out forbidden Cartesian modes (frozen coordinates, rigid-group internal motions, global translation).

Key types and functions: `PullbackConfig` (src/descriptor_space/pullback.rs:9, `damping`, `trust_radius`, `length_scale`); `PullbackConstraints` (src/descriptor_space/pullback.rs:20); `PullbackResult` (src/descriptor_space/pullback.rs:104); `regularized_pullback` (src/descriptor_space/pullback.rs:134).

Constants and defaults: `CONSTRAINT_EPSILON = 1e-12` (src/descriptor_space/pullback.rs:5).

Feeds/consumes: called by `catalog_policy::proposal::pullback_increment` (src/catalog_policy/proposal.rs:211) to turn a catalog-space target increment into a Cartesian proposal for the cooperative "explore"/"leave" actions (see [target-free proposal primitives](catalog.md) below).

### IRA/SOFI canonical order and shape distance

What it is: a permutation-and-frame-invariant point-set matcher. Rather than paying one IRA call per basin comparison (which does not scale to a bias holding thousands of basins), `CanonicalOrder` matches a structure once against a fixed reference to get a canonical atom order and frame; after that, comparing two structures already ordered against the same reference is plain Euclidean distance on aligned coordinates. This is the same idea as the `.con` format's pre-grouping index: carry the permutation rather than quotienting it away.

Key types and functions: `ShapeError` (src/shape/mod.rs:84); `Match` (src/shape/mod.rs:133); `CanonicalOrder` (src/shape/mod.rs:180) and its `Fingerprint` impl (src/shape/mod.rs:239); `match_shapes` (src/shape/mod.rs:274), an optimal match with `kmax_factor` bounding IRA's candidate-frame search (default 1.8, IRA's own equal-size example value); `IraPassthrough` (src/shape/mod.rs:415, defers to `IraMetric` rather than returning a vector, since "optimal over all permutations" cannot be expressed as a fixed-length descriptor); `IraMetric` (src/shape/mod.rs:424) and its `distance` method (src/shape/mod.rs:437); `DEGENERATE_BASIS = -1` (src/shape/mod.rs:700), the IRA return code when a point set spans fewer than two dimensions and has no basis to build a frame from.

Feeds/consumes: an alternative `Fingerprint` for `BasinBias` (config `shape_keyed` / `Keying::Canonical`, config.rs:597-603) and the `distance` argument to `csa_cluster::run` (below) when the `ira` feature is enabled, transferring a `Dcut` threshold between cluster sizes in a way a descriptor-space threshold cannot.

### Symmetry detection and symmetrisation

Covered under [stall escapes](catalog.md) (`crate::symmetrise`); listed here as an identity mechanism because `detect` / `detect_all` (src/symmetrise.rs:202/226) and `mirror_matrix` (src/symmetrise.rs:263) also underlie the point-group diagnostics used in the archive search's near-miss push (src/methods/archive_search.rs:122).

The continuous-symmetry class filter, `preserves_classes` in `src/csm.rs`, keeps an operation when every image lands within 0.25 of a distinct atom of its own class, on unit-radius coordinates (`DETECTION_TOLERANCE`). The bound is per atom, not a mean RMS. A swap onto a different class fails however short the gap, including two atoms 0.08 apart. An octahedron vertex line against its equator fails with it. The number is the detector's deviation cap.

### Census calibration

What it is: derives the fixed census radius (the distance below which two descriptor observations are the same basin) empirically, as the 0.99 nearest-rank quantile of descriptor distances between independent perturbations of the **same** exact quenched minimum, rather than a hand-picked number.

Key types and functions: `CalibrationPair` (src/catalog/calibration.rs:20); `CensusCalibration` (src/catalog/calibration.rs:82); `calibrate_census_radius` (src/catalog/calibration.rs:129); `EmpiricalQuantileMethod::NearestRankV1` (src/catalog/calibration.rs:13-16).

Constants and defaults: `MINIMUM_CENSUS_CALIBRATION_PAIRS = 100` (src/catalog/calibration.rs:7); `CENSUS_QUANTILE = 0.99` (src/catalog/calibration.rs:9).

Feeds/consumes: produces the `census_radius` consumed by `BasinCensus::new` (below); LJ-specific calibration data flows through `crate::catalog::lj` (src/catalog/lj.rs), including `CALIBRATION_ENERGY_TOLERANCE = 1e-7`, `CALIBRATION_GRADIENT_TOLERANCE = 1e-5`, `CALIBRATION_IRA_TOLERANCE = 1e-4` (src/catalog/lj.rs:39-45).

## Cooperative layer

The multi-replica coordination system: identity, validation, the census and active catalog, target-free proposals, population epochs, and the Cap'n Proto wire protocol that carries all of it between processes.

### System signature and candidate validation

What it is: a canonical, versioned, hashed identity for "a system whose replicas may share one catalog": atomic numbers, coordinate dimension, group/frozen structure, cell, length/energy scales, potential-engine identity, and descriptor-schema identity, all folded into one SHA-256 digest so mismatched replicas cannot corrupt a shared catalog unnoticed. `CandidateValidator` re-checks a producer's claimed candidate against a receiving-side fresh potential evaluation before it can enter the catalog.

Key types and functions: `SignatureDigest` (src/catalog/signature.rs:10); `EngineSignature` (src/catalog/signature.rs:14); `DescriptorSignature` (src/catalog/signature.rs:25); `SystemSignature` (src/catalog/signature.rs:38) with `canonical_bytes` / `digest` (src/catalog/signature.rs:67/102); `CandidateRecord` (src/catalog/validator.rs:16); `FreshEvaluation` (src/catalog/validator.rs:47); `ValidatorConfig` (src/catalog/validator.rs:65); `ValidationFailure` (src/catalog/validator.rs:116, covers signature/dimension/nonfinite/ minimum-separation/frozen-coordinate/rigid-group/cell/convergence/ gradient/energy-mismatch failures); `ValidatedCandidate` (src/catalog/validator.rs:214); `CandidateValidator` (src/catalog/validator.rs:223).

Constants and defaults: signature wire prefix `b"ANNEAL\0SYSTEM_SIGNATURE\0"`, `SIGNATURE_ENCODING_VERSION = 1` (src/catalog/signature.rs:6-7). LJ-specific signature and validator config: `crate::catalog::lj::system_signature` / `validator_config` (src/catalog/lj.rs:157/206).

Feeds/consumes: every `CatalogRequest` on the wire carries a `CatalogIdentity.signature_digest` (schema/Catalog.capnp:6-11) checked against the coordinator's own signature before any mutation is considered; only a `ValidatedCandidate` may be admitted to `BasinCatalog` (below).

### Basin census

What it is: an append-only, uncapped, exact census of fixed-radius descriptor basins, giving Good-Turing style saturation evidence (unseen probability mass estimated from the fraction of basins seen exactly once) and per-basin visit counts. Unlike the active catalog, nothing is ever evicted here.

Key types and functions: `BasinId` (src/catalog/census.rs:8); `CensusEntry` (src/catalog/census.rs:24); `CensusObservation` (src/catalog/census.rs:49); `BasinCensus` (src/catalog/census.rs:90), `observe` (census.rs:116), `singleton_count` / `unseen_mass` (census.rs:191/202), `is_saturated` / `saturated_at` (census.rs:207/212).

Constants and defaults: `PRODUCTION_MINIMUM_VISITS = 20`, `PRODUCTION_MAX_UNSEEN_MASS = 0.20` (src/catalog/census.rs:3-4).

Feeds/consumes: `BasinId` is the join key between the census and `BasinCatalog`; `CensusEvidence::from_census` (src/catalog_policy.rs:48) reads the census into the pure policy input; saturation (`globally_saturated`) drives the `GlobalCensusSaturatedExplore` policy reason (below).

### Active basin catalog

What it is: the capacity-limited catalog of **validated** basin representatives that replicas actually exploit, distinct from the uncapped census. Admission compares a candidate's energy against same- basin, geometrically-conflicting, and (at capacity) worst-nonincumbent entries; a shrinking "packing threshold" (derived from the initial population's own half-mean pair distance, floored at `max(census_radius, 0.4 * initial)`) separates distinct packing classes from isomers of one packing as the ensemble's aggregate charged work advances.

Key types and functions: `BasinCatalogError` (src/catalog/basin.rs:7); `AdmissionRejection` / `AdmissionOutcome` (src/catalog/basin.rs:21/32); `ActiveBasinEntry` (src/catalog/basin.rs:66); `BasinCatalog` (src/catalog/basin.rs:116), `admit` (basin.rs:173), `incumbent` (basin.rs:296), `update_threshold` (basin.rs:321).

Constants and defaults: threshold schedule `scheduled = initial * (floor/initial)^progress` where `progress = clamp(largest_charged_work / (0.8 * total_charged_work), 0, 1)` (src/catalog/basin.rs:325-331); `version` increments on every mutating call, which the wire protocol's `CatalogSnapshot.version` tracks.

Feeds/consumes: the coordinator-owned single source of truth consulted by `CatalogPolicy::decide` (relation to catalog, incumbent status) and returned to replicas as `PolicyState` / `CatalogSnapshot` over the wire.

### Local-topology event catalog

What it is: an event catalog keyed by **local topology** (after k-ART), tracking how many times a local key has been seen and how many search attempts it has been paid, under the k-ART `1 + floor(log2 n)` search schedule (extra searches arrive only when a key's visit count crosses the next power of two). A `(from, to)` pair already on file is a recycled event, rather than a fresh discovery.

Key types and functions: `Event` (src/catalog/event.rs:15); `TopologyRecord` (src/catalog/event.rs:26) with `search_entitlement` / `due` / `unsaturated` (event.rs:37/45/50); `EventCatalog` (src/catalog/event.rs:65), `observe_visit` / `observe_bag` (event.rs:76/81), `record_search` (event.rs:110), `known` / `due_key` / `keys_due` (event.rs:128/150/158). `crate::catalog::Catalog` is a compatibility alias for `EventCatalog` (src/catalog.rs:28).

Feeds/consumes: consumed by `crate::methods::archive_search` (below) to decide, per local key, whether the residual budget owes it another search.

### Catalog policy

What it is: a pure, stateless function from evidence to one cooperative action, with no energy-height comparison and no mutable global state read inside the decision itself. Given validation state, the replica's relation to the active catalog, census evidence, aggregate progress, local stall/deepening evidence, and inverted Gelman–Rubin mixing evidence, it returns exactly one of `ContinueLocal`, `Exploit{win_only}`, `Explore`, or `Leave`, each tagged with a stable trace reason. Explore-role mixing forces `Leave`. A certified attractor (uniquely deepest, occupant-mixed, strictly more occupied than every competitor) stays occupied and is taken from elsewhere.

Key types and functions: `ActiveCatalogRelation` (src/catalog_policy.rs:14, `Empty` / `Incumbent` / `SameBasin` / `Unrelated{lower_energy_anchor}`); `ValidationState` (catalog_policy.rs:30); `CensusEvidence` (catalog_policy.rs:39); `AggregateProgress` (catalog_policy.rs:104, `win_only` true once half the aggregate budget is spent); `MixingEvidence` (src/catalog/mixing.rs); `CatalogPolicyInput` (catalog_policy.rs:157); `PolicyAction` (catalog_policy.rs:174); `PolicyReason` (catalog_policy.rs:190, thirteen named reasons, each with a stable `code()`); `CatalogPolicy::decide` (catalog_policy.rs:249).

Constants and defaults: `LOCAL_CENSUS_LEAVE = 8` exact local-basin visits, `LOCAL_STALL_LEAVE = 8` consecutive nondeepening slices (catalog_policy.rs:8-10); both trigger `Leave` from `SameBasin`.

Feeds/consumes: the decision core the cooperative example's checkpoint closure calls every checkpoint via `CooperativeRun::decide` (src/cooperative_search.rs:998); its `Explore` / `Leave` outputs route to `boundary_crossing` and the target-free proposal primitives below; its `Exploit` output routes to the active catalog's incumbent.

### Target-free proposal primitives

What it is: three descriptor-space proposal shapes that never read a known or reference structure, used for cooperative exploration/leave actions: differential-evolution-style crossover between two catalog members (D27), farthest-point-on-the-unit-sphere search away from the occupied cloud (a "hole"), and attraction-plus-differential combination, all optionally realized in Cartesian space through the D21 pullback.

Key types and functions: `ProposalError` (src/catalog_policy/proposal.rs:12); `DifferentialProposal` (proposal.rs:46) and `catalog_differential` (proposal.rs:114); `HoleProposal` (proposal.rs:71) and `farthest_hole` (proposal.rs:133, draws a Gaussian unit vector, flips it away from the catalog centroid, keeps the sample farthest from every normalized catalog entry); `CombinedProposal` (proposal.rs:96) and `attraction_differential` (proposal.rs:175); `pullback_increment` (proposal.rs:211), delegating to `regularized_pullback` above.

Constants and defaults: differential scale must lie in `(0, 1]` (`validate_scale`, proposal.rs:257-263).

Feeds/consumes: `farthest_hole` is what a `Leave` policy decision spends (descriptor-space "hole" step, distinct from `crate::featomic_hop`'s Cartesian leftover hole); `catalog_differential` / `attraction_differential` feed `Explore`; both ultimately produce a descriptor increment that `pullback_increment` turns into a Cartesian proposal.

### Boundary transport

What it is: turns one **observed** attraction-region boundary crossing (an empirical, target-blind source-to-destination displacement) into a usable proposal at the current structure: align the crossing's recorded frame to the current structure by Kabsch/Horn rotation, add a centred stochastic perturbation, clip to a trust radius, and retract onto any declared frozen coordinates or rigid groups.

Key types and functions: `BoundaryTransportError` (src/boundary_transport.rs:12); `ObservedCrossing` (src/boundary_transport.rs:41); `BoundaryTransportConfig` (src/boundary_transport.rs:74); `boundary_transport` (src/boundary_transport.rs:98); `alignment_rotation` (src/boundary_transport.rs:169, delegates to `crate::soap::horn_rotation`).

Feeds/consumes: consumes an `ObservedCrossing` supplied by the coordinator (`CatalogClient::boundary_crossing`, src/catalog_rpc/client.rs) and the caller's own perturbation draw; produces the Cartesian proposal returned as `CheckpointAction::BoundaryProposal` in the example driver (see composition doc).

### Region assignment

What it is: deterministic, diversity-constrained assignment of a fixed population across attraction-region frontiers, covering distinct regions before admitting duplicates, and capping how many population slots any one source chain's family can claim.

Key types and functions: `RegionAssignmentError` (src/region_assignment.rs:12); `RegionUtility` (src/region_assignment.rs:29, additive target-blind score: transition uncertainty + inverse occupancy + outgoing-frontier evidence + geometry compatibility - access cost); `RegionCandidate` (src/region_assignment.rs:72); `diversity_constrained_assignment` (src/region_assignment.rs:123, greedy region-covering pass, then a smallest-family-first fill pass for any remaining slots).

Feeds/consumes: an alternative/complementary population-assignment path to the Feynman-Kac systematic resampling below, keyed on attraction regions rather than on the rank-based selection potential; the `RegionUtility.transition_uncertainty` term reads directly off the transition graph's Dirichlet posterior (next entry).

### Transition graph and attraction regions

What it is: append-only, action-separated transition counts over classified structural microstates (destinations resolved by a fixed probe action are counted separately from unresolved/other-action outcomes). A symmetric-Dirichlet posterior transition matrix and its diffusion power give a diffusion distance between microstates; complete-linkage clustering under a maximum-distance threshold groups microstates into attraction regions, with nodes below a minimum count of resolved probe returns kept as ineligible singletons. Unresolved probes stay in the posterior and do not certify a merge.

Key types and functions: `TransitionOutcome` (src/transition_graph.rs:14); `TransitionGraphError` (transition_graph.rs:23); `AttractionRegionConfig` (transition_graph.rs:46); `TransitionGraph` (transition_graph.rs:77), `observe` (transition_graph.rs:108), `posterior_matrix` (transition_graph.rs:177), `uncertainty` (transition_graph.rs:204), `attraction_regions` (transition_graph.rs:219, diffusion + complete linkage); `matrix_power` / `complete_linkage_regions` (transition_graph.rs:275/292, private).

Feeds/consumes: region identity here is what `region_assignment.rs` consumes; kept deliberately separate from descriptor-based basin identity, since "structural microstate" and "attraction-region membership" are different questions answered by different evidence (descriptors vs. repeated fixed-probe dynamics).

### Cooperative wells and swarm role

What it is: an older, simpler catalog-role mechanism (predating the capnp catalog/policy pair above) used by the bank-style cooperative runs: three questions (am I the occupant of the deepest published packing, on another packing that may be worth adopting, or on a packing exhausted for me) answered from catalog rank and a stall counter.

Key types and functions: `Role` (src/swarm.rs:21, `Occupant` / `Other` / `Leave`); `LedgerHalf` (src/swarm.rs:32, `Open` / `Closed`, first vs. second half of the charged budget); `Decision` (src/swarm.rs:41); `ledger_half` (src/swarm.rs:55); `catalog_role` (src/swarm.rs:64); `policy` (src/swarm.rs:85).

Constants and defaults: `STALL_LEAVE = 8` slices without a deeper own quench (src/swarm.rs:82), matching `LOCAL_STALL_LEAVE` in `catalog_policy.rs`, independently fixed.

Feeds/consumes: an alternative, older decision path to `CatalogPolicy::decide`; both express the same occupant/other/leave shape over different plumbing (this one over a plain packing catalog, the newer one over the full active-catalog/census pair).

### Feynman-Kac population epochs

What it is: the fixed-population, synchronous reconfiguration layer. At a synchronization epoch every live replica submits one `PopulationMember` (energy, descriptor novelty, census scarcity via inverse basin visits, and optional latent-Gaussian transition-field uncertainty); all four are converted to fractional ranks in `[0,1]` and combined into a bounded log-weight selection potential; parents are drawn by **systematic** resampling (not multinomial), replayable from a stored per-epoch offset, then family-capped so no single source chain can flood the destination population. A replica that cannot submit **abstains**, which still closes the epoch rather than wedging every other replica on a barrier nobody can meet.

Key types and functions: `BasinEvidence` (src/methods/feynman_kac.rs:68); `PopulationMember` (feynman_kac.rs:130); `RankedPopulationMember` (feynman_kac.rs:201); `rank_population` (feynman_kac.rs:222, fractional ranks via `ascending_fractional_ranks`, feynman_kac.rs:794); `SelectionCoefficients` (feynman_kac.rs:284); `GenealogyDiagnostics` (feynman_kac.rs:333, Kish effective sample size, unique parents, max family size, offspring variance); `ReconfigurationPlan` / `PopulationEpochPlan` (feynman_kac.rs:346/354); `population_family_position` (feynman_kac.rs:392); `population_rejuvenation_draw` (feynman_kac.rs:430, deterministic per-destination-per-family-ordinal seed so cloned offspring never request the same catalog perturbation); `SynchronousPopulation` (feynman_kac.rs:492), the coordinator-owned barrier: `submit` / `abstain` / `complete_open_epoch` (feynman_kac.rs:646/583/704); `reconfiguration_plan` (feynman_kac.rs:835, builds the bounded log-weight potential, applies systematic resampling via `systematic_parents`, feynman_kac.rs:890, and family capping via `cap_families`, feynman_kac.rs:906).

Constants and defaults: `SelectionCoefficients` default `energy: 1.0, novelty: 0.8, scarcity: 0.6, uncertainty: 0.4, log_weight_clip: 4.0` (feynman_kac.rs:297-306). Log-weight formula `-energy*rank_E + novelty*rank_N + scarcity*rank_S + uncertainty*rank_U`, clipped at `-log_weight_clip` before exponentiating and normalizing (feynman_kac.rs:858-874).

Feeds/consumes: this is the population layer the README explicitly distinguishes from imaginary-time fixed-node DMC physics (fixed- population bookkeeping only) and from an actual INLA/Laplace runtime (the latent field's Gaussian posterior is solved directly). Consumes `BasinCensus` visit counts (scarcity) and the transition-graph uncertainty; produces the `PopulationEpochPlan` a replica reads via `population_family_position` to find its own parent and rejuvenation draw, then requests a `boundary_crossing` from that parent's descriptor (see composition doc).

### Live roster, coordinator clock, and successive halving

What it is: a versioned live replica set on the coordinator, a journaled Tick identity (`u32::MAX`) that advances `SynchronousPopulation::tick`, and a pure successive-halving policy that retires the worst $`1-1/\eta`$ of a rung and requests that many spawns. Attach admits an unknown replica through identity validation that otherwise rejects every other operation from one; Detach retires it from the barrier. A `retired` field on the policy reply tells the worker to return `CheckpointAction::Retire { reason: "halving" }`. `examples/catalog_supervisor.rs` polls observer status once a second and launches one worker per pending spawn.

Key types and functions: `RosterReply` (src/catalog_rpc/mod.rs); `CatalogOperation::Attach` / `Detach` / `Tick` / `Scale`; `SuccessiveHalving` (src/scaling.rs) with `observe` and `set_target`; `ServerConfig::with_quorum` and `with_halving`; `CatalogServer::with_clock`; `CooperativeLedger::attach` (src/cooperative_search/ledger.rs). Schema fields: `CoordinatorStatus.rosterVersion` / `liveReplicas` / `ticks` / `spawnRequested`, `PolicyStateReply.retired`, `AcceptedReply.payload.roster`.

Constants and defaults: Tick identity is replica `u32::MAX` with its own sequence counter, journaled so replay reproduces epoch closes. Halving rungs are $`r_0 \eta^i`$. The supervisor sets `CATALOG_REPLICA` to the next free id and `SEED_OFFSET` to a fresh offset; it does not Attach.

Feeds/consumes: builds on `SynchronousPopulation::attach`, `with_quorum`, `live_replicas`, and `tick` (src/methods/feynman_kac.rs). Ledger events update charged work and feed `observe`. Spawn counts accumulate on the roster reply and observer status. `examples/lj_cluster_search.rs` Attaches after connect and honours `retired`. `CATALOG_CLOCK_MS` turns on the coordinator clock in `examples/catalog_server.rs`.

### Cap'n Proto catalog protocol

What it is: the versioned wire protocol and coordinator/client implementation carrying every mechanism above between processes over Cap'n Proto RPC. `Coordinator.attach` binds a replica identity and a `Subscriber` capability and returns a `Session` plus the live `RosterReply`. `Session.call` carries the existing `CatalogRequest` / `CatalogReply` payload, including candidate offers, descriptor-hole and boundary-crossing requests, policy-state reads, population submit/poll/abstain/join, rides, live-roster attach/detach/tick/scale, and the identity-checked observer-status operation. Attach and detach on the session return the packing `RosterReply`. `Coordinator.observe` returns aggregate status with no identity. `Session.detach` retires the replica and returns the same roster reply. The coordinator pushes `CoordinatorEvent` values (epoch closed, roster changed, retire, spawn, tick) to every attached subscriber.

Key types and functions: `PROTOCOL_VERSION` (src/catalog_rpc/mod.rs); `CatalogIdentity`; `CatalogCandidate`; `CatalogOperation` / `CatalogRequest`; `ProtocolRejection`; `CatalogSnapshot`; `CoordinatorStatus`; `AcceptedReply` / `CatalogReply`; `RosterReply`; `CoordinatorEvent`. Server: `ServerConfig`; `CatalogServer::start`, which runs one `RpcSystem` accept loop on a dedicated `LocalSet` thread. Client: `CatalogClient::connect` keeps its synchronous signature and posts onto that executor; sequenced `attach` / `detach` / `tick` / `scale`, `observe`, and `events` are the RPC surface drivers use besides the existing catalog methods. Schema: schema/Catalog.capnp defines the request/reply structs 1:1 with the Rust types and the `Coordinator` / `Session` / `Subscriber` interfaces.

Constants and defaults: coordinator journal file name `JOURNAL_FILE = "catalog-requests-v5.bin"`, `MAX_JOURNAL_FRAME = 256 * 1024 * 1024`.

Feeds/consumes: enabled by the `bank-rpc` Cargo feature. A `Session` is bound to the identity given at attach; a call whose request identity differs is rejected with `replicaMismatch`. Scientific mutations still check campaign, ensemble, replica membership, and system signature (see [signature entry](catalog.md)). `Coordinator.observe` is the identity-free watch path. `examples/catalog_status.rs` calls `observer_status_frame` and `observer_status` (examples/catalog_status.rs:46 and examples/catalog_status.rs:58). It does not call `observe`.

### CooperativeRun composition layer

What it is: the in-process façade one replica uses to talk to the protocol above (or fall back to purely local execution when no client is attached), recording a complete, replayable, newline-delimited JSON trace of every decision.

Key types and functions: `TraceKind` (src/cooperative_search.rs:37, eighteen stable event classifications: `LocalWork`, `Admission`, `Rejection`, `SnapshotRefresh`, `PolicyLocal`, `PolicyExploit`, `PolicyExplore`, `PolicyLeave`, `PopulationPending`, `PopulationReady`, `RpcFallback`, `SharingDisabled`, `Slice`, `Transition`, `TransitionExecution`, `RideClaim`, `RideReport`, `Retire`); `TraceEvent` (cooperative_search.rs:103); `TransitionTrace` / `PolicyTrace` / `SliceTrace` / `PopulationTrace` (cooperative_search.rs:237/254/368/403); `RunManifest` (cooperative_search.rs:420); `CooperativeRunError` (cooperative_search.rs:613); `CooperativeRun` (cooperative_search.rs:764) with `new` / `attach_client` (cooperative_search.rs:773/833), `record_work` (936), `offer_candidate` (1024), `record_current` / `record_transition` / `record_executed_transition` (1091/1118/1216), `synchronize` (1241), `policy_input` / `registered_policy_input` (1276/1495), `sample_candidate` (1521), `descriptor_hole` (1871), `boundary_crossing` (1979), `submit_population` / `join_population` / `abstain_population` / `poll_population` (2138/2159/2216/2234), `decide` (2252), `record_slice` (2279), `json_lines` (2318).

Feeds/consumes: this is the object the cooperative example's checkpoint closure drives every checkpoint; see [composition.org](composition.md) for the call sequence. Enabled by `#[cfg(feature = "bank-rpc")]` (cooperative_search.rs:5).

### Cooperative ledger

What it is: replay-safe, idempotent aggregate charged-work accounting across an isolated ensemble of replicas, distinct from each replica's own local `Ledger` (src/methods/cluster_hopping.rs:298). Boundaries are typed (`ChargeKind`) so a caller cannot double-charge or mis-tag work unnoticed, and a repeated identical event is a no-op rather than an error.

Key types and functions: covered in full under [statistics and accounting](catalog.md) below.

### Nonequilibrium-umbrella bridge between two minima (`neus_bridge`)

What it is: a string of images through descriptor space between two already-validated minima, tiling the channel into Voronoi-cell regions each with its own confined-walker segment budget. Follows nonequilibrium umbrella sampling (Dickson and Dinner) in its string form and forward flux sampling in its staging, with the descriptor as order parameter, so the machinery is engine-agnostic: any segment runner that propagates and reports descriptors can drive it. The module is pure state and arithmetic: no wire, no engine, no randomness beyond a caller-supplied draw for entry selection (neus_bridge.rs:14-15). The wiring lives in the cooperative layer: the coordinator commissions a bridge across the referee's seam at the population epoch boundary (`commission_bridge`, src/catalog_rpc/server.rs:1616, storing a `BridgeServerState` of string, ledger, and entry lists, server.rs:1589) and serves it through two protocol operations, an assignment poll (`CatalogOperation::BridgeAssignment`, server.rs:638) and a crossing report (`CatalogOperation::BridgeCrossing`, server.rs:685). The run loop consumes it behind the `CATALOG_BRIDGE` switch (examples/lj_cluster_search.rs:2059): entry states re-enter through the ordinary probe-proposal path and every region change of the live descriptor reports as a crossing (`bridge_region_of`, lj_cluster_search.rs:1797). See [composition.org](composition.md) for the role it plays between chains holding different minima.

Governing equations: weight transfer on an attempted exit from region $`k`$ to a neighbour: $`w_{to} \mathrel{+}= s\, w_{from}`$, $`w_{from} \mathrel{-}= s\, w_{from}`$ for transfer fraction $`s \in (0,1)`$, conserving $`\sum_k w_k`$ exactly and converging to flux balance (`WeightLedger::crossing`, neus_bridge.rs:255). The committor surrogate along the string is the running product of forward crossing fractions, $`q_k = \prod_{j<k} p_j`$ with $`p_j`$ the observed fraction of launches from region $`j`$ that reached $`j+1`$ (`committor_surrogate`, neus_bridge.rs:284).

Key types and functions: `BridgeString` (src/methods/neus_bridge.rs:49, image chain with fixed endpoints); `chord` (neus_bridge.rs:56, initial equal-spacing construction); `assign` / `chord_distance` (neus_bridge.rs:86/104, Voronoi region membership and tube-distance test); `update` (neus_bridge.rs:121, drift toward walker means, three- point smoothing, equal-arc-length reparametrization, endpoints pinned); `WeightLedger` (neus_bridge.rs:215, region weights + crossing counts); `flux_balance_residual` (neus_bridge.rs:297); `EntryLists` (neus_bridge.rs:321, capped per-region entry-configuration cache for resuming confined walkers).

Constants and defaults: a bridge string needs at least three images (`BridgeError::TooFewImages`, neus_bridge.rs:24); the transfer fraction must lie strictly in (0, 1) (`InvalidTransfer`, neus_bridge.rs:36).

Feeds/consumes: none yet (see above); the natural caller is the cooperative layer's boundary-crossing machinery, since a bridge between two catalog basins is the same "known pair of minima" a boundary crossing already proposes between, and the referee section below identifies which pairs are seam candidates.

### Spectral referee over the explored landscape (`landscape_graph`)

What it is: the coordinator-side companion to [the transition graph](catalog.md): an undirected, weighted graph over census basins built from every observed `RecordVisit` transition, answering the questions a coordinator faces at a population-epoch boundary: is the ensemble confined, where is the seam, which pair of basins deserves a bridge, and is local work still worth its price (landscape_graph.rs:8-11). Same Fiedler-vector mathematics as `crate::spectral` (`TransitionGraph` / `DiffusionDirection`), but a different use: `spectral` drives a chain-side bias collective variable from one replica's own visited landscape, while `landscape_graph` is the coordinator's server-side referee over the whole ensemble's shared census.

Governing equations: the algebraic connectivity is the second-smallest eigenvalue of the graph Laplacian $`L = D - W`$, recovered by power iteration on the reflected operator $`B = cI - L`$ restricted to the complement of the constant vector, with $`c`$ a Gershgorin bound $`c = 2\max_i \deg(i) + 1`$; the dominant surviving direction is the Fiedler vector and the eigenvalue is $`c`$ minus its Rayleigh quotient (`spectral_split`, src/methods/landscape_graph.rs:115). Conductance of the split is cut weight over the smaller side's volume, $`\phi = \mathrm{cut}(S,\bar S) / \min(\mathrm{vol}(S), \mathrm{vol}(\bar S))`$. Expected passage time to an absorbing target set solves $`(I - Q)\,t = \mathbf{1}`$ over the transient (non-absorbing, target-reachable) basins by dense Gaussian elimination with partial pivoting, where $`Q`$ is the jump chain restricted to them (`passage_times`, landscape_graph.rs:309); unreachable basins price at infinity by construction, since reachability is separated by a frontier search before the linear solve.

Key types and functions: `LandscapeGraph` (landscape_graph.rs:52); `observe_basin` / `observe_crossing` (landscape_graph.rs:75/92, undirected accumulation: confinement is a property of the seam, not the direction it was crossed in); `SpectralSplit` (landscape_graph.rs:34, `algebraic_connectivity`, `left` / `right` basin sets, `conductance`, `representatives`, the highest-degree anchor on each side).

Feeds/consumes: fed by `CatalogOperation::RecordVisit` in `catalog_rpc::server`, which calls `observe_basin` on every validated visit and `observe_crossing` when a replica's last basin differs from its current one (src/catalog_rpc/server.rs:1070-1082, "the census- visit stream is the referee's evidence"). Consumed by `referee_community_coverage` (server.rs:1507, holds one family slot open for a submission on the population plan's currently abandoned community when conductance stays under 0.1, so resampling cannot strand a weakly-coupled community once discovered), by `occupancy_floor` (server.rs, Fiedler split after DECAF labels the sides, or the landfold community count when the book already holds a second packing extras have Left: leftover wells of one packing are one family, a packing seam is two), and by the `observerStatus` reply (server.rs:1964-1997), which reports `landscape_basins` and a `LandscapeSeam` (algebraic connectivity, conductance, community sizes, representative basins) as the seam fields of `CoordinatorStatus` (`landscapeBasins @9` through `seamRightBasin @15`, schema/Catalog.capnp); rendered as a `seam` JSON object by `examples/catalog_status.rs:76-104`.

## Population methods

Mechanisms that manage more than one search trajectory at once inside a single process (as opposed to the cooperative layer's cross-process coordination).

### CSA-style bank

What it is: a bank of chains under an annealed diversity threshold, tying the diversity annealer to the cluster driver. Splits (not multiplies) the budget across chains; a bank of eight running eight chains of an eighth the length costs what one chain costs. The acquisition model (a Gaussian process, `FunnelModel`) fits how low each observed morphology goes, spending the next start on the morphology known least about.

Key types and functions: `morphology` (src/methods/csa_cluster.rs:35, SOAP leftover with `featomic`, CNA fractions otherwise); `BankConfig` (csa_cluster.rs:57) and `BankConfig::published` (csa_cluster.rs:138); `BankOutcome` (csa_cluster.rs:156); `run` (csa_cluster.rs:262, generic over a caller-supplied `distance` closure); `spectrum_distance` (csa_cluster.rs:581, default sorted-pairwise- distance-spectrum Euclidean metric); `coordination_histogram_distance` (csa_cluster.rs:606, Lee-Lee-Lee coordination-histogram distance at shells `r1=1.35`, `r2=1.70`). Those shell counts come from the unwrapped cutoff. The weights are unchanged.

Constants and defaults: bond cutoff derived as `cfg.min_separation * (1.39 / 0.85)` (csa_cluster.rs:291), between first and second neighbour shells.

Feeds/consumes: consumes `crate::methods::bank::Bank` (admission), `crate::funnel_bo::FunnelModel` (below), `crate::diversity::DiversityAnnealer`, `crate::methods::splice::cut_and_splice` (below); calls `crate::methods::cluster_hopping::run` per chain slice.

### Funnel acquisition model

What it is: a Gaussian process over a five-number structural morphology (CNA fractions or SOAP leftover class masses), squared-exponential kernel with one length scale, used by the CSA bank to decide which morphology to spend the next chain start on.

Key types and functions: `FunnelModel` (src/funnel_bo.rs:48).

Feeds/consumes: consumed exclusively by `csa_cluster::run`.

### Archive search

What it is: a residual-budget search strategy over a shared, locked, keyed archive: explore first (skip-return), then spend remaining budget on residual-field holes (new draws that can open an energy class) and on non-incumbent floors whose local-topology key still owes a k-ART search, rather than repeatedly polishing the incumbent key.

Key types and functions: `Archive` (src/methods/archive_search.rs:27, holds the shared catalogue, floors, residual field, pending locks); `ArchiveOutcome` (archive_search.rs:73); `archive_search` (archive_search.rs:421, generic worker on a shared `Archive` until its ledger empties).

Constants and defaults: `LOCAL_CUTOFF = 1.35` contact multiple for local NAUTY (archive_search.rs:23).

Feeds/consumes: consumes `crate::catalog::{Event, EventCatalog}` (local-topology owed-search accounting), `crate::floors::FloorBook`, `crate::localkey::local_keys`, `crate::residual_field::ResidualField`, and `crate::screen::DropModel`; calls `crate::methods::cluster_hopping::run_with_gradient`.

### Splice / cut-and-crossover

What it is: mixes two already-quenched clusters by a random (or prescribed) cutting plane through the recentred frame, keeping shared composition when species are supplied, then pushes any resulting overlapping points apart to a minimum separation before the child is handed to a relaxer.

Key types and functions: `cut_and_splice` (src/methods/splice.rs:25); `splice_at_plane` (splice.rs:94, prescribed normal/offset variant); the overlap-repair routine following it (splice.rs:254 region).

Feeds/consumes: consumed by `csa_cluster::run` as a mixing move between bank members.

### Portfolio (budget-only driver)

What it is: the crate's single-knob global optimizer: one generic budget, Thompson-allocated over arms built from the typed Obj/Cool/Neigh/Move/Accept algebra, each arm a Bernoulli bandit tracked by a discounted Beta-Bernoulli posterior. Scheduler quantities (slice size, active-arm cap, discount) all derive from the problem and budget rather than being hand-tuned.

Values-only loop: under `PortfolioPolicy::Auto` a run with no gradient and no declared noise goes, before any regime routing, to `run_values_only_portfolio` (src/methods/portfolio.rs:3464), a bandit over `VALUES_ONLY_ARMS` (portfolio.rs:3368: `cma`, `qn`, `gsa`, `de`, `surrogate`, `explore`) in slices of `max(4(d+1), min(budget/48, sqrt(4(d+1) budget)))` evaluations (`values_only_slice`, portfolio.rs:3383). Without `x0` it starts from the best of a seeded design of `d+1` points; when the budget affords five gradients per coordinate, an opening finite-difference descent runs while its slices succeed, gain more than `1e-4` times the largest of the opening's last `OPENING_GAINS` gains, and leave its last `OPENING_SPAN` slices with more, together, than that times its largest gain, up to convergence (the first slice from below the start is held to the gain from the start); until the descent has lowered its own value from below the start's, a slice in which it stalls short of convergence or stops at the start's value gives `cma` one slice, once per run, and the opening goes on from the incumbent `cma` leaves, where the descent restarts, and `qn` then rejoins the ranking on the prior. With less, `cma` takes one slice from the start, the descent keeps the turn until a slice gains less per evaluation than the one before (`DescentPace`), and `gsa` then keeps it while each of its slices gains at least as fast as the descent would have gone on to (its last gain per evaluation times the ratio to the one before); until `gsa` has played the descent also hands it the turn once fewer than `GSA_LAST_SLICES` slices are left beyond the closing reserve, and if `gsa`'s first slice falls short the descent keeps the turn until the run has used twice the evaluations it had. From there `gsa` and then `cma` each keep the turn until they have gone `ROUNDS_PER_ARM` slices without a success that gains more than `1e-4` times the phase's largest gain (or as long as the last one took, if longer); `gsa`'s first phase also ends once its gain per evaluation since it began is no more than the descent's last, and a `cma` phase that follows it without taking the turn likewise from its `ROUNDS_PER_ARM`-th slice. A `gsa` slice past the phase's first `ROUNDS_PER_ARM / 2` that gains less than `1/PHASE_SLOWDOWN` of the phase's best per evaluation lends `cma` a slice, which takes the turn if it gains faster than both that slice and `1/PHASE_SLOWDOWN` of the phase's gain per evaluation so far; `gsa` lends no other slice until the run has used twice the evaluations it had, and none after a lent slice that gained nothing. A phase `cma` took lends `gsa` a slice when its last two slices gain less per evaluation than its lent slice had to beat, and hands the turn back if `gsa`'s slice gains faster than those two did; the two alternate, `gsa` resuming after a phase `cma` took from it, for up to `PHASE_TURNS` phases. If the bar on the first slice from below the start ended the opening before the descent converged and `gsa`'s first phase ends at its first slice, the descent takes a turn before `cma`'s phase. The phases, and that turn, stop short of the closing descent plus a slice for each other arm not yet played, counted again at every slice (without an opening, for `de` only, until it has played). Every unplayed arm then takes one turn while eight evaluations beyond the closing reserve are left (a descent's turn holds back only that reserve), after which rounds pick uniformly with probability `1/round`, replay the arm whose last turn succeeded, or take a discounted Thompson draw. The descent closes the run with the rest of the budget, ten gradients' worth of evaluations held back for it, going on with its current descent unless another arm has lowered the incumbent since `qn` last played, in which case it restarts there. A turn is one slice, except that `qn` keeps it while each slice lowers its descent's value by more than the success threshold, until that descent converges; a turn succeeds when it lowers the incumbent by more than the threshold in force when it began, `1e-4 max(g, s)` (`SuccessScale`): `g` is the gain of the last slice that lowered the incumbent from below the start's value, and `s` the resolution `eps |f|` of the first value found below the start's, never less than `f64::MIN_POSITIVE`, which it is until one is found. Gains are differences of values, so a constant added to the objective moves the threshold only through the resolution of the shifted values (the rounding of each gain, and `s`), a power of two multiplying it multiplies every threshold exactly, and the start's value enters neither `g` nor `s`. The GSA arm runs one chain from 10 dimensions and, below, one per eight evaluations of its first slice, between two and four; the first starts at the incumbent, the others at seeded low-discrepancy points, and once another arm has lowered the incumbent below every chain the worst one goes on from there. Chains run quenched, without a local search: each temperature step visits every coordinate once and keeps only improvements. The DE arm keeps one population member at the incumbent. The surrogate and the restart arm take values in the run's unit, the power of two at or below the threshold (`SuccessScale::unit`): the surrogate fits values, and sets its temperatures and their floors, in it, and the restart arm's annealing chains weigh each rise in it against a temperature that starts at one, so a power of two multiplying the objective leaves the whole run unchanged, short of overflow and underflow. The floor the restart guarantee needs is asymptotic in the budget: the opening, the phases and the descent's turns run only while they lower the incumbent, or the descent's value, by more than the success threshold, whose positive floor `s` changes at most once, so on a bounded objective they last a number of slices that does not grow with the budget, while the number of slices does, and every arm keeps a uniform share and is pulled infinitely often as the budget grows.

Measured costs, over 40 paired seeds against the rule each replaced (medians; every row, and what putting the replaced rule back costs, in [the regime notes](../explanation/regime_auto.md)): the rate hand-over trails two fixed `gsa` slices on `ellS30@1000`, `ellS50@5000`, `ellS100@5000`, `ellS100@20000` (1.17 against 0.0282), `ellR100@20000`, `rosen100@20000`, `stybR30@1000`, `levy100@20000`, `rast100_shift@20000` and `rastS100@20000`; the opening's bar trails an opening that goes on while each slice succeeds on `ellS30@5000` and `rosen30@5000` (22.2 against 16.2), with that row's copies and controls, and on the `ellR30@5000` offset controls; the `8 eps` resolution test trails a `1e-12` tolerance on `fit6@1000` (-4.78 against -4.89) with its copies and controls, on `ellR30@20000`, `ellR50@20000` and the `x1e-6` control of `ellR30@5000`, and together with the bar on `ellR30@5000` (3.4e-8 against 0) and its scaled copies; the last-gain threshold trails `1e-4 max(|f|, s)` on `rastR100@20000` (870 against 833) and the `+1e2` copy of `levy30@5000`; the fifth-slice lend trails on `mich10@5000` (-9.655 against -9.66, `p` 0.021). Rotated ellipsoids short of the opening budget trail an earlier form of the loop by up to four times, and rotated Rastrigin and Levy trail 0.10.0.

Key types and functions: top-level module doc at src/methods/portfolio.rs:1-46; `ContractionPosterior` (src/methods/portfolio.rs:272, Normal-Inverse-Gamma posterior over the per-work-unit polish log-contraction rate, fit from work-normalized log-ratios of consecutive polish improvements); the endgame projected-gradient cycle helper (portfolio.rs:146) and its work-unit to `max_fevals` converter (portfolio.rs:134); a coordinate pattern-search fallback (portfolio.rs:182); the values-only `SuccessScale` (portfolio.rs:1431) and `DescentPace` (portfolio.rs:1507).

Constants and defaults: `SLICE_GRAD_EQUIVALENTS = 4` (a slice must afford a few gradient-descent steps); `ROUNDS_PER_ARM = 8`; `ENDGAME_WU_PER_ITER = 4`; `NEAR_BEST_ORDERS = 6.0` (Dolan-More tau=1e-3 to a 1e-9 win tolerance crosses six decimal orders) (src/methods/portfolio.rs:88-98). Endgame polish schedule: two-thirds of remaining budget when no jittered restart has run yet, half of remaining otherwise, always capped at remaining (portfolio.rs:115). Values-only loop: `IMPROVEMENT_RTOL = 1e-4` (portfolio.rs:344); `QN_FTOL = 8 eps` (portfolio.rs:419); `QN_AFFORDABLE_GRADIENTS = 5` (portfolio.rs:422); `GSA_LAST_SLICES = 3` (portfolio.rs:429); `PHASE_SLOWDOWN = 8` (portfolio.rs:432); `PHASE_TURNS = 8` (portfolio.rs:436); `OPENING_GAINS = 3` (portfolio.rs:442); `OPENING_SPAN = 4` (portfolio.rs:450); closing descent of `10(d+1)` evaluations, at most 40% of the budget, skipped below `3(d+1)` (portfolio.rs:452-457).

Feeds/consumes: consumes `crate::methods::regime` for arm priors and exploit probability, and the typed-algebra kernels (`crate::movekernel`, `crate::exchange`, `crate::accept`, `crate::cool`, `crate::neigh`) rather than the cluster-specific move library.

### Parallel tempering / replica exchange

What it is: the classical-SA replica-exchange mechanism, a geometric temperature ladder with periodic swap attempts satisfying detailed balance by construction, generic over the `Exchange` trait's swap rule. Distinct from cluster hopping's own `replicas` / `swap_period` ladder (src/methods/cluster_hopping/config.rs:117-159), which drives the cluster-specific chain rather than the typed-algebra `Sampler`. There one rung hops at a time on the shared budget, each with its own basin bias, and rung `k` of `R` hops at `ladder_top^(k/(R-1))` times the temperature a single chain would hop at (config.rs:534-539): the fixed `temperature`, the budget-window law's temperature, or the statistical estimate clamped to its band around `temperature`, which only the rungs at ratio one feed and so takes over later on a ladder (see [the density-of-states entry](catalog.md)). Every `swap_period` hops the active rung offers to exchange states with the next one up, the hottest with the coldest, and that rung hops next.

Key types and functions: `Exchange<T>` trait (src/exchange.rs:23); `MetropolisExchange` (exchange.rs:40, canonical swap rule, `min(1, exp((1/T_i - 1/T_j)(F_i - F_j)))`); `TsallisExchange<T>` (exchange.rs:63, q-deformed GSA-matching swap rule, reduces to Metropolis at `q=1`); `PtChainState` / `PtResult` (src/methods/parallel_tempering.rs:21/30); `geometric_ladder` (parallel_tempering.rs:46); `ParallelTemperingSampler` (parallel_tempering.rs:61).

Feeds/consumes: cluster hopping's own ladder (`Config.replicas > 1`) computes its swap inline rather than routing through `Exchange` or `ParallelTemperingSampler`, which is reserved for the typed-algebra `Sampler` drivers. Each rung samples its own bias-tilted distribution, so the factor evaluates each rung's bias at both states, at the temperatures the two rungs would hop at from the states they hold, and the funnel bias, the packing pile and the energy bias all rungs share enter through the difference of the two inverse temperatures. It reduces to the `MetropolisExchange` rule when the biases are equal. Under `flat_histogram` every rung reads the one flat-histogram cost and none divides it by its temperature, so the cost cancels from the factor with the energies and a swap is accepted on the biases alone. A state carries its basin and its validation gradient from rung to rung, so the first step a rung takes after its turn comes round is recorded from the state it holds, and the swap reads the pile at that basin. The ladder refuses `delayed_acceptance`: a hop the surrogate decides is tested on the bare energy and one it abstains on with the biases, so a rung under it keeps no one weight for the swap to exchange.

### Warm L-BFGS

What it is: a limited-memory quasi-Newton relaxer whose curvature pairs can persist across calls, built to exploit that a hopping chain relaxes thousands of times from perturbations of already-relaxed structures. Measured on 75 points (`examples/warm_quench_lj.rs`), that does not pay: 151 of 400 warm starts held curvature, they took 1.5 times the evaluations of a cold start, and eight of them did not converge. The hopping drivers therefore start every relaxation cold, with a new handle or after `forget`. The module documentation has the numbers.

Key types and functions: `WarmLbfgs` (src/methods/warm_lbfgs.rs), `forget` / `len` / `is_empty`, `minimize` / `minimize_watched`.

Feeds/consumes: the `Relax` closure most examples and `csa_cluster` build around; consumed throughout the cluster-hopping call sites as the default quasi-Newton engine.

### CSA bank population (`Bank`)

What it is: the diversity-held population under the conformational- space-annealing replacement rule (Lee, Lee and Lee, arXiv:cond-mat/0307690): a candidate is compared to the bank member it most resembles, not the worst member, so a near-copy can only displace its own kind and a bank cannot collapse onto one funnel. A frozen "first bank", written only during seeding, survives every subsequent replacement so there is always a distinct population to mix against even after the working bank converges onto one basin (bank.rs:63-75).

Governing rule: for a candidate at distance $`d`$ from its nearest bank member under threshold $`D_{cut}`$: if $`d \leq D_{cut}`$, keep the lower-energy of the two (`Improved` / `Duplicate`); otherwise the candidate is novel and either fills a free slot (`Added`), displaces the current worst member if it is better (`Displaced`), or is rejected (`Rejected`). $`D_{cut}`$ is supplied externally by [the diversity annealer](catalog.md) and narrows over the run.

Key types and functions: `Bank` (src/methods/bank.rs:63); `Admission` (bank.rs:38, the five outcomes above); `offer` (bank.rs:148, the replacement rule); `seed` / `inject` (bank.rs:206/317, unconditional adds that also write the frozen first bank); `next_start` (bank.rs:249, least-used-first selection so starts spread over the bank rather than concentrating on the incumbent); `grow` (bank.rs:303, deadlock-injection capacity raise).

Constants and defaults: none fixed in this module; capacity and `dcut` are caller-supplied (`csa_cluster::BankConfig` sets them).

Feeds/consumes: consumed by `csa_cluster::run` (admission), `splice::cut_and_splice` (drawing mixing partners), and `bank_rpc::server` (a Cap'n Proto-served bank instance, distinct from the `catalog_rpc` cooperative protocol).

### Committor population resampling (`committor_pop`, measured negative)

What it is: **measured negative**, kept as a reproducibility record of a mechanism that was built, measured against paired controls, and refuted (numbers and failure mode in `docs/derivations/`); not part of the recommended configuration. Each walker in a population carries a Beta posterior over "a segment from here produces a new lower minimum before it ends" (an improvement committor, defined by energy and history alone, rather than a rare-event committor with a named product). Resampling is Thompson: the walker with the worst posterior draw is replaced by a clone of the walker with the best. Unlike diffusion Monte Carlo depth weighting ($`\exp(-\beta E)`$), which clones the deepest walker even when that walker is pinned at the deepest wrong minimum, an improvement- committor posterior culls a deep-but-dead walker that depth weighting would multiply instead (committor_pop.rs:9-22).

Key types and functions: `CommittorOutcome` (src/methods/committor_pop.rs:37); `committor_population` (committor_pop.rs:50, runs `walkers` short cluster-driver segments per round, Thompson-resamples on Beta draws from `crate::allocate::beta_draw` after each round).

Feeds/consumes: consumes `crate::methods::cluster_hopping::{Config, Ledger, run_with_gradient}`; wired into `examples/lj_cluster_search.rs` as a comparison arm, not into the recommended `Config::recommended` path.

### Archive-ratcheted exploration (`ffs`, measured negative)

What it is: **measured negative**, kept as a reproducibility record of a refuted mechanism (numbers and failure mode in `docs/derivations/`), not part of the recommended configuration. Adapts forward flux sampling (Allen, Warren and ten Wolde, <doi:10.1103/PhysRevLett.94.018104>) to a landscape with many minima rather than one target: every distinct quenched arrangement, keyed by its canonical contact graph, is a permanent launch site rather than an energy-indexed interface cleared on descent, so progress composes across launches from anywhere (ffs.rs:9-20). Launch sites are picked by Thompson sampling on a per-site Beta(a, b) discovery posterior ("a launch from here finds a new key"), tilted toward low energy by the same temperature the move kernels use.

Governing score: for each launchable site (energy within `window * temperature` of the best), score $`= \ln(\text{Beta draw}) - (E_{site} - E_{best}) / T`$; the site with the highest score is launched from (ffs.rs:127-146).

Key types and functions: `FfsConfig` (src/methods/ffs.rs:51, `window=6`, `shots=24`, `key_cutoff=1.35`); `FfsOutcome` (ffs.rs:36); `ffs_descent` (ffs.rs:96, the Thompson-launch loop over a `HashMap<u64, Site>` archive keyed by `crate::graphkey::contact_key`).

Feeds/consumes: consumes `crate::graphkey::contact_key` and `crate::methods::cluster_hopping::{ClusterMove, Ledger, random_cluster}`; wired into `examples/lj_cluster_search.rs` as a comparison arm.

### Nested search under a descending ceiling (`nested`, measured negative)

What it is: **measured negative**, kept as a reproducibility record of a refuted mechanism (numbers and failure mode in `docs/derivations/`), not part of the recommended configuration. Applies nested sampling (Skilling, <doi:10.1214/06-BA127>; Partay, Bartok and Csanyi, <doi:10.1021/jp1012973> for quenched landscapes) to the cluster driver: hold `K` live points, repeatedly discard the worst and replace it with a clone of a survivor walked under the hard constraint $`E < E_{worst}`$. No Metropolis ratio appears; every state below the ceiling is equally admissible, which keeps precursor structures above the incumbent best alive across a funnel-crossing excursion that a product-of-acceptance-probabilities chain would reject piecewise (nested.rs:24-38).

Governing relations: each replacement compresses the reachable log-volume by $`-1/K`$ in expectation (an Exponential(K) decrement), so $`\ln V`$ after death $`i`$ has closed-form mean and variance from order statistics; the local slope $`d\ln V/dE`$, fit by least squares over the last window of deaths, is the reciprocal statistical temperature of the minima distribution at the current ceiling, and feeds a stopping rule that starts a fresh population once the posterior mass still reachable below the incumbent best falls under a threshold (nested.rs:300-314, `VolumeCurve`).

Key types and functions: `NestedConfig` (src/methods/nested.rs:69, `live=32`, `walk=8`); `NestedOutcome` (nested.rs:47); `nested_search` (nested.rs:107); `VolumeCurve` (nested.rs:316, `record` / `log_volume` / `slope` / `mass_below`, the volume-energy posterior).

Feeds/consumes: consumes `crate::methods::cluster_hopping::{ClusterMove, Ledger, random_cluster}`; wired into `examples/lj_cluster_search.rs` as a comparison arm.

## Statistics and accounting

Ledgers, calibration evidence, and the evaluation methodology the crate's own doc comments lean on for every measured claim.

### Cooperative ledger and charge kinds

What it is: idempotent, replay-safe, per-replica charged-work accounting for a cooperative ensemble, typed by **boundary** rather than free-form, so a caller cannot charge an uncharged boundary or leave a charged one uncounted.

Key types and functions: `ChargeKind` (src/cooperative_search/ledger.rs:7, eleven variants: `LocalProposal`, `RemoteProposal`, `DescriptorEvaluation` and `RpcFallback` are uncharged; `AcceptedQuench`, `RejectedQuench`, `FreshValidation`, `Retry`, `AuxiliaryEvaluation`, `BasinEscape` (one basin-escape attempt) and `SaddleRide` (one minimum-mode saddle-ride attempt) are charged); `wire_code` / `from_wire_code` (ledger.rs:34/51); `ReplicaLedgerEvent` (ledger.rs:93); `LedgerUpdate` (ledger.rs:108, `Recorded` / `Duplicate`); `LedgerError` (ledger.rs:117, eleven failure modes including `ConflictingReplay`, `BudgetExceeded`, `CounterRegression`); `FirstEncounter` (ledger.rs:199, counter vector frozen at first validated target encounter, for measuring "work to solution" per replica and across the ensemble); `CooperativeLedger` (ledger.rs:218), `record` (ledger.rs:255, idempotent: an identical replay is a no-op, a conflicting one is an error), `record_first_encounter` (ledger.rs:367).

Feeds/consumes: the example driver's checkpoint closure records each quench boundary as `BasinEscape` and the remaining charged work as `AuxiliaryEvaluation`, through `CooperativeRun::record_work_batch` (see the composition doc). `FirstEncounter` is the crate's mechanism for the "work to solution" statistic quoted in measured-status doc comments throughout (for example the `Config::recommended` Bayes-factor comparisons).

### Basin census Good-Turing accounting

Covered under [basin census](catalog.md) above; `singleton_count` / `unseen_mass` / `is_saturated` are the accounting interface a policy or an operator consults to answer "has this ensemble seen most of what it will see."

### System signature digests

Covered under [system signature and candidate validation](catalog.md) above; listed here because `SystemSignature::digest` is the accounting primitive that makes cross-replica catalog sharing auditable: any divergence in engine config, descriptor schema, or physical setup changes the digest and is refused at the wire boundary rather than corrupting shared state unnoticed.

### Paired-seed evaluation methodology

What it is: not a single module but the crate-wide measurement convention its doc comments hold every claim to: seed-matched A/B comparisons between a mechanism on and off (or one arm and its control) at an identical, evaluation-matched charged-work budget, reported as solved-seed counts with a Bayes factor rather than a bare percentage. Examples throughout this catalog are the seed-matched counts the source comments still print, including the 1000-step quench note on `Config::recommended` in src/methods/cluster_hopping/config.rs; the CSA bank's "budget is split, not multiplied" principle (src/methods/csa_cluster.rs:18-20); the README's "sealed, evaluation-matched ensembles rather than reference energies or morphology labels."

Feeds/consumes: this convention is what `CooperativeLedger::FirstEncounter` and each local `Ledger` exist to make possible: every comparison in the crate's own documentation is a statement about charged work, never wall time, and never an unmatched budget.

## Portfolio arms and standalone algebra points

Points of the typed Sampler algebra that act as both a `portfolio::run_capnp_catalog`-adjacent portfolio arm and a standalone, directly callable solver, none of them specific to the cluster/catalog domain above. Grouped here as one section because they share a common role (an interchangeable arm the [portfolio](catalog.md) picks between) rather than a common mechanism.

### Rank-1 additive-independence sampler (`additive_independence_sa`)

What it is: the unified MCMC+SA point enabled by a separable surrogate. A pilot fits an `AdditiveSurrogate` over all `d` coordinates from a uniform design; each temperature epoch then draws a block of proposals two ways (a global independence move sampling every coordinate's own tempered marginal by independent per-coordinate inverse-CDF draws from the surrogate, and a local Gaussian random walk around the incumbent), and every proposal is Metropolis-accepted against the **true** objective, which removes the mean-field bias the surrogate introduces. Because the surrogate factorises across coordinates for a separable objective, one global draw places every coordinate at its own tempered optimum at once, a regime a local random-walk proposal (efficiency decaying like $`1/d`$) cannot reach (additive_independence.rs:1-14).

Governing acceptance: geometric temperature schedule $`T(\text{frac}) = T_{hi} (T_{lo}/T_{hi})^{\text{frac}}`$, $`T_{hi} = \max(|f_x|, 1)`$, $`T_{lo} = 10^{-3} T_{hi}`$; Metropolis accept when $`f_y \leq f_x`$ or with probability $`\exp(-(f_y-f_x)/T)`$ (additive_independence.rs:100-139).

Key types and functions: `AdditiveIndependenceResult` (src/methods/additive_independence.rs:24); `additive_independence_sa` (additive_independence.rs:41, pilot capped at half the budget, degree and inverse-CDF grid resolution as caller parameters).

Feeds/consumes: consumes `eindir_core::AdditiveSurrogate`; exposed directly through `src/python.rs` as a standalone driver, not folded into `portfolio`.

### Whitened BFWT annealed descent, standalone (`amsa`)

What it is: the portfolio's `am_sa` arm exposed as a standalone solver so it can be measured on its own outside the bandit. Pairs the budget-feasible window temperature (below) with Haario covariance whitening: on a general quadratic the descent window collapses by a factor of order $`d/\kappa`$ along soft eigendirections, and a whitened proposal restores $`\theta_c = 2`$ (amsa.rs:1-9). Runs three quarters of the budget as a single adaptive chain with Robbins-Monro proposal-scale control, an online barrier estimate from rejected uphill moves, and IPOP-style reseeding on stagnation; the final quarter runs the stall-recovering projected quasi-Newton polish when a gradient is available.

Governing law: proposal covariance is the running (Welford) scatter regularized as $`\hat\Sigma + \epsilon\,\mathrm{diag}(\text{width}^2)`$, Cholesky- factored (`proposal_chol`, src/methods/amsa.rs:97, falling back to a box-scaled identity before $`2d`$ accepted observations); the Robbins-Monro scale update is $`\log(\text{scale}) \mathrel{+}= (a - \alpha^*)/\sqrt{n}`$ toward $`\alpha^* = 0.32`$ (`AM_ALPHA_TARGET`, amsa.rs:41); a 15% draw probability substitutes a per-coordinate Cauchy jump for the whitened Gaussian step, since well-to-well escape on separable multi-well (Schwefel-class) landscapes needs coordinate flips no single radial jump in the whitened metric supplies (`TAIL_JUMP_PROB`, amsa.rs:175).

Key types and functions: `AmsaResult` (amsa.rs:157); `amsa_optimize` (amsa.rs:190); `AmSaState` (amsa.rs:21, mean/scatter/log_scale/ barrier_hat/reseed_gen); `cholesky_lower` (amsa.rs:133).

Feeds/consumes: consumes [`bfwt::budget_feasible_temp`](catalog.md) and `local_polish::projected_gradient_polish`; consumed by `portfolio` as the `am_sa` arm and exposed directly through `src/python.rs`.

### Automatic Bayesian chain mixing (`bayesian_mixing`)

What it is: a chain-count-free wrapper around any `Sampler<T>` with one visible knob, a total proposal budget. Chain count, incumbent protection, and per-proposal chain selection are all derived online from a Beta-Bernoulli posterior over "the next proposal on this chain improves the global best". Chains start from a quasi-Monte-Carlo design when the sampler exposes QMC bounds.

Governing rule: chain count $`n = \mathrm{clamp}(\min(\lfloor B/64 \rfloor, \lceil\sqrt{d}\rceil), 2, 4)`$ (`auto_chain_count`, src/methods/bayesian_mixing.rs:160); chain selection draws a Beta($`\alpha_c`$, $`\beta_c`$) sample per chain and switches away from the incumbent chain only when the challenger's draw beats the incumbent's own fresh draw by more than 0.05 (`select_chain`, bayesian_mixing.rs:166, a resampled-incumbent comparison that damps switching noise).

Key types and functions: `BayesianMixingSampler<S: Sampler<f64>>` (bayesian_mixing.rs:38); `BayesianMixingResult` (bayesian_mixing.rs:17, per-chain `History`, `proposal_counts`); `run` (bayesian_mixing.rs:56).

Feeds/consumes: generic over any `Sampler<f64>` impl; re-exported at the crate root (src/lib.rs:338) and exercised by `tests/bayesian_mixing.rs`; no example or portfolio-arm call site found in this scan.

### Bayesian pilot for SA/GSA hyperparameters (`bayesian_pilot`)

What it is: replaces hand-picked or grid-searched $`(T_0, \sigma,
q_v)`$ with a Laplace-approximated Bayesian pilot: run `n_pilot` chains at prior draws, observe acceptance and improvement, fit a 3x3 Hessian-inverse Laplace posterior over $`(\log T_0, \log\sigma, q_v)`$, and use the MAP estimate for the production run. $`q_v`$ is the GSA visiting-index model-selection coordinate: $`q_v=1`$ is BSA (Boltzmann/Gaussian), $`q_v=2`$ is FSA (Cauchy), and $`(1,3)`$ interpolates continuously; the pilot fits the exponent to the objective's geometry instead of committing to a fixed literature point (bayesian_pilot.rs:1-13). When the production phase freezes the MAP hyperparameters, Hajek 1988 (<doi:10.1287/moor.13.2.311>) gives a.s. convergence to the global optimum unchanged; unfrozen online adaptation instead needs the diminishing-adaptation condition of Roberts and Rosenthal 2007 (<doi:10.1239/jap/1183667414>).

Key types and functions: `PilotObservation` (src/methods/bayesian_pilot.rs:47); `LaplacePosterior` (bayesian_pilot.rs:64); `PilotPrior` (bayesian_pilot.rs:85, log-Normal on $`T_0`$/$`\sigma`$, truncated scaled-Beta on $`q_v`$ over `(Q_V_MIN, Q_V_MAX) = (1.05, 2.95)`); `fit_laplace`, `pilot_draws`, `pilot_draws_qmc` (re-exported src/methods/mod.rs:65-68).

Constants and defaults: `TARGET_ACCEPT_RATE = 0.234` (bayesian_pilot.rs:38, the Roberts/Rosenthal 2001 asymptotically optimal random-walk-Metropolis rate SA at high $`T`$ is matched against).

Feeds/consumes: consumed by `portfolio` as a hyperparameter-fitting stage ahead of the SA arms.

### Budget-feasible window temperature (`bfwt`, D11)

What it is: a temperature law combining a D6 descent ceiling $`T_{hi} = 2\,\mathrm{gap}/d`$ with a D7 escape floor $`T_{lo} = \hat b / \ln(B_{rem} + e)`$ and a design interior $`T_{des} = \theta^* \mathrm{gap}/d`$, $`\theta^*=1/2`$: the temperature clamps $`T_{des}`$ into the window $`[T_{lo}, T_{hi}]`$ when the window is nonempty ($`T_{lo} < T_{hi}`$), and forces $`T = T_{lo}`$ otherwise. As the barrier estimate $`\hat b \to 0`$ this recovers GPMD's $`T = T_{des}`$ exactly (bfwt.rs:1-11). Explicitly a local law under stated models, not a global solver.

Governing equations: $`T_{hi} = 2\max(\mathrm{gap}, \epsilon)/d`$ (`t_hi`, bfwt.rs:58); $`T_{des} = \theta^* \max(\mathrm{gap},\epsilon)/d`$ (`t_des`, bfwt.rs:65); $`T_{lo} = \max(\hat b, 0)/\ln(\max(B_{rem},0)+e)`$ (`t_lo`, bfwt.rs:72); window nonempty iff $`\hat b\, d < 2\,\mathrm{gap}\,\ln(B_{rem}+e)`$ (`window_nonempty`, bfwt.rs:79); mode selection and clamp (`budget_feasible_temp`, bfwt.rs:87-109, returns one of `Design` / `EscapeFloor` / `DescentCap` / `EscapeForced`).

Key types and functions: `BfwtMode` (bfwt.rs:33); `BfwtResult` (bfwt.rs:113); `budget_feasible_temp` (bfwt.rs:87); `THETA_STAR = 0.5`, `EULER_E` (bfwt.rs:23-25).

Feeds/consumes: consumed by `amsa` (above) as the temperature law inside its adaptive chain, and by `portfolio` as its own arm.

### CMA-ES with BIPOP restarts (`cma_es`, `cma` arm)

What it is: a resumable ask/tell $`(\mu/\mu_w, \lambda)`$-CMA-ES in the unit box, with cumulative step-size adaptation, rank-one plus rank-$`\mu`$ covariance updates, candidates mirror-reflected into the box, and the usual stop tests (TolHistFun, TolX, NoEffectAxis/Coord, ConditionCov, stagnation, divergence) plus pycma's optional absolute `tolfunhist`. `CmaEs::separable` turns a run into sep-CMA-ES (Ros and Hansen 2008): the covariance keeps its diagonal, the learning rates grow by $`(n+2)/3`$, and a candidate costs linear time and memory. `Bipop` alternates large-population runs, whose population doubles from the default up to a cap, with small local runs, by spent budget.

Key types and functions: `CmaEs` (src/methods/cma_es.rs:119); `CmaEs::separable`, `CmaEs::with_tol_fun_hist`, `CmaEs::set_tol_fun_hist` (the tolerance from the next generation on), `CmaEs::tol_fun_hist`, `CmaEs::with_elite` (cma_es.rs:238/256/263/269/291); `CmaStop` (cma_es.rs:59); `covariance_learning_evaluations` (cma_es.rs:111, the horizon $`\lambda/(c_1 + c_\mu)`$); `Bipop` and `CmaRegime` (cma_es.rs:642/621); the portfolio's `CmaArmState` and `run_cma_arm` (src/methods/portfolio.rs:970/3218).

Constants and defaults: `default_lambda` $`4 + \lfloor 3 \ln n
\rfloor`$ (cma_es.rs:82). In the portfolio every run is centred on the incumbent; the first is local, with step 0.025 of each side, and large runs use step 0.3 (portfolio.rs:393-394). Runs keep the full covariance up to `CMA_FULL_MAX_DIM = 100` (portfolio.rs:403) and only when the budget exceeds the learning horizon; in the values-only loop each run's `tolfunhist` is the success threshold in force (`SuccessScale`), set again at every slice the arm plays, so a run stops once its recent best values span less than the threshold in force at its latest slice.

Feeds/consumes: the `cma` arm of the portfolio's values-only loop, which reads the ledger incumbent for every run's mean.

### Population-controlled diffusion search (`dmc_population`, `DmcPop`)

What it is: a budgeted multi-walker global search borrowing diffusion Monte Carlo's population bookkeeping (Reynolds-Ceperley-Alder-Lester; Foulkes et al.) for classical $`f(x)`$ only, with no trial wavefunction and no electronic Hamiltonian. Walkers propose via adaptive differential evolution (SHADE-style F/CR memory; current-to-pbest/best/rand variants), Tsallis/GSA long jumps, and isotropic diffusion; residual resampling controls population size under a D8 entropy-calibrated inverse temperature; elites are refined by a dual-style visit to L-BFGS polish or derivative-free local search (dmc_population.rs:1-16).

Key types and functions: `Walker` / `Population` (src/methods/dmc_population.rs:80/89); `dmc_population_optimize`, `run_dmc_population` (re-exported src/methods/mod.rs:73-77); `population_control` (D8 entropy-calibrated resampling); `recommend_target_n` (dmc_population.rs:69, walker count from budget and dimension: $`\mathrm{clamp}(0.65\sqrt{B}, 6+d, 8, 36)`$ capped at $`B/6`$).

Constants and defaults: `DEFAULT_TARGET_WALKERS = 24`, `DEFAULT_STEPS_PER_CONTROL = 2`, `DEFAULT_BETA0 = 1.0` (dmc_population.rs:29-33).

Feeds/consumes: consumes `local_polish::projected_gradient_polish` for the elite refine step and `accept::TsallisAccept` / `movekernel::TsallisVisit`; consumed by `portfolio` as the `DmcPop` arm and exposed through `src/python.rs` as `anneal.dmc_population_optimize`.

### Finite-difference projected BFGS (`fd_bfgs`, `qn` arm)

What it is: a resumable ask/tell quasi-Newton descent on finite-difference gradients inside a box. Stencils step inward at the bounds and forward differences give way to central ones when they stall. After the first central stencil at a coordinate, its interval is a tenth of the distance $`|g_i / c_i|`$ to the minimum of the quadratic through the stencil, between the rounding limit and the $`\epsilon^{1/3}`$ rule, so a valley narrower than that rule is not straddled; a failed central line search re-differences once an interval has moved by more than a factor of two, at most twice per iterate. Directions come from a projected BFGS inverse Hessian, with curvature-checked updates, followed by a projected backtracking Armijo line search that may extrapolate once. The initial inverse Hessian is the box metric $`D = \mathrm{diag}(w^2)`$, scaled to $`(s^\top y / y^\top D y) D`$ by the first accepted pair, so sides that span decades move as far, relative to their width, as unit ones. Until then each line search's first trial moves the coordinate that moves most by 5% of its side, whatever the gradient's size, so the descent does not depend on the objective's scale. A descent ends on a slow iteration, a projected-gradient tolerance when one is set, or a failed line search.

Key types and functions: `FdBfgs` (src/methods/fd_bfgs.rs:148); `FdBfgsOptions` (fd_bfgs.rs:76); the portfolio's `QnArmState` and `run_qn_arm` (src/methods/portfolio.rs:1059/3292).

Constants and defaults: `ARMIJO = 1e-4`, `MAX_LINE_TRIALS = 40`, `FIRST_STEP_FRACTION = 0.05`, `CENTRAL_INTERVAL_FRACTION = 0.1`, `INTERVAL_MOVE = 2`, `MAX_REDIFFERENCES = 2` (fd_bfgs.rs:50-72). The default options have `ftol = 1e-12`, three slow iterations of patience, the value floor `f64::MIN_POSITIVE` in the slow-iteration test and no gradient tolerance; the portfolio's values-only descents use `ftol = 8 eps` (`QN_FTOL`), so they stop on the resolution of their values.

Feeds/consumes: the `qn` arm of the portfolio's values-only loop (its opening and closing descents, and descents kicked from the incumbent once one converges).

### GLE-thermostatted Langevin annealing (`gle_langevin`)

What it is: the colored-noise point of the typed algebra: a gradient-driven Move slot running BAB Langevin dynamics under a generalized Langevin equation thermostat (Ceriotti-Bussi-Parrinello) rather than single white-noise friction. A white-noise thermostat critically damps one frequency, so an ill-conditioned objective (a wide spread of Hessian curvatures) decorrelates slowly on most modes; the GLE shapes a frequency-dependent friction from a few auxiliary momenta to flatten sampling efficiency across the curvature band, while temperature annealing settles the trajectory into a basin. Conditioning is handled by the noise spectrum exactly as a $`1/\sqrt{D}`$ proposal scale handles dimension; both are Move-slot transforms any driver could read (gle_langevin.rs:1-14).

Key types and functions: `GleLangevinResult` (src/methods/gle_langevin.rs:37); `GlePreconditioner` (gle_langevin.rs:56, diagonal preconditioner in transformed coordinates); `estimate_gle_omega0`, `estimate_gle_preconditioner`, `gle_langevin_sa`, `gle_langevin_adaptive_sa`, `gle_langevin_preconditioned_sa` (re-exported src/methods/mod.rs:78-81).

Constants and defaults: `DEFAULT_GLE_OMEGA0 = 0.2` (gle_langevin.rs:23, characteristic frequency fallback when local curvature yields no finite estimate).

Feeds/consumes: consumes `eindir_core::{GleThermostat, optimal_sampling_drift}`; consumed by `portfolio` as an arm and exposed through `src/python.rs`.

### Gap-proportional Metropolis descent (`gpmd`)

What it is: a local-descent arm and standalone helper, explicitly not a new global solver (`docs/derivations/gpmd_algorithm.org` states it is not dual-annealing, CMA-ES, or field SOTA). Temperature $`T = \theta^* \max(f-f_{best},\epsilon)/d`$ from the D6 sphere-limit window using the best-so-far gap as a proxy, Haario-style scatter with Robbins-Monro scale control toward $`\alpha^* \approx 0.32`$, and a terminal polish fraction of the budget (gpmd.rs:1-8).

Governing equation: `gap_proportional_temp` (src/methods/gpmd.rs:63), $`T = \theta^* \max(f-f_{best},\epsilon)/d`$, $`\theta^*=1/2`$ (`THETA_STAR`, gpmd.rs:20, statically asserted inside $`(0,2)`$).

Key types and functions: `GpmdResult` (gpmd.rs:36); `gpmd_optimize` (gpmd.rs:70); `run_gpmd` (gpmd.rs:86, the RNG-parametrized entry `gpmd_optimize` wraps).

Constants and defaults: `ALPHA_TARGET = 0.32`, `POLISH_FRACTION = 0.25` (gpmd.rs:26-28).

Feeds/consumes: consumes `local_polish::projected_gradient_polish`; generalized by `bfwt` (above) with an added escape floor; exposed through `src/python.rs`.

### Bounded local refinement (`local_polish`)

What it is: the deterministic polish stage run after a stochastic annealing or pilot phase: bounded L-BFGS (two-loop, Armijo backtracking, active-set projection) inside the box, plus QMC-seeded variants that screen a batch of low-discrepancy starts before polishing the best. Cluster hops quench through `WarmLbfgs` / rgmin, not this function.

Key types and functions: `LocalPolishResult` (src/methods/local_polish.rs:23); `QmcPolishResult` (local_polish.rs:40); `projected_gradient_polish`, `qmc_projected_gradient_polish`, `shifted_qmc_projected_gradient_polish`, `qmc_best1bin_scout`, `qmc_gsa_global_search`, `qmc_trust_region_poll` (re-exported src/methods/mod.rs:86-90).

Constants and defaults: `ARMIJO_SUFFICIENT_DECREASE = 1e-4`, `BACKTRACK_SHRINK = 0.5`, `TRUST_REGION_RADIUS_DIMENSION_SCALE = 2.0` (local_polish.rs:15-19).

Feeds/consumes: the shared polish primitive consumed by `amsa`, `bfwt`, `gpmd`, `dmc_population`, `routing_probe`, and `portfolio`; the terminal-polish pattern common to nearly every arm above traces back to this one implementation.

### MCMC-style multi-chain SA with Gelman-Rubin termination (`mcmc_sa`)

What it is: the MCMC-tradition point of the typed algebra, contrasted with classical SA's fixed inner-loop count $`K`$: at fixed temperature both are the identical Metropolis-Hastings kernel with Boltzmann-Gibbs stationary distribution, differing only in loop control. This module runs until a between-chain Gelman-Rubin diagnostic crosses convergence, then advances the temperature epoch, using the same fixed-temperature kernel as [parallel tempering](catalog.md) with a different epoch-stopping rule (mcmc_sa.rs:1-14).

Governing statistic: per-coordinate Gelman-Rubin $`\hat R = \sqrt{\hat V/W}`$ with within-chain variance $`W`$, between-chain variance $`B`$, and pooled estimate $`\hat V = \frac{N-1}{N} W + \frac{B}{N}`$ over $`M`$ chains of length $`N`$; the reported $`\hat R`$ is the maximum over coordinates, since SA practice converges on the worst-mixing coordinate (`GelmanRubin::compute`, src/methods/mcmc_sa.rs:47).

Key types and functions: `MultiChainState` (mcmc_sa.rs:25); `GelmanRubin` (mcmc_sa.rs:42); `MultiChainSampler` / `MultiChainResult` (re-exported src/methods/mod.rs:143).

Feeds/consumes: generic over any `Sampler<f64>` impl; re-exported at the crate root (src/lib.rs:341) and exercised by `tests/mcmc_sa.rs`; no portfolio-arm or example call site found in this scan.

### Multimodality routing probe (`routing_probe`)

What it is: evidence-gathering for portfolio regime routing. A static mean-box-width rule cannot separate a true multi-basin box (Styblinski-class) from a single deep least-squares valley of the same width, and the two want opposite regimes (global heavy-tailed visiting versus deep local descent). This module spends a small, ledger-charged probe budget on short projected-gradient descents from spread starts and counts distinct basin-depth classes among the endpoints; routing commits to the global regime only when at least two competitive basins are found (routing_probe.rs:1-10).

Governing rule: two descent endpoints belong to the same depth class when their gap is at most `BASIN_DEPTH_REL_TOL = 1e-2` of the probe's own depth scale $`\max(|f_{worst\_start} - f_{best\_descent}|, |f_{best\_descent}|, 1)`$ (`distinct_depth_classes`, src/methods/routing_probe.rs:50, scale- and-offset invariant by construction).

Key types and functions: `RoutingProbe` (routing_probe.rs:18, `multimodal` is `distinct_basins >= 2`); `multimodality_probe` (routing_probe.rs:74).

Feeds/consumes: consumes `local_polish::projected_gradient_polish`; consumed by `portfolio` for regime routing (compare [regime selection](catalog.md)).

### Sketch-map embedding (`sketchmap`)

What it is: a landmark fit to a 2-D embedding plus cheap out-of-sample projection, adapted from the sketch-map dimensionality reduction of Ceriotti, Tribello and Parrinello (JCTC 2011, cosmo-epfl/sketchmap). High-D and low-D pairwise distances pass through sigmoid switch functions so only intermediate length scales contribute to the embedding stress, preserving local neighborhoods while discarding uninformative long-range metric noise. Built for MetaD collective variables and TPS basin geometry, not as a full MD trajectory-analysis stack (sketchmap.rs:1-10).

Governing equations: high-D switch $`F(r) = 1 - \left(1 + (2^{a/b}-1)(r/\sigma)^a\right)^{-b/a}`$ (`sigmoid_switch`, src/methods/sketchmap.rs:31), with the low-D switch $`G`$ the same form under its own $`(a',b',\sigma')`$; embedding stress $`\sum_{i<j} w_{ij} (F(D_{ij}) - G(d_{ij}))^2`$ over landmark pairs; an out-of-sample point is placed by minimizing stress against the landmarks with high-D distances held fixed.

Key types and functions: `SketchMap2d` (sketchmap.rs:88); `pairwise_l2`, `row_l2`, `median_pairwise`, `farthest_point_landmarks` (re-exported src/methods/mod.rs:101-104).

Constants and defaults: `DEFAULT_A = 4.0`, `DEFAULT_B = 2.0`, `DEFAULT_A_LOW = DEFAULT_B_LOW = 2.0` (sketchmap.rs:21-27, sketch-map literature defaults).

Feeds/consumes: consumed by `portfolio` for collective-variable projection; no direct call site found outside `portfolio` and its own tests in this scan.

### TPE dual-density allocation (`tpe`)

What it is: tree-structured Parzen estimator allocation (Bergstra et al. 2011) for the portfolio's arm/category selection. Observations `(config, score)` split by quantile $`\gamma`$ into a "good" top-score set and a "bad" set; independent Parzen or Dirichlet densities $`l(\mathrm{config})`$ and $`g(\mathrm{config})`$ fit each set, and selection maximises the density ratio $`l/g`$, equivalent to expected improvement under the TPE model. Pure: no I/O, no portfolio types leak into this module (tpe.rs:1-7).

Key types and functions: `TpeCategorical` (src/methods/tpe.rs:20, categorical TPE over `n_categories` discrete arms; higher score is better); `TpeContinuous1d` (re-exported src/methods/mod.rs:105).

Constants and defaults: `DEFAULT_GAMMA = 0.25`, `DEFAULT_ALPHA = 1.0` (tpe.rs:12-14, Dirichlet/Laplace smoothing).

Feeds/consumes: consumed by `portfolio` as the arm-allocation policy alternative to the Thompson/depth allocators used inside `cluster_hopping` (compare [learned allocation](catalog.md)).

### Transition-path shooting moves (`tps_shoot`)

What it is: continuous-box adaptation of transition-path shooting from pnastps (TYCeTS / PNAS 2019, `pnastps-master/code/tps-only_pnas/main.cpp`). The source algorithm maintains a path of frames between reactant and product basins distinguished by an order-parameter threshold, shoots by re-propagating a random interior frame forward or backward and accepting if the trial path stays reactive, and shifts by extending one end while dropping the other. Here path frames are box points, the path is a linear (or noised) interpolation between two archived basin endpoints, the order parameter defaults to the true objective value along the path (or a geometric near-seed test), and shooting re-propagates half-paths by isotropic noise plus optional local descent (tps_shoot.rs:1-27).

Key types and functions: `linear_path` (src/methods/tps_shoot.rs:35); `path_is_reactive` (tps_shoot.rs:59, classical OP-threshold reactivity); `path_reactive_objective` (tps_shoot.rs:72, objective-as- OP variant, lower is better); `path_reactive_geometric` (tps_shoot.rs:82, endpoint-proximity variant); `ShootDirection`, `apply_shoot`, `accept_reactive_shoot`, `pick_shoot_direction`, `pick_shoot_index`, `best_frame_index` (re-exported src/methods/mod.rs:106-109).

Feeds/consumes: consumed by `portfolio` as a comparison arm; every evaluated frame charges the true objective so the best point on accepted or trial paths is available for incumbent updates.
