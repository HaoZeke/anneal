# Descriptor catalog geometry

## Scope

This note records the mathematical contracts implemented by `DescriptorSpace`, `regularized_pullback`, `BasinCatalog`, and `BasinCensus`. The descriptor has no reference energy, named target structure, or runtime morphology label. System signatures determine which transformations and records are admissible.

## D20: quotient descriptor pseudometric

For one system signature `s`, let `X_s` contain the valid Cartesian configurations and let `G_s` contain exactly the signature-preserving translations, proper rotations, and like-species permutations. The physical configuration space is

``` math
  {\cal Q}_s = X_s/G_s.
```

The versioned descriptor map is `p_s : X_s -> R^m`. Every block is an invariant aggregate of local SOAP or ACE features and is normalized independently. The catalog distance is

``` math
  d_s([x],[y]) = ||p_s(x)-p_s(y)||_2.
```

The local SOAP power spectrum and ACE contractions are unchanged by proper rotations. Mean and diagonal central-moment aggregation are unchanged by atom reordering. Species channels restrict that reordering to like species. Therefore `p_s(gx)=p_s(x)` for every `g in G_s`, and `d_s` is well-defined on the quotient.

Nonnegativity and symmetry follow from the Euclidean norm. The Euclidean triangle inequality gives `d_s(a,c) <` d<sub>s</sub>(a,b)+d<sub>s</sub>(b,c)=. Distinct quotient points can have the same finite descriptor, so identity of indiscernibles is not asserted. The result is a pseudometric. Exact minimum identity remains separate validation evidence.

The implementation rejects distance evaluation unless the schema name, version, block ordering, cutoffs, dimensions, and normalization layout agree. `tests/descriptor_invariance.rs` checks allowed transformations, schema isolation, the pseudometric laws, and separation of named LJ75 diagnostic fixtures without consulting their labels during descriptor evaluation.

## Normalized multiscale blocks

Let `q_i in R^r` denote a local invariant vector for atom `i` and let `N` be the atom count. The mean and diagonal second central moment are

``` math
  \mu = {1\over N}\sum_i q_i,
  \qquad
  v = {1\over N}\sum_i (q_i-\mu)\odot(q_i-\mu).
```

An ACE nu=3 block uses the corresponding mean of the local contracted features. For every raw block `b !` 0=, the stored block is `\widehat b=b/||b||_2`. Zero raw blocks remain zero. Block metadata records the aggregation kind, radial and angular resolutions, cutoff, vector interval, raw norm, and normalization convention.

## Analytic descriptor Jacobian

Let `L_i = partial q_i / partial x` be the analytic local SOAP or ACE Jacobian. The raw mean and diagonal-variance derivatives are

``` math
  {\partial \mu\over\partial x}={1\over N}\sum_i L_i,
  \qquad
  {\partial v\over\partial x}={2\over N}\sum_i
  \mathop{diag}(q_i-\mu)L_i.
```

The second identity uses `sum_i(q_i-mu)=0`. For a nonzero raw block `b` with Jacobian `B`, differentiation of its L2 normalization gives

``` math
  {\partial \widehat b\over\partial x}
  = {B\over ||b||_2}-{b(b^T B)\over ||b||_2^3}.
```

`DescriptorSpace::jacobian_analytic` applies these equations block by block. `DescriptorSpace::jacobian_fd` supplies an independent central-difference check. `tests/descriptor_pullback.rs` compares the full normalized, species-aware multiscale Jacobian with central differences.

## D21: constrained regularized pullback

For desired descriptor increment `Delta p`, positive diagonal weight `W`, damping `lambda > 0`, and allowed Cartesian subspace projector `P`, define `A=J P`. The Cartesian increment minimizes

``` math
  ||A z-\Delta p||_W^2 + \lambda^2||z||_2^2,
  \qquad \Delta x=Pz.
```

The first-order condition is

``` math
  (A^T W A+\lambda^2 I)z=A^T W\Delta p.
```

Positive damping makes the normal matrix positive definite, so the implementation uses Cholesky factorization. The projector removes frozen coordinate axes, global translation when allowed by the signature, and first-order pair stretches inside rigid groups.

For `W^(1/2) A = U Sigma V^T`, the realized descriptor component along a left singular vector is multiplied by

``` math
  {\sigma_i^2\over\sigma_i^2+\lambda^2} \in [0,1).
```

Thus the linearized map cannot amplify an attainable requested component. This does not imply global contraction of the nonlinear descriptor. The implementation bounds `||Delta x||_2/L_0` by a trust radius and measures the descriptor after applying the step; noncontraction is a classified proposal rejection at the policy boundary.

`proofs/tests/test_descriptor_pullback.py` checks the normal equations and singular attenuation. `tests/descriptor_pullback.rs` checks analytic and finite-difference Jacobians, rank deficiency, frozen coordinates, rigid modes, trust clipping, and measured nonlinear contraction.

## D21a: finite rigid retraction of molecular cloud hops

The observed-cloud hop uses a related but distinct construction. Its stacked SOAP plus ACE `nu=3` residual is pulled back through the analytic Jacobian and scaled to the Cartesian trust cap, giving an ambient trial

``` math
  \widetilde x_i=x_i+\widetilde{\Delta x}_i.
```

For every declared rigid group `g`, let `c_g` and `\widetilde c_g` be the centroids of the current and ambient coordinates. The finite proposal uses the nearest proper rigid motion

``` math
  R_g^\star=\mathop{\rm arg\,min}_{R\in SO(3)}
  \sum_{i\in g}\left\|
    R(x_i-c_g)-(\widetilde x_i-\widetilde c_g)
  \right\|_2^2,
  \qquad
  x_i^+=\widetilde c_g+R_g^\star(x_i-c_g).
```

Consequently `||x_i^+-x_j^+||_2=||x_i-x_j||_2` for every pair in the same group. Translation and rotation selected by the ambient descriptor direction survive, while its bond stretches and bends do not. Ungrouped atoms retain their ambient step and frozen atoms remain pinned because they are excluded from movable groups and from the pullback columns.

The rotation is obtained from Horn's symmetric `4 x 4` quaternion eigenproblem, which remains well defined for planar groups such as water. This is a metric retraction onto a product of finite rigid-body manifolds, not the first-order projector `P` in D21. `src/soap.rs::step_away_cloud` applies the retraction to both descriptor backends after trust scaling; `tests/cloud_hop_compare.rs` exercises it through the comparison of searches with and without the proposal.

## D22: active-catalog packing and incumbent invariants

Let `C_t` be the finite active catalog and let `D_t` be its coordinator-owned packing threshold. Admission maintains

``` math
  i \ne j \Longrightarrow d_s(c_i,c_j) \ge D_t.
```

The threshold schedule is nonincreasing. A candidate conflicting with active entries replaces the complete conflict set only when its energy is lower than every conflicting representative. Removing that set eliminates all candidate conflicts, while distances among retained entries are unchanged. A separated candidate is added when capacity permits. At capacity it can replace the worst nonincumbent only when it has lower energy. These cases preserve capacity and pairwise packing.

Same-neighborhood updates retain only the lower-energy representative. The incumbent is the least-energy validated representative and therefore has monotone nonincreasing energy. Every active record retains its census basin identifier and provenance.

The initial-population scale is

``` math
  \overline D={2\over M(M-1)}\sum_{i<j}d_s(p_i,p_j),
  \qquad D_0=\min(\overline D,D_{\min}).
```

Using `D_0 <` D<sub>min</sub>= makes the initial set packing-safe. The schedule decreases geometrically over charged ensemble work to `min(D_0,max(D_census,0.4D_0))`. `tests/basin_catalog.rs` checks these cases and their invariants under generated admission streams.

## D23: fixed-census Good–Turing saturation

The census assigns every validated charged quench to exactly one immutable descriptor neighborhood. Let `n_j` be the visit count for census basin `j`, `n=sum_j n_j`, and `N_1=sum_j 1[n_j=1]`. The unseen-mass estimator is

``` math
  \widehat P_0={N_1\over n}.
```

It is undefined for `n=0`. The policy declares saturation only when `n >` 20= and `N_1/n < 0.20`. Active-catalog replacement does not change census medoids, membership, or counts, so eviction cannot erase visits or change the statistical species being counted. `tests/basin_census.rs` checks exact count conservation, immutable medoids, deterministic assignment, and saturation from census visits only.

## D28: target-free Feynman–Kac population reconfiguration

At one charged-work synchronization epoch, let the `N` replicas provide one validated quenched representative each. The empirical search population is

``` math
  \eta_t^N={1\over N}\sum_{i=1}^N\delta_{x_{t,i}}.
```

The local perturbation and quench executed by a replica is the mutation kernel `K_t`. Selection uses no target structure, published reference energy, or morphology label. For energy rank `r_E in [0,1]`, descriptor-novelty rank `r_N in [0,1]`, census-scarcity rank `r_S in [0,1]`, and transition-field uncertainty rank `r_U in [0,1]`, define

``` math
  \log G_{t,i}=-\beta_t r_E(i)+\lambda_t r_N(i)+\gamma_t r_S(i)
                  +\kappa_t r_U(i).
```

Lower energy rank is favorable, while higher novelty, scarcity, and posterior uncertainty ranks are favorable. The scarcity rank is derived only from the inverse exact census visit count. The uncertainty rank is derived separately from the latent Gaussian basin-transition graph. Within-epoch fractional ranks are invariant under positive affine changes of energy units. Subtracting `max_i log G_{t,i}` and clipping the remaining log weights to `[-c,0]` bounds the normalized weight ratio by `exp(c)` and prevents numerical extinction.

The normalized weights are

``` math
  w_{t,i}={G_{t,i}\over\sum_jG_{t,j}},
  \qquad
  N_{\rm eff}={1\over\sum_iw_{t,i}^2}.
```

A stored offset drives systematic resampling, making a coordinator snapshot and its parent assignment exactly replayable. The offspring population has the same size as the source population. A declared family cap repairs any assignment that would let one observed funnel occupy every replica. The event records `N_eff`, the number of unique parents, the largest family, and the offspring-count variance. Replicas sharing a parent require distinct descriptor-space rejuvenation proposals before their next local epoch.

The resulting composition is

``` math
  \eta_{t+1}^N={\cal R}_{N,c}(\eta_t^N G_t)K_t,
```

where `R_{N,c}` is fixed-population systematic resampling with family cap `c`. This borrows the interacting-particle bookkeeping of fixed-population diffusion Monte Carlo. It does not import imaginary-time propagation, a trial wavefunction, a fixed-node constraint, or a Green-function convergence claim. The exact census remains the statistical species counted by Good–Turing; structured latent-field uncertainty contributes only through `r_U` and cannot change census membership or visit totals.

`tests/feynman_kac_population.rs` checks energy-unit invariance, fixed population size, deterministic replay, family-cap preservation, genealogy diagnostics, sibling rejuvenation, and the ability of novelty, scarcity, and transition uncertainty to protect alternatives from energy-only collapse.

## D29: Bayesian layers and the latent Gaussian transition field

Each validated catalog observation gives a basin `b_t`, a fresh quenched energy, and a replica identity. Consecutive observations from the same replica create an undirected edge `(b_{t-1},b_t)`. On the bounded transition graph, the latent floor vector has Gaussian precision

``` math
  Q=\tau_0 I+L_G+\tau_y I_{\rm observed},
```

where `L_G` is the graph Laplacian. The coordinator caches the Cholesky factor of `Q`. Its uncertainty score for basin `b` is

``` math
  u_b={(Q^{-1})_{bb}\over 1+n_b},
```

where `n_b` is effort recorded at that graph node. Nodes outside the bounded field receive the prior residual-cell variance. Population selection ranks `u_b` across the synchronous replicas to obtain `r_U`. This is the useful latent-GMRF component of an INLA-style construction. Because both prior and likelihood are Gaussian, the conditional posterior is exact and no Laplace approximation or R-INLA runtime is required.

Equivalently, `G_Q=Q^{-1}` is the screened Green function of the basin graph. Its diagonal `G_Q(b,b)` is the local posterior susceptibility used in `u_b`; an off-diagonal entry `G_Q(b,c)` propagates floor evidence between basins along all graph paths, with `tau_0` providing the screening mass. This is the classical Green-function analogue useful to the search. It acts on a bounded graph of validated basins rather than on the `3N` coordinate space and is solved exactly by the cached Cholesky factor, so no factorized mean-field closure is introduced.

`methods/additive_independence` is a separate rank-1 mean-field construction. It factorizes a coordinate-space surrogate to draw an independence proposal, then applies the true-objective Metropolis correction. That mechanism is useful for approximately separable bounded objectives; it is not an approximation to `G_Q`. Replacing the graph solve by that factorization would discard the off-diagonal cross-basin covariance that supplies the cooperative uncertainty signal.

The Bayesian mechanisms have distinct conditioning information and therefore remain separate. Discounted Thompson allocation in `methods/cluster_hopping` chooses local perturbation kernels. The cost-asymmetric Bayesian screen chooses whether a proposed quench receives full work. The GMRF contributes transition uncertainty to the cross-chain selection potential. Exact Good–Turing counts retain the unseen-mass and saturation semantics.

Nested sampling in `methods/nested` replaces the search population with a descending likelihood ceiling and its own volume process. It remains a matched-budget comparison arm because combining its live-point weights with the Feynman–Kac genealogy would destroy both methods' weight semantics. The large-cluster result determines whether that arm is competitive; its presence in the code does not make it part of the cooperative production stack.

## Executable verification

On Terra, run:

``` bash
scripts/terra_verify_descriptor_math.sh
```

The verifier runs the D20–D23 and D28–D29 Rust suites in release mode with the lockfile and the D21/D27 Python witnesses in the Pixi `verify` environment.
