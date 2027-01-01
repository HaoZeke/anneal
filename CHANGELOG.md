# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- towncrier release notes start -->

## [0.19.0](https://github.com/HaoZeke/anneal/tree/v0.19.0) - 2027-01-01

### Removed

- The modules ``hmc::integrator``, ``hmc::momentum`` and ``hmc::nuts`` are
  gone, and ``HmcTrajectory`` replaces them.
  The traits ``Momentum`` and ``HmcIntegrator`` go with their
  implementations.
  ``NutsSaSampler``, ``NutsTransition`` and ``nuts_step`` are gone.
  ``LeapfrogResult`` and ``OMELYAN_LAMBDA`` are gone.
  ``HmcSaSampler::with_momentum`` is gone, and the fields of
  ``HmcSaSampler`` are private.
- ``hmc::DualAverage``, ``hmc::WarmupSchedule`` and ``hmc::Metric`` are
  gone; ``eindir-sample`` has them.
  ``HopChain``, ``HopProposal``, ``hop::Energy``, ``MetricAdaptation``,
  ``RigidModes``, ``RIGID_MASS`` and ``MAX_DELTA_H`` are no longer public.
  Only the cluster search used them.
  ``HopConfig``, ``HopDiagnostics`` and ``MetricKind`` stay as they were.

### Added

- ``Sampler::try_step`` is the checked form of ``Sampler::step``.
  ``try_run_rs`` is the checked form of ``run_rs``.
  A sampler returns an ``InputError`` from ``try_step`` when no later step
  can repair the failure.
  ``try_run_rs`` ends the run at that step and returns the error.
  ``run_rs`` panics with the text of the error.
  Samplers that define only ``step`` need no change.
- ``HmcTrajectory`` states how a Hamiltonian proposal moves.
  ``leapfrog``, ``omelyan`` and ``no_u_turn`` pick the map and its length.
  ``with_q`` picks q-Gaussian momentum.
  Each of them checks its arguments and returns an ``InputError``.

### Changed

- ``Metropolis``, ``GelmanRubin`` and ``rhat_series`` use the formulas of
  ``eindir-sample``.
  A Metropolis probability can differ by one unit in the last place.
  An ``f32`` probability can differ by more.
  Its exponent is formed in double precision and rounded once.
  ``GelmanRubin::compute`` returns infinity for chains of unequal length.
- ``TsallisVisit`` takes ``ln Gamma`` from ``rgsafemath-core``.
  The visiting scale moves in its last few digits.
  A seeded search that refines a point from this kernel can follow another
  path.
  That includes the portfolio, ``dmc_population``, ``nd_hybrid`` and
  ``MoveLibrary::Visit``.
  Pure GSA, such as the ``Gsa`` preset, nearly always keeps its path.
- ``tempering::inverse_normal_cdf`` evaluates the certified quantile of
  ``rgsafemath-core`` and is within one unit in the last place.
  An argument at or below 0 still gives negative infinity and one at or
  above 1 gives positive infinity.
  The ladder step from ``beta_step_for_acceptance`` moves by a relative
  ``1.2e-9`` at most.
- The refinement screen and ``info_rl`` evaluate the certified Student-t
  cdf of ``rgsafemath-core``.
  Both cdfs are within one unit in the last place.
  They keep their results for infinite and NaN arguments and for ``nu`` at
  or below 0.
  ``info_rl::student_t_pdf`` takes its normaliser from the certified
  ``ln Beta``.
- ``HmcSaSampler`` runs an ``HmcTrajectory`` on the kernels of
  ``eindir-sample``, and it covers the no-U-turn tree as well.
  ``HmcSaSampler::new`` and ``with_initial_pos`` return a ``Result``.
  A tree depth has to lie in 1 to 20.
  The same seed gives another ``run_hmc`` and ``try_hmc_sa`` run.
  The portfolio also takes another path once its HMC arm has run.

  An accepted step calls the objective once, where it called it twice.
  A trajectory that ends outside the box costs no call at its end.
  A gradient that is not finite ends the trajectory at once.
  A temperature that is not finite and positive ends the run as an error.
  Such a run went on before, with every step rejected.
  A gradient of the wrong length is an ``InputError`` from ``try_hmc_sa``,
  where it panicked before.
  ``run_hmc`` keeps its ``TypeError`` for one.
- The Hamiltonian proposal of the cluster search now uses the no-U-turn
  sampler, step search and warmup of ``eindir-sample``.
  A search with ``hmc`` set and the same seed takes another path.
  The step size, acceptance, reach and charges per hop stay the same
  within their spread over seeds.
  A proposal that searches for its step charges one evaluation fewer.
  Warmups of 1 to 9 hops follow the schedule of ``eindir-sample``.

  Every search refuses a target acceptance outside (0, 1).
  Every search refuses a tree depth above 20.
  A gradient of the wrong length ends the search with
  ``HopStop::NoTrajectory``, where it panicked before.
  A start without a finite gradient counts as a divergence, and the step
  search waits for a start that has one.

### Fixed

- The no-U-turn sampler for annealing now samples the density of its
  temperature and stays inside the box of the objective.
  A divergence keeps the point drawn from the valid part of the tree.
- The wheel and test cluster kernels now pin ``rgpot-pair`` 4.3.0, so
  Morse pair evaluations share the certified ``rgsafemath-core``
  exponential identically across glibc versions and macOS.

## [0.18.0](https://github.com/HaoZeke/anneal/tree/v0.18.0) - 2026-12-31

### Added

- ``Config::try_for_scales``, ``Config::try_with_species``, ``Config::try_with_rigid_bodies`` and ``Config::try_recommended_for_pair`` are the checked forms of the cluster presets.
  ``Config::try_update`` changes settings and keeps the change only when ``Config::check_settings`` finds every setting in its documented range.
  The built-in potentials, the coordinate helpers of water and the annealing schedules and moves have ``try_`` forms that return an ``InputError``.
  ``InputError::MissingKernels`` and ``SearchError::InvalidInput`` are new.
- ``Config::gradient_free_climb`` chooses what a climb with no gradient
  does in a stall draw beside another arm.
  A call plateau uses this choice only under ``PlateauClimb::Follow``.
  ``GradientFreeClimb::Fallthrough`` is the default.
  A lone climb still clears the stall clock under every choice.
  A directed multi-species seat move still clears it under every choice.
  Under Fallthrough, the climb leaves the clock for another ready arm.
  Fallthrough enters the climb when no other arm can answer.
  Enter clears the clock when that climb is drawn.
  Yield does not enter from a draw among several arms.
- ``Config::plateau_climb`` chooses the call-plateau leave.
  The leave follows ``Config::gradient_free_climb`` when Follow is set.
  ``PlateauClimb::Directed`` is the default and keeps that leave on the
  climb.
  Beside an armed cap, that climb stays in the leave draw.
  ``PlateauClimb::Follow`` uses the climb choice on the call plateau.
  Under Follow, Yield and Fallthrough hand a gradient-free climb that
  cannot move a seat to another armed stall arm.
  Fallthrough enters the climb when every other arm declines.
- ``Config::stall_count`` selects the stall quarantine count.
  ``StallCount::EmptyFunnel`` is the default.
  Under that default, distance keying leaves the funnel list empty and
  counts the shelf.
  ``StallCount::Longer`` counts the longer list under distance keying.
  Any other keying adds the two lengths.
  ``StallCount::Union`` counts the shelf plus a funnel the shelf misses.
  ``StallCount::Step`` counts a distinct funnel inside the merge radius
  when the escape step misses it.
  Union treats that funnel as held.
  With Union, Longer or Step under distance keying, the funnel list also
  refuses a return on a skipped basin scan.

### Developer

- The Morse M38 packing-screen pin records every warm L-BFGS spend.
  The four passes are open, solving, refused and audit, in that order.
  On macOS they spend 1139, 446, 297 and 1095 calls.
  On every other platform they spend 1014, 389, 297 and 970 calls.
  Both catalogues reach the published minimum.

### Changed

- anneal-core now uses rgmin 2.3 and eindir-core 0.8.
  A Rust project can use anneal-core together with rgmin 2.3 again.
  Rust code that hands its own objective to anneal-core has to use eindir-core 0.8 too, where ``eindir_objective_t`` has the new field ``descriptor``.
  The functions and types of the C header of anneal-core do not change.
  The shared library also exports the C functions of eindir-core, and those are now the ones of 0.8: ``eindir_objective_t`` is 8 bytes longer, and ``eindir_objective_new`` returns null for a side that is infinite or not a number and for a pair out of order.
  In Python, ``anneal.Bounds`` and ``make_bounds`` raise ``BoundsError`` for an infinite side, an empty box and an infinite ``slack``.
  Before, they built such a box, and its ``contains`` and ``clip`` worked.
  Every search refused a box with an infinite side or without dimensions, but the ``*_objective`` searches ran with an infinite ``slack``; pass a large finite one instead.
  ``Bounds.clip`` raises ``ValueError`` for a point of the wrong length, where it panicked before.
- The workspace now pins ``rgsafemath-core`` 0.25 and routes production elementary math through its certified kernels.

### Fixed

- A cluster search in Rust returns an error for a setting, a start or a potential that it cannot use, before the first call.
  A ``length_scale`` of NaN, a ``merge_radius`` of 0 or a start of the wrong length ended in a panic, and a ``record_gradient`` of 0 spent the whole budget without a result.
  ``BinaryLennardJones`` refuses counts whose sum overflows, where ``2**63`` and ``2**63 + 2`` atoms gave a cluster of two.
  In Python a built-in potential of ``10**14`` points raises ``MemoryError``. It ended the interpreter.
- Beside an armed cap turn, Directed keeps the climb in the leave draw
  under every ``gradient_free_climb`` choice.
- For distance keying, ``Outcome::tabu.0`` by default counts the
  quarantined shelves on every rung.
- On macOS a potential or a search of too many points returns ``InputError::Memory``, and ``MemoryError`` in Python.
  macOS grants address space that it cannot back, so the check passed and the system then killed the process.
  A request for more than eight times the memory of the machine is now refused.
- Pixi installs the extension with the features in ``pyproject.toml``.
  ``ras=True`` runs there instead of raising ``FeatureUnavailableError``.
- Pytest in a checkout imports ``experiments`` from the repository root.
  The path is ``pythonpath`` in ``pyproject.toml``.
- The default distance-keyed stall count is the shelf.
  The funnel list stays empty, so one stall is one quarantine.
  The shelf refuses a later accept when that geometry and its energy both
  match and the move did not improve.
  Union, Longer, and Step stay available for the count.
- ``StallCount::Union`` holds every funnel when the radius is positive
  infinity and a shelf row exists.
  A parked shelf row is enough for that hold.
  ``StallCount::Union`` holds only an identical fingerprint when the
  radius is not a ball.
  ``StallCount::Step`` holds only an identical fingerprint when the escape
  step is not a shelf length.
  A finite radius of at least zero keeps ``tabu_covers``.
  A valid escape step keeps ``same_distance_geometry``.


## [0.17.2](https://github.com/HaoZeke/anneal/tree/v0.17.2) - 2026-12-29

### Developer

- Remove redundant explicit intra-doc link targets in ``src/`` so ``RUSTDOCFLAGS="-D warnings" cargo doc`` passes on Rust 1.101.0.

### Fixed

- Cap the ``rgmin`` dependency to ``>=2.1.0, <2.3`` in ``Cargo.toml`` so fresh downstream lockfiles stay on ``eindir-core`` 0.6 and do not pull ``rgmin`` 2.3's ``eindir-core`` 0.8 alongside it.
- The Linux native-library release consumer check links ``tests/ffi_smoke.c`` with ``-lm`` for its ``cos`` and ``sin`` callbacks, matching the CI FFI smoke job.
- Undefined bracket spans in Markdown docs stay text, so a later changelog entry cannot become a broken fragment link.


## [0.17.1](https://github.com/HaoZeke/anneal/tree/v0.17.1) - 2026-12-29

### Fixed

- The changelog displays the LJ55 quartiles and the ``activation`` module name without linking to missing headings.
- The native-library release job disables Cargo diagnostic color when reading ``rustc --print native-static-libs``, so ``CARGO_TERM_COLOR=always`` on runners does not wrap ``note:`` in ANSI escape sequences and empty ``native-static-libs.txt``.


## [0.17.0](https://github.com/HaoZeke/anneal/tree/v0.17.0) - 2026-12-28

### Added

- Added a ``catalog`` Cargo feature, kept in ``default``, that gates the ``readcon-core`` and ``readcon-db`` dependencies along with ``minima_db``, ``pes_db``, and the corpus and slab examples and tests.
  Downstream Rust crates that link another version of ``readcon-db`` can pass ``default-features = false`` to leave out ``readcon-core``, ``readcon-db`` and their unmangled ``rkr_*`` and ``rkrdb_*`` C symbols.
  Default consumers keep the same public API.
- Rejected Python input now raises typed exceptions under ``anneal.AnnealError``, a subclass of ``ValueError``.
  ``anneal.Bounds`` checks its arrays and slack, ``Config.field_names()`` and ``Config.to_dict()`` read the resolved settings, and ``Ledger.quench_boundaries`` lists the recorded relaxation boundaries.
  The C ABI gains ``anneal_box_options_default`` and ``anneal_box_minimize_ex`` for every box ensemble setting and its history and coverage counters.
  ``anneal_box_config_default`` now uses the Rust default budget of 8000 work units instead of 400.
- The GFN2 covalent head-to-head harness can cap anneal by CREST's wall, censor a corrupt CREST run, and rescore retained bests from a fresh single point.
  ``WarmLbfgs::refusal_spacing`` ends a line search once its next probe sits beside a refused probe.
  The covalent examples share one Illinois dimer solver.
- The GitHub release gains ``anneal-core-linux-aarch64.tar.gz``, a native
  library archive for aarch64 Linux. It is cross-compiled on the x86_64
  runner with the distribution's ``gcc-aarch64-linux-gnu``, and the
  release job links a consumer against it and runs that consumer under
  ``qemu-user`` before the archive is uploaded.
- The Python ``Ledger`` gains ``priced``, ``charge_many``, ``charge_frac``, ``slice`` and ``settle_child``.
  A call settled past the budget is in ``settled_beyond_cap`` and ``charged``, and a child's overrun and priced units reach the ledger it is settled onto.
- The Rust searches have checked forms with the prefix ``try_``, such as ``try_projected_gradient_polish`` and ``Config::try_for_molecular``.
  They return an ``InputError`` for a box, a start, a number or a count that the plain form panics or aborts on.
  ``try_search_box`` builds a box that every search accepts, and ``try_hmc_sa`` is the Hamiltonian search of ``anneal.run_hmc``.
- The native library archives on the GitHub release carry
  ``lib/pkgconfig/anneal-core.pc``. Its paths are relative to the file, so
  after extracting, ``PKG_CONFIG_PATH=<archive>/lib/pkgconfig`` is enough
  for ``pkg-config --cflags --libs anneal-core``. The version, description
  and library name come from the cargo-c metadata in ``Cargo.toml``, and
  ``Libs.private`` lists what rustc says the static library needs. The
  release job builds a consumer through pkg-config before it uploads each
  archive.
- The native library archives on the GitHub release carry ``LICENSE.txt``
  and ``README-licensing.md``, the "License and citation" section of the
  README. The release job fails if either is missing from an archive.
- ``Config::recommended_adaptive`` turns on an opt-in population search.
  ``Config::stream_hold`` keeps the incumbent on the single-chain proposal stream for an opening run of calls, then spends the rest on a forked copy of that stream.
  ``Config::recommended`` leaves both off.

### Developer

- A CPMD profile session accepts the Potentials file id without the
  0x prefix. When libcpmdc.so is present, one water gradient is
  compared with a central difference. The deck sets ``CONVERGENCE
  ORBITALS`` to ``1e-7`` a.u. (the orbital-gradient threshold ``GNMAX``,
  not a Hartree total-energy tolerance), and the finite-difference noise
  floor uses one ulp of the returned energy. Four components are zero by
  symmetry and are not counted.
- CI and the release workflow install ``cbindgen@0.29.4`` through the
  SHA-pinned install-action. A new cbindgen can no longer change
  ``anneal-core.h`` between two tags. A contract test requires that one
  exact version in every workflow.
- Documentation builds of ``anneal-core``, the ``anneal`` binary and ``anneal-python`` now deny missing docs, and CI runs ``cargo doc`` with ``RUSTDOCFLAGS=-D warnings``.
  Feature-gated intra-doc links no longer break a default documentation build.
- Finite-difference checks cover the force and gradient conversions
  outside the rgpot eindir callbacks. The step and the bound come from
  the energy precision, and a missing engine library is named and skipped.
- Finite-difference checks now run the CuH2, Sutton-Chen, and covalent
  force conversions when those libraries are present, and the PET-MAD
  pipe when pet-mad imports. The profile negation is checked when the
  build enables the capnpc profile feature. A missing library is still
  named and skipped.
- The CI sdist job runs ``scripts/check_installed_anneal.py`` before pytest,
  as the release workflow does. The earlier check compared the module path
  with ``python/anneal/__init__.py``, which an install and a shadowing
  package both fail to match, so it could not fail.
- The CI workflow contract tests parse ``ci.yml`` as YAML and check steps,
  jobs and conditions, the way the release workflow tests do. The audit of
  large files and the step that picks the macOS test matrix also run from
  the contract tests, in a throwaway repository and shell.
- The Morse M38 packing-screen spend pin matches the warm L-BFGS
  catalogue.
  The screen keeps the published minimum.
  The fully refused pass spends 297 calls.
- The Python 3.10 CI cells install ``tomli`` before ``cargo test``. The release
  contract tests run ``scripts/native_pkgconfig.py`` with the matrix
  interpreter, and on 3.10 it found neither ``tomllib`` nor ``tomli``.
- The check for readcon symbols passes ``--no-llvm-bc`` to the ``nm`` of Xcode, which cannot read the bitcode of a newer LLVM in the Rust standard library.
- The cluster-hopping tests and ``wolfe_lbfgs`` close the blocks that the merge of the backlog left open, and the Rust sources are formatted again.
- The compile-contract probe builds against the repository's ``Cargo.lock``, so a new release of a dependency no longer changes its result.
  The release contract tests follow the shared release action, skip jobs that call a reusable workflow and pass inside the packaged crate.
  The Linux test job builds the ``profile`` feature, and the release workflow pins ``setup-python`` by commit.
- The documentation environment holds pandoc, which the site build calls.
- The metatomic engine finite-difference check uses the float32 unit
  roundoff when the returned energy is a float32 value.
- The metatomic finite-difference check loads the checkpoint it cites,
  pet-mad-1.0.2.pt, and rejects a file with another name.
- The reference lists which call raises which error. A test compares the list with the docstrings and provokes each error.
- The release consumer check reads the ``pkg-config`` flags for the archive into
  bash arrays and passes them quoted, so shellcheck reports no SC2046 and the
  flags are not globbed. A failing ``pkg-config`` now fails the step.
- The release packaging step lists each native library archive once to a file
  and checks every entry with ``grep -Fxq``. ``tar tzf | grep -Fq`` failed with
  status 141 under ``pipefail`` when grep stopped reading early and tar took
  SIGPIPE, and ``-F`` without ``-x`` let ``anneal-core.hpp`` stand in for
  ``anneal-core.h``. The step now runs under bash with ``pipefail``.
- The release workflow uploads ``anneal-core`` to crates.io only after the PyPI upload has succeeded.
- The release workflow's token reads the repository by default. Only the GitHub
  release job is granted ``contents: write``; the build, sdist, wheel and
  crates.io jobs could write to the repository before.
- The rgpot eindir objective gradient is compared with a central
  difference of the energy from the same callback. The step and the
  bound come from the energy precision, so a second negation of a
  published force fails.
- The stored walks of ``packing_charge``, ``plateau_heat`` and ``shelf_inert`` are those of the current rgmin and of the shelf that a plateau fills.
  ``plateau_heat`` also checks that both walks are those of 0.16.0 when the shelf and the packing probe are off.
  The Morse M38 packing screen has its own spends on macOS, whose exponential rounds differently.
- The test for inverted bounds accepts the wording of ``eindir-core`` 0.6 and of 0.12.
  A new test runs the additive independence search on an objective with infinite values in its pilot.
- Three tests pin the walks that offer the generic packing probe at the first hop again.
- When libnwchemc.so is present, one water DFT gradient is compared
  with a central difference. The noise term is that deck's convergence
  energy of 1e-6 Hartree. Components that symmetry sets to zero are
  not counted.
- ``tests/no_motif_constants.rs`` scans the search sources for size-tuned and named-motif branches.
  Every hit must be pinned by an allowlist entry, and ``AUDIT.md`` records the original review.

### Changed

- Make the pinned GMIN panel build reproducible and fetch its immutable archive from the paper dataset before falling back to the public URL. ([#132](https://github.com/HaoZeke/anneal/issues/132))
- Cluster search again offers generic fcc, polyicosahedral, Mackay, and axial packings.
  Their nearest-neighbour spacing is measured from the potential, and all comparison calls are charged to the search budget.
  The probe costs a known number of calls on every walk that reaches the offer without a hit: 188 on Lennard-Jones 38, 2069 on 75 and 2667 on 98.
  Paired runs of 12 seeds read +2068 charged calls on 75 (1.0009), +2667 on 98 (1.0034) and about +1951 per seed on 102, with no hit lost.
  It is charged in full, never refunded.
- On Linux, the members of ``libanneal_core.a`` from the Meson build have a zero mtime, uid, and gid also without ``ANNEAL_REPRODUCIBLE_ARCHIVE``.
  A rebuild that gives the same archive keeps the old file, and a failed one no longer destroys it.
- The energy_lattice option also enables the generic packing probe for atomic, non-rigid, non-frozen searches. The probe is offered at hop 36 of the walk by default, which is Config.packing_deferral (four) times nine, and one hop below max_hops at the latest in a capped walk.
  A walk that hits earlier does not pay for it.
  Every potential call of the probe is charged.
- The generic packing probe screens each candidate before its full relaxation, with the walk's own energy screen.
  A candidate is relaxed for Config.screen_steps first and finished only if that energy, less the descent the walk has measured such a pass to leave undone, can still come below the lower of the walk's best and the best candidate already held.
  A finished candidate is relaxed again from its placement, so it reaches the minimum it reached without the screen.
  Screening passes are charged like every other call.
  The fixed probe costs quoted with the restored packings are those of the unscreened probe.
  Screened, on the paper drivers at seeds 2000 to 2011, the probe's charge per walk fell from 188 to 101 calls on Lennard-Jones 38, from 2069 to a median of 536 on 75, from 2668 to 847.5 on 98, from 1952 to 850 on 102, and from 2584 to 1052 on Morse 55 at rho 14.
- The non-LJ Morse ASE head-to-head now covers twelve Cambridge Morse systems: M38 and M55 at rho = 3, 6, 10 and 14, and M75 and M80 at rho = 6 and 14.
  The earlier four-system rows stay as recorded.

### Fixed

- A Meson build with an empty Cargo cache can fetch locked dependencies.
  The path dependencies in ``vendor/`` no longer force an offline build.
  Cargo still honours ``CARGO_NET_OFFLINE`` and ``net.offline``.
- A caller stop raised inside a relaxation of the generic packing probe no longer discards the lower candidate it returned.
  The probe follows the same recording rule as every other quench: a target hit or a caller stop closes the run and keeps the lowest point it paid for, with or without a certifying gradient.
- A diagnostic quench, such as the generic packing probe's, now descends on the plain surface under a legacy ``two_phase`` configured without a surface portfolio.
  Before, only the portfolio was bypassed, so with ``Config.surfaces`` empty a probe's quenches still ran their first phase on the compacted surface.
  The walk's own quenches still use ``two_phase``, and every call is charged as before.
- A distance-keyed stall records the occupied geometry on one shelf.
  The quarantine count is one per stall.
  A later accept is refused when that geometry and its energy both match.
  A climb with no gradient stays in the stall draw.
  Entering that arm clears the stall clock.
- A macOS Python cdylib receives ``-undefined dynamic_lookup``.
  Test, bench and example binaries still link libpython.
  ABCluster and Sutton-Chen rules declare their tables under ``/work``.
  The c-MCTS timing suite uses the campaign runner paper budgets.
  The copyright audit leaves upstream ``third_party`` headers in place.
  The recv_fd probe carries the project header.
- A plateau shelf is now bounded and kept on the rung that failed to leave it.
  A stall restart, trail, cap turn or climb that returns to that shelf is counted in ``Outcome::stall_non_leaves`` and does not clear the stall.
  ``DepthAllocator::select_leaving`` draws stall arms from that leave record.
  ``Outcome::tabu.0`` counts the quarantined shelves on every rung.
- An empty-memory L-BFGS step no longer opens at one coordinate unit when that step would stretch a declared bond past the bond check.
  The trial is the longest fraction of the steepest step that leaves the bond inside ``bond_tolerance`` times the covalent radii.
- Benchmark row readers now share ``require_lf`` in ``scripts/machine_provenance.py``.
  The ASE panel summary, the Sutton-Chen rerun, and the template-free runner refuse a row file that holds a carriage return.
- Element-aware call floors keep the absolute fallback when either element has no covalent radius.
  The covalent driver reads non-contiguous coordinate views instead of treating them as empty.
- Engine-specific ``CPMDC_CONFIG`` and ``NWCHEMC_CONFIG`` environment
  variables now take precedence over the generic ``POTENTIAL_CONFIG``
  fallback in ``examples/common/profile_engine.rs`` and
  ``examples/water_hexamer.rs``, preventing ambient ``POTENTIAL_CONFIG``
  values from shadowing generated engine decks.
- Every search that reports a charge reads ``Ledger::charged`` and sets ``settled_beyond_cap`` through ``Outcome::carry_charge``, on the early returns as well as the last one.
  ``gmin_hop::hop`` reported no charge when its opening quench was refused.
  The DLS, lattice, bank, archive and binary outcomes report the overrun, and the record rows, the ledger's record time and the checkpoint's charged count read the charged total.
  A held packing's record row names the hop it was found on.
- Folding a rigid TIP4P rotation takes one step for any angle, and a rotation that is not finite is left as it was given.
  A cycle move leaves coincident molecules alone, and a cluster search refuses a proposal that is not finite before the objective sees it.
  ``cluster_search`` and the ``Config`` presets refuse a number of points whose state does not fit in a machine word, and raise ``MemoryError`` when the allocator refuses the first-hop working set.
  ``global_optimize`` clips a finite ``x0`` start onto the box bounds.
- Keep the checkout clean when Meson records the wrap checksum in the root
  of an Anneal subproject. Generated headers remain in the build directory.
- Meson and CMake track ``src/ffi.rs`` and generate ``anneal-core.h`` in
  the build directory. Meson installs the same header that consumers use.
- Meson installs the static archive with its link flags and builds the C and
  C++ examples. CMake installs the Rust libraries. Both install the companion
  C++ header alongside the generated C declarations.
- On Linux, a shared library can hold ``libanneal_core.a`` from the Meson build and another static library written in Rust.
  The linker stopped at the hidden symbol ``DW.ref.rust_eh_personality``.
- Python searches raise an error that ``except Exception`` catches for every bad box, start, number and count.
  An inverted box, a NaN step or a molecule group out of order ended in a ``PanicException``, an infinite bound was searched, and a budget of ``2**63`` aborted the interpreter.
  ``Ledger.stop_below`` refuses a threshold that is not finite.
- The C box search refuses a negative DLPack shape, misaligned data, an overflowing box width and a start that is not finite.
  ``anneal_box_options_default`` writes only the bytes its caller names in ``struct_size``, so the caller sets ``struct_size`` first.
  ``Config::validate`` reports a configuration the cluster search cannot run, and the search returns ``SearchError::InvalidConfig`` instead of panicking.
  A NaN or infinite ``step0`` or ``grad_tol`` raises ``InvalidArgumentError``, and ``ras=True`` is refused for a ``Config`` with species or molecules.
- The C header declares the Anneal interface without redeclaring imported
  GPRidge functions. Both headers can be included in either order.
- The CuH2 finite-difference check uses an operation-by-operation forward
  error bound covering distance, cutoff shifts, exponentials, explicit
  density powers, and reductions in ``rgpot_cuh2``, and the truncation
  bound includes the noise in the measured gap.
- The GFN2 covalent examples report an unconverged SCC cycle as ``RGPOT_SCC_NOT_CONVERGED`` and count every engine failure in ``scc_rejected``.
  The handle guard and ``quench_is_sane`` use ``element_call_floor``, so a physical water O-H bond is called and a detached covalent atom is not a recordable minimum.
  ``scripts/covalent_h2h/gfn2_crest.py`` keeps each run's final geometry under ``finals/`` and rescores it with standalone xtb.
  A hit whose standalone SCC does not converge is recorded as a miss.
  New rows go to ``rows-v2.csv``.
- The Python stub and the export reference list the typed exceptions and ``make_bounds``.
  The rgpot example helper compiles again after the SCC flag argument was added.
- The climb stall arm clears the stall clock when it starts, including a gradient-free draw and a multi-species seat move.
  An older C caller can end its box statistics partway through the coverage decision counters.
- The generic packing probe relaxes its candidates as diagnostic quenches.
  Through ``search_from`` it used the walk's own quench, whose surface portfolio counted each probe screening pass as a hop of the held block and each probe minimum as a block result.
  That moved the block boundary and the reward of every later block, so the walk after the probe was not the walk without it.
  Morse 55 at rho 14, seed 2001 under ``h2h_seed``, reached the reference at 884178 charged calls without the probe and missed it at 1000000 with it.
  The ``search_from`` quench now honours ``Ledger::is_diagnostic_quench``: a diagnostic quench descends on the plain surface and leaves the portfolio and the local-step decision to the walk.
  That seed now hits at 884563, the walk's 884178 plus the probe's 385 calls.
- The generic packing probe's screen no longer drops a refused candidate.
  Its credit for the descent a screening pass leaves undone is the upper decile of the walk's measured descents, an estimate, so a candidate whose full relaxation would beat the bar could be refused, and the catalogue is offered once, so a refused candidate was never seen again.
  A refusal now defers the candidate, once per distinct placement, and the catalogue is offered a second time one ``Config::packing_deferral`` after the first.
  That offer relaxes every deferred candidate in full, the one whose screening pass came closest to the bar that refused it first, and holds the lowest that beats the walk's best and the packing already held.
  Its calls are charged like every other call.
  A budget that ends during the audit, which has half the walk's remaining budget, leaves the candidate it cut short and the farther ones deferred, and the walk offers them again one ``Config::packing_deferral`` later until each has been relaxed in full or the walk ends.
  A candidate cut short is relaxed again from its placement, so it is started only when the audit has more calls than the cut relaxation paid.
  The probe screens with a copy of the walk's ``ScreenDescent``, whose window every full relaxation feeds, and the walk's own count and window are left alone.
  A walk that runs past the audit with refusals waiting spends those calls, so its later hops can differ from the walk without the audit.
- The native library archives on the GitHub release carry
  ``include/dlpack/dlpack.h``. ``anneal-core.h`` includes ``<dlpack/dlpack.h>``,
  and the archives held only the three anneal headers, so a C consumer of an
  extracted archive failed to compile. The release job now compiles a consumer
  against each archive before it uploads it.
- ``Ledger::charge_many`` keeps ``Ledger::spent`` within the budget.
  Settled evaluations that do not fit are counted by the new ``Ledger::settled_beyond_cap``, so ``spent`` plus ``settled_beyond_cap`` is every evaluation a side quench made, and no call goes uncounted.
  ``Ledger::charged`` returns that sum, and ``Outcome::charged`` and the other reported charges read it, so the overrun is in the number a benchmark reads.
  ``Outcome::settled_beyond_cap`` and the Python ``Ledger.settled_beyond_cap`` and ``Ledger.charged`` show the part that passed the budget.
  ``Ledger::settle_child`` settles a sub-ledger with its own overrun, so the overrun reaches the top of the run.
  The paired check example appends a ``beyond_cap`` column to its row.
- ``Ledger::settle_child`` settles the units a child ledger priced through ``Ledger::charge_frac`` onto the parent's ``Ledger::priced``, together with its spend.
  Work priced inside a stall branch, a side probe or a slice was in ``spent`` but missing from ``priced``, so a count of calls plus ``priced`` fell short of ``spent`` for a run that settled children.
- ``check_molecular_groups`` and ``InvalidConfig``, the error of ``Config::validate``, can be named again from ``anneal_core::methods::cluster_hopping``.
- ``global_optimize`` with ``replicas`` above 1 starts from ``x0``. It ignored the start before.
- ``repr`` of a ``Config`` names the call that built it, such as ``Config.for_tip4p(3)``.
  Three waters printed as ``Config.for_cluster(3)``.


## [0.16.0](https://github.com/HaoZeke/anneal/tree/v0.16.0) - 2026-12-26

### Added

- ``Config::retry_noop_stall_leave`` and ``Config::align_directed_stall_source``
  gate two directed-leave behaviours. The first consumes the call-clock
  plateau only when a stall response runs, and retries a leave that produced
  no candidate. The second starts that leave from the recorded best rather
  than the live walker. Both default off. ``lj_cluster_search`` names them
  ``retrynoop`` and ``alignstall``.

### Fixed

- A crates.io build of ``anneal-core`` links the nng sources shipped in
  this crate.
  ``pair0_sock_fini`` releases the readable and the writable readiness
  descriptors.
  ``nng_rpc::recv_fd`` followed by a socket close no longer leaves that
  pipe open.
  On Windows that build also links ws2_32, mswsock and advapi32.
- A dropped ``CatalogServer``, ``CatalogClient`` or ``CooperativeRun``
  closes its sockets and ends its threads before the drop returns.
  Each end of a connection used to keep four descriptors until its process
  ended.
  A long run or a test suite then failed with "too many open files".
  The repair also holds for builds that take ``nng-sys`` from crates.io.
  A silent peer holds a drop up for 2.004 to 2.056 seconds.
  A ``CooperativeRun`` finishes queued and running calls before the close.
  Each of those calls can wait out its I/O deadline and then retry once.
  ``CATALOG_IO_TIMEOUT_SECS`` sets that deadline, 30 seconds by default.
  A ``CatalogServer`` aborts connection tasks before the close.
  A ``CatalogClient`` call returns before its drop starts.
- Corrected the ``communication`` explanation: the ChemFit bridges drive single-replica ``global_optimize`` / ``run`` rather than ``minimize(..., jac=False)``, and multi-replica communicating runs with ``store`` persistence use ``anneal.minimize(..., jac=None, replicas=...)``.
- Rejected nested-empty parameter mappings in ``flatten_parameters`` (and thus ``fit_anneal``), checked ``callable(fitter.fit_anneal)`` in ``run_fitter``, and expanded ``test_chemfit*`` path and example coverage.
- The Sutton–Chen gold and ABCluster head-to-head drivers count a hit with ``energy_hits``.
  A finite energy at or below the Cambridge minimum plus ``1e-3`` is a hit.
  The release archive check reads a saved listing, so an early ``grep`` exit no longer fails ``tar``.
- The crest-equal call script negated the driver's gradient file. That
  file is already dE/dx, so the CREST arm followed the reversed slope.
  The script now leaves the file unchanged. A regression test compares
  it with a central difference on a water cluster when xtb is present.
- ``examples/cmcts_au.rs`` turns off ``Config::prior_soap`` only.
  It no longer sets the removed ``prior_reseed``, ``prior_growth``, ``prior_core``, ``prior_handover`` and ``prior_motif`` switches.
  The Python ``Config`` binding and its stub define ``detected_symmetry`` once.


## [0.15.0](https://github.com/HaoZeke/anneal/tree/v0.15.0) - 2026-12-24

### Removed

- **Breaking:** the public module ``types``. It was empty.

### Added

- **Breaking:** ``PesExplorationConfig::saddle_time_step`` sets the opening time
  step of the climb to a saddle. A literal that names every field needs the new
  one. The default of 0.1 suits energies in eV and lengths in angstrom; a surface
  in other units needs its own value. A climb along a stiff curved valley no
  longer leaves the valley at its start.

### Changed

- **Breaking:** ``IrcKind::Gs2`` takes the Gonzalez-Schlegel step its name
  promises: the energy minimum on a sphere of half a step about a pivot half a
  step down the gradient. The sphere about the last point that it selected
  before is ``IrcKind::SellaSphere`` and stays the default.
- **Breaking:** ``PesNetworkDatabase`` writes version 4 of its frames, which keeps the whole record of each minimum and saddle: the gradient, the stop, the charge and the solver as well. It also keeps the saddles whose two branches ended in one minimum, and the evaluations of each stage of the ride to a saddle. A snapshot of an older version has none of these and is refused with its version number.
- **Breaking:** the minima and saddles of ``pes_exploration`` are records of the type ``rgmin::StationaryPoint``. Each holds its value, its coordinates, its gradient with two norms, why its run stopped, what the run cost and the settings of its solver, and a saddle also its lowest eigenpair and its number of negative eigenvalues.
  ``quench_minimum`` and ``quench_minimum_with_norm`` return that type in place of ``QuenchedMinimum``, and ``SourceEscapeOutcome::Converged`` holds it in place of ``SourceEscapeRecord``.
  ``MinimumRecord::stationary`` and ``NdMinimumRecord::stationary`` replace the fields ``energy``, ``coordinates`` and ``max_gradient``. ``SaddleConnection::saddle`` and ``NdSaddleConnection::saddle`` replace ``saddle_energy``, ``saddle_coordinates``, ``saddle_max_gradient``, ``curvature``, ``lowest_mode`` and ``negative_modes``. ``lowest_eigenpair`` and ``negative_modes`` read the spectrum of a record.
  ``admit_minimum`` and ``admit_minimum_with_context`` take a record and refuse one whose run did not settle or that has a counted negative curvature. ``NdPesNetwork::admit_minimum`` therefore returns a ``Result``.
  ``CartesianConnectionAttempt`` and ``NdConnectionAttempt`` are one generic type, ``ConnectionAttempt``. The records of a network and the attempts are non-exhaustive.
- **Breaking:** the solver, saddle, descriptor and neighbour-list crates are the current releases:
  ``rgmin`` 2.1.0, ``rgsaddle`` 3.1.0, ``rgsafemath-core`` 0.11.0,
  ``rgdesc-core`` 0.4.2 and ``linkcell`` 0.8.8. Types of ``rgmin``, ``rgsaddle``,
  ``rgdesc-core`` and ``readcon-db`` are part of the interface, so a program that
  names them needs these versions. The minimum Rust version stays 1.89. Every
  quench still takes its steps from the strong Wolfe search.
- Structures are read with ``readcon-core`` 0.27.3 and ``readcon-db`` 0.4.0.
  A build from source now needs a C compiler and CMake, because ``readcon-core`` compiles zlib-ng.
  Unit names are case sensitive: ``MinimaCorpus::record`` refuses ``Hartree`` and takes ``hartree``.
  A frame that ``PesNetworkDatabase`` or ``MinimaCorpus`` writes carries the current patch level of the CON specification, so its content hash, and with it ``PesSnapshotReceipt::frame_hashes``, differs from the one an older version gives the same structure. A minima corpus written by an older version stays readable.
- The branches of a ride to a saddle come from ``rgsaddle::edge_with_quench``.
  ``ConnectionAttempt::edge`` is its record of the edge: the saddle, both ends with their barriers, the reaction path, the evaluations of each stage and the error that stopped one.
  ``charge`` on ``SaddleConnection`` and ``NdSaddleConnection`` splits the evaluations of a ride into search, path and quench, and ``NdSaddleConnection::irc_at_minimum`` says whether each branch met its force condition. ``failed_searches`` on ``PesNetwork`` and ``NdPesNetwork`` keeps the rides that found no edge.
  The negative curvatures of both ends are counted like those of the saddle, and each end carries its lowest eigenpair. A path along a symmetric ridge can end on another saddle: the ride then returns ``NotMinimum`` and no connection. A count costs at most one central difference for each coordinate and belongs to ``RideCharge::quench``.
  Both branches run before the first end is quenched, the reverse branch first. A ride whose first end does not settle therefore costs more evaluations than before. The error of a failed path names its branch and counts its steps from one.

### Fixed

- A molecular quench goes on after trial steps that break a declared bond.
  Such a step never calls the potential, but it was counted as a failed call,
  and the second one ended the quench at its start.
- A quench that holds its stereocentres no longer takes a contact repair that
  turns one of them over.
- A ride to a saddle holds its frozen atoms also when the surface reports a force on them. The quenches of its start and of both ends moved them, while the search for the saddle did not.
- A source escape whose surface reports a spent budget of its own is no longer recorded as one that spent its evaluation budget.
  The hybrid explorers read that from the text of the error; ``SourceEscapeFailure::budget_exhausted`` states it now, and a literal that names every field needs the new one.
- Links between manual chapters open the rendered pages and preserve section fragments.
- ``conf::apply_soap_toml`` leaves the spec as it was when it refuses a document. The keys before the refused one were already written.
  ``conf::rgdesc_soap_config_from_toml`` refuses a setting that nothing reads and names it: a factor of the automatic scale without ``auto_scale_from_rnn = true``, and a smoothing width with the smoothing ``none``.


## [0.14.0](https://github.com/HaoZeke/anneal/tree/v0.14.0) - 2026-12-23

### Added

- The feature `conf` reads SOAP settings from TOML through rgconf 0.6.
  `conf::soap_spec_from_toml` builds a `SoapSpec`, and `conf::apply_soap_toml` sets the keys a document names on an existing one.
  With the feature `rgdesc`, `conf::rgdesc_soap_config_from_toml` returns the configuration of `rgdesc-core`.
  The error type is `conf::ConfError`.

### Changed

- The minimum Rust version is 1.89; it was 1.88.
- The error function and the normal distribution function come from `rgsafemath-core` 0.10.1.
  They replace a rational approximation with an absolute error of up to 1.5e-7, which left no correct digit in the far lower tail.
  This changes the acquisition functions of `funnel_bo` and `universal_coverage`, the arm posterior of `methods::portfolio`, the stopping test of `methods::nested` and `tail::Prior::shape_mass`, so a run with the same seed can take another path than in 0.13.0.
- The weights of a trajectory in `hmc::{hop, nuts}` and the distances in `soap::push_away_means` come from `rgsafemath-core` too and can differ in the last digits.
- The example `bank_server` listens on the loopback address unless its first argument names another one.
- The feature `bank-rpc` needs tokio 1.53.3 or newer.

### Fixed

- The extension module links again on macOS x86_64.
  The C kernels of `rgpot-pair` read the features of the processor from a symbol of Clang's runtime library, which rustc does not link.
  The wheel job stopped there for 0.12.0 and 0.13.0, so neither version is on PyPI.
- The C header that `cargo cinstall` installs defines `ANNEAL_CORE_MAJOR`, `ANNEAL_CORE_MINOR` and `ANNEAL_CORE_PATCH`.
  It defined `ANNEAL_CORE` three times instead, and every C file that includes it was compiled with warnings.
- `nng_rpc::recv_fd` returns a duplicate of the descriptor nng polls.
  The runtime kept watching a closed descriptor when another handle closed the socket first.
- `Cargo.lock` names versions of `serde_json`, `url`, `form_urlencoded`, `tokio` and `pin-project-lite` that have no open advisory.


## [0.13.0](https://github.com/HaoZeke/anneal/tree/v0.13.0) - 2026-12-17

### Removed

- ``Config::prior_reseed``, ``Config::prior_growth``, ``Config::prior_core``,
  ``Config::prior_handover`` and ``Config::prior_motif`` are removed, and
  ``reseed_hops`` is removed from ``ContinuousSymmetry::Measure``.
  The measure variant's field is ``interval``.
  ``REMOVED_PRIOR_KEYS`` lists those six names.
  ``Config`` and ``ContinuousSymmetry`` have no ``#[non_exhaustive]``
  attribute, so a struct literal or a ``Measure`` pattern that names a
  removed field fails to compile.
  ``Config::validate_toml_keys`` and ``Config::validate_json_keys`` return
  ``RemovedConfigKeyError`` when a document sets one of the six.
  ``RemovedConfigKeyError`` is exhaustive.
  Its public fields are ``key: String`` and ``message: String``.
  ``key`` is the rejected key, path, switch, knockout or environment
  variable, and ``message`` is the diagnostic ``Display`` writes.
  A path ``reseed_hops`` or ``continuous_symmetry.reseed_hops`` says the
  key was removed (inert since 1c1b1238) and that
  ``ContinuousSymmetry::Measure`` takes only ``interval``.
  Each other removed key says the key was removed (inert since 1c1b1238)
  and tells the caller to remove it, naming ``prior_soap`` as what remains.
  Deserializing ``ContinuousSymmetry`` from TOML or JSON that sets
  ``reseed_hops`` fails, and the error text names ``reseed_hops`` and
  says the key was removed.
  ``CampaignConfig::parse`` reports ``campaign file rejected`` followed by
  that message.
  ``anneal.Config.validate_toml`` and ``anneal.Config.validate_json`` raise
  ``ValueError`` with the message.
  A ``continuous_symmetry`` dict on ``anneal.Config`` that contains one of
  the six keys raises ``ValueError`` saying the key was removed (inert
  since 1c1b1238) and that ``ContinuousSymmetry::Measure`` takes only
  ``interval``.
  Reading any of the six names on an ``anneal.Config`` raises
  ``AttributeError``.
  ``Config::parse_prior_switches`` returns ``PriorSwitches``, whose
  fields are ``soap`` and ``all_off``.
  ``Config::check_removed_env`` and ``Config::check_removed_env_vars``
  return ``RemovedConfigKeyError`` when ``H2H_HANDOVER``, ``PRIOR_RESEED``,
  ``PRIOR_GROWTH``, ``PRIOR_CORE``, ``PRIOR_HANDOVER`` or ``PRIOR_MOTIF``
  has a trimmed value that contains a character. The message says the
  environment variable was removed (inert since 1c1b1238) and tells the
  caller to unset it.
  ``anneal.Config.parse_prior_switches`` raises ``ValueError`` for
  ``reseed``, ``prior_reseed``, ``growth``, ``prior_growth``, ``core``,
  ``prior_core``, ``handover``, ``prior_handover``, ``motif`` and
  ``prior_motif``. The message says the prior switch was removed (inert
  since 1c1b1238) and names ``soap``, ``0``, ``none`` and ``1`` as the
  supported tokens.
  Passing one of the six names as a keyword to ``cluster_search`` raises
  ``TypeError``.
- ``soap::fivefold_plateau``, ``soap::extended_scale`` and
  ``soap::motif_fractions`` are removed. ``fivefold_plateau`` reported a
  fivefold contact plateau, ``extended_scale`` reported a nearest
  neighbour outside the Lennard-Jones scale, and ``motif_fractions``
  returned the ``555``, ``421`` and ``422`` contact fractions.

### Added

- Exposed full ``Outcome``, ``RelaxStats``, ``SearchPhase``, and ``ArchiveOutcome`` diagnostics from ``cluster_search``, ``Ledger`` target/charging/encounter methods, ``best_grad`` from ``polish``, ``hop_state`` from ``global_optimize``, and ``history_attempts`` / ``charged`` from ``box_ensemble_optimize`` and ``ensemble_optimize``.
- The openconf pairing scorer (``scripts/openconf_h2h/paired_score.py``) writes a ``hit_mirror`` column beside ``hit``.
  ``hit_mirror`` also accepts a candidate whose reflection is the reference conformer, and it counts that match only when the reflected geometry keeps the stereo key of the input SMILES.
  A molecule without handedness, or a meso one, accepts the reflection; a chiral molecule never does, since its reflection is the other enantiomer.
  ``hit`` is unchanged.
- The presets page lists every name in ``anneal.__all__``, the
  ``anneal._core`` stub, and ``anneal.chemfit.__all__``. The Rust API
  page lists every crate-root re-export.
- With the `featomic` feature, `anneal_core::decaf::featomic_rows` rebuilds the DECAF rows on featomic's `spherical_expansion` calculator (a Dirac density without the centre, with anneal's radial functions tabulated as the basis). It is a test reference: the rows agree with `soap::local_nu3_z` to 1e-12 relative and the classes are identical on an LJ75 cluster and the Grignard endpoints of the Birkholz benchmark. `decaf::atom_classes` and `anneal.decaf_atom_classes` always use anneal's own expansion, and their `descriptor` reads `anneal`. `examples/decaf_cost.rs` times the two. `featomic_rows::hypers` is the tabulated basis, `featomic_rows::expansion` and `featomic_rows::rows` build the reference rows, and `featomic_rows::SPLINE_POINTS` is 2049.
- ``ChargeName`` names a ledger counter.
  ``Ledger::charges`` returns those counters as ``ChargeSplit``.
  ``ChargeSplit::named`` sums every counter except ``unnamed``.
  ``ChargeSplit::total`` adds ``unnamed`` to that sum.
  ``ChargeSplit::internal`` sums ``lattice``, ``reoccupy``, ``quench`` and
  ``settle``. Those four stay out of the Python objective.
  ``Ledger::with_charge_name`` records its body under the given name and
  then restores the previous name. A nested call restores the outer name
  first.
  ``ChargeSplit::absorb_paid`` merges another split for a paid count.
  Units above that count are clipped from unnamed, then probe, reoccupy,
  lattice, settle, quench, closure, check, full and screen.
  A shortfall is added to unnamed.
  ``Ledger::assert_named_charges`` returns ``SearchError::UnnamedCharge``
  when the unnamed count is above zero.
  ``Ledger::absorb_charges`` folds another ledger's spent into this one
  through ``absorb_paid``, clipping that spent to the budget still
  unpaid, and returns whether the side's spent was within
  ``Ledger::remaining``.
- ``Config::align_directed_stall_source`` starts a call-clock leave from
  the recorded best when that state is present. The flag defaults off,
  so the leave starts from the live walker.
- ``Config::call_floor_elements`` names each point's atomic number, and
  ``element_call_floor`` sets that pair's floor to 0.70 of the summed
  covalent radii or to ``Config::call_floor``, whichever is larger.
  Si-Si is 1.55 angstroms and C-C is 1.06 angstroms, and a count other
  than the point count is refused.
  ``CallFloor`` holds that absolute floor and the optional element list.
  ``clears_call_floor`` reports whether every coordinate is finite and
  every pair lies past a floor.
  ``open_call_floor`` separates pairs at or inside a floor along their
  axis and returns whether the result clears the floor.
  ``CallFloor::of`` returns that floor when ``Config::call_floor`` is set,
  carrying ``Config::call_floor_elements``.
  ``CallFloor::overlap`` uses ``OVERLAP_CALL_LIMIT`` (0.90) with no element
  list.
  ``CallFloor::pair`` is the floor of one pair.
  ``CallFloor::clears`` reports whether every coordinate is finite and
  every pair lies past its own floor.
  ``CallFloor::open`` separates pairs at or inside their floor and returns
  whether the result clears.
- ``Config::cap_twist`` adds a cap turn about a local symmetry axis as a
  stall response for unlabelled atomic chains. The axis and its order come
  from the best rotational self-map of a pivot's first shell, and the cap
  is everything beyond half a layer from the pivot. On a call-plateau
  leave a learned allocator draws the turn against the climb. Off by
  default, so the paper preset draws the same calls.
  ``Outcome::cap_escapes`` counts cap-turn stall exits whose energy is
  finite and whose coordinates ``structure_is_sane`` accepts.
  ``cap_twist::propose`` returns the coordinates with one cap turned, or
  the input coordinates when no cap is found.
- ``Config::capped_lindh_quench`` is false in ``Config::with_scales``.
  A search quench calls ``anc_quench::anc_minimize_watched`` with
  ``Config::record_gradient`` as the tolerance when the flag is true,
  ``Config::species`` is set, ``MoveLibrary::is_molecular`` is true, and
  ``MoveLibrary::is_rigid_body`` is false.
  ``cap_atoms`` shortens a trial so the longest atom move is at most the
  trust radius, and that radius is at most ``anc_quench::MAX_ATOM_STEP``
  (0.2).
  ``Outcome::branch_draws`` and ``ArchiveOutcome::branch_draws`` count the
  fresh-start branches ``Config::branch_on_stall`` actually runs.
  ``Outcome::branch_spent`` and ``ArchiveOutcome::branch_spent`` count the
  charged evaluations spent inside those branches.
  ``Config``, ``Outcome`` and ``ArchiveOutcome`` have no
  ``#[non_exhaustive]`` attribute and every field is ``pub``, so a struct
  literal written out field by field has to name the fields added since
  0.12.0, including ``capped_lindh_quench``, ``cap_escapes``,
  ``branch_draws`` and ``branch_spent``.
- ``Config::plateau_heat`` doubles the Metropolis temperature and the
  lattice-exchange temperature on each escape plateau, up to four times
  the preset, and returns both to the preset when a new lowest minimum
  is recorded. The proposal step stays the configured length, the flag
  defaults off so the walk keeps the preset temperatures, and
  ``h2h_gmin_proof``, ``h2h_morse`` and ``h2h_metal`` turn it on when
  ``H2H_PLATEAU_HEAT`` is ``1``.
- ``Config::polish_on_improve`` polishes the incumbent when a hop
  improves it, at the component gradient tolerance, and charges every
  evaluation on that hop's ledger. A polished point at the stop target
  ends the search on that evaluation. The point replaces the incumbent
  only when it is lower. The option is off on every preset, so a
  resolved preset is unchanged. ``H2H_POLISH_ON_IMPROVE=1`` turns it on
  for the molecular H2H driver.
- ``Config::recommended_for_pair`` applies ``Config::recommended`` at a
  unit-depth pair potential's own length scale and unit depth, so
  Lennard-Jones keeps the diameter the preset was measured in.
  ``h2h_morse`` uses it when ``H2H_PAIR_SCALE`` is ``1`` and keeps
  ``Config::recommended`` for every other state of that variable.
- ``Config::retry_noop_stall_leave`` leaves the plateau clock in place
  when a directed leave produces no outcome, and consumes the window
  when a leave runs. The flag defaults off, so an attempted leave
  consumes its plateau window.
- ``DEFAULT_HIT_TOL`` is 1.0e-3 and ``SEARCH_HIT_TOL`` is 1.0e-4.
  ``energy_hits`` is true when ``energy``, ``target`` and ``tol`` are
  finite, ``tol`` is at least zero, and ``energy <= target + tol``.
  Both constants and ``energy_hits`` live in ``target_tol``, and the crate
  root re-exports them.
  ``anneal._core`` exposes them, and ``anneal`` imports them.
  The Python ``energy_hits`` defaults ``tol`` to 1e-3.
- ``FlooredThompson::select_where``, ``DepthAllocator::select_where`` and
  ``ContextualAllocator::select_where`` draw an arm only when the
  predicate is true.
  Each asserts when the predicate accepts nothing.
  ``FlooredThompson`` and ``DepthAllocator`` say at least one arm must be
  open, and ``ContextualAllocator`` says at least one move must be open.
  ``DepthAllocator::select_where`` leaves a parked arm out of the draw.
- ``Knockouts::parse`` reads a comma-separated list into ``Knockouts``.
  An empty list is the default. ``prior_soap`` and ``move_choice`` set
  those fields. Any other token returns ``RemovedConfigKeyError``.
  ``Knockouts`` and ``Config::apply_knockouts`` switch off named parts of
  a preset: ``prior_soap`` turns off the fivefold SOAP proposal and
  ``move_choice`` draws the move arm uniformly. The ``h2h_gmin_proof``,
  ``h2h_morse`` and ``h2h_metal`` drivers read a comma list of these names
  from ``H2H_KNOCKOUT``. Unset or empty, a run is bit-identical to the
  preset, and an unknown name stops the driver.
- ``PairPotential``, ``BinaryLennardJones``, ``SuttonChen``, ``Gupta``,
  ``Tip4pCluster``, ``GminTip4p``, the TIP4P chart helpers
  (``rigid_from_ohh``, ``energy_ohh``, ``block_from_interleaved_gmin``,
  ``interleaved_gmin_from_block``, ``gmin_tip4p_sites``), and
  ``anneal.ase.PotentialCalculator`` are exposed to Python. ``cluster_search``
  and ``quench`` accept native cluster potentials directly without per-call
  Python callbacks.
  The Rust structs are ``PyPairPotential``, ``PyBinaryLennardJones``,
  ``PySuttonChen``, ``PyGupta``, ``PyTip4pCluster`` and ``PyGminTip4p``
  in the private module ``python::potentials``.
- ``TRIPLE_BOND_FRACTION`` is 0.77.
  ``shortest_bond_length`` is that fraction of the summed covalent radii,
  or the full sum when either atomic number is 1.
  With species present, contact repair of a declared bond keeps the
  distance when ``distance + 0.02`` is at least the greater of the bond
  target and ``shortest_bond_length``, and otherwise moves the pair to
  that greater length.
  With no species present, a declared bond is kept when the distance is
  at least ``bond_target``, and otherwise moved to ``bond_target``.
- ``anneal.Config`` exposes the full ``cluster_hopping::Config`` preset,
  builder, digest, and field surface in Python, and ``cluster_search``
  accepts ``energy_scale`` and a user-configured ``config`` instance while
  matching ``Config::recommended_with_scales`` and
  ``Config::for_cluster_with_scales`` exactly on scaled runs.
- ``anneal`` ships PEP 561 ``py.typed`` metadata and ``.pyi`` stub files for
  ``anneal``, ``anneal._core``, ``anneal.ase``, ``anneal.device``,
  ``anneal.chemfit``, ``anneal.tvm_ffi``, and ``anneal._landfold``.
- ``cluster_search`` returns a ``ledger`` dict that says where the search's budget went.
  One charge is one oracle evaluation. An energy and a gradient returned together are one charge, and a separate energy call and a separate gradient call are two.
  ``spent`` equals the sum of ``screen``, ``full``, ``check``, ``closure``, ``quench``, ``settle``, ``lattice``, ``reoccupy`` and ``probe``, in a release build as well as a debug build.
  A search that finds an unnamed charge returns an error instead of aborting.
  ``callbacks`` counts raw Python callbacks and ``split_extras`` counts the together-returns, each on its own. The orientation probe is charged once per callback it makes. ``probe_unbacked`` is the probe charges that had no callback, and an early return leaves it at zero. ``callbacks`` plus the internal charges plus ``probe_unbacked`` equals ``spent`` plus ``split_extras``.
  The dict also counts the relaxations that ``converged`` or were ``capped``, the trials the screen dropped (``screened_out``) or the return test sent home (``returned``), the fresh-start branches run (``branch_draws``), their charged evaluations (``branch_spent``), the line-search geometries refused for overlap (``overlap_rejected``) and the ``basins`` registered.
  On archive searches, ``charged`` and ``ledger.spent`` are that same charge total.
  The Python entry point accepts ``branch_on_stall=True`` to run and report the fresh-start branch path.
  The openconf pairing job (``scripts/openconf_h2h/h2h_job.py``) writes the ledger of each run into its ``job.json``.
  Head-to-head scoring uses this one unit for both codes. Openconf requests energy and gradient separately, so its count remains ``energy_calls + grad_calls``. An anneal run records ``oracle_calls``, and its ``call_budget`` equals the search budget. A develop run has no ledger, so its ``oracle_calls`` is the harvest count. That count matches ``spent`` when the run charges no lattice pair rows. An atomic lattice run's ``spent`` also counts those rows. A job file with no ``oracle_calls`` still derives twice the search-point budget. Archive search checks the same callback identity as the other Python adapters.
- ``dmc_population_optimize`` defaults (``target_n=None`` via
  ``recommend_target_n``, ``steps_per_control=2``, ``beta0=1.0``) now match
  Rust ``dmc_population_optimize``. ``box_ensemble_optimize``,
  ``ensemble_optimize``, ``minimize``, and ``global_optimize`` expose the
  remaining ``BoxEnsembleConfig``, ``GleEscapeConfig``, and
  ``BoxCoverageConfig`` parameters; ``global_optimize_objective`` accepts
  ``noise_sigma`` and ``policy``; ``osa_acceptance_rate`` and
  ``recommend_target_n`` are exported at top level; and ``BasinBias``
  exposes ``w0 >= 0``, ``merge_radius``, ``height``, ``well_depth``,
  ``wells``, ``deepest_wells``, and ``cap_basins``.
- ``gmin_losses2`` compares the parent preset, this tree with Morse
  lengths on the pair minimum, and GMIN, and writes the rows under
  ``$OUTPUT`` or ``/work/gmin-losses2``. The Snakemake output is a
  stamp, so a rerun leaves the tracked table in place.
- ``lattice::observed_basis_candidate`` builds a compact lattice
  candidate from a well-conditioned Gabriel tetrahedron in the current
  geometry. On a directed stall, a search whose geometry is free to move
  can propose one lattice body grown from a contact tetrahedron of the
  current structure. The cloud stops at as many sites as the body has
  distinct 4-point frames. When that count is reached with fewer sites
  than the structure has points, the stall proposes nothing. Cluster
  hopping runs this probe once per basin on a side ledger, and only while
  the remaining budget can pay for every distinct tetrahedron the point
  count can present. It is on by default under ``Config::recommended``.
  Rigid-body, molecular, frozen, and active-region configurations skip
  it. Charging the side quench against the run budget moved the pinned
  preset-walk and heated fingerprints in
  ``metropolis_heat_follows_the_plateau`` and
  ``lattice_exchange_follows_the_plateau`` in ``tests/plateau_heat.rs``.
- ``methods::surrogate_level::polish_tip4p_minima`` hops on TIP4P from a
  Cartesian start with oxygen first, then polishes the lowest distinct
  cages with ``anc_quench::anc_minimize``. The polish keeps up to ``keep``
  cages, and one cage when ``keep`` is zero.
  The TIP4P hop leaves the caller's ledger uncharged.
  Each polish evaluation charges that ledger, and the polish stops when
  ``Ledger::remaining`` is zero.
  The return value is ``SurrogatePolish``, with the cheap-model
  ``calls``, the cheap hop's ``wall_s``, the ``polished`` count, and the
  lowest finished ``best_energy`` and ``best_state``.
- ``potentials::kj_per_kcal`` returns the ``readcon_core::units`` factor
  from kcal to kJ.
  That factor has the same bits as 4184/1000.
- ``scripts/openconf_h2h/h2h_paired_stats.py`` compares one arm of a ``rows.csv`` with a base arm on the same seeds.
  It reports the exact McNemar test on the discordant seeds, the invalid candidates of each arm, the median time per call outside the potential, and the Wilcoxon signed-rank test of those times.
  The Wilcoxon p is exact for up to 50 pairs, with equal pairs dropped first, and the normal approximation past that.
  ``scripts/openconf_h2h/rescore_diff.py`` lists the scored cells that differ between two ``rows.csv`` files of the same runs.
- ``spectral::tridiagonal_jacobi_values`` returns the eigenvalues of a
  real symmetric tridiagonal matrix, sorted ascending, by Jacobi sweeps.
  ``spectral::tridiagonal_jacobi`` returns those eigenvalues and the
  eigenvectors, one per column.
  An empty diagonal returns an empty result.
  A subdiagonal shorter than ``n - 1`` panics.
- ``symmetrise::safe6_nearest_index_calls`` returns how many safe6
  nearest-image lookups this process has made.
  The counter is process-wide and stays on.
- `anneal.decaf_atom_classes(frames, species, rcut=3.5, radius=None)` classifies the atoms of several frames by DECAF. It pools the species-resolved `local_nu3_z` rows of every atom and leader-clusters them. Without a radius it uses half the median distance between pooled rows, the default of `examples/decaf_local_classes.rs`, leaving out rounding-level distances between copies of one environment so a symmetric molecule keeps its equivalent atoms together. Classes are shared across frames. The Rust entry point is `anneal_core::decaf::atom_classes`, returning `Result<AtomClasses, AtomClassesError>`. `AtomClassesError` has variants `NoFrames`, `Ragged(usize, usize)`, `SpeciesLength(usize, usize, usize)`, `NonFinite`, `Cutoff` and `Radius`. `AtomClasses` carries `classes`, `radius`, `leaders` and `descriptor`. `leader_classes` clusters descriptor rows that are already computed, and `descriptor_rows` builds one frame's `local_nu3_z` rows.

### Developer

- A contract test checks that the root crate, the wheel crate and ``Cargo.lock``
  name one ``rgpot-pair`` revision. Cargo resolves two revisions side by side
  and links both copies of the kernels, so a bump that misses a manifest is
  caught here and not in a built wheel.
- Tests pin that the cluster-hopping torsion move leaves imine, oxime and amidine C=N bonds and azo N=N bonds alone, by bond length against the radii of the bonded atoms.
- The CI sdist job runs ``scripts/check_installed_anneal.py`` before pytest,
  as the release workflow does. The earlier check compared the module path
  with ``python/anneal/__init__.py``, which an install and a shadowing
  package both fail to match, so it could not fail.
- The CI workflow contract tests parse ``ci.yml`` as YAML and check steps,
  jobs and conditions, the way the release workflow tests do. The audit of
  large files and the step that picks the macOS test matrix also run from
  the contract tests, in a throwaway repository and shell.
- The audit helpers run on macOS and on Python 3.10, and the tests start their child Python with ``sys.executable``, never a bare ``python3``.
  ``paper/jctc/scripts/tblite_receipt.py`` and ``scripts/optbench/anneal_globalopt.py`` read TOML with ``tomli`` when ``tomllib`` is absent, and the ``testing`` extra and the CI test install declare ``tomli`` for Python before 3.11.
  ``scripts/paper_audit.py`` matches the template switches in old revisions in Python after a fixed-string ``git grep``, since the BSD regex library has no ``\b``.
  ``scripts/session_metadata.py`` records every CPU where the OS has no ``sched_getaffinity``.
  ``scripts/machine_provenance.py`` reads the hardware UUID with ``ioreg`` and the CPU brand with ``sysctl`` on macOS; a host that offers neither still raises rather than record an invented value.
- The release workflow contract tests parse ``release.yml`` as YAML. They check
  the step order, that a step has no ``if`` or ``continue-on-error``, the exact
  ``cargo publish`` command and the version it publishes, and the wheel matrix.
  A step that moves, is skipped or swallows its exit status now fails them.
- The release workflow's sdist smoke test runs ``scripts/check_installed_anneal.py``.
  It fails unless ``anneal`` and ``anneal._core`` import from ``site-packages``
  inside the venv the sdist was installed into. The earlier check compared the
  module path with ``python/anneal/__init__.py``, which no interpreter started
  at the repository root can return, so it could not fail.
- The revision tests in ``pytest/test_paper_audit.py`` take their tip from the remote refs the audit counts as pushed, listed by ``audit_remote_refs()`` in ``scripts/paper_audit.py``, which the revision index reads too: ``origin/develop`` first, then ``origin/main`` while the audit counts it, then the rest of the set.
  A clone that holds other remote branches, as the CI checkout does, no longer yields the alphabetically first or the newest ref, and the helper fails with a message when no audited branch is present.
  ``scripts/paper_audit.py`` tests that a commit exists with one ``git cat-file --batch-check`` helper everywhere.
- ``scripts/paper_audit.py`` fails when a cross-document label file differs from the output of ``cross_labels.py``, or when ``paper/jctc/logs/pdf-length.txt`` is missing, lacks a count, or holds a sha256 that does not match its source.
  A rendered length outside the limits of ``pdf_length.py`` is reported as expected and does not fail the run.
  ``pytest/test_paper_audit.py`` copies the paper sources to a scratch root and checks that an edited ``si.tex`` or ``macros.tex`` fails the audit.
- ``scripts/paper_audit.py`` runs on a Python without numpy.
  ``scripts/sc96_78_common.py`` imports numpy inside ``write_start``, the only function that draws starts, so the audit, which loads ``scripts/sc96_78_hits.py`` for the Sutton-Chen step, no longer pulls it in.
  ``pytest/test_paper_audit.py`` runs the whole audit entry point with numpy, scipy and matplotlib refused by an import hook, requires exit status 0 and that no blocked import was even attempted, and checks that the same harness fails for a script that imports numpy.

### Changed

- An auxiliary rigid quench is recorded only when it is finite, sane,
  stationary and clear of a centre clash, and a walk that has reached its
  target spends no further evaluations. That record does not move the
  main chain's stall clock, its escape target, or the reward paid to its
  move allocator. A rigid contact is the
  body's span, and not tighter than the cycle move's own threshold, so
  on TIP4P it stays 2.5 angstroms. A failed chain reversal is not a move,
  and a custom body can declare its bonds.
  ``RigidBodyGeometry::new_bonded`` takes the sites, the species and the
  bonds, and ``RigidBodyGeometry::new`` calls it with an empty bond list.
  ``RigidBodyGeometry::bonds`` returns that list after each pair is ordered
  and the list is sorted and deduped.
  The archive walk no longer indexes past its kernels when every arm
  reverses a chain, and it ends when it has no proposer.
  A rigid search restores its separate chain incumbent on a ledger that
  an atomic search had cleared.
  The rigid search no longer prints a rigid_diag line to stderr. Its
  side-walk counts are returned in the outcome as ``Outcome::rigid_path``.
  That value is ``RigidPathDiag``, with ``shell``, ``archive``,
  ``recorded``, ``withhold_nonfinite``, ``withhold_insane``,
  ``withhold_overlap`` and ``withhold_gradient``. The Python
  ``cluster_search`` carries them as a rigid_path dict for a rigid
  body. A test checks that a rigid search writes nothing to stderr. ([#160](https://github.com/HaoZeke/anneal/issues/160))
- A revision that a benchmark row cites must be a full 40-character SHA, a repository URL at a full SHA, or a pinned revision of another project. The record ingest and the ASE panel refresh refuse an abbreviated SHA through one shared validator.
- A row of the openconf pairing benchmark names its host by a label, never by the machine's own name.
  The label is ``BENCH_HOST`` when set, ``bench`` inside the bench namespace, and ``unlabelled`` otherwise (``scripts/openconf_h2h/bench_host.py``).
  Scoring a run directory whose ``job.json`` predates the label no longer stops with a ``KeyError``; its rows read ``unlabelled``.
- Bench scripts and board examples no longer write a raw hostname. ``host_label`` in ``scripts/machine_provenance.py`` keeps the sandbox name ``bench`` and turns any other name into a salted digest; shell scripts call ``machine_provenance.py host-label``. The TIP4P rerun drops its ``hostname`` column, so fresh output has the columns of the committed artifacts. The kernel boot id is likewise written as a salted digest through ``boot_label``, with ``machine_provenance.py boot-label`` for shell scripts. A test fails when a script reads the host or the boot id another way. Bank and catalog endpoints are logged through ``endpoint_label``, which keeps the port and replaces the host by its label, while the job still dials the real address. The Rust examples read the host name and boot id only in ``examples/common/host_label.rs`` and write ``unknown`` where the kernel gives none.
- Campaign and panel scripts stamp ``machine_id`` as the literal ``unrecorded`` through ``machine_columns()``, which reads no host identifier. ``cpu_model`` still comes from that helper. Rows already on disk are not changed.
- Cut fixed per-run overhead in ``cluster_hopping``, ``csm``,
  ``assignment``, and ``lattice::candidate_from_basis`` while keeping
  trajectories bit-identical. ``cluster_hopping`` no longer computes a
  write-only ``PackingBank`` on every accepted hop and hoists environment
  flag reads out of the acceptance loop. ``candidate_from_basis`` grows and
  peels lattice clouds with deterministic integer-hashed indexed maps and
  binary heaps instead of quadratic frontier scans. ``csm`` caches group
  tables, precomputes class blocks, hashes cached operations without per-op
  bit-vector allocations, and certifies duals in place. ``assignment``
  reuses scratch buffers and keeps the AVX2 target region across the
  shortest-paths, uniqueness, and Kuhn-Munkres loops.
- Every script, bench runner, paper script and shell wrapper that checks a commit id calls ``scripts/revision_reach.py``: ``is_full_sha`` for a whole id, ``commit_id_pattern`` for text that may quote a prefix, and ``revision_reach.py full-sha`` for the shell. A test fails when a new forty-character hex check or machine id read appears elsewhere, with no exemption for a whole file.
- Restricted crate publication to a minimal ``Cargo.toml`` include allowlist so
  large research trees (for example ``paper/`` and ``bench/``) are not packaged,
  while required crate build inputs remain included.
- Reuse the coordinate and gradient buffers of a local relaxation check.
  Objective calls, charged totals, and search results stay the same.
- Symmetry detection takes the sine and cosine of a rotation once per
  axis and order instead of once per rotated point. Deviations, detected
  operations and symmetrised structures are unchanged bit for bit.
- The full public API diff from 0.12.0 is in
  [docs/source/api-diff-0.13.0](https://anneal.rgoswami.me/api-diff-0.13.0.html).
  Rust items are listed for the default features and for the buildable
  feature set, and the Python lines are the ``anneal._core`` surface.
- The release workflow publishes ``anneal-core`` to crates.io only after the
  sdist and every wheel are built. A tag that cannot reach PyPI no longer
  leaves a crates.io release that cannot be undone.
- ``BasinIndex::lookup`` skips a stored centre when the block sums of the
  two descriptors already put it past the merge radius, before reading
  the descriptor. The bound allows for the rounding of the sums, so every
  lookup returns the basin the plain walk returns. It applies to metrics
  whose new ``BasinMetric::is_euclidean`` is true, which
  ``EuclideanMetric`` is.
- ``ClusterKernels`` is ``#[non_exhaustive]``. A struct literal or a
  ``match`` on it outside the crate no longer compiles without
  ``ClusterKernels::new`` and a wildcard arm. A later kernel is not a
  further breaking change.
  ``ClusterKernels::new`` takes ``binary_lj`` after the Gupta kernel.
- ``Ledger::hold_tail`` returns a ``TailHold`` for the calls it hid.
  ``TailHold::calls`` is the count that hold still keeps hidden.
  ``Ledger::release_tail`` takes that hold back and restores only its calls.
  Dropping a hold restores whatever it still keeps. A release leaves the
  hold empty, so the later drop does not restore those calls again. A hold
  cannot be copied, a second release of it restores nothing, and a hold
  from another ledger restores nothing, so one caller cannot release
  another caller's reserve.
- ``MotifCounts`` is ``LocalPairCounts`` and ``MotifClass`` is
  ``DescriptorClass``. ``motif_counts`` and ``motif_class`` are
  ``local_pair_counts`` and ``descriptor_class``. The count fields
  ``five_fold``, ``fcc`` and ``hcp`` are ``ring_like``,
  ``branch_disjoint`` and ``branch_shared``.
  ``SPARSE_FIVE_FOLD_PER_ATOM`` and ``DENSE_FIVE_FOLD_PER_ATOM`` are
  ``SPARSE_DESCRIPTOR_PER_ATOM`` and ``DENSE_DESCRIPTOR_PER_ATOM``.
  ``MotifClass::None`` is ``DescriptorClass::Low``. ``descriptor_class``
  returns ``DescriptorClass::Low`` when the ring-like density is 0, the
  same density test on which ``motif_class`` returned ``MotifClass::None``.
  ``Sparse``, ``Moderate`` and ``Dense`` keep their names, and ``index``
  still returns 0, 1, 2 and 3 for ``Low``, ``Sparse``, ``Moderate`` and
  ``Dense``. ``LocalPairCounts::contacts`` is the contact-pair count, the
  field ``MotifCounts::contacts`` carried.

  ``symmetrise::generate_group`` returns
  ``Result<Vec<Rot>, GroupCapExceeded>``. A set that would pass ``cap``
  before it closes is ``Err(GroupCapExceeded)``, whose ``elements`` are the
  operations collected up to ``cap`` and whose ``cap`` is the cap that
  stopped it. A caller that kept the truncated set takes ``elements``.
  ``symmetrise::detect`` and ``symmetrise::detect_all`` skip a turn that
  carries no atom onto another atom. ``symmetrise::best_order_about`` and
  ``symmetrise::detect_orders`` are new.

  ``Config::detected_symmetry``, set by ``Config::with_detected_symmetry``,
  is off by default and is in the resolved configuration only when on.
  On, detection scans every order the point count can hold instead of
  ``[2, 3, 4, 5, 6]``, symmetry groups must close, tolerantly if the
  operations are approximate, and the continuous-symmetry measure projects
  onto the operations detected on the incumbent. Off, the orbit
  completions of every ``OrbitCore``, the symmetry moves and the
  continuous-symmetry measure are as before, bit for bit.
  ``Activation::detected_symmetry`` likewise turns on the force-residual
  and dominant-axis-order openings, and ``ClusterMove::OrbitComplete`` and
  ``ClusterMove::PointSymmetrise`` carry a ``detected_symmetry`` field.

  ``csm::propose`` projects onto ``D_5h``, ``C_5`` and ``C_i`` as before.
  ``csm::propose_for`` takes the flag: on, it projects in the input frame
  onto the detected operations that carry every atom onto an atom of its
  own class, and its ``GroupProjection::group`` is ``"detected"``.
- ``PyClusterConfig`` is defined in the private module ``cluster_config``.
  ``anneal_core::python`` declares that module with ``mod cluster_config``
  and the struct stays inside it, so the 0.12.0 path
  ``anneal_core::python::PyClusterConfig`` is absent.
  The pyo3 class name is ``Config``.
  ``anneal._core`` registers that class, and ``anneal`` imports ``Config``
  from ``anneal._core``.
- ``archive_search`` returns ``Result<ArchiveOutcome, SearchError>``. A
  non-finite opening quench is ``SearchError::NoFiniteStart``.
- ``catalog::molecular::HARTREE_EV``, ``BOHR_ANGSTROM`` and ``WATER_RECORD_GRADIENT`` changed from constants to functions: ``hartree_ev()``, ``bohr_angstrom()`` and ``water_record_gradient()``.
  Callers replace the path with a call.
  The factors now come from ``readcon_core::units`` (CODATA 2018), as in rgpot, instead of a typed numeric literal, and the Python scripts read the same factors from ``scripts/codata2018.py``.
  The values agree with the old literals to the digits the literals carried.
- ``cluster_search(..., communicating=True)`` and
  ``cluster_search(..., derived=True)`` now honour ``length_scale`` and
  ``energy_scale``. Both presets used to ignore those arguments and run
  at scale 1. A communicating run starts from
  ``for_cluster_with_scales`` and keeps the orbit, recognition, and
  surface schedule; the surface beta is
  ``energy_scale / length_scale**4``. A derived run starts from
  ``recommended_with_scales`` and still turns on the budget window and
  the cost-asymmetric Bayes screen.
- ``dmc_population_optimize`` no longer defaults ``target_n`` to 16 or
  ``steps_per_control`` to 4. Omitting ``target_n`` now follows
  ``recommend_target_n(budget, dim)``, which is between 8 and 36 and at
  most ``budget / 6``. ``steps_per_control`` defaults to 2. ``beta0`` is
  keyword-only and still defaults to 1. A caller who relied on a
  population of 16 and 4 steps between controls gets a different
  schedule.
- ``lattice_search::run`` now scales the radius of its random starts when
  ``min_separation`` is wider than the Lennard-Jones preset pair floor of
  0.85. The radius is multiplied by ``min_separation / 0.85``, so starts
  spread out for larger separations. At or below 0.85, including the
  default 0.5, the radius is unchanged. A non-finite ``min_separation``
  also leaves it unchanged.
- ``length_scale`` and ``energy_scale`` now change ``ras=True``,
  ``species``, and ``rigid`` searches. Those runs used to keep the
  unit-scale start, temperature, and merge radius when a scale was
  passed. A species or rigid geometry is drawn at ``length_scale``, and
  its energies follow ``energy_scale``. An archive search uses
  ``recommended_with_scales``.
- ``scripts/session_metadata.py`` records ``dirty``, whether ``git status --porcelain`` lists a change or an untracked file, for the checkout and for ``anneal_repro``, and ``openmp_in_use``, the OpenMP runtime named by the libraries mapped into the recorder or by the dynamic section of the command's executable. A runtime or a state that cannot be established is recorded as ``unknown`` or null, never inferred from the installed libraries.

### Fixed

- A GFN2 call that returns success with ``rgpot_xtb_last_eval_flags`` bit 0
  set (``RGPOT_XTB_EVAL_SCC_RESCUED``) is an unconverged SCC. The worker
  rejects it, so the energy is not finite and that geometry cannot be
  stored as a target, a best, or an answer. A dropped status leaves a zero
  force buffer; a non-finite energy is not accepted as that force.
  rgpot-core stays crates.io 3.5.1. The flag word is read with ``dlsym``
  when the loaded engine exports it. That symbol is the rgpot 3.8.0
  engine ABI (``ac6f6f5f``), which is not on crates.io. An engine without
  the symbol is unchanged.
- A ``TailHold`` that went out of scope without ``Ledger::release_tail``
  kept its calls hidden, so the ledger budget stayed short. Dropping the
  hold now returns those calls, including on an early return or an error.
  Releasing the hold and then dropping it still restores them once.
  A hold is ``Send``. Guards that drop on different threads, or that
  drop while the ledger grants or hides more calls, no longer lose each
  other's updates. The ledger budget and its held count change together,
  so no call stays hidden.
- A caller stop during the main hop quench now keeps that quench's lowest
  evaluated state as the run's answer. Side-ledger charges made before the
  stop are added up to the budget that remains, so the charged count matches
  the evaluations the run performed.
- A capped ``BasinIndex`` reuses its latest seat once ``with_cap`` or
  ``set_cap`` is full. ``push``, ``basin_of`` and a ``BasinBias`` deposit
  follow that seat, which is what a rigid chain does past 2048 basins.
- A run closed by its target or a caller stop inside a quench now reports
  the lowest energy the potential returned, with its geometry. The
  observed-basis probe and the auxiliary quenches recorded through
  ``record_quenched_answer`` used to drop that point when the certifying
  gradient could not be charged on a closed run, so ``Outcome::best``
  could sit above the lowest evaluated energy. Calls a side quench made
  before it raised the caller stop are also settled on the run's ledger
  (``Ledger::charge_many``), so ``Outcome::charged`` matches the
  potential evaluations the run made.
- A stall arm that cannot act is now redrawn among the arms not yet
  tried for that stall. Only the arm that acts is scored, and its
  score is the energy that action reached, so an idle trail draw no
  longer leaves the stall posterior at its prior.
- A tuned-GMIN row is now refused when its harness commit, even an ancestor of HEAD or a repository URL form, lacks the recorded data blob or the tuned.py of HEAD. The one accepted tuned.py rewrite applies only to the recorded harness commit, and a side commit may no longer change a Python file under ``scripts/`` that tuned.py can import.
- Archive search reconciles its Python charge identity after the callback
  error is finished, so a ``KeyboardInterrupt`` or another ending exception
  is re-raised instead of a panic. ``NoFiniteStart`` is a ``ValueError`` and
  ``UnnamedCharge`` is a ``RuntimeError`` on every Python path.
  A search compares the screen, full and check charges it added with its own
  relaxation counters, so a ledger that already holds named charges, such as
  after ``polish_answer``, is not an abort.
  ``search_from_with_history`` returns ``SearchError::UnnamedCharge`` when the
  run ends with an unnamed charge, as it does at the start.
  ``SearchError`` is ``#[non_exhaustive]``.
  ``SearchError::UnnamedCharge`` carries ``count: usize``, the unnamed
  units present when the search refused them.
  A develop harvest matches ``spent`` only when the run charges no lattice
  pair rows. An atomic lattice run's ``spent`` also counts those rows.
- Cap GMIN by ``GRADT=true`` gradient passes while refusing post-abort
  ``GRADT=false`` energy-only entries and reporting pre-abort energy-only
  entries separately, and key every GMIN build cache on source revision,
  tarball digest, cap and patch contents, and compile options.
- Crate packages now exclude Python bytecode and cache directories created while
  testing the scripts, keeping generated files out of the published archive.
- Every benchmark row writer now reads the ``ANNEAL_MACHINE_ID`` and ``ANNEAL_CPU_MODEL`` hand-off that the row provenance notes describe, through ``machine_columns()``. Only one of the two, or an identity that is not a salted SHA-256 digest, is refused. The unused ``environment()`` helper is gone.
- Kernel installation now selects its packaged fallback inside ``anneal-core``
  instead of exposing a private configuration name to crates that call the
  installation macro.
- Native rigid-potential searches now keep internal evaluations in block
  coordinates while translating interleaved Python inputs and outputs.
  Structured ``Config.reoccupy`` and ``Config.hmc`` values reject mismatched
  point counts, and ``rigid_body_geometry`` is read-only so rigid-body
  invariants stay atomic. The ASE adapter rejects unsupported restart files,
  honours ``master=False`` for trajectory output, and preserves ASE's
  one-shot semantics for nonpositive observer intervals.
- Plain ``rcycle`` now reads the anchor and donors from the declared
  bond graph. It picks oxygen and hydrogen by atomic number only when a
  geometry declares no bonds.
- Record a salted physical-machine identifier, CPU model, and GMIN build key
  across all paper and GMIN benchmark runners while retaining the compatibility
  hostname, stage ``machine_provenance.py`` into isolated work directories,
  record all build-key inputs (``cap=``, ``patch=``, ``fc=``, ``cc=``, ``cxx=``,
  ``fcflags=``, ``cppflags=``) and ``binary_sha256=`` in ``gmin-source.txt``,
  reuse saved GMIN rows only when both ``code_revision`` and ``gmin_build_key``
  match (rejecting mismatches naming the field), mark missing provenance on
  reused legacy ``metal_h2h`` rows as ``unknown`` in summaries, and refuse
  legacy schemas or mixed sample provenance unless panel runners target an
  alternate ``--out`` directory or explicitly opt in with ``--overwrite-legacy``.
- Release wheels build with the ``graphkey`` feature, so the documented
  ``cluster_search(ras=True)`` runs in a published wheel instead of
  raising that the feature is missing.
- Scaled cluster searches now scale liquid-density start spheres in the Rust
  core and preserve ``length_scale`` and ``energy_scale`` on stock
  ``species`` and ``rigid`` runs without panicking across Python.
  ``anneal.Config`` additionally exposes ``rigid_body_geometry``,
  ``two_phase``, ``surfaces``, ``reoccupy``, ``hmc``, and
  ``with_rigid_bodies``, PyO3 extension classes are marked ``@final`` in
  ``_core.pyi`` and verified by ``mypy.stubtest``, and the
  ``cluster_search`` docstring documents the full result surface.
- The ACE factorial continues past 20! as a running product of the cached
  table, which stays exact through 20!. ACE results at ``l_max`` 7 and 8
  change because those couplings divide by ``(l1 + l2 + l3 + 1)!``.
- The GFN2 examples built on ``examples/common/rgpot_eindir.rs`` descend
  on the energy again. ``rgpot_xtb_force`` already writes the force,
  -dE/dx in eV/Å, and the callback negated it a second time before rgpot
  negated it to make the objective gradient, so every quench climbed.
  The callback now publishes the engine force unchanged. The unreleased
  ``anneal_core::xtb_gradient`` module, which held that extra negation,
  is removed. ``tests/rgpot_xtb_gradient.rs`` checks the objective
  gradient against a central difference of the engine energy.
- The Meson build's sealed `libanneal_core.a` keeps only anneal's C ABI global. Since the archive was packed into one object, it also exported the Rust standard library, so a consumer that links it beside another Rust static archive (gpridge with rgmin's) failed with multiple definitions.
- The ``enter_*.sh`` wrappers copy the local modules a staged campaign script imports, found by ``scripts/stage_python.py``, instead of a hand-kept list, so a staged script no longer stops on a missing module. A test checks every wrapper.
- The benchmark row provenance notes describe how ``machine_id`` and ``cpu_model`` are read on macOS (``ioreg`` and ``sysctl``), the order of the Linux sources, and the ``ANNEAL_MACHINE_ID`` and ``ANNEAL_CPU_MODEL`` hand-off.
- The generic packing probe relaxes its candidates as diagnostic quenches.
  Through ``search_from`` those quenches used the walk's own quench, so the
  surface portfolio counted each probe screening pass as a hop of the held
  block and each probe minimum as a block result. That moved the block
  boundary and the reward of later blocks. ``search_from`` now honours
  ``Ledger::is_diagnostic_quench``: a diagnostic quench descends on the
  plain surface and leaves the portfolio and the local-step decision with
  the walk.
- The generic packing probe's quenches still reached the walk's own
  quench-boundary record and, under a single fixed ``two_phase``
  transform with no learned portfolio, could still descend on that
  transformed surface instead of the plain one. The quench-boundary
  record is what a checkpoint snapshot exposes to a caller's
  Good-Turing retire decision, descriptor-catalog candidate feed, or
  readcon minima corpus, so a probe's quenches could reach any of
  those as if the walk itself had found them. ``search_from`` now
  leaves a diagnostic quench's boundary unrecorded and always routes
  it to the plain surface, matching ``Ledger::is_diagnostic_quench``
  on every surface mode a run can be configured with.
- The molecular-cluster example is documented as GFN2-xTB through
  ``libxtb_engine.so``. ``surface_hop_on_best`` is recorded and not
  applied. The Sutton-Chen and Morse hit pages were rewritten from
  their runs. A cycle-reversal comparison, a one-start TIP4P printout
  and the landfold survey table no longer copy numbers the documented
  commands did not print. The vesin build names the 0.6.2 source layout.
- The native library archives on the GitHub release carry
  ``include/dlpack/dlpack.h``. ``anneal-core.h`` includes ``<dlpack/dlpack.h>``,
  and the archives held only the three anneal headers, so a C consumer of an
  extracted archive failed to compile. The release job now compiles a consumer
  against each archive before it uploads it.
- The paper table generators, the paper audit and the record ingest now share one check of a tuned GMIN row and one definition of a held revision, in ``scripts/revision_reach.py``. The generator no longer keeps a copy that could give a different verdict for the same row.
- The runnable user-doc examples follow the current calls. A batched
  ensemble objective returns one value per chain. Landfold is invoked
  with ``cargo run``, because ``.cargo/config.toml`` does not put the
  binary in ``target/release``. ``molecular_cluster`` is checked with
  ``rgpot-ex``, ``featomic``, and ``bank-rpc`` together. The
  twelve-molecule TIP4P page no longer quotes a summary this tree
  does not print.
- Voided GFN2 Si13 references are no longer treated as valid by the audit,
  rescore, or floor-gate tooling. ``filter_rows`` in
  ``scripts/covalent_h2h/gfn2_crest.py`` applies ``--anneal-revision`` and
  ``--false-hits`` the same way to summaries and rescores; a named false
  hit counts as a miss at its budget, with ``best`` set to its ``xtb_eV``.
- ``ANNEAL_REPRODUCIBLE_ARCHIVE=1`` builds the Meson cargo static archive with
  remapped source, target, and ``CARGO_HOME`` paths. A target directory inside
  the source tree, such as a Meson build directory in the checkout, maps to
  ``/build`` rather than ``/source``. The archive written after ``ld -r`` has a
  zero mtime, uid, and gid, including when the archiver has no deterministic
  mode. The default build is unchanged.
- ``ClusterMove::Plane`` takes the sine and cosine of its drawn turn from
  ``libm::sincos``. That seeded rotation matches across hosts. The plane
  and the choice of cap or slab are drawn as before, and the move still
  names no packing.
- ``anneal._core.cluster_search`` and the remaining ``_core`` optimizer and
  ledger docstrings now document every returned dictionary field and match
  the runtime ``length_scale`` / ``energy_scale`` preset rules.
- ``bench/gmin-tuned/README.md``, the procedure ``scripts/gmin_panel/tuned.py`` reads in ``--self-test`` and splices results into in ``--report``, is restored, so both modes run again.
  ``paper/jctc/labels-manuscript.tex`` and ``paper/jctc/labels-si.tex`` are rewritten by ``cross_labels.py`` to match the labels of ``manuscript.tex`` and ``si.tex``, and ``paper/jctc/logs/pdf-length.txt`` records the current manuscript, macros and label sources.
- ``cluster_search(ras=True)`` draws its start where the normal search does,
  through ``cluster_hopping::search_start``: a point cluster at liquid
  density. It drew from the container sphere before, so one seed gave the
  two searches different starts. ``Config.search_start(seed)`` and
  ``Config.liquid_start_radius(n)`` expose the rule in Python.
- ``ras=True`` raises ``ValueError`` when the opening quench is not finite.
  An objective that is never finite used to abort that call. The other
  search path already raised ``ValueError`` for the same miss. Later hops
  on the archive walk return the same error, and evaluations already
  spent stay on the ledger.
- ``scripts/gmin_panel/tuned.py --verify`` no longer runs the ``command`` text of a stored row. It rebuilds the command from the row's system, code and seed, refuses a row whose stored command, budget or ``data_blob`` differs, and runs only the rebuilt one. An evaluation row's ``data_blob`` is now the blob of the input bytes GMIN read: each run copies the input to a scratch ``$ROOT`` and refuses an input that differs from HEAD. An evaluation does not start when ``tuned.py`` or a module it loaded from ``scripts/`` differs from the ``harness_commit`` it records, every binary is hashed before each run, and the anneal arm needs a clean checkout of ``anneal_commit``. ``enter_tuned.sh`` passes its paths to ``tuned.py`` as quoted words and builds the examples from the recorded base on every entry.
- ``scripts/ingest_record.py`` refuses a record when any revision field of any row is blank, ``unknown`` or not a commit, whatever other valid commits the row holds, as the paper audit counts such a field as unrecorded. A tuned-GMIN row is accepted when ``paper_audit.py`` accepts it, so a record whose harness is a side commit that matches the data and ``tuned.py`` of ``HEAD`` is no longer refused. The summary of the ASE panel, the paper tables, the GMIN panel, the audit and the ingest of a record share one rule for a held commit, an ancestor of ``HEAD`` (``scripts/revision_reach.py``), so a commit that is in the object store but not an ancestor is held by none of them.
- ``scripts/ingest_record.py`` stages each row file beside its destination and moves it into place with ``os.replace``, and puts every file it may have touched back as it was when a generator fails. The table generators of the ASE panel, the paper and the GMIN panel write through ``scripts/atomic_write.py``, so a failed write leaves the old file and no temporary file.
- ``soap::contact_cutoff`` follows the length its spec is written
  at. The default spec still returns 1.35. A spec at half that
  length returns half the cutoff.


## [0.12.0](https://github.com/HaoZeke/anneal/tree/v0.12.0) - 2026-11-16

### Added

- ``bench/h2h.json`` lists every head-to-head Snakemake rule with its competitors, runners, budget source, asv suite and committed row tables. Rules that are not head-to-heads are listed with a reason. ``pytest/test_h2h_coverage.py`` checks that every rule is classified, that each suite imports and has a smoke, that the suite, the runner and the committed rows agree on ``PAPER_BUDGETS``, that runners use at least six seeds, that drivers pin to one core, that committed rows carry ``code_revision`` and ``host``, and that ``snakemake -n`` resolves every head-to-head target.
- Every head-to-head asv suite has a smoke built on ``bench/h2h.py``. The helper builds an example and runs it at a small budget in a scratch directory. Setup raises ``NotImplementedError`` when an external engine, library or Python stack is missing, so asv reports n/a. New suites cover the Darby metal run, the third covalent panel, the (H2O)20 GOAT campaign and the TRIC quench. Those smokes write to scratch instead of over the committed tables.
- ``covalent_h2h`` runs the third covalent panel. It calls ``scripts/covalent_h2h/enter_bench.sh`` with ``BENCH_OUT=v3`` and ``BEFORE_REV=7da10659``, and writes ``bench/covalent-h2h/v3/seeds.csv`` and ``results.csv``.
- Head-to-head rows record ``code_revision`` and ``host``. ``code_revision`` is the anneal checkout for anneal rows and the competitor's own revision where the runner knows it. openconf keeps its harness checkout in ``code_revision`` and the pinned openconf commit in ``openconf_revision``. ``host`` is the UTS nodename the drivers set to bench. Rows already on disk are not backfilled. An append-only table widens a stored header to the new columns once and leaves the new cells empty.
- ``Config::recommended_molecular`` turns on ring crankshafts. A rotatable bond is a bridge of the bond graph, so a torsion never changes a ring. With ``ring_moves`` the torsion kernel also turns one arc of a flexible ring about the axis through the two ring atoms that bound it. A molecule with no flexible ring draws the same hops.
- ``Config::hold_stereocentres`` refuses a quench step that turns a declared stereocentre over from the hand the quench started in. The refused step is not a potential call. It backs off toward the anchor and the descent continues. ``recommended_molecular`` sets it.
- ``Config::measured_energy_scale`` replaces ``energy_scale`` in a single chain's temperature and deposit height with the median quenched energy change of the first 20 hops. Convergence and the return screen keep the declared scale. A replica ladder is left alone. ``recommended_molecular`` sets it. It is off unless the preset or the caller sets it.
- On a labelled cluster the paper preset exchanges unlike pairs on the quenched geometry, keeps an exchange when the unrelaxed energy drops, quenches the reordered geometry, and keeps the lower of the two. It ranks that polish of a new best by one unrelaxed read and quenches the lowest of those reads. It sets the temperature from the budget-window law rather than from the Lennard-Jones well. The flags are ``homotop_descent``, ``homotop_ranked`` and ``homotop_window``.
- ``Config::homotop_reorder`` reorders a stalled labelled incumbent from its own packing. The smaller label goes on the innermost sites and the ordering is ranked by site energy and refined by quenched exchanges. A lower ordering is recorded and the walker stays on its own packing. The wait after a try that leaves the lowest where it was doubles, and it resets when the lowest moves. Off in the paper preset. ``h2h_metal`` reads ``H2H_REORDER``.
- ``Config::prior_handover`` stops the labelled core cuts once they stall and hands their best to the walk. The cuts get at most half of the calls that remain. Before each refinement they stop when the calls since their last lower quench exceed the calls it took to reach that quench. The improvement is stamped with the probe call that found it. On in the paper preset. ``h2h_metal`` reads ``H2H_HANDOVER``.
- ``Config::recommended`` draws one lattice-site exchange. The occupied site of highest pair energy moves onto a vacant site of the lattice the current structure defines, and the quench is kept only when the Metropolis test accepts it. A fully coordinated interior atom stays put.
- A how-to guide shows how to run the Sutton-Chen head-to-head runner over a seed range and score its arms.
  ``docs/scripts/plot_sc_hits.py`` prints hits, median calls to hit, mean penalised average runtime with factor 2 (PAR-2) and a paired sign-flip p-value.
  It also plots the fraction of seeds solved against energy calls.
- A shared minimum history can claim the orbit completion of each minimum.
  ``HistoryHook::claim_completion`` returns true the first time a chain asks for a minimum and false after that.
  Its default is true, so a chain without a history completes as before.
  Each completion product is now reported to the history, so other chains recognise it.
  When a second orbit candidate is identical to the first, it is skipped before its quench.
  ``Outcome::orbit_duplicates`` counts those skips.
- The Sutton-Chen potential has the 10-8 row for gold and platinum.
  Its constants are ``c = 34.408`` and a basin-hopping temperature of 5, from Doye and Wales (1998).
  A test minimises the 13-point icosahedron over its one free length for all three rows.
  Each energy agrees with the printed Cambridge value to within 5e-4.
- ``Config::orbit_core`` chooses the core orbit completion reads its point group from.
  The default, ``OrbitCore::Fraction``, is the innermost ``Config::symmetrise_core_fraction`` of the atoms about the centroid, as before.
  ``OrbitCore::Shells(ShellCore)`` builds the core one shell at a time about a centroid weighted by ``exp(-decay r)``.
  The core grows until the detector finds an operation on it or until it reaches ``max_points`` atoms.
  Each operation found is refined to the orthogonal fit of the core onto its images, and products equal within ``closure`` close the set.
  Completion then acts about that core's centre.
  ``OrbitCore::Both`` relaxes the shell candidate and the fraction candidate and offers the lower.
  ``ShellCore::scaled`` takes the ``SYMMETRY`` settings of Wales's global minimisation program (GMIN) at 75 atoms.
  Core symmetrisation and the continuous-symmetry reseed keep the fraction core.
  ``graph_split`` takes ``GRAPH_ORBIT_CORE=fraction|shells|both``.
- ``Config::surface_hop_on_best`` adds surface hops to the cluster hop.
  Each time the run finds a new lowest structure, every least-bound atom is tried on every vacant hollow site where it keeps its neighbour count.
  Every try is quenched, and the descent follows the lowest product while it goes down.
  ``packing::surface_hops`` builds the tries.
  The flag is off by default, and a configuration without it has the same resolved digest as before.
- ``PairPotential::ccd_morse_minimum`` gives the Cambridge Cluster Database
  Morse global minima for 38, 55 and 75 atoms, including 55 atoms at
  ``rho = 3``. A test relaxes the database's 55-atom structures to the table
  energies.
- ``anneal landfold`` folds a minima book onto the plane by landmark
  sketch-map, with farthest-point landmarks, a classical MDS start, the
  mixed sketch-map stress, and out-of-sample placement. ``anneal.landfold``
  and ``anneal.landfold_book`` expose it to Python, and a seed fixes the
  map at any thread count.
- ``examples/sc_h2h.rs`` records each chain's validated minima in a readcon-db corpus when ``ANNEAL_MINIMA_DB`` names its root.
  Those minima are read back by ``examples/sc_minima.rs``.
  The reader lists the distinct energies, how many chains reached each, and their common-neighbour and coordination counts.
- ``examples/sc_h2h.rs`` runs arm 3 on a Sutton-Chen cluster from a start file.
  The runner lets the head-to-head with Wales's global minimisation program (GMIN) start both codes at the same random point.
  Its ``iso`` arm is one chain.
  In the ``ens`` arm, chains split the budget and share one exact minimum history.
  That ensemble has no shared bias, no gossip and no restart.
  The chains take turns at each checkpoint, so a run uses one thread and repeats exactly.
  A hit stops every chain once a validated quench reaches the reference energy plus 0.001.
  The ``iso-hop`` and ``ens-hop`` arms add surface hops from each new lowest structure.
- ``methods::gmin_hop`` is a basin-hopping chain with the structural moves the literature uses on short-range Morse clusters and rigid water: a surface-vacancy relocation and a Deaven-Ho cut-and-splice for atoms, and for TIP4P a whole-cluster orientation step, single-molecule reorientation, relocation of the worst hydrogen-bonded molecule to the surface and a molecular cut-and-splice.
  Every value-and-gradient call is charged.
  ``ccd_hits`` runs it as the ``gmin`` arm.
  On Morse 55 at ``rho = 14`` it does worse than the ``recommended`` preset, 0 of 32 hits against 2 of 32 on seeds 9200 to 9231, so it is not a Morse default.
- ``paper_controls`` starts each hop arm from a GMIN ``coords`` file when
  ``PAPER_STARTS`` names a directory of them. Seed ``seed_start + k`` takes
  ``coords.<k + 1>`` centred at the origin, and the log records the file name
  and its SHA-256. The walk still draws from the seed. The 200 LJ75 starts
  are ``lj75_clusters.tgz`` from
  https://theory.cm.utexas.edu/benchmarks/globalopt/lj75/lj75_clusters.tgz,
  which is not vendored.


- ``paper_controls`` runs the registered control arms: ``recommended``,
  ``for_cluster`` (screened basin hopping, and the in-tree control while
  GMIN stays on the optbench side), ``derived``, and soap on against
  soap off. The log header carries the commit, config digest, engine
  digest, seed, force count, wall time and CPU model, and each run
  writes a ``RunManifest``. LJ38 uses the first 72 seeds of 2000-2199
  at 400000 evaluations. LJ75 and LJ98 use the first 48 at 4000000.
  Held-out landscapes use 2200-2247 and do not invent a budget. A run
  launched before the v0.12.0 tag is a smoke and is labelled smoke.
- Catalogue selection uses four ranks. The default log weight is
  ``-r_E + 0.8 r_N + 0.6 r_S + 0.4 r_U``, clipped at 4 nats. ``r_U`` is
  the rank of the graph-field score ``variance / (1 + effort)``. Scores
  within one part in 1e8 share that rank.
  ``lj38_catalogue_epoch`` logs one four-replica LJ38 epoch on seeds
  3100-3103. The paper force total is 400000, shared by the four
  replicas. A run launched before the v0.12.0 tag is a smoke and is
  labelled smoke.
- ``water_hexamer`` reads deposited isomer geometries from
  ``WATER_ISOMER_DIR`` and sets the assignment gate to half the minimum
  species-aware IRA RMSD before any seed. ``ASE_PYTHON`` selects the
  deposited calculators: tblite 0.7.0 GFN2-xTB, PySCF 2.14.0 RKS
  PBE/6-31G* grid level 3, and pet-mad 1.4.4 checkpoint 1.0.2 on CPU,
  through ASE 3.29.0. The helper keeps one ASE atoms object and
  updates positions. The gate is printed even when the engine does
  not load. A non-finite opening quench is reported and does not drop
  the gate or the reference energies.
- ``water_hexamer`` searches (H2O)6 under GFN2-xTB, NWChem PBE/6-31G*, and
  PET-MAD. The PBE arm records basis 6-31G*, theory dft, functional PBE,
  charge 0, multiplicity 1, task gradient, and no named dispersion
  correction. Recommended, communicating, derived, and Good-Turing arms
  keep the molecular groups. Integrity requires exactly two hydrogens
  within 1.2 angstrom of each oxygen. A dissociated monomer is
  unassigned. Isomer names wait on same-level reference geometries.
  The isolated-water template is not that set. Seeds are 0-31 and the
  force budget is 4000 on every engine. A run launched before the
  v0.12.0 tag is a smoke and is labelled smoke.
- Lattice-ensemble ablation arms on ``Plan``. ``retire = 0`` never frees a
  bank slot. ``Resemblance::LeeCsa`` uses eq. (2) of Lee, Lee and Lee,
  Phys. Rev. Lett. 91, 080201 (2003): the weighted absolute difference of
  the first and second shell coordination histograms, radii 1.35 and 1.70
  at sigma = 1, scaled by the pair minimum on any other pair.
  ``CutoffSchedule::LeeFixedRatio`` reduces the merge distance by a fixed
  ratio from D_ave/2 to D_ave/5 over 10000 local minimizations and then
  holds it. ``banked = false`` runs Shao, Cheng and Cai's lattice move
  from a fresh start, with no bank and no splice. The defaults stay the
  radial key, the held cutoff, retirement after 20 draws, and the bank.
  ``lj_lattice_ensemble`` runs its private arm at two slots unless
  ``SLOTS`` is set, and its default seed is the registered block.
  ``lattice_ensemble_ablation`` reports the T1 columns and the paired
  difference against the full ensemble. The quench and the lattice site
  energy follow ``PairKind``, so a Morse ensemble is Morse.
- ``pt111_heptamer`` quenches the OptBench Pt(111) heptamer with rgmin and
  certifies edges with an rgsaddle dimer from each quenched endpoint pair.
  The hop and the RMSD use the smallest free layer split at 1.0 angstrom.
  Other free layers keep a live gradient. Morse parameters and reference
  geometries are read from the OptBench problem file and ``.con`` tree.
  ``mid.con`` is not treated as a saddle. A match is an energy within
  0.05 eV and an RMSD within 0.1 angstrom.
- ``paper/seeds.toml`` registers the paper seed ranges before any run.
  R1, R12 and R15 use 2000-2199. R2 uses 2200-2247. The lattice
  ensembles use 3000-3029 on LJ75 and LJ98 and 3100-3199 on LJ38,
  including the shared arm with splice 0 (``nosplice``). The Pt(111)
  heptamer uses 4000-4047 and the soap pairs use 5000-5063.
  ``Plan::default`` is frozen at the field values pinned by
  ``plan_default_is_frozen``.
- Binary Lennard-Jones and rigid TIP4P on the stock cluster presets.
  ``cluster_search`` takes ``species``, ``sigmas``, ``rigid``, ``layout``,
  and ``target``. Two or more species labels add a swap move. A wide
  diameter ratio leaves the occupied basin by one softened constant-energy
  (NVE) step and one inner-outer exchange, then quenches that point in full.
  That step needs the ``rgsaddle`` feature.
  The same chart also tries one unlike-pair exchange from a side
  generator and keeps it only when the quench is downhill.
  A rigid chart orients every body and keeps the centres fixed. The
  acceptance temperature of a rigid chart is scaled inside the hop. A
  chart with more than ten bodies holds that factor at 4 and scales the
  orientation amplitude toward an acceptance ratio of one half. A chart
  of ten bodies or fewer is unchanged. Temperature, screen length,
  relax length, and record gradient stay on the preset. A rigid quench
  is that same L-BFGS descent, and it returns when the energy crosses
  the run target. A rigid record accepts the root-mean-square force.
  A rigid chain that goes 1000 hops and records no new lowest minimum
  returns to that minimum when it lies within one hopping temperature
  of the run target. Farther above the target the walker is replaced
  by a fresh draw and quenched, and the ledger keeps the lowest
  minimum. That 1000 is the restart-file interval in
  the source. The compiled reseed window is zero. The C header is unchanged.
- ``BinaryLennardJones`` is a two-species Lennard-Jones cluster with no
  cutoff. Species A is the first ``n_a`` atoms and the unlike diameter is
  the value the caller passes. ``GminTip4p`` is rigid TIP4P on the GMIN
  DEFTIP4 coefficients, stored as centres followed by Rodrigues rotations.
  Neither potential adds a C or Python parameter.
- ``cluster_search`` takes ``water_sites``, the body-frame O, H, H positions of
  a rigid water, and then searches ``n`` molecules as centres followed by
  exponential-map rotations, on ``Config.communicating_tip4p``,
  ``Config.recommended_tip4p`` or ``Config.for_tip4p``. The gradient-sign
  probe runs at the start on a rigid state. ``Config`` gains the two TIP4P
  constructors and the ``rigid_body``, ``screen_margin`` and
  ``calibrated_screen`` getters.
- The cluster and communicating presets project a free point set onto the continuous symmetry measure of C_i, C_5, and D_5h every ten quenches, and quench the lowest average that is not a coordinate singularity.
  An icosahedral plateau that has not deepened the incumbent for five hops draws a fresh cluster, closes its core orbits, and projects before that quench.
  A rigid chart leaves the move off.
- A cluster hop run reports why it returned in ``Outcome::stop``.
  ``HopStop`` names the budget, the target, a caller stop, a checkpoint retirement and its reason, a missing NVE escape, the hop cap, or an empty Hamiltonian proposal.
  ``HopStop`` is ``#[non_exhaustive]``, so a ``match`` on it outside the crate needs a wildcard arm, and a later reason is not a breaking change.
  The water hexamer record prints it as ``hop_stop``.
  Search results are unchanged.
- A molecular quench can be preconditioned with the covalent bond graph (``Config::precondition_bonds``).
  The preconditioner has the exponential form of Packwood and co-workers (2016).
  It needs ``Config::species`` and is off by default.
  On a 30-atom spring chain it settles a quench in fewer than half the calls of the plain descent.
- The ``conformer_search`` example searches the conformers of a flexible molecule at a fixed call budget.
  Its chains divide the budget and can share one minimum history.
  The default is one chain with preconditioned quenches, and a tenth of the budget is kept back to settle the best minimum.
  The validated minima go to a readcon-db corpus.
- The molecular move library proposes a torsion.
  It turns the smaller side of one rotatable covalent bond by a uniform angle.
  The bonds come from covalent radii in the current geometry.
- The molecular torsion turns one to three rotatable bonds and checks the proposal for non-bonded contacts before anything pays for it; a contact is repaired by descent in torsion space, which keeps every bond length and angle.
  A lone free group of four or more atoms drops the whole-group moves, which only carried it; when that group is one molecule joined from bonded groups, the torsion replaces the SOAP pullback as well.
  A molecular search whose declared groups are bonded to each other at the start searches each covalent fragment as one molecule; libraries of unbonded molecules, such as water clusters, search as before.
- ``Config::local_step = LocalStep::Tric`` quenches a molecular search in translation-rotation internal coordinates (TRIC), with bonds, angles and dihedrals inside each covalent fragment and a translation and rotation per fragment.
  ``anneal.quench(..., method="tric", species=...)`` and ``cluster_search(..., groups=..., local_step="tric")`` expose it in Python.
  It is opt-in and left out of the resolved JSON when unset, so every existing preset resolves and searches as before.
- ``Config::orbit_arm`` offers orbit completion as a move-allocator arm, ``ClusterMove::OrbitComplete``, to a configuration that does not complete orbits on every new basin. It is off on every preset, and a preset with ``orbit_complete_on_new`` draws the same kernels with it on.
- ``Config::pair_range`` holds a pair force's reach, measured by ``PairRange::measure`` as the dimer separation past which energy and force are exactly zero. When the reach is shorter than the container's diameter, a hop moves every part of the trial back within reach of the largest part instead of into the container sphere. It is unset on every preset, so Lennard-Jones, Morse and every potential without a cutoff search as before.
- ``Config::with_dual_orbit_core`` and the ``Config::for_cluster_dual_core`` preset complete each new basin on two cores and offer the lower quench (``OrbitCore::Both``).
  One core is a shell core about a weighted centre, after the ``SYMMETRY`` routine of the Cambridge global minimisation program (GMIN), and the other is the fraction core.
  They also restart a chain from a random cluster after 4000 calls without a new best.
  Both are opt-in.
  The fraction core is left out of the resolved JSON, so ``for_cluster``, ``recommended`` and every other preset resolve to the same configuration as before.
- ``LocalStep::Auto`` times the opening Cartesian quench of a molecular search per potential call and one TRIC step outside the potential, and quenches with TRIC from then on only when the call costs more.
  ``Config::recommended_molecular`` sets it, so a cheap force field keeps L-BFGS and an electronic-structure gradient gets TRIC; its resolved digest changes.
  ``cluster_search(local_step=None)`` keeps the preset's quench, accepts ``"auto"``, and reports the quench in force and the two timings.
- ``cluster_hopping::Config::for_tip4p`` and the presets built on it add a third move arm, ``rcycle``.
  It reverses a directed hydrogen-bond cycle.
  It borrows the loop move for proton arrangements in ice.
  It has no proposal ratio, so it is a minimiser's move.
  ``MoveLibrary::RigidBody`` turns it on and off with ``reverse_cycles``.
- ``cluster_search::search_from_with_history`` reports every certified quench to a minimum history.
  Chains with hooks over one history share minimum identity and visit counts.
  ``cluster_hopping::run_with_history`` is the matching walk without checkpoints.
- ``cluster_search::settle`` descends a minimum past ``Config::record_gradient`` on the caller's ledger.
  It returns the lowest evaluated point whose gradient passes ``Config::record_gradient``.
  A caller that reports energies can use calls kept back from the search to settle the best minimum.
- ``conformer_search`` takes ``--arm communicating``, which lays the molecular communicating overlay of ``configure_water_arm`` over the preset.
  ``--superbasin on`` turns on the superbasin report and escape, and each chain prints its superbasin census.
  The run header prints the overlay and superbasin settings in force.
- ``examples/h2h_seed`` runs one seed of the ABCluster head-to-head from its recorded start.
  It writes the trace of lowest energies and the lowest geometry.

### Developer

- ``lj_causal_runner`` no longer fails on a checkout the causal runner refuses
  to seal. Before it runs the script, the test applies the script's own
  ``git diff --quiet HEAD --`` check. On a tree whose tracked files differ from
  HEAD, or on a directory that is not a git checkout, it prints a warning naming
  the reason and returns. On a clean commit it runs as before.


- A half turn composed on the TIP4P Rodrigues chart stays on its own axis.
  The composition helper is what a rigid orientation step calls, and it
  lives with the potential so the hop and the energy share one product.
  The C header and the Python bindings are unchanged.
- Coordinate-length checks on the GMIN TIP4P helpers use
  ``is_multiple_of``. The C header and the Python bindings are unchanged.
- The stock binary and rigid helpers compile under the current clippy
  denies. Species and diameter lists use ``repeat_n``. The rigid move
  list is returned directly, and the wide-exchange guard is one
  condition. Behaviour is unchanged. The C header and the Python
  bindings are unchanged.
- The normal-quantile table and the format strings that name their
  values satisfy clippy's deny set. The quantile values are unchanged.
  The TIP4P profile walks the sites it indexes. The C header and the
  Python bindings are unchanged.
- ``examples/globalopt_profile.rs`` profiles the cluster presets on optbench
  archive starts under harness-style counting, and
  ``scripts/optbench/anneal_globalopt.py`` scores them through optbench's
  lane-B harness with native kernels checked against optbench's own.
- The ``PR title`` workflow runs ``cog verify`` on the title of each open pull request.
  GitHub names the squash of a multi-commit pull request after its title.
  A title that breaks the commit convention now fails before the merge.
  The check reruns on every push to the pull request and on every edit of its title.
  ``a_rigid_chain_has_no_restart_among_its_stall_arms`` turns ``restart_on_stall`` on in its own configuration.
  The recommended preset leaves it off.
  A rigid chain still drops the restart from its stall arms.
  ``two_unreached_references_give_one_water_trajectory`` turns off the cycle reversal of ``Config::for_tip4p``.
  Its chain then moves by translation and rotation alone and stalls inside the budget, as the test expects.
  The reached-reference test keeps the full preset.
- The heavy-atom root-mean-square deviation of the ``conformer_search`` example satisfies the deny set of clippy 1.88.
  Its values are unchanged.
- ``examples/conformer_cost.sh`` reruns the two peptide cost runs of the ``conformer_search`` benchmark.
  Its start is ``examples/fixtures/ac-ala3-nhme-s9743.xyz``.

### Changed

- The package version is ``[workspace.package].version`` in the workspace
  ``Cargo.toml``. Member crates inherit that field.
  Cog (https://nedbatchelder.com/code/cog/) generates the copies from that
  field.
  Those copies are the Python, Pixi, Meson, citation, Zenodo, README and C
  header files.
  CMake, Sphinx and the compiled libraries read the same field when they
  configure or compile.
  Towncrier (https://towncrier.readthedocs.io/en/stable/) reads it when
  assembling the changelog.
  A release bump edits that one line, runs cog, then builds the news
  fragments.
  Meson and CMake had stayed at 0.5.0.
- ``Config::for_cluster`` sets ``Config::orbit_core`` to ``OrbitCore::Both(ShellCore::scaled(length_scale))``.
  Each orbit completion then relaxes a candidate from the shell core and one from the fraction core and offers the lower.
  The setting carries over to every caller built on ``for_cluster``, such as ``packing_superbasin``.
  ``recommended``, ``communicating`` and ``derived`` keep the fraction core.
  ``for_cluster`` is not the base of the presets for the four-point transferable intermolecular potential (TIP4P) water model.


- The Pt(111) heptamer dimer stops translation on the maximum force
  component. ``rgsaddle`` 0.3.0 has no force-gate field on
  ``MinModeConfig``.

- ``Plan::start`` is ``StartRule::PresetSphere`` or ``StartRule::Density``.
  The default is the preset sphere of ``Config::recommended``, radius
  ``0.9 * L0 * N^(1/3)`` with ``L0`` the preset length scale. A fresh
  trial used to be ``random_cluster`` at density 0.7; that draw is
  ``StartRule::Density(0.7)``. The serial arm at seed ``s`` quenches to
  the same first energy, bit for bit, as the recommended chain at that
  seed. Changing the default does change existing output. The 13-atom
  ensemble tests still pass and still finish on the icosahedron, but
  the best-energy bits and the trace are not the density-0.7 values.
  ``lj_lattice_ensemble`` prints different energies unless ``DENSITY``
  is set, which selects ``StartRule::Density``.
- ``Lattice::for_pair`` sets bond, hollow, site, clearance and merge
  distances to 1.2, 1.47, 1, 0.85 and 0.25 times ``PairKind::r_min``.
  ``interior_coordination`` stays a field. ``Lattice::default`` is
  ``for_pair(LennardJones)`` and matches the previous hard-coded well
  bit for bit. ``lattice_ensemble::run`` takes that pair kind.
- The optional ``rgsaddle`` feature is off by default. It compiles
  minimum-saddle-minimum sessions and stationary-index checks. It
  compiles the constant-energy (NVE) minima-hopping escape and the
  dense symmetric eigensolve for a connected landscape split. A default
  build omits those paths. Connected spectral splits return
  ``GraphError::FeatureDisabled``. Saddle sessions and stationary-index
  checks return ``PesExplorationError::SaddleUnavailable``. An NVE
  escape returns ``NveError::FeatureDisabled``. ``md_escape`` and the
  binary wide-diameter-ratio escape stop the run and set
  ``Outcome::nve_unavailable``. ``IrcKind`` and ``NveError`` each have
  one definition. ``python`` and ``bank-rpc`` enable the feature.
  PyPI wheels and in-repo feature builds keep the sessions. The
  feature compiles rgsaddle 0.3.0 from crates.io against rgmin 0.5.0.
  ``rgsaddle``, ``python``, and ``bank-rpc`` build from crates.io.
  The lockfile records rgmin 0.5.0, rgsaddle 0.3.0, eindir-core 0.6.0,
  and linkcell 0.3.11. The activation relaxation leaves ``ftol_rel`` and
  ``noise_floor`` unset.
- ``nve_escape`` and ``nve_escape_seeded`` return ``NveError``.
  ``GraphError::FeatureDisabled``,
  ``PesExplorationError::SaddleUnavailable``, and
  ``NveError::FeatureDisabled`` are new. ``Outcome``, ``ArchiveOutcome``,
  ``CommittorOutcome``, ``BankOutcome``, and ``StockSearch`` gain
  ``nve_unavailable``.
- The cluster hop's energy screen credits each trial with the descent its
  screening pass leaves undone, the upper decile of screened minus full over the
  last 256 full relaxations, and relaxes every eighth refusal in full so the
  estimate also samples the trials it refuses (``Config::calibrated_screen``).
  A full relaxation that ends on its step cap below the incumbent is continued
  until it stops descending (``Config::finish_improving``). Both are on in
  every preset. ``Config.calibrated_screen`` and ``Config.finish_improving``
  read the two flags from Python. On 256 TIP4P10 archive starts at
  development seeds and 1e6 force calls, PAR-2 went from 78681 to 15870 on
  ``Config::for_tip4p`` and from 92738 to 16369 on
  ``Config::communicating_tip4p``.
- The cluster-search quench stops at ``Config::record_gradient``, the gradient
  at which a minimum is recordable. The stop sits above rgmin's 1e-6.
  On 32 LJ38 archive starts at development seeds the communicating preset's
  PAR-2 fell from 5792 to 4269 force calls and its median from 5726 to 3253.
- ``Config::recommended`` completes the core's orbit on every new basin and,
  below 98 points, draws between the plain and the two-phase relative 0.7
  surface, the rule ``Config::communicating`` already used. On optbench archive
  starts at development seeds the preset went from a median 1.4e5 force calls
  on 32 LJ38 starts to 4.9e3, and from 2 to 16 of 16 LJ75 starts solved in 1e6.
- ``cluster_search`` keeps both chart keyword sets on one call. ``species``,
  ``sigmas``, ``rigid``, ``layout`` and ``target`` select a stock preset and
  then a binary or rigid chart. ``water_sites`` selects the TIP4P presets and
  a caller body frame. The two sets exclude each other. A callback that raises
  ``KeyboardInterrupt`` still stops the run. The C header is unchanged.
- The manifest resolves rgmin 0.5.0 and rgsaddle 0.3.0 from crates.io. linkcell stays 0.3.11.
  The activation relaxation leaves the relative tolerance and the noise floor unset.
- Cluster searches reuse pure structural descriptors, avoid stable-sort scratch allocation, build open neighbour rows from one distance calculation per pair, and share TIP4P rotation work while preserving seeded output bit for bit.
- Dense assignments of 98 points or more are solved by successive shortest paths.
  The continuous-symmetry projection skips the matching for the identity operation.
  Smaller assignments keep the Kuhn-Munkres solver, so searches below 98 atoms follow the same trajectories as before.
  From 98 atoms the solver finds a matching of the same minimum cost but can pick another among equal optima.
  Seeded trajectories from 98 atoms therefore change.
  On one thread, a 2e5-call search of the 98-atom Lennard-Jones cluster takes 15.7 to 18.3 s in place of 34.7 to 39.7 s.
- ``Config::recommended`` no longer sets ``restart_on_stall``.
  ``Config::derived`` and the binary Lennard-Jones and rigid-water stock presets inherit the change.
  In those presets the random stall restart was never drawn.
  The climb on each 5000-call plateau resets the count of quiet hops that the stall arms wait for.
  Seeded searches follow the same trajectories as before, and the resolved configuration digest changes.
  A caller that turns ``escape_on_stall`` off on these presets no longer gets a random redraw every ``restart_patience`` calls.
- ``Config::recommended`` lets a full quench run 1000 steps instead of 200.
  At 200 steps, at least 27 per cent of the full quenches of LJ98 runs ended above the record gradient.
  Those quenches could not be recorded, and the chain accepted on their energies.
  On LJ98 seeds 0 to 63 at 2e6 force calls, 61 of 64 runs reach the Leary tetrahedron against 53 of 64.
  All 64 runs reach the LJ55 target. The median number of calls rises from 6603 to 10200.5.
  The interquartile ranges are 3344 to 16285.25 and 4292.5 to 19646.75, respectively.
  The Bayes threshold of ``Config::recommended`` keeps its 200-step value, ``7/15``, and ``Config::derived`` recomputes it to ``39/79``.
  The resolved digests of both presets change, and so do their search results.

### Fixed

- ``LocalStep::Auto`` times one TRIC step as the least of three probes. The call side is already a mean over at least three charged calls. One cold wall-clock sample could make a slow gradient look cheaper than the step and keep L-BFGS.
- Acklam's inverse-normal coefficients keep an allow for the published digits. The TIP4P profile keeps its index loops. The cutoff test names the fractional wrap inside its format string.
- An orbit-completion quench that lowers the incumbent is an encounter. The charged count on that row is the ledger's spent when the incumbent was stored. A first-encounter hit reads that count.
- The Python ``cluster_archive_search`` relaxes with
  ``cluster_search::warm_relax``, the closure ``cluster_search::search``
  uses. Its quench now reads the preset's surfaces, stops at
  ``record_gradient``, and screens with the predictor. It ran a bare L-BFGS
  to a 1e-6 gradient on the plain surface before. ``warm_relax`` is public,
  so a driver that calls the chain itself can take the same relaxation.
- The icosahedral contact test bonds the first shell at the preset's own length.
  ``ih_dominated`` and the 555, 421 and 422 class masses use ``contact_cutoff(spec)``.
  That cutoff is 1.35 at the default ``SoapSpec`` and scales with its cutoff.
  The cluster hop passes ``SoapSpec::at_length(length_scale)`` at every call.
  A Sutton-Chen cluster in Cambridge units has nearest neighbours near 0.71.
  There the fixed 1.35 also bonded the second shell, and an icosahedron read no 555 pairs.
  Lennard-Jones runs at length one are unchanged.
- The quickstart now opens with a first `global_optimize` run, showing one budget, where it went, a repeat with the same seed, a gradient and a known start.
  Its `run_ensemble` example passes an objective that returns one value per chain, which the ensemble requires.
  The pixi and maturin builds moved to the install how-to, and the pixi steps now build the package before importing it.
- When the chain is stuck, an orbit completion now faces the biased Metropolis test that a hop faces if it ends in the deposited basin of the lowest structure seen, so the deposits can refuse it.
  Before, it was accepted on raw energy alone and returned the walk to the shelf it was stuck on.
  Any other completion still faces the raw energy test.
  On Sutton-Chen arm 3 (seeds 14100 to 14115, 2e6 potential evaluations), hits rose from 2/16 to 4/16 on 12-6 N=73, from 5/16 to 7/16 on 12-6 N=63, from 9/16 to 11/16 on 9-6 N=61, from 15/16 to 16/16 on 9-6 N=43 and from 14/16 to 15/16 on 9-6 N=78.
  Every Lennard-Jones 38 seed reports the same calls and energy as before on the recommended preset and on the Smooth Overlap of Atomic Positions (SOAP) preset (72 seeds, 4e5 evaluations).
  The biased test now takes the energy difference before adding the deposits.
- ``Config::recommended_with_scales`` builds the recommended preset in a pair potential's own length.
  ``PairKind::length_scale`` gives that length, ``r_min / 2^(1/6)``.
  A Morse cluster on reduced units had every length in the preset 12% too wide, including its step and coordination shells.
  The two-phase surface penalty scales with them.
  ``Config::recommended`` and every other preset are unchanged.
  ``examples/morse_table.rs`` scores Morse clusters against the Cambridge table.
- ``Tip4pCluster`` uses the TIP4P parameters the Cambridge Cluster Database minima were computed with: the oxygen well depth is ``C6^2 / 4 C12`` from Jorgensen's coefficients instead of the rounded 0.6485 kJ/mol, and the Coulomb prefactor is GMIN's 1389.354848.
  The rounded depth left every minimum about 1.3e-3 kJ/mol per molecule above the database, so 15 and 20 molecule runs on this objective could not reach the published energies.
  ``ccd_tip4p_minimum`` lists the database energies for 2 to 21 molecules at full precision; ``wales_hodges_minimum`` now returns the same values, which adds the missing 15-molecule entry and replaces the two-decimal values for 8, 12, 20 and 21 molecules, which sat up to 2.57e-3 kJ/mol (N = 21) below the database energies.
- ``WATER_POLISH_EXTERNAL=1`` runs the Euclidean answer polish only when the search geometry is outside the IRA gate, and stops that polish at the first accepted iterate inside the gate. CREST ``--opt extreme`` runs only on that outside path. Unset, ``answer_gradient`` stays zero and the reported geometry is unchanged.
- ``WATER_POLISH_EXTERNAL=1`` stops the Euclidean polish after CREST at the first accepted iterate inside the IRA gate and keeps the lowest-energy geometry that is already inside that gate. A polish that starts inside the gate cannot report a geometry outside it.
- ``WarmLbfgs`` backtracks from an evaluation answered with a non-finite
  value or gradient, and a refused start ends only that relaxation, at
  ``+inf``. ``rgmin`` 0.5.0's line search doubled the step on a NaN value,
  and a NaN gradient at the start became a NaN direction, so one refused SCF
  sent the engine geometries far out and then NaN coordinates.
  ``RelaxStats::refused`` counts the refusals.
- ``paper_controls`` runs every arm but ``population`` through
  ``cluster_search``. The control arms had their own closure: a bare L-BFGS
  to a 1e-6 gradient on the plain surface, a start in the preset sphere, and
  no stop at the reference. ``recommended`` on LJ75 therefore ignored the
  preset's surfaces and spent far more calls than ``cluster_search::search``
  on the same seed. A system with a reference now stops at the reference
  plus ``HIT``, and ``force_to_hit`` is the charged count at that stop. The
  example's unit tests run under ``cargo test``, and one checks that the
  ``recommended`` and ``derived`` arms match ``cluster_search::search`` on
  LJ75 seeds 2000 to 2003 in best energy bits and charged calls.
- ``ttt_lj38`` and the ``serial`` and ``indep`` arms of
  ``lj_lattice_ensemble`` run ``cluster_search``, so they walk the preset
  ``Config::recommended`` names, surfaces included. ``lj_lattice_ensemble``
  no longer replays ``lj_ensemble_splice`` chains bit for bit, and those arms
  print different energies and first hits.
- ``water_tip4p`` relaxes with ``cluster_search::warm_relax`` on
  ``Config::for_tip4p`` and folds the rotation vectors after it. The descent
  stops at ``record_gradient`` and each full quench ends with the charged
  convergence check, as in ``cluster_search::search_from``. It descended to
  a 1e-6 gradient before, so its hops and first hits move.



- A declared group that has lost a bond is not evaluated. The line search
  receives an uphill step back toward the last finite geometry, so a descent
  that already has a finite start does not end there when the first trial
  stretches a bond. The refusal is not charged.
- The sdist includes ``vendor/metatensor-sys``, ``vendor/nng`` and
  ``vendor/nng-sys``. The root manifest names the first as a
  ``[patch.crates-io]`` target and ``vendor/nng`` as an optional path
  dependency, and the sdist was packing neither, so ``cargo metadata``
  failed on ``pip install``.
- The published ``anneal-core`` crate does not depend on ``rgpot-pair``.
  Free-cluster kernels are installed at run time through
  ``install_cluster_kernels``. Without them, Lennard-Jones and Morse use
  the pair loop and Gupta refuses. The wheel crate installs the kernels
  before it registers ``anneal._core``.
- A labelled motif reseed is charged for every probe call, and the probe
  stops at the calls the chain has left.
- With the ``rgsaddle`` feature, the labelled binary-core probe takes half
  of the calls the chain has left. A default build still offers the probe
  the whole remainder.
- ``Config::recommended`` keeps ``MoveLibrary::LeanBurst`` at every size.
  A reseed library that grows named face-centred, hexagonal, icosahedral
  and simple cubic templates was installed at 38 atoms only. Those
  templates are the truncated octahedron at that size, and at 75 and 98
  atoms the published minima are not those packings, so the library is
  not part of the preset. A stall takes the recorded basin trail, the
  climb, and the restart. ``for_cluster`` turns the Bayes screen on at
  ``(R-S)/(2R-S)``, which is ``7/15`` at 25 and 200 steps. A call plateau
  with the climb enabled is the directed leave, not a fresh Mackay draw.
  ``paper_controls`` passes the potential gradient, which is what the
  climb reads.
- The LJ75 Mackay opening is read in the deposited fixture's atom order.
  Sorted distance signatures put a search minimum at that geometry back
  into that order before the fivefold residual, which otherwise follows
  storage order and misses the axis at length 0.9018. The quench is
  adopted only when the current energy is the shelf and the gap above it
  sits in ``(1.02, 1.12)``. The climb stays the gate, so ``for_cluster``
  does not take the opening.
- The seam restart banks a structure only when it is within two epsilon
  of the previous floor and its icosahedral template share is strictly
  below that floor. A DECAF gap and an energy doorway are not the
  broadcast. ``communicating`` leaves ``restart_on_stall`` off.
- The census IPC address, the q-Gaussian bound check, the q-Gaussian
  error, and the MD work directory name the values they test. The address,
  the accepted ``(q_v, q_a)`` interval, the error text, and the directory
  name are unchanged.
- ``rgpot-ex`` links one ``eindir_abi_stamp_t``. ``rgpot-core`` is crates.io
  3.5.1, which depends on ``eindir-core`` 0.6.0, the same crate the rest of
  the workspace uses. The git pin at 3.0.2 compiled a second eindir, and
  packaging rewrote that pin to registry 3.0.2, which depends on
  ``eindir-core`` 0.5.2.
- The certified-constructor UI tests record the current compiler wording.
  Each uncertified combination still fails to compile: an acceptance rule
  is not a certified acceptance, a downstream crate cannot implement the
  sealed acceptance trait, and a full-space move is not certified for a
  box. The UI build repeats the path patches the parent resolve used, so
  the check runs offline.
- The Rust API page is generated again. ``sphinx-rustdocgen`` 1.3.0 joined
  a ``#[path]`` module onto the file that declared it, then failed to read
  that path. The docs build installs 1.3.0 with that join made from the
  file's directory. Generated pages join a wrapped code span onto one line,
  keep a literal closed when a word follows it, and escape LaTeX bars.
  The cluster-search title line matches the title. The method catalog, the
  composition walk, the communication and regime notes, and the box
  Langevin escape are in the contents. The eindir inventory is no longer
  fetched at build time.
- Water isomer names use species-aware IRA. The gate is half the
  minimum gap between distinct deposited references and is computed
  before any seed. A dissociated monomer is unassigned. Search
  geometries and deposited GOFEE geometries use that same classifier.
  The Kabsch helper is not the label. A build without the ``ira``
  feature leaves the gate unset instead of substituting that helper.
- A search whose first quench is not finite returns
  ``SearchError::NoFiniteStart`` instead of continuing from that value.
  The ledger redraws a start, up to ``DEFAULT_START_ATTEMPTS`` (8), and
  records each redraw. A finite first quench is unchanged. A caller stop
  during that opening quench returns the outcome recorded so far.
- Slab hop groups use a species-pair cutoff. Cu-Cu is 2.36 angstrom,
  above the Cu2 bond length 2.21927(3) angstrom (Ram, Jarman and
  Bernath, J. Mol. Spectrosc. 156, 468, 1992,
  doi:10.1016/0022-2852(92)90247-L) and below the 2.5 angstrom fixture
  contact. Other metal pairs use the unscaled Cordero sum, so Pt at
  2.77 angstrom stays separate and a shorter metal dimer stays one
  body. Light pairs stay at 1.25 times the Cordero sum, which bonds H2.
  A rule that never bonds two radii of at least 1 angstrom splits that
  Cu2 bond, so it is not used.
- An in-process census cohort dials neighbours only after every publisher
  is bound. A dial that landed on a port reservation completed the TCP
  handshake there and waited for a protocol header the reservation never
  sends. That wait is ten seconds. Closing the reservation on macOS leaves
  the unaccepted connection open. A five second connectivity check then
  expired with replicas missing.
- Search drivers return as soon as the caller stops evaluation and keep the
  best state found. They no longer spend the rest of the budget after the
  potential stops answering. A ledger slice keeps the caller's stop flag.
  ``ANNEAL_STOPPED`` from a C callback ends
  ``anneal_box_minimize`` the same way and writes the best point. A flag
  that stays down leaves the force-call count unchanged. Stock binary
  Lennard-Jones and rigid TIP4P searches, including a batch of them, return
  on that stop. So does ``cluster_search`` on a binary chart, a rigid chart,
  or a water-site chart.
- Stopping a catalog coordinator closes its listen socket before stop
  returns, so a new coordinator can bind that same address. The thread
  that owned the listener kept running after stop, and the listen fd
  was closed only after stop had already returned, so a restart on that
  port failed with the address already in use.
- The JCC LJ causal pair runner runs under bash 3.2, the bash GitHub puts
  on macOS images. Protocol values are assignment exports. Replica indexes
  use a shell loop. The dynamic-loader check runs where ``ldd`` is present.
  Run artifacts are sealed with a portable read loop and a plain ``sort``.
- The cargo-c install places ``dlpack/dlpack.h`` (DLPack 1.3, the header
  ``dlpk`` 0.1.5 was translated from) beside ``anneal-core.h``. The C header
  includes that file. ``pkg-config --cflags anneal-core`` compiles a
  consumer, including ``DLManagedTensorVersioned``. Meson and CMake install
  the same header.
- Two-choice restarts read the occupied state a peer published at the
  same checkpoint. A peer that has already finished contributes the last
  state it published. The mailbox returned the scheduler's stored state.
  An empty store made one run restart from a different state than its pair.
  A private repeat then disagreed by a hop, 1250 against 1251.
- ``cluster_search`` ends at its next evaluation when a callback raises a
  ``BaseException`` outside ``Exception``, such as ``KeyboardInterrupt``,
  and re-raises it. ``Ledger::with_stop`` closes a ledger on a caller-owned
  flag.
- Common neighbour analysis returns on a compressed, unrelaxed structure.
  A bonded pair with more than ``TRAIL_BOND_CAP`` (twelve) bonds among its common neighbours is reported as ``(r, s, 0)`` without tracing its trail, so ``cna``, the per-point triplet fractions and ``ih_dominated`` no longer run without end on such input.
  Relaxed clusters never reach the cap and are unchanged.
- The Thomson cover reuses its Gauss-Seidel work arrays.
  The point set is unchanged.
- The hexamer force call no longer copies a contiguous geometry, allocates an idle OH-wall gradient, or allocates a new xTB force buffer.
- A hop cap set with ``max_hops`` now bounds every hop a cluster hopping run takes.
  A first-stage rejection under delayed acceptance, a symmetrisation or stall move after the last allowed quench, and each growth and activation inside a climb no longer take a hop past it.
  A cap of zero takes no hop.
  Runs that never reach their cap are unchanged.
- The hexamer assignment reads the isomer name before moving it, so the IRA feature build can use that path.
- A stalled icosahedral search no longer opens a fivefold axis.
  It grows close-packed and pentagonal lattice orders from its own stream, and keeps a bank of minima separated by common-neighbour fractions so a lower minimum of another packing is not discarded.
  The chain takes a grown quench only when it deepens the incumbent.
  A face-centred-cubic plateau does not take either step.
- A cluster search records each quench boundary, including the validation gradient when the descent converged, so a Good-Turing checkpoint can see the minima it is meant to count.
- A closed-shell SOAP hop reads the power spectrum before its position gradients.
  The packing kick's random draws still happen, so the proposal matches the gradient path.
- A SOAP power spectrum reuses per-centre rows when every neighbour inside the cutoff is unchanged.
- SOAP power-spectrum blocks are read in place when the array is already in logical order.
- The 96 by 54 Thomson cover used for a water hexamer is the stored point set.
  Other sizes still relax.
- A structural witness merges near-duplicate minima that the census radius splits, and the Good-Turing stop waits until that witnessed target is found with the production confidence rule.
- A witnessed target is found with confidence when the Esty unseen-mass bound sits under the production ceiling.
  The anonymous visit floor is unchanged.
- An opt-in witnessed stop uses a one-third unseen-mass ceiling, so a clean tripleton can retire.
  The default ceiling stays one fifth.
- A cluster-search quench no longer pays twice for one point.
  The record check reuses the descent's last evaluation, and a descent that starts where the last one ended reuses that one too.
  A record polish is now a descent to the solver's default tolerance rather than to ``Config::record_gradient``, so the best a run reports is settled.
  ``Config::polish_records`` sets the length of the polish, and zero turns it off.
- A molecular hop now proposes a geometry the 0.35 Å overlap rule accepts.
  A refused geometry is counted apart from the energy calls and is not charged.
  The recorded best stays a quench that met the preset gradient tolerance.
- A molecular search no longer refuses an aromatic, carbonyl or triple bond as an overlap: the bonded call floor is 0.70 of the single-bond covalent sum, down from 0.95.
- A non-finite evaluation no longer becomes the recorded cluster-search best.
  The line search now shortens a failed call as an uphill step, so a finite quench stays eligible and keeps its geometry.
  The xtb coupling refuses a pair closer than 0.35 Å before the Self-Consistent Charge (SCC) cycle starts, and an SCC abort stays in the child process.
- A stalled rigid chain no longer reads the run target or draws a new cluster.
  The chain keeps the eight lowest distinct minima of its quenched start, accepted quenches and lowest recorded minimum.
  Each stall follows 1000 hops with no new lowest minimum.
  At each stall the walker moves to the lowest kept minimum that is neither its own nor one of the last four stall destinations.
  When no kept minimum qualifies, the walker stays put.
  Two runs now follow one trajectory when their only difference is a target neither reaches.
  The recommended preset no longer puts the random restart among a rigid chain's stall arms.
  On a call plateau a rigid chain draws no fresh cluster even with ``restart_on_stall`` on and ``escape_on_stall`` off.
- A water hop now relaxes once to the record gradient, and a chain more than 0.02 eV above its best minimum proposes the next hop from that minimum.
  The split screen left a GFN2 hexamer hundreds of meV short of its basin, and the walk then spent the 4000-call budget in higher basins.
- An adaptive screen can stop a quench early.
  Its last paid evaluation is now kept, so a descent from that point does not pay for it again.
- Compile-fail checks for sealed components follow the compiler error, so a change in rustc's help layout does not fail the suite.
- The interleaved TIP4P converters keep GMIN's angle-axis vectors as they are: GMIN's ``NTIP`` places sites by the same active map as the rigid chart, and its ``CHECKD`` energy of a converted start is now anneal's.
  ``binary_water_campaign`` reads optbench ``.aa`` starts as GMIN ``coords`` (centres, then angle-axis vectors); ``--legacy-interleaved`` keeps the earlier reading, and ``GminAngleAxisFile::LegacyInterleaved`` loads interleaved files written with negated rotations.
  ``scripts/optbench/anneal_globalopt.py`` opens the archive start GMIN opens.
- The macOS test harness links libpython and does not pass ``-undefined dynamic_lookup``.
  With that flag and no libpython, dyld stops the feature tests before they start because ``_PyBaseObject_Type`` is missing from the flat namespace.
  Maturin still builds the extension with that lookup. The interpreter that imports the extension provides the symbols.
- The water arms now record and quench at ``catalog::molecular::WATER_RECORD_GRADIENT``, the xtb ``vtight`` gradient of 2e-4 Eh/bohr.
  At the molecular preset's 5e-2 eV/Å a recorded energy could sit 0.3 eV above its own minimum, so the GFN2 hexamer search reached the CREST minimum and then ranked a higher basin first.
  The ``gfn2_water_h2h`` comparison now polishes its answer with ``cluster_search::polish_answer`` toward the catalog's GFN2 stationary-point gate, inside the same evaluation budget, so the scored energy is the minimum's and not the quench's.
- Under the molecular move library with species set, the container returns a whole covalent fragment as a rigid body.
  It used to scale each far atom onto the sphere, which shortened the bonds of any molecule wider than that sphere.
- When the two sides of a rotatable bond have the same size, the torsion move turns one that is not a symmetric top, so whether the bond is offered no longer depends on atom order.

### Miscellaneous

- The large-file audit skips the blobs named in ``.github/large-blobs.txt`` and no others. Those objects are already in develop and are over 1 MiB. Any other blob over 1 MiB still fails a push or a pull request. Lint steps after ``cargo fmt`` run unless the job is cancelled, so a red fmt still reports the clippy checks. ``rgsaddle`` has its own clippy step.
- CI runs on pushes to ``develop`` and to ``main``. ``cargo fmt`` checks
  the workspace member. Workspace exclude covers ``nng`` and ``nng-sys``.
  It also covers ``metatensor-sys``. Stable rustfmt formats the workspace
  member. The vendored crates' ``rustfmt.toml`` asks for nightly options.
  The ``ignore`` key is unstable on stable. ``cargo fmt --all`` would still
  walk a path dependency.

## [0.11.1](https://github.com/HaoZeke/anneal/tree/v0.11.1) - 2026-10-11

### Fixed

- The box ensemble drivers keep the callback error record the other
  drivers already keep, and a callback exception ends the call the same
  way.


## [0.11.0](https://github.com/HaoZeke/anneal/tree/v0.11.0) - 2026-10-11

### Deprecated

- The ChemFit bridges still run these calls anneal 0.10.0 took, and give a
  ``FutureWarning`` that says what to pass instead; each will raise in a future
  release. Preset keywords under the portfolio are ignored: ``preset_kwargs`` in
  ``fit_anneal`` and ``run_fitter``, the preset keywords of ``fit_chemfit``, and
  ``preset`` in ``run_benchmark`` and ``run_fitter``. So is a ``fit_chemfit``
  preset keyword of another method, so one set of keywords still sweeps
  ``boltzmann``, ``fast`` and ``gsa``, and a ``run_fitter`` preset of another
  kind than its classical ``method`` (``method="sa"`` runs the preset).
  ``run_benchmark`` runs a preset of another method, or one given with
  ``method="sa"``, as that preset's own method. A numeric string given for a
  parameter value, a bound, ``bound_span``, ``default_span`` or a preset keyword
  a ``fit_chemfit`` method takes, such as a bounds pair PyYAML reads from
  ``[1e-3, 1e1]`` or an item of an object array, is read as a number, with one
  warning per call, and a string parameter comes back as the float it reads as.
  An ``x0`` dict leaf with its parameter's size but another shape is read in C
  order, and one ``x0`` value for the fitter's only parameter fills it where
  ``fitter.bounds`` gives both of its sides and ``low`` and ``high`` are
  omitted. ``fit_chemfit`` reads a fitter's ``initial_parameters`` given as
  ``(key, value)`` pairs, which ChemFit 3.1 keeps as given, as the dict they
  make, whether a list, a tuple, ``d.items()``, a zip or a generator; as in
  0.10.0 they are read once, so a zip or a generator is spent after one fit.
  ``run_benchmark`` drives a fitter that has ``evaluate`` but no ``step``, or
  ``ask`` but no ``tell``, with its ``tell`` or ``step`` as the step notice, or
  with no step notices when it has neither.

### Added

- `tensor_id`: basin identity from a three-body tensor invariant.
  `SortedPairs` identifies a basin by the multiset of pairwise distances, which
  fixes `tr A^2` of the Gaussian kernel `A` and leaves `tr A^3`, the weighted
  triangle sum, free to differ; Bloom's homometric pair `{0,1,4,10,12,17}` and
  `{0,1,8,11,13,17}` share the multiset and are not congruent. `TripletSpectrum`
  appends the spectra of `A` and of the mode-3 contraction
  `M = A .* (A A)` of the triangle tensor `T_ijk = A_ij A_jk A_ik`, both exactly
  invariant to relabelling and to rigid motions, to the sorted distances it
  leaves unchanged. Worst-case separation over all pairs of distinct quenched
  Lennard-Jones minima, in units of the descriptor's own response to a 0.02
  jitter, goes from 0.85 to 1.17 at 38 points and from 0.87 to 1.11 at 55, both
  from below 1 where no merge radius separates the closest pair at all, and the
  homometric pair from exactly 0 to 10.3. At 13 points, where the distance
  descriptor was not failing, it does not move. The cost is 91.1 us at 38 points
  and 1.05 ms at 98, against 2.45 us and 17.8 us for one Lennard-Jones gradient
  of which a hop spends thirty-one, and no potential evaluations at all. The
  Tucker core is not a descriptor: it is invariant only up to a block-orthogonal
  gauge, and the full `N^4` mode spectrum separates no better than the `N^3`
  contraction. ([#tensor_id](https://github.com/HaoZeke/anneal/issues/tensor_id))
- A ``cma`` arm for values-only portfolio runs (``policy="auto"``, no
  ``grad_fn``, no ``noise_sigma``): resumable (mu/mu_w, lambda)-CMA-ES with
  cumulative step-size adaptation, rank-one plus rank-mu covariance updates, and
  BIPOP restarts. Every run is centred on the incumbent, which is ``x0`` until a
  lower point is found; the first run is local, and the first restart after it
  has the default population and a box-wide step size. A run ends once its
  recent best values span less than the portfolio's success threshold in force
  when the arm last took a slice, which ``CmaEs::set_tol_fun_hist`` sets between
  generations (``CmaEs::tol_fun_hist`` reads it). Above 100 dimensions, or when
  the budget is shorter than the covariance's learning horizon, runs keep only
  the diagonal (sep-CMA-ES), so a candidate costs linear time and memory.
  Candidates are mirror-reflected into the box and each one is a single charged
  evaluation.
- A ``qn`` arm for values-only portfolio runs: projected BFGS on
  finite-difference gradients from the incumbent, with a projected backtracking
  line search and stencils that step inward at the bounds. The initial inverse
  Hessian is the box metric ``diag(w^2)``, so sides that span decades descend as
  fast as unit ones. A descent that begins at an incumbent already evaluated,
  ``x0`` included, reuses its value. Forward differences give way to central ones
  when they stall, a converged descent is kicked from the incumbent with draws
  independent of the CMA-ES arm's, and every stencil point and trial is a single
  charged evaluation.
- A rigid Jorgensen TIP4P water objective, with an exponential-map
  rotation chart and a Wales--Hodges translation/rotation move library,
  so water clusters can be searched against the published putative
  minima.
- Added ``from anneal.ase import Anneal``. Same ``run(fmax=...)`` call site
  as ASE ``BFGS`` / ``LBFGS`` / ``FIRE``. Default ``mode="local"`` is a
  quench only. ``mode="search"`` hops from the current geometry
  (``search_from``, length scale from nearest neighbours) then quenches;
  ``mode="auto"`` hops when there are four or more free atoms. Not a local-optimizer rename: hops leave the
  starting basin. Hop ``seed`` and ``budget`` are explicit. Periodic
  cells and cell filters are refused on hop.
- Box-constrained communicating hops share a Euclidean minimum history
  and Goedecker escape feedback. The move is a reflected Gaussian plus
  quench, not a 3N cluster kick.
- Chains share a motif-class table. A chain restarts when its own best
  in the class has not improved for ``CORE_PATIENCE`` charged calls, or
  when a finished trial sits above the class median. The in-process
  cooperative catalog and the Cap'n Proto coordinator expose the same
  ``report`` operation.
- Cu(111) multi-adsorbate fixture: ``scripts/make_cuh2_fcc_slab.py --hydrogens 6``
  writes ``examples/fixtures/cuh2_fcc_slab_h6.con``, a 4x4, 4-layer slab with
  the bottom two layers frozen and six randomly placed hydrogens.
- Dynamic lattice search (``methods::lattice_search``) keeps two readers of a
  pair cluster. One builds hollow sites over the triangles and squares of the
  current structure, grows an interior lattice that carries both stackings of
  every facet, places the surface around the kept interior, and walks
  occupations until no relocation lowers a point. The ``dls`` driver token
  uses it, and the restoration tests cover the LJ98 and LJ104 minima.
  The other is a variant of the dynamic lattice search of Shao, Cheng and Cai,
  J. Comput. Chem. 25, 1693 (2004), doi 10.1002/jcc.20096. Its sites sit at the
  pair-well distance over the cluster's own triangles and are not relaxed;
  every atom with fewer than twelve bonds is movable; one deterministic greedy
  pass weighs the highest-energy movable atoms against all sites; and one
  L-BFGS quench in the step-capped form used by GMIN follows each search. The
  lattice needs a pair potential with one well distance. Every value-and-gradient
  call is charged as one call. Lattice pair terms are charged at their fraction
  of the n(n-1)/2 pairs of a full evaluation and settled in whole calls. Under
  one call per chain can be outstanding at a first hit or at the end of a run,
  while choosing a move costs at most one call. ``examples/lj_lattice_probe.rs``
  reports the cost and end energies of random starts taken down the descent.
- Leave extra starts are SHS downward distortions on the active-volume sphere and farthest-point packing covers.
- Occupancy Leave searches an active volume of packing leftover, several times, and discards unused starts.
- Python ``ensemble_optimize`` is the box search entry: with a
  gradient it hops and quenches; without one it is the values-only
  portfolio. Each Python eval and grad callback spends one ledger unit.
  The design vector is never treated as a point set.
- Reoccupation move inside the chain (``Config::reoccupy`` and
  ``reoccupy_interval``, driver token ``reocc``): every interval of charged
  calls the chain rebuilds its surface on the lattice grown from its interior,
  relaxes it and adopts the result when lower, charging all of the work to the
  ledger. Takes LJ104 from 0 to 23 of 32 seeds and LJ102 from 59 to 117 of 128
  chains at 400k evaluations.
- ``examples/lj_lattice_ensemble.rs`` compares the shared and private lattice
  ensembles with the serial recommended chain and forty independent recommended
  chains at one ensemble force total, on paired seeds and at most the requested
  number of threads. Its recommended arms reproduce ``lj_ensemble_splice`` in
  ``indep`` mode bit for bit.
- ``global_optimize`` and ``global_optimize_objective`` accept ``x0``, a start
  point inside the box that is evaluated first and becomes the first incumbent.
  ``portfolio_optimize_from`` is the Rust entry point. An invalid start raises
  ``ValueError``.
- ``methods::lattice_ensemble`` runs chains that split one force budget and pool
  the minima their lattice descents reach in a bank held apart by a radial
  resemblance cutoff, under the bank rule of conformational space annealing
  (Lee, Scheraga and Rackovsky, J. Comput. Chem. 18, 1222 (1997)) with the
  D_ave/2 merge distance of Lee, Lee and Lee, Phys. Rev. Lett. 91, 080201
  (2003), arXiv cond-mat/0307690. Trials start from random clusters, from members
  with surface atoms moved onto vacant hollows, or from cut-and-splice pairs of
  members (Deaven and Ho, Phys. Rev. Lett. 75, 288 (1995)). A member drawn twenty
  times without improving gives its slot to the next random start that resembles
  no member, so the bank keeps taking in new funnels after its first members stop
  descending. The retirement rule, the radial resemblance key, the held merge
  distance and the counted accounting are this work's. ``Sharing::Private``
  gives each chain its own bank. A one-slot private bank never splices and never
  draws the splice coin, so its random streams part from the shared arm's at the
  first bank draw, if not sooner, and the private ablation removes cross-chain
  splicing together with the exchange of members. Chains advance in synchronous
  generations with parents drawn and offers admitted in chain order, so a run
  replays bit for bit at any thread count.

### Changed

- Central differences in the values-only finite-difference descents (the ``qn``
  arm and the closing polish) adapt their interval to the curvature each stencil
  measures. After the first central stencil at a coordinate, its next interval is
  a tenth of the distance ``|g / c|`` to the minimum of the quadratic through the
  stencil, never above the ``eps^(1/3)`` rule and never below ``eps^(2/3)`` times
  the coordinate's scale or the rounding limit ``sqrt(eps |f| / |c|)``. A failed
  central line search re-differences at the same point when an interval has
  moved by more than a factor of two, at most twice per iterate. Fits whose
  valleys are narrower than the ``eps^(1/3)`` interval, such as
  ``binary_lj_fit``, now descend to the noise floor instead of stalling where the
  stencil straddles the valley.
- In values-only portfolio runs the GSA arm runs one chain from 10 dimensions,
  and below that one for every eight evaluations of its first slice, between two
  and four. The first chain starts at the incumbent, as dual_annealing starts
  from ``x0``, and the others at seeded low-discrepancy points; once another arm
  has lowered the incumbent below every chain, the worst chain goes on from
  there. Chains run quenched, without a local search: each temperature step
  visits every coordinate once, with dual_annealing's visiting distribution
  cooling from box-wide steps to local ones, and keeps only improvements.
  Without a local search, Metropolis moves at dual_annealing's temperatures
  spent most of a short budget uphill, and on separable multimodal objectives
  (shifted Rastrigin, Styblinski-Tang, Levy) a one-coordinate visit drops that
  coordinate into a lower basin where a visit to every coordinate at once almost
  never improves a good point. The DE arm's population starts with the
  incumbent, as SciPy's differential_evolution places ``x0``, and its first slice
  evolves the population once it is seeded.
- In values-only portfolio runs the additive surrogate and the QMC restart arm
  take values in the run's unit, the power of two at or below the success
  threshold, where their temperatures and floors were absolute. The surrogate
  fits values, and sets its temperatures and their floors, in that unit, and the
  restart arm's annealing chains weigh each rise in it against a temperature
  that starts at one, so they all but never take a rise as large as the last
  gain. Multiplying the objective by a power of two now leaves a whole
  values-only run unchanged, short of overflow and underflow, where a run used
  to depart from the unscaled one once the surrogate or the restart arm played.
- In values-only portfolio runs the success threshold, which decides whether the
  opening descent goes on, whether a descent keeps its turn, whether a GSA or
  CMA-ES phase has gained and when a CMA-ES run stops, is ``1e-4 max(g, s)`` in
  place of ``1e-4 max(|f|, 1)``, which turned absolute below ``|f| = 1`` and
  coarsened when a constant was added to the objective. ``g`` is the gain of the
  last slice that lowered the incumbent from below the start's value, and ``s``
  the run's resolution: ``eps |f|`` of the first value the run finds below the
  start's, but never less than the smallest positive normal double, which it is
  until such a value is found (when the start's value is not finite, every
  finite value is below it). Gains are differences of values and a slice from
  the start's value records none, so the start's value sets no threshold, and a
  constant added to the objective changes one only through the resolution of the
  shifted values: the rounding of each gain, and ``s``. ``s`` changes at most
  once and never falls below that positive floor, so a bounded objective still
  allows only a bounded number of successes, as the restart guarantee needs.
  The values-only descent likewise stops on the resolution of its values, an
  iteration that lowers its value by less than ``8 eps`` of it being slow, and
  until a curvature pair scales the inverse Hessian each line search of a
  finite-difference descent starts with a trial whose largest move is 5% of a
  side whatever the gradient's size, where a small gradient used to shorten it.
  Multiplying the objective by a power of two multiplies every threshold
  exactly. Measured over 40 paired seeds against the rules they replaced
  (medians, "A against B" with A's wins/ties/losses, rows named
  ``problem@budget`` from ``x0`` as in the regime notes), the descent's
  resolution test trails a fixed ``1e-12`` tolerance on ``fit6@1000``, -4.78
  against -4.89 (3/20/17) and without ``x0`` -3.334 against -3.334 (1/32/7),
  with its x1e-6 and x2^-20 copies and its +1e2 and x1e-6 controls, on
  ``ellR30@20000`` and ``ellR50@20000``, where five and six seeds stop short of
  0 (0/35/5, 0/34/6), and on the x1e-6 control of ``ellR30@5000`` (1.2e-6
  against 0, 2/19/19). With the tolerance these come level, but the offset
  copies of ``fit6@5000`` fall back, +1e2 to -11.6 against -12.8 (9/9/22),
  +1e4 to -9.33 against -12.6 (0/17/23) and -1e4 to -8.15 against -12.8
  (0/24/16), and ``fit6@5000`` itself is -12.78 against -12.83 (12/10/18); a
  slow test at a fraction of the threshold costs more (``fit6@5000`` -6.79).
  ``ellR30@5000``, 3.4e-8 against 0 (0/19/21), and its x1e-6 and x2^-20 copies
  come level only with the tolerance and the opening without its bar on recent
  gains together (0, 0/38/2). The threshold on the last gain trails
  ``1e-4 max(|f|, s)`` on ``rastR100@20000``, 870 against 833 (4/18/18), and on
  the +1e2 copy of ``levy30@5000``, 6.4e-11 against 4.3e-12 (5/22/13); the
  ``|f|``-scaled threshold brings both level but costs the offset copies: +1e4
  ``rosen10@1000`` is 5.40 against 1.2e-10 (0/0/40), +1e4 ``fit6@1000`` is
  -0.847 against -4.67 (1/0/39) and at 5000 -6.16 against -12.6 (1/1/38), and
  +1e4 ``ellR30@5000`` is 4.4e-3 against 2.9e-4 (0/6/34). Of the 88 offset and
  x1e-6 copies, six trail their rounding-only control at p < 0.05, about as many
  as chance gives and none past a correction for the 88 tests: +1e2
  ``fit6@1000`` (-4.82 against -4.79, 16/0/24), +1e2 ``ackS30@5000`` (1.05e-6
  against 6.9e-7, 11/8/21), +1e4 ``ackley10@5000`` (1.6e-10 against 2.1e-11,
  2/32/6), -1e4 ``ellR30@1000`` (5589 against 5589, 12/0/28) and x1e-6
  ``rosen30`` at 1000 and 5000 (74.1 against 74.1, 12/1/27; 22.1 against 22.0,
  14/0/26). Every x2^-20 copy repeats its plain row run for run.
- Periodic cutoff lists keep every linkcell image inside the cutoff, after
  dividing coordinates and the cell by the descriptor length scale. Where one
  direction is not periodic, the list keeps one shortest image and does not
  wrap that direction. Free-cluster shell counts use that unwrapped cutoff.
- The ChemFit bridges now raise, before ``fitter.init()``, on arguments anneal
  0.10.0 coerced or ignored without a word. A fractional ``budget`` or ``seed``
  raises instead of passing through ``int()`` (a budget of 60.5 ran 60
  evaluations), and a negative seed, or one of ``2**64`` or more, raises
  ``ValueError`` where it raised ``OverflowError`` after ``init``. A string or
  bool ``budget``, ``seed``, ``steps_per_epoch`` or ``tell_every``, a bool
  ``bound_span`` or ``default_span``, and a string one that is not a number,
  raise ``TypeError``, where 0.10.0 passed them through ``int()`` or
  ``float()``, reading ``"60"`` as 60 and ``True`` as 1, or did not read them.
  Each of these settings, and each preset keyword of ``fit_chemfit``, may be a
  ``Decimal`` or a one-element array, read as the number it holds, as 0.10.0's
  ``int()`` and ``float()`` read it; a one-element ``array_api_strict`` array
  with dimensions, which they refused, is read the same way. ``tell_every`` and
  ``steps_per_epoch`` must be positive whole numbers under every method: where
  the method uses one, 0 ran as 1 and 2.5 as 2, and where it does not
  (``tell_every`` under the classical methods, ``steps_per_epoch`` under the
  portfolio), any value ran. ``bound_span`` must be positive and finite beside
  ``low`` and ``high`` too, and ``default_span`` when the fitter bounds every
  parameter, where 0.10.0 did not read them. ``fit_chemfit`` raises
  ``TypeError`` on a keyword no preset takes, such as ``t_inti`` or
  ``tell_evry``, which it ignored, and on a preset keyword of its method that is
  not a number, such as ``True`` or ``"hot"``, which it passed through
  ``float()`` after ``init``. A ``preset_kwargs`` that is not a dict, and a
  ``preset`` that is not ``Boltzmann()``, ``Fast()`` or ``Gsa()``, raise
  ``TypeError`` under the portfolio too. ``run_benchmark`` raises ``ValueError``
  on an unknown method, where it ran the preset it was given or raised
  ``KeyError`` after ``init``. A bounds entry that is not one ``(lower, upper)``
  pair, such as a 3-tuple or a list of three per-element pairs, or that holds a
  non-numeric string, raises in ``fit_chemfit`` and ``chemfit_box``, which
  ignored it in favour of ``default_span``; a two-item list is that pair, each
  side a scalar or an array of the leaf's shape. ``fit_chemfit`` and
  ``chemfit_box`` now read bounds pairs they ignored in favour of
  ``default_span``: one with per-element sides, such as a NumPy array of two
  rows, and a NumPy pair that does not hold numbers, such as
  ``np.array(["0", "0.8"])``, which is read as ``[0, 0.8]`` with the
  ``FutureWarning`` for numeric strings. An entry that is not one pair raises in
  ``run_benchmark``'s context bounds and the ``context_bounds`` of
  ``resolve_bounds`` too, where 0.10.0 fell back to ``fitter.bounds``, and in
  ``bounds_from_fitter``, which returned ``None``. A NumPy pair there is now
  read where 0.10.0 ignored it, and so are bounds held in a mapping other than a
  dict, such as a ``MappingProxyType``, there and in ``fit_anneal`` and
  ``run_fitter``. A parameter that is not finite or holds ``None``, which 0.10.0
  read as NaN, raises in ``ChemFitVector``, in ``fit_chemfit``, whose portfolio
  ignored it, and in ``run_benchmark``, which moved an infinite start to the
  nearer bound and raised on NaN after ``init``. A complex leaf, or a NumPy
  complex number in an object array, raises instead of losing its imaginary
  part. Each ``x0`` dict leaf must have its parameter's size, apart from one
  value for the fitter's only parameter where ``fitter.bounds`` gives both of
  its sides and ``low`` and ``high`` are omitted: 0.10.0 read the leaves flat,
  so leaves of the wrong sizes with the right total moved values across
  parameters (``{"a": 0.3, "b": [0.6, 0.7]}`` started ``a`` at ``[0.3, 0.6]``).
  ``resolve_bounds`` and ``bounds_from_fitter`` raise on an infinite or NaN
  bound, a box too wide for a float, or a lower bound above the upper, and
  ``chemfit_box`` on an infinite bound or a box too wide for a float, where each
  returned the box. ``fit_chemfit`` and ``run_fitter`` now read method names in
  any case, as ``fit_anneal`` and ``run_benchmark`` did.
- With ``policy="auto"``, no ``grad_fn`` and no ``noise_sigma``,
  ``global_optimize`` runs one values-only loop whatever the box width, in place
  of the regime-routed Thompson allocation and its DE/GSA front-load. Without
  ``x0`` it starts from the best of a seeded design of ``dim + 1`` points, so
  seeds vary the start. When the budget lets it converge, five finite-difference
  gradients per coordinate, a descent from the start opens the run and goes on
  while each slice lowers the incumbent by more than the success threshold and
  by more than ``1e-4`` times the largest of the opening's last three gains,
  and while its last four slices have gained more, together, than ``1e-4``
  times its largest gain; the first slice from below the start is held to the
  gain of the slice from the start. Until that descent has
  lowered its own value from below the start's, a slice in which it stalls short
  of convergence, as when its first curvature pair spans a steep wall, or stops
  at the start's value, as behind a sentinel, gives CMA-ES one slice, once, and
  the opening goes on from the incumbent CMA-ES leaves. With less, as for a
  30-dimensional problem under 4650 evaluations, CMA-ES takes one slice from the
  start, the descent keeps the turn until a slice gains less per evaluation than
  the one before, and GSA then keeps it while each of its slices gains at least
  as fast as the descent would have gone on to (its last gain per evaluation
  times the ratio to the one before). Until GSA has played, the descent also
  hands it the turn once fewer than three slices are left beyond the closing
  reserve; if GSA's first slice falls short, the descent keeps the turn until
  the run has used twice the evaluations it had. From there GSA and then CMA-ES
  each keep the turn while they pay: a phase ends once it has gone eight slices
  (or as long as its last such gain took) without lowering the incumbent by
  more than the success threshold and by more than ``1e-4`` times the phase's
  largest gain, GSA's first phase also once its gain per evaluation since it
  began is no more than the descent's last, and a CMA-ES phase that follows it
  without taking the turn likewise from its eighth slice. From its fifth slice
  on, a GSA slice that gains less than an eighth of the phase's best per
  evaluation lends CMA-ES a slice, which takes the turn if it gains faster than
  both that slice and an eighth of the phase's gain per evaluation so far; GSA
  lends no other slice until the run has used twice the evaluations it had, and
  none after a lent slice that gained nothing. A phase CMA-ES took lends GSA a
  slice when its last two slices gain less per evaluation than its lent slice
  had to beat, and hands the turn back if GSA's slice gains faster; the two
  alternate for up to eight phases. If the bar on the first slice from below
  the start ended the opening before the descent converged and GSA's first
  phase ends at its first slice, the descent takes a turn before CMA-ES's
  phase. After an opening the phases, and that turn, stop short of the closing
  reserve plus a slice for each other arm not yet played, counted again at
  every slice, and without one short of a slice for DE while it has not played.
  CMA-ES, the descent, GSA,
  DE, the additive surrogate and the QMC restart arm then each take a turn if
  they have not yet and the budget left holds eight evaluations beyond the
  closing reserve; later rounds pick uniformly with probability ``1/round``,
  otherwise replay an arm whose last turn lowered the incumbent, and otherwise
  draw by discounted Thompson sampling. A turn is one slice, but the descent
  keeps the turn while each slice lowers its value by more than the success
  threshold, until it converges, so a kicked descent, or a long one from a poor
  start, is scored on the basin it reaches. The descent closes the run with a
  reserve of the ten gradients' worth of evaluations a descent needs to converge
  (at most 40% of the budget, and none when that leaves fewer than three
  gradients' worth), going on with its current descent unless another arm has
  lowered the incumbent since it last played, in which case it restarts there.
  A slice is four gradients' worth of evaluations or a 48th of the budget,
  whichever is larger, but at most the geometric mean of the budget and four
  gradients' worth, so past 48 times 48 four-gradient slices the number of
  slices keeps growing with the budget. The floor the restart guarantee needs is
  asymptotic in the budget: the opening, the phases and the descent's turns go
  on only while they lower the incumbent, or the descent's value, by more than
  the success threshold, whose positive floor changes at most once, so on a
  bounded objective they last a number of slices that does not grow with the
  budget, and every arm keeps a uniform share and is pulled infinitely often as
  the budget grows. Measured over 40 paired seeds against the rules they
  replaced (medians, "A against B" with A's wins/ties/losses, rows named
  ``problem@budget`` from ``x0`` as in the regime notes), these rules trail on
  the following rows, and putting a replaced rule back costs the rows named with
  it. The rate hand-over short of the opening budget, against two fixed GSA
  slices after the descent's first: ``ellS30@1000`` 1673 against 711 (7/0/33),
  ``ellS50@5000`` 6.88 against 1.52 (2/0/38), ``ellS100@5000`` 1839 against 1110
  (2/0/38), ``ellS100@20000`` 1.17 against 0.0282 (0/0/40), ``ellR100@20000``
  2.48 against 2.41 (19/0/21), ``rosen100@20000`` 74.9 against 72.0 (17/0/23),
  ``stybR30@1000`` -1057 against -1057 (4/18/18), ``levy100@20000`` 0.0416
  against 1.0e-11 (5/15/20), ``rast100_shift@20000`` 9.95 against 7.96 (9/3/28)
  and ``rastS100@20000`` 10.9 against 7.96 (8/3/29); the two slices back cost
  ``ackS50@5000`` 4.31 against 2.94 and ``ackS100@5000`` 13.2 against 5.94
  (1/0/39 each), ``ellR30@1000`` 12557 against 5589 (3/0/37), ``ellR100@5000``
  20110 against 15750 (5/0/35) and ``rosen100@5000`` 252 against 168 (7/0/33).
  The opening's bar on its recent gains, against an opening that goes on while
  each slice is a success: ``ellS30@5000`` 0.0626 against 0 (0/13/27),
  ``rosen30@5000`` 22.2 against 16.2 (2/1/37) with its copies and controls (22.0
  to 22.5 against 15.9 to 16.7), and the ``ellR30@5000`` controls for +1e2, +1e4
  and -1e4 (2.8e-11, 2.3e-4 and 8.7e-4 against 3.2e-12, 1.4e-5 and 1.2e-5);
  dropping the bar costs ``ackS30@5000`` 3.8e-6 against 6.2e-7 (1/18/21),
  ``levyR30@5000`` 3.51 against 0.544 (5/0/35) and ``levy30@5000`` 7.2e-7
  against 4.5e-10 (6/17/17). ``ellR30@5000``, 3.4e-8 against 0 (0/19/21), and
  its x1e-6 and x2^-20 copies come level only with both the opening without its
  bar and the descent's ``1e-12`` tolerance (0, 0/38/2), at the costs of each.
  Lending from a GSA phase's fifth slice: ``mich10@5000`` -9.655 against -9.66
  (3/28/9, p 0.021), which no tried rule brings level without putting other rows
  behind: lending from any slow slice puts ``mich10@5000`` without ``x0``,
  ``rast10_shift@1000`` and ``styb10_45@1000`` without ``x0`` behind, from the
  fourth slice ``rast10_fixed@1000`` and ``schwefel10_cec@1000``, a lent slice
  held to a quarter of the phase's pace ``ackley10@1000`` (1.16 against 0.0694),
  and ending a phase CMA-ES took once its slices slow ``ackS30@5000``. With
  phases that keep the turn while they still find lower basins, the fifth-slice
  lend also costs ``ackS30@20000``, 8.6e-7 against 6.3e-7 (12/1/27, p 0.048),
  and ``ackley10@5000`` without ``x0``, 4.1e-11 against 3.2e-11 (6/23/11), with
  its -1e4 copy and two controls. Rotated ellipsoids short of the opening budget
  trail an earlier form of the loop: ``ellR50@1000`` 1.38e5 against 4.79e4,
  ``ellR50@5000`` 37.7 against 9.20, ``ellR100@20000`` 2.48 against 0.633 and
  ``ellR30@1000`` 5589 against 2987; letting the descent keep the turn while it
  pays brings ``ellR50@5000`` to 17.4 and ``ellR100@20000`` to 0.890 but costs
  ``ellR30@1000`` (20880), ``ellR100@5000`` (41370), ``ackS50@5000`` (3.26),
  ``ackS100@5000`` (9.86), ``levy100@5000``, ``rosen50@5000`` and
  ``stybS100@5000``. Against 0.10.0 the loop trails on rotated Rastrigin and
  Levy: ``rastR30@1000`` 281 against 173 (3/0/37), ``rastR50@5000`` 427 against
  296 (1/0/39), ``rastR100@5000`` 893 against 650 (9/0/31), ``rastR100@20000``
  870 against 470 (1/0/39), ``levyR50@5000`` 98.8 against 69.8 (8/0/32) and
  ``levyR100@20000`` 203 against 108 (0/0/40); the diffusion population in DE's
  place and a rotation-invariant DE leave each of them behind, and CMA-ES
  restarting each phase with four times its population brings ``rastR50@5000``
  level (313) and ``rastR100@20000`` to 749 but costs ``ackS30@5000`` (2.01
  against 6.2e-7).
- ``run_fitter`` now runs the ``preset`` it is given and passes ``x0``,
  ``low``, ``high``, ``bound_span``, ``steps_per_epoch`` and
  ``preset_kwargs`` on to ``fit_anneal``. anneal 0.10.0 dropped them all, so
  the same call can give a different fit: ``method="sa"`` with
  ``preset=Fast()`` runs Fast where 0.10.0 ran Boltzmann, a classical
  ``method`` runs a preset of its own kind, and ``x0``, ``low`` and ``high``
  set the start and the box. A forwarded value that ``fit_anneal`` refuses
  raises, and any other keyword, such as ``n_epochs`` or ``tell_every``,
  raises a ``TypeError`` that names ``run_fitter``.

### Fixed

- Continuous population search does not round candidates to absolute integers
  or select integer-neighborhood jumps. Its scalar refinement uses box-relative
  opposition and continuous axial and diffusion moves, without a caller gradient.
- Occupancy ArchiveHole aims in the landfold book and quenches on a compacted surface, then names the landing by landfold.
- Occupancy Leave is a catalog draw or a walk. It is not a covering or a min-mode climb of the occupied structure.
- Scalar portfolio warmup reserves exploration work for untried active arms
  before applying preferred slice sizes. Enlarged slices cannot consume those
  shares or the protected scalar-refinement reserve.
- The ChemFit bridges ``fit_anneal``, ``fit_chemfit``, ``run_benchmark`` and
  ``run_fitter`` drive ``evaluate`` / ``step`` when the fitter has them and
  ``ask`` / ``tell`` otherwise, and refuse a fitter with neither pair before
  ``init``; only ``run_benchmark`` still drives ``evaluate`` or ``ask`` without
  its partner, with a ``FutureWarning``. On current ChemFit, ``fit_anneal``,
  ``fit_chemfit`` and ``run_fitter`` called the missing ``ask``, scored every
  candidate as ``+inf`` with the ``AttributeError`` swallowed, and handed
  ``finish`` a point that was never evaluated. The first exception the fitter
  raises, or a loss that is not one real number, now ends the fit: the fitter is
  not called again, ``finish`` is skipped, and the exception reaches the caller.
  anneal 0.10.0 read a numeric string, a bool or the real part of a NumPy
  complex number as the loss, and scored a loss it could not read, such as an
  array of two values, as the worst value. Every bridge reads a ``Decimal`` loss
  as its value, and a one-element list, tuple or array of any shape, an
  ``np.matrix`` or another library's array included, as its element. 0.10.0 read
  such a list only from ``ask`` in ``fit_chemfit`` and ``run_benchmark``, and
  such an array only where ``float()`` reads it, which for a NumPy array of one
  or more dimensions gives NumPy's ``DeprecationWarning``.
- The ChemFit bridges evaluate the start first, bit for bit, count it against
  the budget, and never exceed the budget. Every parameter leaf comes back in
  its own type: a Python number, a ``Decimal`` included, as a ``float``, a NumPy
  scalar or array with its shape and floating dtype (integer, bool and object
  leaves as float64), and a list or tuple as a list or tuple nested the same
  way. The bounds of a ``float32`` or ``float16`` leaf are rounded inward so the
  cast candidate stays inside them, and a floating leaf wider than float64, such
  as an x86 ``longdouble``, raises ``TypeError`` naming it. Bounds may be NumPy
  pairs or per-element arrays, and a bound that is not finite, is inverted, or
  is too wide for a float raises ``ValueError`` naming the parameter element. A
  parameter whose two bounds are equal is held fixed, and every argument is
  checked before ``fitter.init()``.
- The documentation of ``Ledger::charge_frac`` says what it charges. Fractions
  accumulate and are charged as a whole call each time their sum crosses one;
  a residue under one call is never charged, so a ledger can report up to one
  call less than the work done, mid-run and at the end, and a charge that runs
  into the budget leaves the rest of its work unpaid. It had said the residue
  was still owed when the run ended, and nothing collected it.
- The portfolio population-diffusion arm applies shared peer geometry to global
  proposals before evaluation and stores the corrected walker coordinates.
  Scalar objectives need no gradient callback; local refinement remains raw.
  Private and zero-height controls bypass the proposal adapter.
- With ``replicas`` above one, every rung of the cluster-hopping ladder hopped
  at ``temperature``, so the ladder's temperatures reached only the swap test.
  Rung ``k`` of ``R`` now hops at ``ladder_top^(k/(R-1))`` times the temperature
  a single chain would hop at. Under ``budget_window`` the law sets the coldest
  rung's temperature, and a rise a rung declines enters the barrier estimate
  divided by that rung's ratio. Under ``statistical_temperature`` the estimate is
  clamped to its band around ``temperature`` before the ratio multiplies it, and
  only the rungs at ratio one feed the density of states it is read from. The
  swap factor reads each rung's temperature from the state it holds and weighs
  the funnel bias, the packing pile and the energy bias every rung shares by the
  difference of the two inverse temperatures. Under ``flat_histogram`` it weighs
  the biases alone, since the flat-histogram cost is the same on every rung and
  cancels from the factor with the energies. Under ``energy_bias`` the bias's
  tempering factor and its deposits read the temperature the coldest rung would
  hop at from the state it holds, so which rung fills its first sample or
  deposits no longer sets them. A state keeps its basin and its validation
  gradient as it moves between rungs, so the first step a rung takes after a
  switch is recorded from the state that rung holds, and every rung's starting
  quench is validated before it is recorded. A ladder refuses
  ``delayed_acceptance``: a hop its surrogate decides is tested on the bare
  energy and one it abstains on with the biases, so no swap factor can balance an
  exchange between rungs that hop by two weights. A single chain is unchanged.
- ``Reflected`` mirrors a proposal whose offset or sum overflows ``f64``
  instead of placing it on a wall. The step comes from
  ``MoveKernel::displacement``, which ``Gaussian`` and ``Cauchy`` implement.
  ``run_rs_qmc_variant`` starts its chains on the finite wall of an axis with
  an infinite wall. In the Rust sampler a NaN objective value counts as worse
  than every number, ``+inf`` included, so a chain no longer stalls at a NaN
  start and a NaN never beats a number. A Python objective that returns NaN
  is still scored as ``+inf``, the same value an ordinary exception receives.
  The unbounded ``boltzmann``, ``fast`` and ``gsa`` constructors stay on
  ``R^dim``; the boxed presets are ``boltzmann_in_box``, ``fast_in_box`` and
  ``gsa_in_box``.
- ``global_optimize``, and with it the default ChemFit portfolio, no longer
  panics on a box narrower than about ``2e-7`` in some coordinate. The gradient
  arm bounded its central-difference step with ``clamp(1e-8, 0.05 * width)``,
  whose floor exceeds its cap on such a coordinate; the step now stays within a
  twentieth of the width.
- ``methods::cluster_search::median_encounter`` decides the Kaplan-Meier median
  in exact integer arithmetic. The survival is exactly a half once half the runs
  are found before any is censored, and the floating-point product it replaces
  rounded above a half at some even run counts, 24, 28, 30 and 38 among them, so
  the median came back one encounter late: the sixteenth first encounter of
  thirty instead of the fifteenth. A run censored at the time of an encounter
  is still at risk at it, so the median no longer depends on the order the runs
  are given in.
- ``occupancy_retire_at`` honours leftover dwell unless the packing
  book has one family, matching ``Hop.leftover_unsaturated_does_not_retire``.


## [0.10.0](https://github.com/HaoZeke/anneal/tree/v0.10.0) - 2026-10-09

### Added

- Occupancy ArchiveHole starts from an even covering of \(S^{3N-1}\)
  around the occupied minimum (SoftSaddle `triangulation_hight_v2`),
  not a random packing-mean \(\nu=3\) kick. Plasencia Gutiérrez, M.;
  Argáez, C.; Jónsson, H. Improved Minimum Mode Following Method for
  Finding First Order Saddle Points. *J. Chem. Theory Comput.* **2017**,
  *13* (1), 125-134. <https://doi.org/10.1021/acs.jctc.5b01216>
- Occupancy Leave quenches through xtsci L-BFGS on a PES whose known
  packings (this chain's origin and previous chains in the packing
  archive) are inverted in the DECAF map: \(\mu\) is the mean of
  per-center SOAP+ACE \(\nu=3\), \(P=J_\mu^{\mathsf T}\hat u_\varphi\)
  is the Cartesian pullback, and the dimer Householder of Henkelman
  and Jónsson, *J. Chem. Phys.* **1999**, *111*, 7010
  <https://doi.org/10.1063/1.480097> is applied to \(P\) instead of
  the lowest mode or a Cartesian radius. Leftover SOAP \(p_i-\mu\)
  is not this map. A raw-\(E\) polish and leftover-SOAP requench are
  projectors onto the occupied packing and do not run on that walk.
- A packing is a single-linkage community of DECAF book cells at
  ``PACKING_LINK`` \(=0.35\), and the cell grain ``PACKING_MERGE``
  \(=0.20\) names a cell rather than a packing. Measured on quenched
  isomers within \(8\varepsilon\) of each icosahedral floor
  (``examples/decaf_packing_separator``): the LJ75 shelf reaches L1
  \(0.56\) from the ico reference while ico-Marks is \(0.4267\), so no
  radius around one reference separates them, while under single linkage
  the shelf chains into one community and Marks stands alone from
  \(0.10\) through \(0.40\). One atom carries \(2/N\) of the
  histogram, so the same L1 is a tighter grain on a smaller cluster: the
  LJ38 shelf chains 148 of 154 at \(0.30\), 153 at \(0.35\) and 155 at
  \(0.40\), with Oh alone throughout at an ico-Oh L1 of \(1.1579\).
  \(0.35\) is the middle of what both sizes allow. Leave adopts on that
  community, OtherFamily draws on it, and the certificate counts live
  packings rather than cells.
- The packing angular band stays at ``l_max`` 3 with ``PACKING_LINK``
  \(0.35\). On 72 LJ75 points (70 shelf isomers within \(8\varepsilon\)
  of the icosahedral floor, plus the two references; seed 20260821)
  the book gap is \(0.4267\) at ``l_max`` 3, with Marks alone at link
  \(0.35\) (71 of 72 in the icosahedral component) and the join at
  \(0.45\). At ``l_max`` 4 the gap is \(0.4533\) and the join is at
  \(0.50\). At ``l_max`` 6 the gap is \(1.6267\), Marks stays alone
  through radius \(1.20\), and the link \(0.35\) component holds 64 of
  72. On 159 LJ38 points (157 shelf isomers plus the two references)
  the same link holds 152 of 159 at ``l_max`` 3 and 60 of 159 at
  ``l_max`` 6. ``DECAF_LMAX`` selects the band in
  ``examples/decaf_packing_separator``. Production ``PACKING_SPEC``
  does not change. The class-histogram icosahedron-Marks distance
  \(0.6933\) is a different codebook.
- The Leave start is a rung of a ladder in the packing map
  (``known_basin::leave_packing_rung``): a covering direction of the
  DECAF feature with the \(\mu\) component stripped, pointed away from
  the packings on file and pulled back through \(J_\mu\). A rung whose
  quench lands back in the same packing walks the next rung
  (``known_basin::leave_packing_ladder``) with the invert armed, instead
  of drawing another hole of the same size. Wales, D. J.; Doye, J. P. K.
  *J. Phys. Chem. A* **1997**, *101*, 5111
  <https://doi.org/10.1021/jp970984n> put the LJ75 ico-Marks barriers at
  8.69 and 7.48 \(\varepsilon\), which a Cartesian 0.35 cap cannot reach
  in any direction.
- Occupancy Leave climbs the covering or ladder start up the local
  ridge (Quapp gradient extremal / Barkema--Mousseau ART / SoftSaddle
  MMF via ``activation``) until the force along the mode flips, then
  quenches from the overshoot. A packing-map kick plus a quench is
  still inside the occupied well; the ridge walk is the crossing.

- New ``anneal.chemfit.fit_anneal`` drives the gradient-free optimizers from a
  ChemFit fitter through ``init`` / ``ask`` / ``tell`` / ``finish``. The default
  driver is the Thompson-allocated portfolio. ``boltzmann``, ``fast``, and
  ``gsa`` are the single-chain ablations. Nested parameter dictionaries are
  flattened to vectors and rebuilt on return. The fitter's initial parameters
  are the start unless ``x0`` is passed, and every evaluation stays in the box.

- New ``anneal.chemfit.fit_chemfit`` and ``ChemFitVector`` flatten a fitter
  with dotted keys, build a finite box from ``fitter.bounds`` (unbounded
  parameters fall back to ``init +/- default_span``), and close the run with
  ``fitter.finish``. ``run_benchmark`` accepts the same session when the fitter
  speaks ``evaluate`` / ``step`` instead of ``ask`` / ``tell``.

- ``CooperativeRun::flush`` waits for a replica's posted work to reach the
  coordinator, and ``CooperativeRun::set_on_published_prize`` reports a
  published reference the coordinator cannot know about.

- Inverted Gelman--Rubin on the cooperative catalog: explore-role chains
  that mix are forced to leave, and a sampled incumbent is marked dominant
  only when occupant chains have mixed onto it and it is strictly more
  occupied than every observed competing packing. This is a convergence
  diagnostic, not a global-optimality certificate.

- Occupancy visit floor, hatch-stable dwell, Cheeger Fiedler
  witness, and Gelman--Rubin certificate length are derived
  bounds with Lean and SymPy identities, not free constants.

- Occupancy retires only on a compact putative: one connected
  first-neighbour component with a cycle. A path or a split
  fragment is not a cluster.

- Leftover dwell uses the Esty (1983) upper bound. Occupant
  mixing is Vehtari split-R-hat at 1.01. Leave accepts a new
  Franzblau ring class as well as a new DECAF family.

- Symbolic identities for inverted Gelman--Rubin certification, the
  Good--Turing occupancy stop, keep-fraction ranking, Chatterjee--Voter
  frequent-hop refusal, and same-packing Exploit versus different-packing
  Explore.

- Live catalog roster with Attach/Detach/Tick/Scale, a deterministic
  coordinator clock, and successive-halving spawn/retire decisions.
  The supervisor launches workers for pending spawns; workers Attach
  themselves and honour a retired policy reply.

- Same-system cooperative searches enact Raft-committed spectral segments by
  retrieving one coordinator-validated basin anchor per changed assignment;
  stale replies and repeated snapshots cannot restart a live chain.

- Two-phase relaxation on a molecular library penalizes group centroids
  rather than atoms, so the diameter and compression terms cannot squeeze
  intramolecular bonds.

- ``global_optimize``, ``global_optimize_objective``,
  ``qmc_gsa_global_search`` and ``qmc_gsa_global_search_objective`` take
  ``x0``. The portfolio charges it as its first evaluation and records it as
  the first incumbent, so arms that read the incumbent, such as the
  trust-region poll, HMC and the population arm, start from it until a lower
  point is found; the GSA search uses it as its first chain's start. A
  starting point outside the box, of the wrong size, or not finite raises
  ``ValueError``. While no evaluation is finite the incumbent is the first
  point evaluated, so ``global_optimize`` returns ``x0`` rather than a point it
  never evaluated. ``portfolio_optimize_from`` and
  ``qmc_gsa_global_search_from`` are the Rust entry points.

### Changed

- The cooperative catalog speaks Cap'n Proto RPC. A replica attaches
  with a subscriber capability, calls through a session bound to its
  identity, and receives epoch-close, roster, and retire events. The
  existing CatalogRequest/CatalogReply payload, journal, and operation
  handlers are unchanged. Observe needs no identity.

- Plain-exchange population replacement anneals its distance cutoff from
  half the mean pairwise distance of the first bank to one fifth, and
  draws mix partners from that frozen bank.

### Fixed

- A shared catalog checkpoint requests one observed boundary crossing
  on the probe interval. The proposal is the aligned displacement at
  the parsed transport noise and radius. A private catalog, an empty
  region, a rejection, and a transport that does not fit keep the fixed
  probe. The recorded destination is not adopted.
- ``SurfacePortfolio::sharing`` records the occupied source before the
  shared book is attached. The draw and the block credit use that
  source. A book with no source is not attached.
- Occupancy extras idled against a one-packing book. A Leave trades a
  replica's walk for coverage, and that trade is only worth making when
  the Leave has somewhere to go: with one community on the book the
  ArchiveHole it draws has no measured yield, since a packing-ladder rung
  sized by bisection to spend exactly its barrier quenches back to the
  floor it started on at every rung from \(1.32\) to \(42.3\)
  \(\varepsilon\), five times the LJ75 ico-Marks barrier in one
  displacement. ``OccupancyLeaveTarget::Walk`` is what a one-packing book
  returns, and the extra keeps walking with the shared bias holding it off
  the basins the others are on. The walk is what crosses: 3 of 64
  independent LJ75 walks at 400k evaluations reached \(-397.492331\), at
  hops 4160, 6226 and 4411 of about 11000.
- A Leave fired on the checkpoint slice, which is 500 hops against a
  crossing that costs of order four thousand. It now waits out the longest
  run of quiet checkpoints the replica has itself come back from, which is
  that replica's own history rather than a constant.
- The packing census certified completeness from a single merged bin,
  where Chao1 has \(n_1=0\) by construction: a run reported
  ``packing_sat`` and ``stop`` while the raw book carried \(n_1=99\) and
  \(\hat p_0=0.54\). Communities now come from single linkage rather than
  a forced 2-means bipartition, and a one-community book is answered by
  the Good--Turing sample of the cells it folds.
- ``arm_leave`` read its references from the leftover-SOAP archive, which
  holds cloud means rather than structures, so the length check dropped
  every one and the Householder inverted nothing but the well it started
  in. References cross as structures.

- ``run`` and ``run_qmc`` keep every evaluation inside ``[low, high]`` and take
  ``x0``. The ``Boltzmann``, ``Fast`` and ``Gsa`` presets now pair their
  Gaussian, Cauchy and Tsallis moves with mirror reflection into the box and the
  box neighbourhood (``boltzmann_in_box``, ``fast_in_box``, ``gsa_in_box``), a
  pairing the composition laws certify. Before, ``low`` and ``high`` only drew
  the start, and a 13-atom walk in a ``[-3, 3]`` box evaluated 99.95% of its
  points outside the box. ``run`` starts its walk at ``x0`` and ``run_qmc``
  uses it as the first start; a starting point outside the box, of the wrong
  length, or not finite raises ``ValueError``, and so do invalid preset
  parameters, which used to panic. ``low``, ``high`` and ``x0`` may be any
  array-like of one shape, an ``(n_atoms, 3)`` positions array included; they
  are flattened in C order and ``obj_fn`` receives the flat vector.

- Python callbacks no longer fail silently. ``KeyboardInterrupt`` and
  ``SystemExit`` raised inside ``obj_fn`` or ``grad_fn`` end the run and are
  re-raised when the driver returns, where they used to be scored as ``+inf``
  while the run went on. A return value that is not a number raises
  ``TypeError``. An ordinary exception is still scored as the worst value, so
  budget counters can stop a driver by raising, and the driver now reports how
  many were scored, with the first message, as one ``RuntimeWarning``. A NaN
  objective value is scored as ``+inf``, and in ``run`` and ``run_qmc`` two
  infeasible points count as level, so a walk started where the objective is
  NaN or ``+inf`` moves until it finds the feasible region instead of freezing
  there. ``cluster_search`` follows the same rules for exceptions and return
  values; its hop chain still skips quenches whose energy is not finite.
  Gradients may be returned as any array-like (``jax.grad``, torch, lists).

- Universal descriptor schema version 2 applies the nonexpansive map
  ``x / sqrt(1 + ||x||^2)`` to every dimensionless block. Near-zero chiral
  signals retain their amplitude instead of being inflated to unit scale, while
  large radial, angular, graph, SOAP, and ACE blocks remain bounded.

- Family extras of a crowded DECAF packing Leave it. The packing
  champion stays and walks isomers.

- ``global_optimize`` only calls ``grad_fn`` inside the box. A point an arm
  proposes outside is mirror-reflected before the objective sees it, and the
  gradient is now taken at the same reflected point, its sign flipped along
  every coordinate the fold reverses, which is the gradient of the function
  the portfolio actually evaluates. Before, the gradient was called at the
  unreflected point, up to 0.34 outside a ``[-3, 3]`` box. No arm hands the
  caller's objective or gradient a non-finite coordinate: the population arm's
  success-history mean weighed a success from a walker at ``+inf`` as
  infinite, its scale factors became NaN, and up to 15% of a run's calls went
  to NaN points when part of the box was infeasible.

- An occupancy Leave that keeps the unquenched hole step records that
  geometry's own energy, updates the basin the chain stands in, and is
  reported as unvalidated rather than validated.

- A TIS extra seated on a leftover-SOAP interface Leaves once its path
  maximum crosses that interface, and interface seats persist across
  policy requests so the RETIS exchange and the one-sided promotion have
  an ordering to repair. Leave-path frames carry their own lambda rather
  than the replica's running maximum, so the shoot returns to the frame
  furthest from the occupied well.

- Occupancy Leave waits for the measured Marks crossing floor before interrupting a quiet walk.

- Occupancy retire honors leftover-SOAP dwell unless the packing
  book holds one family. MixingCertified plus packing saturation
  does not retire extras while leftover is still hatching.

- Occupancy extras walk while leftover SOAP is unsaturated, so Marks is a long chain not a Leave.

- MixingCertified on a two-family book waits for leftover-SOAP
  hatch-stable dwell. Mixed ico plus a mixed shallower competitor
  is not MixingCertified on that pair alone.

- Occupancy workers skip policy RPC during the Leave crossing floor and print hops per core-hour.

- Occupancy Leave takes a catalog representative of a different DECAF
  family, or a hole of the shared occupied-packing archive. Occupancy
  extras do not draw a random cluster.

- Occupancy OtherFamily walks when FunnelModel EI on seen packings is exhausted.

- A packing-book query can no longer credit a visit. Histograms built for
  a read fold unseen environments into one shared bin, and taking one on
  the visit path merged structurally distinct packings into a single
  family.

- Mirror reflection folds a box whose period ``2 (high - low)`` overflows,
  and a box with one infinite wall, across the wall the point crossed.
  An axis with equal bounds stays at that value. The Python drivers still
  refuse a box whose width is not finite.

- Reflection into a box returns a point already inside unchanged, so a point
  on the upper wall is no longer folded to ``high`` plus an ulp and evaluated
  outside the box. The Tsallis visiting step is formed from logarithms: near
  ``q_v = 3`` its scale underflowed to zero while ``|y|^{-e}`` overflowed, the
  product was NaN, and ``Gsa`` walks stalled with fewer evaluations than the
  schedule promised; below ``q_v`` of about 1.007, ``Gamma`` in the scale
  overflowed and every step was zero or a tail redraw. ``run`` and ``run_qmc`` take ``max_evals`` to spend an
  exact number of objective calls.


## [0.9.0](https://github.com/HaoZeke/anneal/tree/v0.9.0) - 2026-08-13

### Added

- A durable cooperative-search protocol with replica identity, monotone event
  sequences, idempotent replay, snapshot-version checks, validated candidate
  ingress, descriptor-hole proposals, policy-state queries, and an append-only
  charged-work ledger.  The Cap'n Proto client and coordinator expose the same
  catalogue operations in process and over RPC.
- Cut-and-splice mixing for the CSA bank: a random plane cut between two
  members, with atom-count repair, as the ``mix_fraction`` step.
- Elja campaign drivers pin a full source object ID, verify calibrated inputs,
  record the complete run contract, require terminal markers, and seal every
  result package with a closed ``SHA256SUMS`` manifest.  Shared and private-bank
  arms use the same ensemble budget and provenance contract.
- Event-catalogue residual search (``graphkey``): local NAUTY topology keys,
  a ``log n`` event catalogue, energy-floor flicker classes with record EI,
  a remaining-drop screen predictor, a GMRF residual on the class graph, and
  ``archive_search`` (CLI token ``ras`` / ``pair``). Large-budget ras is one
  ungated polish hop for ``N >= 70`` (LJ75 Marks) and a 30/70 skip-return
  then polish split for smaller clusters (LJ38/55). Small-budget molecular
  and slab walks stay on their own branch. Archive search schedules its
  return-polish stages on cloned configurations and does not mutate the caller's
  preset.
- Persistent in-process minimum-profile adapters for molecular-cluster and slab
  searches. ``nwchemc`` and ``cpmdc`` load once, reuse the same ``ProfileEngine``
  for the complete hop loop, and require neither an RPC server nor a result
  cache. Molecular requests omit a cell while periodic slab requests carry it
  through the same request type.
- Synchronous, fixed-population Feynman--Kac reconfiguration for cooperative
  chains.  Complete epochs rank energy, basin scarcity, and GMRF residual
  uncertainty, then return a replayable systematic-resampling plan with parent,
  family-size, rejuvenation, and effective-sample-size diagnostics.

### Changed

- Cluster proposal libraries implement the general ``MoveKernel`` interface and
  ``Config::proposal_kernel`` plugs them into the same ``HoppingSampler`` used by
  ordinary bounded objectives. Length- and energy-bearing preset values,
  including restart and rigid-group repacking geometry, derive from declared
  ``length_scale`` and ``energy_scale`` values rather than Lennard-Jones units.
- Shared-bank samples cross a charged local validation boundary before they can
  affect a receiving chain.  Molecular and slab campaign drivers support one
  shared bank or one private bank per replica, record the selected topology, and
  retain per-replica validation and snapshot evidence.
- ``Config::recommended`` is the complete scientific hop: Thompson-allocated
  LeanBurst includes the analytic SOAP pullback alongside the atomic proposals,
  the return screen rejects basin returns before a full quench, and stall
  symmetrisation is enabled. ``Config::for_cluster`` remains the plain
  Wales--Doye comparison preset.

### Fixed

- Accepted coordinator sockets are normalized to blocking mode so framed RPC
  connections remain open across multiple requests on BSD, macOS, and Linux.
- The recommended SOAP pullback scales both its Cartesian RMSD and descriptor
  cutoff from the preset's declared ``length_scale`` instead of assuming
  Lennard-Jones coordinate units.


## [0.8.0](https://github.com/HaoZeke/anneal/tree/v0.8.0) - 2026-08-08

### Added

- Exact basin identity by canonical contact-graph labelling through nauty,
  vertex-coloured with per-species-pair cutoffs (``graphkey`` feature);
  vesin cell lists compiled from upstream as the neighbour backend
  (``vesin-nl``); Franzblau primitive-ring profiles; the diffusion-map
  direction of the minima archive with Nystrom extension; a joint
  multi-sweep multinomial estimator for the density of minima; and
  fractional evaluation pricing through ``Ledger::charge_frac`` with the
  staged-quench ``Settle`` hook.
- Molecular clusters: rigid group moves (shake, relocation of the
  least-bound group by inter-group contacts, composed bursts), with groups
  derived each hop from the structure's own connectivity under the
  bond-matrix rule over Cordero covalent radii, so a reactive event
  regroups the moves instead of stranding the walker. Frozen substrates,
  dynamic active regions that follow the adsorbate through neighbour
  shells, and con-file geometries through readcon; engines attach through
  the rgpot RPC server, so the driver holds no engine code.
- Python bindings for the measured cluster-search layer: ``Config.recommended`` /
  ``Config.for_cluster``, ``Ledger`` with a charged budget, and
  ``cluster_search(obj_fn, grad_fn, n, budget, seed, recommended)`` returning
  ``{best, best_energy, hops}``.
- ``Config::recommended(n)``: the measured cluster-search configuration.
  Composed surface relocations paying one acceptance test per excursion,
  Normal-Gamma Thompson allocation over move arms rewarded by depth, and
  tabu on stall, each layer confirmed against paired controls across four
  Lennard-Jones morphologies with Beta-Binomial posterior comparisons.
  Reference GMIN at matched potential-call budgets does not reach the 75-
  and 98-point systems this stack solves. ``Config::for_cluster(n)`` stays
  the plain Wales-Doye comparison baseline.

### Miscellaneous

- Mechanisms that measured null or harmful against paired controls ship as
  reproducibility evidence with explicit banners, not as advice:
  flat-histogram acceptance, statistical temperature, well-tempered energy
  bias, soft-subspace and learned-covariance perturbations, nested search
  as configured, archive-discovery acquisition, committor population, and
  the early-gated screen.


## [0.7.2](https://github.com/HaoZeke/anneal/tree/v0.7.2) - 2026-08-01

### Changed

- Lint cleanup with no behavioural change: removed the superseded endgame
  basin-grind driver and the portfolio-local unit-box helpers (the
  stall-recovering interpolated polish owns that path since 0.7.0),
  collapsed nested conditionals into let-chains, switched to
  `clamp`/`is_multiple_of`, documented `GpmdResult` fields, and promoted
  the theta-star descent-window check to a compile-time assertion.
- Commit lint in CI now checks from the latest tag; the pre-convention
  legacy history is no longer linted.

## [0.7.1](https://github.com/HaoZeke/anneal/tree/v0.7.1) - 2026-07-18

### Added

- `amsa_optimize`: the portfolio's whitened BFWT annealed-descent machinery
  (Haario covariance whitening, budget-feasible window temperature, online
  barrier estimate, Robbins--Monro scale control, IPOP reseeds) as a
  standalone solver with per-coordinate Cauchy tail moves, stagnation
  polish bursts, a Python binding, and comparison-protocol wiring. The
  portfolio's behaviour is unchanged.


## [0.7.0](https://github.com/HaoZeke/anneal/tree/v0.7.0) - 2026-07-18

### Added

- Probe-based regime routing: mid-width multimodal-global commitments now
  spend ~2% of the budget on three short projected descents from spread
  starts; a single basin depth class demotes to polish-heavy routing, and
  multi-basin landscapes where descents pay route large slices to the
  perturb-and-descend hop arm (full slice depth) instead of GSA
  (`routing_probe` module).

### Fixed

- `projected_gradient_polish` no longer plateaus on ill-conditioned
  valleys: quadratic-interpolation backtracking replaces naive halving,
  the L-BFGS curvature floor drops from sqrt(eps) to 8*eps so genuine
  high-kappa pairs survive, and a failed line search restarts the memory
  two orders finer from the best point instead of returning early. On the
  CUTEst least-squares loss set this converts repeated 4e-6 plateaus into
  cell wins (LANCZOS2LS to 2e-11, NELSONLS 52 -> 3.8) with no control
  regressions.
- `rgpot_minimize` example gated behind the `capi` feature with
  `eindir-core/capi` forwarded, restoring plain `cargo test`.

## [0.6.0](https://github.com/HaoZeke/anneal/tree/v0.6.0) - 2026-07-18

### Added

- Population-controlled diffusion arm `dmc_pop`: branch/kill walker
  bookkeeping for classical box-constrained minimization, with residual
  branching, SHADE differential-evolution memory, QMC initialization,
  elitist inject, shrinking population targets, dual-style L-BFGS elite
  polish, and multi-walker batch evaluation on the CUTEst SOTA path.
- Annealed-descent arm `am_sa` implementing the D6 gap-proportional
  cooling law with running-covariance proposals and Robbins--Monro step
  control, plus the D11 budget-feasible window temperature (BFWT)
  schedule and a `MultimodalGlobal` regime with a dual-class GSA path.
- Portfolio auto policy: feature-based regime routing, Tree-structured
  Parzen density-ratio allocation, Good--Turing x record-statistics
  budget-conversion gate, D5 terminal polish reserve, Bayesian
  one-step-lookahead endgame with Luby restarts, and a bounded
  coordinate-opposition scout.
- Enhanced-sampling arms behind the same ledger: well-tempered
  metadynamics on sketch-map collective variables and transition-path
  shooting moves for continuous boxes.
- Executable derivation ledger extended to D5--D11 (SymPy, and Lean for
  the T1 window), with the GPMD design lab emitting shipped constants.
- Status-bearing SOTA census tooling: frozen CUTEst manifests, budgeted
  TuRBO and NGOpt/Py-BOBYQA baselines, solver-local restart recovery,
  and performance/data/Pareto profile plotting from the census CSV.
- Rayon fan-out for parallel tempering, QMC multi-start, polish, and
  `dmc_pop`; quickstart notebook and stand-alone portfolio script.

### Changed

- `eindir-core` requirement raised to 0.5.2 for the parallel
  `eval_batch` and Halton design paths.

## [0.5.0](https://github.com/HaoZeke/anneal/tree/v0.5.0) - 2026-06-26

### Removed

- The ``anneal_core::grad`` module (and its public re-exports of ``Gradient``, ``AnalyticGradient``, and ``FiniteDiffGradient``) has been removed entirely.

  Gradient support is now provided exclusively by the ``eindir_core`` primitives crate (on which anneal is built):

  - ``eindir_core::Gradient``
  - ``eindir_core::DifferentiableObjective``
  - ``eindir_core::AnalyticGradient``
  - ``eindir_core::FiniteDiffGradient``
  - The full ``eindir_core::gradient`` module

  All drivers (HMC/NUTS, GLE-Langevin, projected-gradient polish and QMC variants, etc.) continue to work unchanged. Internal code and tests now import directly from ``eindir_core``.

  Python users should supply gradients via ``grad_fn`` when constructing ``eindir.PyObjective`` (or pass plain callables to the anneal wrappers, which continue to work).

  See the eindir documentation (cross-linked via intersphinx) for the full story, including analytic gradients on the surrogates and best practices for supplying native derivatives from Python frameworks.

### Added

- Fixed-budget benchmark drivers (``anneal_sota.qmc_annealed_hybrid`` and ``sota_cutest``) wire the shared ``eindir`` and ``anneal`` primitives through the comparison path:

  - Tensor-train, additive, and Chebyshev surrogates as Move-slot proposal sources.
  - GLE colored-noise dynamics with native gradients.
  - Native-gradient L-BFGS-B and QMC polish with objective and gradient evaluations charged through ``Counter``.
  - QMC seeding through the typed algebra components.

  The ``hybrid_de`` / anneal entry in comparisons now calls the same hybrid path used by the benchmark helpers instead of a separate reimplementation.


### Miscellaneous

- Resolve ``dlpk`` (0.1.5), ``eindir-core`` (0.5.0), and the ``rgpot-core``
  example dependency from crates.io instead of git/path pins, unblocking
  registry publication of ``anneal-core``.

## [0.4.0](https://github.com/HaoZeke/anneal/tree/v0.4.0) - 2026-04-26

### Added

- Bayesian-pilot SA with Laplace fit on hyperparameters (T_init, sigma, and q_v extension to 3D/4D); multi-chain bGSA over (T, eps, L, q).
- MCMC-SA (sparse-skip + Gelman-Rubin), log-domain Metropolis as f16 default, Kahan compensated summation experiments, and adapter/laws A2/A6 scaffolds.
- bGSA (Bayesian-pilot + q-deformed HMC + parallel tempering) with Gelman-Rubin termination, MCMC-SA method, CUTEst benchmark catalog, Dolan-More/More-Wild/Pareto figures, and HMC/Bayesian-pilot drivers integrated into the typed algebra (including PyGradient + run_hmc).


## [0.3.1](https://github.com/HaoZeke/anneal/tree/v0.3.1) - 2026-04-26

### Added

- Added finite-precision experiments runner plus four manuscript studies (underflow, cancellation, trajectory bias, compensated summation).


## [0.3.0](https://github.com/HaoZeke/anneal/tree/v0.3.0) - 2026-04-26

### Added

- Landed typed component algebra: SaVariant, Objective traits, BSA/FSA/GSA implementations with law witnesses, sympy proofs for limit reductions, TLA+ specs + Apalache/TLC verification, and pixi verify env.
- SaVariant::checked preset constructors enforcing the L1-L4 invariants.

### Changed

- BREAKING refactor: hard-broke legacy quencher API. New pure-Rust SA driver (run_rs), criterion benches, and tests now use SaVariant + run().


## [0.2.0](https://github.com/HaoZeke/anneal/tree/v0.2.0) - 2026-04-26

### Added

- Added OIDC PyPI + Zenodo release workflow and DOI/citation metadata.
- Pixi workspace with default, python, docs, verify, and gpu environments (replacing environment.yml and PDM).
- Replaced legacy MyST + furo docs with orgmode export + Sphinx (shibuya theme) pipeline, including rustdoc post-processing.
- Scaffolded anneal-core Rust crate (lib + cdylib + staticlib) plus C/C++ bindings via cargo-c, pkg-config, meson, CMake, and hand-written C++ companion.

### Changed

- Adopted cog for conventional commits + cargo-dist style releases; dropped .pre-commit-config.yaml and tbump (CI + cog bump handle lint/release).
- BREAKING: build system migrated from PDM to maturin mixed mode. Python sources moved under python/anneal/; wheel now ships Rust extension anneal._core.


## [0.1.0](https://github.com/HaoZeke/anneal/tree/v0.1.0) - 17-02-2024


No significant changes.
