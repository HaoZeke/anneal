# Bindings

## Python (maturin)

The Python package `anneal` ships from PyPI as a maturin-built wheel. The Rust extension is exposed as the submodule `anneal._core`. The package source lives at `python/anneal/` in the repo and is installed via `maturin develop --features python` during development.

PEP 561 `py.typed` metadata and `.pyi` stub files cover `anneal`, `anneal._core`, `anneal.ase`, `anneal.device`, `anneal.chemfit`, `anneal.tvm_ffi`, and `anneal._landfold`.

Built-in cluster potentials (`PairPotential`, `BinaryLennardJones`, `SuttonChen`, `Gupta`, `Tip4pCluster`, and `GminTip4p`) and TIP4P chart helpers (`rigid_from_ohh`, `energy_ohh`, `block_from_interleaved_gmin`, `interleaved_gmin_from_block`, `gmin_tip4p_sites`) are exported from `anneal`. Each potential evaluates in Rust without per-call Python callbacks when handed directly to `cluster_search(pot, None, n, budget)` or `quench(pot, x0, gtol)`, converts to `PyObjective` via `pot.to_objective()`, and plugs into ASE `Atoms` via `anneal.ase.PotentialCalculator`.

`anneal.Config` exposes every Rust `cluster_hopping::Config` preset (`recommended_with_scales`, `recommended_for_pair`, `for_cluster_with_scales`, `for_cluster_dual_core`, `with_scales`, `packing_superbasin`, `for_tip4p`, `for_molecular`, `recommended_molecular`), builder and inspection methods (`with_species`, `with_dual_orbit_core`, `with_rigid_bodies`, `with_flexible_molecules`, `resolved_json`, `resolved_sha256`, `check_removed_env`, `parse_prior_switches`), and read/write attributes for every active configuration field (including `rigid_body_geometry`, `two_phase`, `surfaces`, `reoccupy`, and `hmc`). `cluster_search` accepts `energy_scale` and a pre-configured `config` instance directly, and delegates scaled presets to `Config::recommended_with_scales` and `Config::for_cluster_with_scales`.

`dmc_population_optimize` defaults (`target_n=None` via `recommend_target_n(budget, dim)`, `steps_per_control=2`, `beta0=1.0`) match Rust `dmc_population::dmc_population_optimize`. `box_ensemble_optimize`, `ensemble_optimize`, `minimize`, and `global_optimize` expose the full `BoxEnsembleConfig`, `GleEscapeConfig`, and `BoxCoverageConfig` keyword surface (`identity_tol`, `shared_deposits`, `shared_visit_policy`, `escape="gaussian"|"langevin"`, `langevin_*`, `coverage_height`, `coverage_well_tempering`, `coverage_peer_weight`). `global_optimize_objective` accepts `noise_sigma` and `policy`, `osa_acceptance_rate` is exported at top level, and `BasinBias` supports `w0 >= 0` along with `merge_radius`, `height`, `well_depth`, `wells`, `deepest_wells`, and `cap_basins`.

`cluster_search` returns full `Outcome`, `RelaxStats`, and `SearchPhase` diagnostics (`spent`, `final`, `final_energy`, `basins`, `screened_out`, `restarts`, `visit_counts`, `escape_scale`, `escape_threshold`, `merge_radius`, `mean_step`, `arms`, `improvements`, `stop`, `quenched`, `energy_trace`, `converged`, `capped`, `screens`, `screen_charged`, `full_charged`, `check_charged`, `overlap_rejected`, `refused`, `screen_steps_taken`, `search_seconds`, `polish_seconds`, `polish_calls`; plus `screens`, `same_floor`, `artn`, and `best_at` under `ras=True`). `Ledger` exposes `best_state`, `target`, `target_reached`, `stopped`, `answer_polish_calls`, `start_redraws`, `encounters`, `stop_below`, `below_target`, `charge`, `charge_many`, `charge_frac`, and `record`. `polish` includes `best_grad`, `global_optimize` and `global_optimize_objective` include `hop_state`, and `box_ensemble_optimize` and `ensemble_optimize` report `history_attempts` alongside `charged`.

## C and C++ (cargo-c)

The Rust crate produces a `cdylib`, `staticlib`, generated header `anneal-core.h`, and pkg-config metadata `anneal-core.pc` via cargo-c.

``` bash
cargo cinstall --release --prefix /usr/local
pkg-config --cflags --libs anneal-core
```

`cargo cinstall` turns on the `capi` feature, which compiles the C ABI in `src/ffi.rs`. A plain `cargo build` needs `--features capi` before those symbols exist.

The four exports are `anneal_box_config_default`, `anneal_box_minimize`, `anneal_last_error` and `anneal_core_version`. `anneal_box_config_default` writes four replicas, a budget of 400 work units, the default coverage field and Gaussian escapes, and returns `ANNEAL_SUCCESS`. A null output pointer returns `ANNEAL_INVALID_PARAMETER` and writes nothing. Set `seed`, `budget`, `replicas`, the coverage fields and `escape` (`ANNEAL_BOX_ESCAPE_GAUSSIAN` or `ANNEAL_BOX_ESCAPE_LANGEVIN`) before `anneal_box_minimize`. `anneal_last_error` returns the message of the last failed call on this thread, and `anneal_core_version` the package version.

A hand-written companion header `anneal-core.hpp` wraps the C declarations in `namespace anneal` for ergonomic C++ usage.

`anneal_box_minimize` reads `ANNEAL_SUCCESS` from a callback as "keep going". `ANNEAL_STOPPED` asks the search to return at once: the best point found is written back, and the call itself returns `ANNEAL_STOPPED`. Any other status is a failure and leaves the start in place. The variants (`ANNEAL_SUCCESS`, `ANNEAL_INVALID_PARAMETER`, `ANNEAL_INTERNAL_ERROR`, `ANNEAL_STOPPED`) live in the generated `anneal-core.h`.

The install also places `dlpack/dlpack.h` (DLPack 1.3, the header `dlpk` 0.1.5 was translated from) on that include prefix. `anneal-core.h` includes it, so `pkg-config --cflags anneal-core` is enough to compile a consumer. Meson and CMake install the same header.

## Build-system glue

### Meson

``` meson
anneal_core_dep = dependency('anneal-core')
executable('myprog', 'main.cpp', dependencies: anneal_core_dep)
```

### Reproducible static archive

Meson builds the static archive with `scripts/meson_cargo_build.py`. Leave `ANNEAL_REPRODUCIBLE_ARCHIVE` unset for that ordinary build. The script then forwards the caller's Cargo environment. On hosts where Meson passes `objcopy` and `nm`, it packs the final object with `ar crs`. On macOS and Windows it ships Cargo's archive as built.

Set `ANNEAL_REPRODUCIBLE_ARCHIVE=1` to change three things.

Archiver flags. On hosts where Meson passes `objcopy` and `nm`, the members are joined with `ld -r` and the archive that ships is packed with `ar crsD` when that archiver accepts `D` (zero mtime, uid, and gid). An archiver that rejects `D` is packed with `ar crs` and the member headers are then rewritten to those same zeros. On that path `AR` is used when it is set, otherwise `ar` on `PATH`, otherwise `llvm-ar`. On macOS and Windows, Meson passes an empty `objcopy` and `nm`, so no archiver runs: the copied Cargo archive's headers are rewritten in process and `AR` is ignored.

Remapped prefixes. Cargo runs with `CARGO_INCREMENTAL=0` and `-Ccodegen-units=1`. `--remap-path-prefix` sends the source tree to `/source`, the Cargo target directory to `/build`, and `CARGO_HOME` (or `~/.cargo` when it is unset) to `/cargo`. When several prefixes match a path, rustc applies the last matching flag. The script passes them shortest first, so the most specific one wins: a target directory inside the source tree maps to `/build`, not `/source/target`.

`CARGO_ENCODED_RUSTFLAGS` merge. When that variable is set, even to empty, its unit-separator list is kept and `RUSTFLAGS` is not read. Otherwise `RUSTFLAGS` is split on spaces. The remap flags are appended, and the whole list is written back as `CARGO_ENCODED_RUSTFLAGS`. Cargo honours that form when both variables are set, so a flag that contains a space survives.

Export the variable for `meson compile`. Setup does not run the archive script. Ninja does not track the variable either, so after changing it in an existing build directory run `meson compile --clean` first, or use a fresh build directory. Compare two checkouts at different paths. Pass debug info so the source path is actually in the objects; a release build often has none, and then `cmp` can match even when the prefixes were not rewritten.

``` bash
export ANNEAL_REPRODUCIBLE_ARCHIVE=1
export CARGO_ENCODED_RUSTFLAGS=-Cdebuginfo=2
meson setup build-repro
meson compile -C build-repro
```

Run the same commands in the second checkout, then:

``` bash
cmp "$A/build-repro/libanneal_core.a" \
    "$B/build-repro/libanneal_core.a"
strings "$A/build-repro/libanneal_core.a" | grep -F /source
strings "$A/build-repro/libanneal_core.a" | grep -F "$A"
```

`cmp` exits 0 when the archives match. `grep` should find `/source` and should not find the checkout path. On Windows the file is `anneal_core.lib`. On GNU `ar` 2.42, `D` is already the default, so two builds of one tree match without the variable. The two-checkout comparison is the check that the remap and the final archive step agree.

### CMake

``` cmake
find_package(PkgConfig REQUIRED)
pkg_check_modules(ANNEAL_CORE REQUIRED IMPORTED_TARGET anneal-core)
target_link_libraries(myprog PRIVATE PkgConfig::ANNEAL_CORE)
```

### Tiny C example (box ensemble)

The objective and its gradient are DLPack callbacks. `x` goes in as the first replica's start and comes back as the best point.

``` c
#include <anneal-core.h>
#include <stdio.h>

static enum anneal_status_t sphere(void *user,
                                   const DLManagedTensorVersioned *x,
                                   double *value_out) {
    const double *v = (const double *)x->dl_tensor.data;
    (void)user;
    *value_out = v[0] * v[0] + v[1] * v[1];
    return ANNEAL_SUCCESS;
}

static enum anneal_status_t sphere_grad(void *user,
                                        const DLManagedTensorVersioned *x,
                                        DLManagedTensorVersioned *grad_out) {
    const double *v = (const double *)x->dl_tensor.data;
    double *g = (double *)grad_out->dl_tensor.data;
    (void)user;
    g[0] = 2.0 * v[0];
    g[1] = 2.0 * v[1];
    return ANNEAL_SUCCESS;
}

static void point_at(DLManagedTensorVersioned *t, double *data,
                     int64_t *shape, int64_t *strides, int64_t n) {
    shape[0] = n;
    strides[0] = 1;
    t->version.major = 1;
    t->version.minor = 0;
    t->manager_ctx = NULL;
    t->deleter = NULL;
    t->flags = 0;
    t->dl_tensor.data = data;
    t->dl_tensor.device.device_type = kDLCPU;
    t->dl_tensor.device.device_id = 0;
    t->dl_tensor.ndim = 1;
    t->dl_tensor.dtype.code = kDLFloat;
    t->dl_tensor.dtype.bits = 64;
    t->dl_tensor.dtype.lanes = 1;
    t->dl_tensor.shape = shape;
    t->dl_tensor.strides = strides;
    t->dl_tensor.byte_offset = 0;
}

int main(void) {
    double x[2] = {1.5, -1.0};
    int64_t shape[1], strides[1];
    DLManagedTensorVersioned tensor;
    double low[2] = {-5.0, -5.0};
    double high[2] = {5.0, 5.0};
    struct anneal_box_config_t cfg;
    struct anneal_box_report_t report;
    enum anneal_status_t status;

    point_at(&tensor, x, shape, strides, 2);
    if (anneal_box_config_default(&cfg) != ANNEAL_SUCCESS)
        return 1;
    cfg.seed = 1;
    status = anneal_box_minimize(sphere, sphere_grad, NULL, &tensor,
                                 low, high, &cfg, &report);
    printf("%s status %d value %.6f at (%.4f, %.4f)\n",
           anneal_core_version(), (int)status, report.value, x[0], x[1]);
    return status == ANNEAL_SUCCESS ? 0 : 1;
}
```

### Tiny C++ example (using the hand-written header)

Compiled as C++, the generated declarations live in `namespace anneal`. `anneal::version()` is the hand-written wrapper.

``` cpp
#include <anneal-core.hpp>
#include <iostream>

static anneal::anneal_status_t sphere(void *, const DLManagedTensorVersioned *x,
                                      double *value_out) {
    const double *v = static_cast<const double *>(x->dl_tensor.data);
    *value_out = v[0] * v[0] + v[1] * v[1];
    return anneal::ANNEAL_SUCCESS;
}

static anneal::anneal_status_t sphere_grad(void *, const DLManagedTensorVersioned *x,
                                           DLManagedTensorVersioned *grad_out) {
    const double *v = static_cast<const double *>(x->dl_tensor.data);
    double *g = static_cast<double *>(grad_out->dl_tensor.data);
    g[0] = 2.0 * v[0];
    g[1] = 2.0 * v[1];
    return anneal::ANNEAL_SUCCESS;
}

static void point_at(DLManagedTensorVersioned *t, double *data,
                     int64_t *shape, int64_t *strides, int64_t n) {
    shape[0] = n;
    strides[0] = 1;
    t->version.major = 1;
    t->version.minor = 0;
    t->manager_ctx = nullptr;
    t->deleter = nullptr;
    t->flags = 0;
    t->dl_tensor.data = data;
    t->dl_tensor.device.device_type = kDLCPU;
    t->dl_tensor.device.device_id = 0;
    t->dl_tensor.ndim = 1;
    t->dl_tensor.dtype.code = kDLFloat;
    t->dl_tensor.dtype.bits = 64;
    t->dl_tensor.dtype.lanes = 1;
    t->dl_tensor.shape = shape;
    t->dl_tensor.strides = strides;
    t->dl_tensor.byte_offset = 0;
}

int main() {
    double x[2] = {1.5, -1.0};
    int64_t shape[1], strides[1];
    DLManagedTensorVersioned tensor{};
    double low[2] = {-5.0, -5.0};
    double high[2] = {5.0, 5.0};
    anneal::anneal_box_config_t cfg{};
    anneal::anneal_box_report_t report{};
    point_at(&tensor, x, shape, strides, 2);
    if (anneal::anneal_box_config_default(&cfg) != anneal::ANNEAL_SUCCESS)
        return 1;
    cfg.seed = 1;
    auto status = anneal::anneal_box_minimize(
        sphere, sphere_grad, nullptr, &tensor, low, high, &cfg, &report);
    std::cout << anneal::version() << " value " << report.value
              << " at " << x[0] << "," << x[1] << "\n";
    return status == anneal::ANNEAL_SUCCESS ? 0 : 1;
}
```
