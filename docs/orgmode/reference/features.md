# Cargo features

The library enables `catalog` by default (`default = ["catalog"]`). Every other flag is off until named to Cargo. The command is the check that compiles that flag.

## `catalog` (default)

Durable `readcon-db` minima and PES network corpora (`minima_db` and `pes_db`), backed by `readcon-core` and `readcon-db`. Kept on by default so existing consumers and CLI examples see no public API change.

Downstream Rust crates that already link another version of `readcon-db` can disable it with `default-features = false` (or `--no-default-features`) so `anneal-core` omits `readcon-core` and `readcon-db` along with their unmangled `rkr_*` and `rkrdb_*` C symbols:

``` bash
cargo check --locked --no-default-features
```

The unit conversions in `catalog::molecular` and `potentials::gmin_tip4p` stay available without `catalog`. They use the same CODATA 2018 and thermochemical literals that `readcon_core::units` uses.

## `ira`

Shape matching through the IRA Fortran library. The link path needs `libira`. Set `IRA_LIB_DIR` when it is not on the default path.

``` bash
IRA_LIB_DIR=/path/to/ira/lib cargo check --locked --features ira
```

## `lammps`

In-process MD segments through the LAMMPS C library. The link path needs `liblammps`. Set `LAMMPS_LIB_DIR` when it is not on the default path.

``` bash
LAMMPS_LIB_DIR=/path/to/lammps/lib cargo check --locked --features lammps
```

## `graphkey`

Exact basin identity by canonical contact-graph labelling through nauty. The Python wheel enables it for `cluster_search(ras=True)`. The nauty build generates its bindings with bindgen, which requires libclang at compile time.

``` bash
cargo check --locked --features graphkey
```

## `featomic`

featomic SOAP power spectrum. Off by default because the metatensor C core is built from source by cmake.

The feature never replaces anneal's own SOAP. The hand-rolled expansion in `src/soap.rs` is the implementation: it is faster than featomic and gives the analytic Jacobians the hop moves pull back through. With this feature, `decaf::featomic_rows` rebuilds the same DECAF rows on featomic's spherical expansion. The tests use it as the reference (rows agree to 1e-12 relative, classes are identical) and `examples/decaf_cost.rs` times both; no search or classification path calls it.

``` bash
cargo check --locked --features featomic
```

## `rgdesc`

SOAP and ACE `nu=3` features, their pullback, and DECAF leader clustering from `rgdesc-core`, in pure Rust. The module is `anneal_core::rgdesc_bridge`.

``` bash
cargo check --locked --features rgdesc
```

## `conf`

SOAP settings from a TOML document through `rgconf`, in pure Rust. `conf::soap_spec_from_toml` starts from `SoapSpec::default`, and `conf::apply_soap_toml` writes onto a spec that already exists. Both copy only the keys the document sets, and a refused document changes nothing. With `rgdesc`, `conf::rgdesc_soap_config_from_toml` reads the same document into `rgdesc_core::SoapConfig`. It refuses a factor of the automatic scale without `auto_scale_from_rnn = true` and a smoothing width with the smoothing `none`, because nothing would read them.

``` bash
cargo check --locked --features conf,rgdesc
```

## `vesin-nl`

Neighbour construction through the vesin cell lists. The build script reads `VESIN_SRC`. It compiles `vesin/src/vesin.cpp`, `cpu_cell_list.cpp`, `verlet.cpp`, `shared_libraries.cpp`, `threadpool.cpp` and `vesin_cuda_stub.cpp`. That is the layout of vesin 0.6.2. A later checkout moved those files.

``` bash
VESIN_SRC=/path/to/vesin cargo check --locked --features vesin-nl
```

## `rgsaddle`

Minimum-saddle-minimum sessions, stationary-index checks, the constant-energy (NVE) minima-hopping escape, and the dense symmetric eigensolve used by a connected spectral split. The feature compiles rgsaddle from crates.io.

``` bash
cargo check --locked --features rgsaddle
```

## `bank-rpc`

Cap'n Proto shared bank. Chains are separate processes. This flag turns `rgsaddle` on.

``` bash
cargo check --locked --features bank-rpc
```

## `history-nng`

REQ/REP transport for `MinimumHistory`. Independent of the catalog and census sockets.

``` bash
cargo check --locked --features history-nng
```

## `gpr`

The gradient-enhanced Gaussian process of gpr_optim, over its C API. The link path needs `libgpr_optim`. Set `GPR_OPTIM_LIB_DIR` when it is not on the default path.

``` bash
GPR_OPTIM_LIB_DIR=/path/to/gpr cargo check --locked --features gpr
```

## `capi`

C API of the eindir objective bridge.

``` bash
cargo check --locked --features capi
```

## `python`

PyO3 extension. This flag turns `rgsaddle` on. A development install is `maturin develop`. Maturin reads `[tool.maturin] features` in `pyproject.toml`, and that list includes `python`. A feature flag on the command line replaces that list.

``` bash
maturin develop
```

## `python-host`

The crate that links this one supplies the `anneal._core` entry point. `crates/anneal-python` does, after it installs the rgpot kernels.

``` bash
cargo check --locked --features python-host
```

## `rgpot-ex`

Examples that use an in-process rgpot eindir handle. The library does not link rgpot. The molecular-cluster example is the consumer.

The example requires `rgpot-ex`, `featomic`, and `bank-rpc`. Naming only `rgpot-ex` does not turn the other two on, and a bare `--example` does not either.

``` bash
cargo check --locked --features rgpot-ex,featomic,bank-rpc --example molecular_cluster
```

## `profile`

rgpot's minimum profile client. It is off by default because it runs `capnpc`, and a host without that compiler cannot build it. The finite-difference checks in `tests/rgpot_force_fd` and `tests/force_gradient_fd` compare published gradients with a central difference of the same energy. Those checks need `rgpot-ex`; `force_gradient_fd` also needs `featomic`, `bank-rpc` and `ira`.

``` bash
cargo test --locked --features rgpot-ex,featomic,bank-rpc,ira --test rgpot_force_fd --test force_gradient_fd
```
