# Install anneal

## Install anneal

Pick the mode that matches what you need. The [quickstart](../quickstart.md) needs only the first.

### From the Python Package Index (PyPI)

``` bash
pip install anneal
python -c "import anneal; print(anneal.__version__)"
```

This installs the latest release. The release can trail the development branch these pages describe, so check the printed version against the . The quickstart needs no optional dependency. CuPy is needed only when you pass CuPy arrays to `run_device` or `run_ensemble`.

### From source with pixi

From a checkout of the repository:

``` bash
pixi install
pixi run -e python python-build
pixi run -e python python -c "import anneal; print(anneal.__version__)"
```

`pixi install` installs the pinned Rust toolchain and tools but not the package. The `python-build` task compiles the package into the `python` environment with `maturin develop`, together with the test dependencies.

### From source with maturin

From a checkout of the repository, with Rust 1.89 or newer, a C compiler and CMake on the path:

``` bash
python -m venv .venv
source .venv/bin/activate
pip install "maturin>=1.5,<2"
maturin develop --release
python -c "import anneal; print(anneal.__version__)"
```

`--release` builds an optimized extension. The feature list is `[tool.maturin] features` in `pyproject.toml`. A feature flag on that command replaces the list.

### Build these pages

``` bash
pixi run -e docs docbld
```

The Org sources are exported to reStructuredText by `meerkat.sphinx_site` and built with Sphinx into `docs/build`.
