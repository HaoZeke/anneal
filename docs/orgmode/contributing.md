# Contributing

## Setup

``` bash
git clone https://github.com/HaoZeke/anneal
cd anneal
pixi install
pixi run -e python python-test
```

## Conventional Commits

Commit messages follow the Conventional Commits convention. CI checks them with cocogitto (<https://docs.cocogitto.io/>). Use the standard prefixes:

- `feat:` new functionality
- `fix:` bug fix
- `docs:` documentation only
- `refactor:` behaviour-preserving code change
- `chore:` tooling, build, dependency updates
- `ci:` CI configuration

## Version

The package version is `[workspace.package].version` in the workspace `Cargo.toml`. Member crates inherit it. Release bumps run through `cog bump` (configured in `cog.toml` to invoke the shared `stackhands/.github` `prepare.py` script), which updates `Cargo.toml`, `Cargo.lock`, `pyproject.toml`, `pixi.toml`, `meson.build`, `CITATION.cff`, `codemeta.json`, `.zenodo.json`, `include/anneal-version.h`, the README badge, and `CHANGELOG.md` in one pass. CMake, Sphinx, and the Rust crate read `Cargo.toml` directly when they configure or compile. Towncrier (<https://towncrier.readthedocs.io/en/stable/>) reads the field through `scripts/anneal_version.py`. Do not write a version into `towncrier.toml`.

## Changelog (towncrier)

Changelog notes are assembled with towncrier (<https://towncrier.readthedocs.io/en/stable/>) from news fragments. Do not edit `CHANGELOG.md` by hand. The org sources under `docs/orgmode/` are exported to RST automatically by `meerkat.sphinx_site` during `pixi run -e docs docbld`; write contributor notes there, not in generated RST. For any user-visible or breaking change, add a fragment under `docs/newsfragments/` before merging the PR:

- Name: `+short-desc.type.rst` (or `123.type.rst` for PR \#) where type is one of: added, changed, removed, fixed, deprecated, security, dev, misc.
- Content: one or more lines describing the change (towncrier, <https://towncrier.readthedocs.io/en/stable/>, adds the bullet and wires the issue link from filename when numeric).

Preview/build locally (requires the uv feature or uv on PATH):

``` bash
pixi r towncrier-draft   # preview, no write
pixi r towncrier-build   # write to CHANGELOG.md and consume fragments
```

Run `cog bump` (or `prepare.py X.Y.Z`) as part of preparing a release tag. Fragments are required for changes that should appear in release notes.

The publish tag must be named `vX.Y.Z`. An unprefixed tag does not start `.github/workflows/release.yml` and does not upload to PyPI. See [Release process](release.md).

## Style

Rust code is formatted with `cargo fmt` and linted with `cargo clippy --all-features -- -D warnings`. Documentation builds deny missing docs, and CI runs `RUSTDOCFLAGS=-D warnings cargo doc --no-deps --locked`. Python code follows `ruff`.

## Tests

Rust tests under `tests/` and `benches/`; Python tests under `pytest/`. The full pixi-driven matrix is what CI exercises.
