# Release process

A PyPI, crates.io, or GitHub Release upload happens only when a `vX.Y.Z` tag is pushed. That is the entire publish trigger.

## Tag name

`.github/workflows/release.yml` listens for `push.tags: 'v*'`. The publish jobs also require `startsWith(github.ref, 'refs/tags/v')`.

- Correct: `v0.9.0`, `v0.7.2`
- Wrong: `0.8.0`, `release-0.9.0`, a branch named `v0.9.0`

An unprefixed tag such as `0.8.0` is a Git object only. It does not start the workflow, so it does not upload wheels, does not publish `anneal-core`, and does not open a GitHub Release.

Leave a mistaken unprefixed tag in place. Add the `v` tag on the same commit. Do not move or delete the old name.

## Version

The package version lives in `[workspace.package].version` in the workspace `Cargo.toml`. Member crates inherit it. Running `cog bump` (<https://docs.cocogitto.io/>) or the shared `stackhands/.github` `prepare.py` script updates every manifest, `Cargo.lock`, `pyproject.toml`, `pixi.toml`, `meson.build`, `CITATION.cff`, `codemeta.json`, `.zenodo.json`, `include/anneal-version.h`, the README badge, and runs towncrier (<https://towncrier.readthedocs.io/en/stable/>) in one step. Extra non-manifest version files are declared under `[version]` in `meerkat.toml`. CMake, Sphinx, and the Rust crate read `Cargo.toml` themselves. CMake records `Cargo.toml` in `CMAKE_CONFIGURE_DEPENDS` so an existing build directory reconfigures after a bump. Towncrier reads the field through `scripts/anneal_version.py`. Do not write a version into `towncrier.toml`, and do not edit `CHANGELOG.md` by hand. Contributor notes stay in `docs/orgmode/` and are exported automatically by `meerkat.sphinx_site` during `pixi run -e docs docbld`.

`cog bump` does not rewrite `CHANGELOG.md` (`disable_changelog = true`); its pre-bump hook calls `prepare.py` and its post-bump hook verifies every copy with `prepare.py --check`.

`validate-release` reads the workspace manifest, `pyproject.toml`, and `CITATION.cff`, requires them to equal the tag with the leading `v` stripped, and runs `prepare.py --check`. If any copy disagrees, the workflow stops before wheels and nothing is published. The validate step uses `set -euo pipefail` so a failed `test` fails the job.

## Steps

1.  Add towncrier (<https://towncrier.readthedocs.io/en/stable/>) fragments under `docs/newsfragments/` for every user-visible change.
2.  Run `cog bump --auto` (or run `prepare.py X.Y.Z` directly) to update every manifest, `Cargo.lock`, `.zenodo.json`, `codemeta.json`, `include/anneal-version.h`, `README.md`, and assemble `CHANGELOG.md`.
3.  Confirm `prepare.py --check` passes so no drifted copy remains.
4.  A reproducible Meson static archive sets `ANNEAL_REPRODUCIBLE_ARCHIVE=1` and is checked with the two-build comparison on the [Bindings](bindings.md) page. Published wheels leave the variable unset.
5.  Commit. Push `main`.
6.  Create an annotated, signed tag named **exactly** `vX.Y.Z` on that commit (the same object the changelog describes, not a later campaign commit):

``` bash
git tag -a vX.Y.Z <commit> -m "vX.Y.Z"
git push origin vX.Y.Z
```

1.  Confirm the `Release` workflow on that tag is green and that <https://pypi.org/project/anneal/X.Y.Z/> exists.

Do not use `workflow_dispatch` as a substitute for the tag. Dispatch builds artifacts; it does not publish unless `github.ref` is a `v*` tag.

## What the tag starts

On `vX.Y.Z` the workflow builds abi3 wheels, an sdist, and native library tarballs, then publishes the Python artifacts to PyPI. After that upload it publishes `anneal-core` to crates.io if that version is absent, because an upload to crates.io cannot be undone. It also opens the GitHub Release.

## Why 0.8.0 and 0.9.0 were missing from PyPI

PyPI and crates.io stopped at `0.7.2` (`v0.7.2`, 2026-08-01).

- `0.8.0` (2026-08-08) was tagged `0.8.0`, not `v0.8.0`. The workflow never ran. That commit also left `CITATION.cff` at `0.7.2`, so a later `v0.8.0` on the same tree still fails `validate-release`.
- `0.9.0` had matching `0.9.0` metadata and assembled notes (`df28dd2`) and no tag at all.

The corrective tags are `v0.8.0` on `0.8.0` and `v0.9.0` on `df28dd2`. The `0.8.0` tree's workflow file does not `set -e` in validate, so that historical tag can still build wheels even though `CITATION.cff` is `0.7.2`. New tags use the `set -euo pipefail` validator.
