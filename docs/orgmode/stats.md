# Usage & Adoption Statistics

Public, aggregate adoption and distribution metrics for `anneal` are refreshed automatically each week from public registry and scholarly APIs. Machine-readable snapshot (including longitudinal history): [stats.json](https://anneal.rgoswami.me/_static/stats.json) / [stats.capnp.bin](https://anneal.rgoswami.me/_static/stats.capnp.bin).

## Package Registries & Releases

| Channel | Package / Artifact | Latest | Total Downloads | Recent / Notes |
|----|----|----|----|----|
| [crates.io](https://crates.io/crates/anneal-core) | `anneal-core` | `0.16.0` | 170 | 32 (90d), 9 versions |
| [PyPI](https://pypi.org/project/anneal/) | `anneal` | `0.16.0` | 4,334 | 1,125 (30d), 21 releases |
| [GitHub Releases](https://github.com/HaoZeke/anneal/releases) | `Release assets & installers` | `v0.16.0` | 83 | 14 tagged releases |

## Scholarly Impact & Reproducibility Archives

| Source | Identifier | Citations / Downloads | Views / Notes |
|----|----|----|----|
| anneal (Zenodo) | [<doi:10.5281/zenodo.10672746>](https://doi.org/10.5281/zenodo.10672746) | 0 (Crossref) / 0 (OpenAlex) | paper |
| SA Design Patterns (2023) | [<doi:10.48550/arXiv.2302.02811>](https://doi.org/10.48550/arXiv.2302.02811) | 0 (Crossref) / 0 (OpenAlex) | paper |
| Zenodo Software Concept Archive | [<doi:10.5281/zenodo.10672746>](https://doi.org/10.5281/zenodo.10672746) | 104 unique downloads | 806 unique views all versions |
| Zenodo Reproducibility Archive | [<doi:10.5281/zenodo.20672620>](https://doi.org/10.5281/zenodo.20672620) | 87 unique downloads | 111 unique views paper data |

## Codebase Composition (tokei)

Measured natively with `tokei`: **545,288** source lines of code across **3,424** files (50,223 comments, 62,273 blanks).

| Language | Files | Code    | Comments | Blanks | Share |
|----------|-------|---------|----------|--------|-------|
| Rust     | 604   | 297,925 | 8,594    | 18,975 | 54.6% |
| Python   | 534   | 128,313 | 2,294    | 16,208 | 23.5% |
| C        | 212   | 65,627  | 6,264    | 11,092 | 12.0% |
| AsciiDoc | 339   | 16,821  | 2,887    | 6,472  | 3.1%  |
| Shell    | 206   | 12,867  | 1,420    | 924    | 2.4%  |
| Org      | 52    | 8,782   | 21       | 1,789  | 1.6%  |
| C Header | 93    | 5,565   | 4,149    | 1,742  | 1.0%  |
| JSON     | 55    | 3,128   | 0        | 0      | 0.6%  |
| CMake    | 51    | 1,555   | 632      | 325    | 0.3%  |
| TOML     | 27    | 1,082   | 199      | 165    | 0.2%  |

Repository health: **6,651** commits (2,734 in the last 90d, 6,554 in 365d), **4** authors, **23** tags (latest `v0.16.0`), **8** CI workflow(s), license `MIT`.

## CHAOSS Sustainability & Security

| Metric | Value | Source |
|----|----|----|
| CHAOSS Bus Factor (50% commit share) | 1 | Local git log |
| New Contributors (90d / 365d) | 1 / 3 | Local git log |
| Dependency Freshness (Libyears) | 13.38 libyears (24/33 outdated) | Cargo.lock + crates.io index |
| Software Heritage Archive | `swh:1:snp:112f477bb931935493e9a8d4ce5a38436cc42713` | archive.softwareheritage.org |

## FAIR4RS Readiness (8/8)

| Check | Status | Detail |
|----|----|----|
| FRSM-01 (Persistent Identifier (DOI / SWHID)) | PASS | DOI + Software Heritage SWHID present |
| FRSM-02 (Citation Metadata (CITATION.cff / citations.toml)) | PASS | Both CITATION.cff and citations.toml present |
| FRSM-03 (Software Metadata (codemeta.json / package manifest)) | PASS | codemeta.json present |
| FRSM-04 (Open-Source License (SPDX)) | PASS | Detected license: MIT |
| FRSM-05 (Documentation (README & docs/)) | PASS | README and docs/ directory present |
| FRSM-06 (Versioned Releases (Git tags)) | PASS | 23 version tag(s) detected |
| FRSM-07 (Automated Testing / CI) | PASS | 8 GitHub Actions workflow(s) |
| FRSM-08 (Reproducible Lockfile / SBOM Readiness) | PASS | Present: Cargo.lock, pixi.lock |

## Documentation Traffic

Documentation pages on `anneal.rgoswami.me` use cookieless, privacy-respecting [Antics](https://antics.turtletech.us/) analytics. View the live read-only public dashboard: [Antics public dashboard](https://antics.turtletech.us/share/4f98cfe6-7430-4cfb-b736-77de5ba6f8ae).

| Metric (30d snapshot) | Count   |
|-----------------------|---------|
| Visitor-days          | 54,658  |
| Pageviews             | 141,106 |

| Top Documentation Pages | Visitor-days | Pageviews |
|-------------------------|--------------|-----------|
| `/crates/anneal_core`   | 48,931       | 123,613   |
| `Crawler`               | 6,521        | 16,749    |
| `/tutorials/methods`    | 149          | 149       |
| `/explanation/methods`  | 84           | 127       |
| `/`                     | 72           | 122       |

## Updating These Statistics

This page and `docs/source/_static/stats.json` are regenerated automatically each week by `.github/workflows/update_stats.yml` using `TurtleTech-ehf/meerkat`. Last updated: **2026-12-28T15:50:07Z**.
