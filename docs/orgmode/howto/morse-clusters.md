# Search Morse Clusters

## Scale the preset to the pair

`Config::recommended` is written in Lennard-Jones diameters, with the pair minimum at 2<sup>(1/6)</sup>. A Morse pair has its minimum at 1, at every range. On reduced units, every length in the preset is 12% too wide for Morse.

`Config::recommended_for_pair(n, kind)` is that rescaling at energy scale 1. Lennard-Jones stays `recommended`. Morse takes the pair minimum. The same call by hand:

``` rust
use anneal_core::methods::cluster_hopping::Config;
use anneal_core::potentials::PairPotential;

let pot = PairPotential::morse(43, 6.0);
let cfg = Config::recommended_with_scales(43, pot.kind().length_scale(), 1.0);
```

`PairKind::length_scale` is `r_min / 2^(1/6)`: 1 for Lennard-Jones and 0.891 for Morse.

## What scales

- These lengths: the step, the neighbour cutoff behind the coordination counts, the merge radius, the container and the minimum separation.
- The two-phase surface's quartic penalty, as an energy per length^4.
- The temperature, which scales with the energy. The Morse well depth is 1, the same as the Lennard-Jones epsilon, so the temperature keeps the preset's value.

The range rho does not enter. At rho = 6 the Morse well has the Lennard-Jones curvature once its minimum is fitted.

## Measured effect

`scripts/morse6_hits.py` runs the search below and writes one row per seed to `data/morse6_hits.csv`. The figure is written to `build/morse6/morse6-hits.svg` from that file.

- N = 35: 7 hits at the pair length, 6 on reduced units, of 16 seeds.

- N = 37: 10 hits at the pair length, 11 on reduced units, of 16 seeds.

- N = 43: 9 hits at the pair length, 12 on reduced units, of 16 seeds.

- N = 44: 12 hits at the pair length, 6 on reduced units, of 16 seeds.

- N = 60: 13 hits at the pair length, 12 on reduced units, of 16 seeds.

- Sizes: N = 35, 37, 43, 44 and 60 at rho = 6.

- Seeds: 12000 to 12015.

- Budget: 100000 calls per run.

- Hit: an energy at or below the Cambridge table energy plus 1e-3, and every gradient component at most 1e-3. The energy test is `energy_hits`.

To reproduce:

``` bash
cargo run --release --example morse_table -- \
  examples/fixtures/morse_ccd.csv 6 35,37,43,44,60 100000 12000 16
```

Append `reduced` to run `Config::recommended` on reduced units.

`Config::for_cluster_with_scales` is `Config::for_cluster` at a caller-supplied length and energy.
