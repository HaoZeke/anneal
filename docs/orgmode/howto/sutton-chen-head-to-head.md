# Compare Search Arms on a Sutton-Chen Cluster

This guide shows how to run `examples/sc_h2h.rs` over a range of seeds, score the arms, and compare them with another code. The [Sutton-Chen shelf tutorial](../tutorials/sutton-chen-shelf.md) introduces that runner, so read it first.

## Choose an arm

Start by choosing which of the four arms to run. Each of them runs arm 3, the orbit-completion search, in Cambridge reduced units. The Metropolis temperature is the published basin-hopping temperature of the row.

| arm       | chains | surface hops     |
|-----------|--------|------------------|
| `iso`     | 1      | no               |
| `ens`     | 4      | no               |
| `iso-hop` | 1      | set, not applied |
| `ens-hop` | 4      | set, not applied |

The `ens` chains split the budget and share one exact minimum history. They take turns, so a run repeats exactly on one thread. The hop arms set `Config::surface_hop_on_best`. The search records the flag and does not quench the candidates. The [method catalog](../methods/catalog.md) describes the flag and `packing::surface_hops`.

## Give every code the same starts

A fair comparison starts both codes from the same structures. The runner reads its start from a Cartesian coordinate (XYZ) file with `n` atoms. Store one start per seed and pass the same file to the other code. Then the two codes differ only in their search.

## Run a seed range

To run an arm over a seed range, pass the arm, the row, the size, the energy-call budget, the seed, the start and the reference energy. The reference only decides when a run stops. A run hits once a validated quench is at or below the reference plus 0.001.

``` bash
mkdir -p runs/iso-hop
for seed in $(seq 9532 9563); do
  cargo run -q --release --example sc_h2h -- iso-hop 9-6 78 2000000 $seed \
    starts/n78/seed$seed.xyz -19054.3977 > runs/iso-hop/seed$seed.out
done
```

## Read one run

To read a run, look up the keys it prints. Each output line is a key and a value, and the keys below answer most questions.

`hit`  
Its value is `true` once a validated quench reaches the reference window.

`hit_calls`  
Energy calls spent before the hit.

`hit_minimisations`  
Full quenches done by that point.

`best`  
Lowest validated energy.

`full_quenches`  
Full quenches over the whole run.

`screen_calls`  
Calls spent on short screening descents.

`surface_hops`  
Legacy surface-hop counter; stays `0` because `outcome.surface_hops` is fixed at `(0, 0, 0.0)` and the hop loop does not quench surface candidates.

`surface_descents`  
Legacy surface-descent counter (second element of `outcome.surface_hops`); stays `0` because candidates are not quenched.

`resolved_sha256`  
Digest of the resolved configuration.

The digest changes only when the configuration does. The output repeats for two runs with the same digest, start and seed.

## Score and plot the arms

To score the arms, pass one directory per arm to `docs/scripts/plot_sc_hits.py`. The script also reads one JavaScript Object Notation (JSON) file per seed from another code, with the keys `hit` and `calls_at_hit`. It prints the hits, the median calls to hit, the mean penalised average runtime with factor 2 (PAR-2) and a paired p-value against the first label. PAR-2 charges a miss twice the budget. The p-value comes from a two-sided sign-flip test on the per-seed PAR-2 differences.

``` bash
python3 scripts/sc96_78_hits.py
```

The script draws the figure with `docs/scripts/plot_sc_hits.py` from the run logs.

``` example
label hits median_calls_to_hit mean_par2 paired_p
gmin 20/32 1272371 2187979 -
iso 23/32 588617 1570333 0.0562
iso-hop 23/32 588617 1570333 0.0562
```

The table is written from `data/sc96_78_hits.csv`. The figure is written to `build/sc96-78/hits.png`. GMIN is the Wales program at SVNREV aac1548a, linked against OpenBLAS. Its rows are those of harness 9149d1b0, one seed at a time on one core, from `scripts/metal_h2h/enter_sc96_gmin.sh`. Its file is the 9-6 row of `scripts/metal_h2h/run_sc.py`: temperature 10, step 0.251984, the container GMIN sizes for Sutton-Chen, and the quench block there. `gmin` hits 20 of 32 seeds, median 1272371 calls to a hit. It misses 12. `iso` hits 23 of 32 seeds, median 588617 calls to a hit. It misses 9. `iso-hop` hits 23 of 32 seeds, median 588617 calls to a hit. It misses 9. The earlier GMIN rows, with temperature 0.8, step 0.40 and a container radius of 30, hit 0 of 32 seeds. They are kept in the file. When a curve rises earlier, its arm solves more seeds at a smaller budget. The paired p-value comes from a sign-flip test on the per-seed differences. The test flips the sign of each seed's difference at random. It then counts how often the flipped mean is at least as large as the observed one. A small value means the gap is unlikely to come from the seeds alone.

## Split the cost

To see where a gap in calls comes from, split the calls to hit into two factors. Calls to hit are quenches to hit times calls per quench. Divide `hit_calls` by `hit_minimisations` for the calls per full quench. That figure includes the screening calls, which are a small share for these rows. Even with cheaper quenches, a code can still lose when it needs more of them.
