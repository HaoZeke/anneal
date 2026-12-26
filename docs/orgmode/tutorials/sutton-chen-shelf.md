# One Sutton-Chen chain on the stored 78-atom start

This page runs one 9-6 N=78 chain from the stored start, then the iso-hop arm on the same start. `scripts/sc96_78_shelf.py` writes `data/sc96_78_shelf.csv` and the blocks below.

The Cambridge Cluster Database lists the global minimum at -19054.3977. The search uses that number only to stop.

## Build the two programs

``` bash
cargo build --release --example sc_h2h --example sc_minima
```

The start is the file stored with this page.

``` bash
START=docs/orgmode/tutorials/starts/sc96-78-seed20003.xyz
SIG=7d6d13bd2eaac63b9bbd156cd516df4ba45fb4ac881cf083f3377c937cd071a5
```

`SIG` is the digest the runner prints as `minima_signature` for this row and size.

## Record the minima of one run

Start with `iso`, one chain of arm 3. `ANNEAL_MINIMA_DB` names the directory that receives every minimum it finds.

``` bash
ANNEAL_MINIMA_DB=db cargo run -q --release --example sc_h2h -- \
  iso 9-6 78 2000000 20003 $START -19054.3977 > iso.out
grep -E '^(spent|best|hit):' iso.out
```

``` example
spent: 27646
best: -19054.3976551075
hit: true
```

The chain reached the global minimum after 27646 calls.

## List the lowest minima

`sc_minima` groups them by energy. Pass it the temperature and the length scale the run printed.

``` bash
cargo run -q --release --example sc_minima -- db $SIG sc9-6-78 10 0.6299605249 3 xyz
```

``` example
system: sc9-6-78
frames: 203
chains: 1
distinct: 93
energy chains bonds 555 421 422 other coordination(z:count)
-19054.397655 1 332 4 94 69 165 4:1,6:20,7:10,8:14,9:10,10:4,12:19
-19052.995717 1 332 4 96 70 162 4:1,5:2,6:16,7:13,8:13,9:10,10:3,11:1,12:19
-19052.921135 1 332 4 96 70 162 4:1,5:2,6:16,7:13,8:13,9:10,10:3,11:1,12:19
```

The chain found 93 distinct minima. The columns 555, 421 and 422 count bonded pairs by their common-neighbour signature. The lowest minimum has 332 bonds, 19 twelve-coordinated atoms, 0 five-coordinated atoms and 1 four-coordinated atoms.

## Run the iso-hop arm

`iso-hop` sets `Config::surface_hop_on_best`. The legacy surface-hop counters stay at zero and the arm matches `iso` on the shelf fixture (`tests/surface_hop.rs`, `surface_hops_run_from_new_bests_only_when_asked`).

``` bash
ANNEAL_MINIMA_DB=db-hop cargo run -q --release --example sc_h2h -- \
  iso-hop 9-6 78 2000000 20003 $START -19054.3977 > hop.out
grep -E '^(surface_hops|surface_descents|hit|hit_calls):' hop.out
cargo run -q --release --example sc_minima -- db-hop $SIG sc9-6-78 10 0.6299605249 3 xyz-hop
```

``` example
surface_hops: 0
surface_descents: 0
hit: true
hit_calls: 27646
system: sc9-6-78
frames: 203
chains: 1
distinct: 93
energy chains bonds 555 421 422 other coordination(z:count)
-19054.397655 1 332 4 94 69 165 4:1,6:20,7:10,8:14,9:10,10:4,12:19
-19052.995717 1 332 4 96 70 162 4:1,5:2,6:16,7:13,8:13,9:10,10:3,11:1,12:19
-19052.921135 1 332 4 96 70 162 4:1,5:2,6:16,7:13,8:13,9:10,10:3,11:1,12:19
```

The iso-hop chain hit: true, after 27646 calls. `surface_hops` and `surface_descents` stayed at 0 and 0; the lowest minimum matched `iso`. It found 93 distinct minima. Its lowest minimum has 332 bonds, 19 twelve-coordinated atoms, 0 five-coordinated atoms and 1 four-coordinated atoms.

## Compare the two lowest structures

``` bash
python3 docs/scripts/plot_sc_coordination.py 0.6299605249 coordination.png \
  "iso lowest, -19054.397655=xyz/sc9-6-78-00.xyz" \
  "iso-hop lowest, -19054.397655=xyz-hop/sc9-6-78-00.xyz"
```

`tests/surface_hop.rs` checks the separate shelf fixture. The flag is `Config::surface_hop_on_best`, described in the [method catalog](../methods/catalog.md).
