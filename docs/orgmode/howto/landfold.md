# Map a minima book with landfold

`landfold` places every minimum of a book on the plane by landmark sketch-map. Funnels and structural families separate, near-identical minima stay together, and minima found later can be added without moving the old ones. A seed fixes the map bit for bit at any thread count. The explains the choice of method and gives the benchmark.

## Inputs

A book is a `.min` dump, one minimum per line with the energy and then 3N coordinates, or a multi-frame `.xyz` file. Each minimum becomes one row of a packing-identity descriptor. The descriptor comes from the Descriptor Embedding and Clustering for Atomistic-environment Framework (DECAF). A row is the class histogram of the atoms of a minimum on one codebook shared by the book. Rows are compared by L1 distance. Any other descriptor matrix can be folded directly.

If you have no book at hand, the `landfold_lj_book` example writes one. It is the 38-atom Lennard-Jones (LJ38) book of the benchmark, with 2000 distinct minima from seed 38. Run the example from the repository root:

``` bash
cargo run --release --example landfold_lj_book -- 38 2000 38 lj38.min \
    tests/fixtures/lj38_fcc.xyz tests/fixtures/lj38_ico.xyz
```

## Command line

`.cargo/config.toml` puts the binary in `../tmp/anneal-target`, not in `target/release`. `cargo run` finds it.

``` bash
cargo run --release --bin anneal -- landfold --help
cargo run --release --bin anneal -- landfold lj38.min --seed 0 --format csv --quiet --out lj38.csv
cargo run --release --bin anneal -- landfold lj38.min --seed 0 --format json --out lj38.json --dump-descriptors lj38.desc.csv
cargo run --release --bin anneal -- landfold --descriptors lj38.desc.csv --metric l2 --out again.csv
```

If you pass more than one book, landfold reads them in order and folds them as one. The comma-separated values (CSV) output has one row per minimum, in book order. Its columns are `index,energy,x,y,landmark,family,community`. `landmark` is 1 for a landmark. `family` and `community` are the DECAF family and occupied-class community. `community` is empty when a minimum has none.

The JavaScript Object Notation (JSON) output is a single object. It has `kind` ("landfold"), `n`, `landmarks`, `sigma`, `sigma_low`, `high`, `low`, `stress`, `spectrum` and `points`. Each point carries the CSV fields. The output format follows the extension of `--out`, or `--format csv|json`.

The `--dump-descriptors` output parses back to equal doubles. Folding that file with `--descriptors` therefore gives the map of the book bit for bit.

The options below control how landfold folds a book.

| option | default | meaning |
|----|----|----|
| `-o`, `--out FILE` | standard output | write the map here |
| `--format` | from `--out` | `csv` or `json`; `csv` when `--out` has none |
| `--descriptors` | off | read each BOOK as CSV descriptor rows |
| `--dump-descriptors FILE` |  | also write the descriptor rows as CSV |
| `--seed N` | 0 | first landmark and eigensolve start |
| `--landmarks M` | 400 | farthest-point landmarks |
| `--sigma S` | auto | high-dimensional switch scale |
| `--sigma-scale F` | 0.5 | auto sigma as F times median landmark distance |
| `--sigma-low S` | sigma | map switch scale |
| `--high A,B` | 2,4 | high-dimensional switch exponents |
| `--low a,b` | 2,4 | map switch exponents |
| `--grid G` | 21 | grid nodes per dimension; 0 skips the grid |
| `--iterations K` | 200 | L-BFGS iterations per stage |
| `--mix M1,...` | 1,0.5,0.25,0.1,0 | raw-distance weight of each stage |
| `--weight-power G` | 0.5 | landmark weight is Voronoi population to G |
| `--metric` | l1 | row distance, `l1` or `l2` |
| `--threads T` | all cores | worker threads |
| `-q`, `--quiet` | off | drop the timing summary on standard error |
| `-h`, `--help` |  | print the usage text and exit |

A summary on standard error gives sigma, the final stress, and the read and fold times. It also gives lambda1 and lambda2 of the landmark multidimensional scaling (MDS) start. `-q` drops it.

## Plot the map

Any plotting tool can read the `x`, `y` and `energy` columns of the CSV. The figure below comes from `docs/figures/landfold/plot_map.py`, which writes the LJ38 book above, folds it with `anneal landfold --seed 0` and plots `x` against `y` colored by `energy`. Run it from the repository root, with matplotlib installed:

The plot script reads `$CARGO_TARGET_DIR/release`, or `target/release` when that variable is unset. Point it at the directory above.

``` bash
cargo build --release --bin anneal --example landfold_lj_book
CARGO_TARGET_DIR=../tmp/anneal-target python docs/figures/landfold/plot_map.py
```

<figure>
<img src="../../figures/landfold/lj38-map.png" />
<figcaption>The LJ38 book folded by <code class="verbatim">anneal landfold --seed 0</code> and colored by energy, with a star on the lowest minimum.</figcaption>
</figure>

## Python

The two fixtures are the funnel bottoms the example starts from. `lj38.min`, once the example has written it, is the same call with that path.

``` python
import anneal

fold = anneal.landfold_book(
    ["tests/fixtures/lj38_fcc.xyz", "tests/fixtures/lj38_ico.xyz"],
    seed=0,
    landmarks=2,
)
x, y = fold["xy"].T
energy = fold["energy"]

more = anneal.landfold(fold["rows"], seed=0, landmarks=2)
placed = fold["map"].project(fold["rows"][:1])
```

Both calls take the options of the command-line interface (CLI) as keywords. These include `landmarks`, `sigma_scale`, `high` and `threads`. They return a dict with `xy`, `landmarks`, `sigma`, `sigma_low`, `high`, `low`, `stress`, `spectrum` and `map`. `landfold_book` adds `energy`, `rows`, `family` and `community`, with -1 for no community. `map.project` places rows against the fixed landmarks, and `map.landmark_xy` and `map.weights` expose the fit.

## Rust

``` rust
use anneal_core::landfold::{LandfoldConfig, book_descriptors, landfold, read_book};

let book = read_book("lj38.min".as_ref())?;
let coords: Vec<Vec<f64>> = book.iter().map(|m| m.coordinates.clone()).collect();
let rows = book_descriptors(&coords)?;
let fold = landfold(&rows.rows, &LandfoldConfig { seed: 0, ..LandfoldConfig::default() })?;
let new_xy = fold.map.project(&rows.rows[0]);
```

`Landfold` has `xy`, `landmarks`, `map`, `stress` and `spectrum`. `LandfoldMap::project` and `project_distances` place one new row. `farthest_point_landmarks` and `classical_mds` are public for other uses.

## Snakemake

In the anneal_repro workflow, `landfold/Snakefile` runs the CLI per book in its `landfold_coords` rule. The rule writes `results/maps/{book}.csv`.
