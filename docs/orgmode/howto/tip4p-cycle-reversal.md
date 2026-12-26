# Turn hydrogen-bond cycle reversal off

The rigid water presets reverse directed hydrogen-bond cycles as one of their moves. Their water model is the transferable intermolecular potential with four points (TIP4P). This guide turns that move off on a preset, and counts the accepted hops each move made. Use it to compare a search with and without the move on your own clusters.

## Switch the move on the preset

Three presets turn the move on: `Config::for_tip4p`, `Config::recommended_tip4p` and `Config::communicating_tip4p`. The switch is `reverse_cycles` on `MoveLibrary::RigidBody`. Set it to `false` before the search starts.

``` rust
use anneal_core::methods::cluster_hopping::{Config, MoveLibrary};

let mut cfg = Config::recommended_tip4p(12);
if let MoveLibrary::RigidBody { reverse_cycles, .. } = &mut cfg.move_library {
    *reverse_cycles = false;
}
```

The library then offers `rkick`, `rtrans`, `rrot`, `rtrans1`, `rreor` and `rreloc`. `rcycle` is the arm this switch removes. The Python `Config` has no switch for this move.

## Count accepted hops per move

`Outcome::accepted_transitions` records every accepted hop with the name of the move that proposed it. This program runs one start with the move on and then off, at 200,000 calls each. The objective is `GminTip4p`, so the program installs its body frame with `gmin_water_geometry`. The move finds the hydrogens through that geometry.

``` rust
use std::collections::BTreeMap;

use anneal_core::methods::cluster_hopping::{Config, Ledger, MoveLibrary};
use anneal_core::methods::cluster_search::search_from;
use anneal_core::potentials::{GminTip4p, gmin_water_geometry, random_tip4p_cluster};
use rand::SeedableRng;
use rand::rngs::StdRng;

fn main() {
    let n = 12;
    let water = GminTip4p::new(n);
    let start = random_tip4p_cluster(n, &mut StdRng::seed_from_u64(7));
    for reverse in [true, false] {
        let mut cfg = Config::recommended_tip4p(n);
        cfg.rigid_body_geometry = Some(gmin_water_geometry());
        if let MoveLibrary::RigidBody { reverse_cycles, .. } = &mut cfg.move_library {
            *reverse_cycles = reverse;
        }
        let mut ledger = Ledger::new(200_000);
        let (out, _) = search_from(&water, &cfg, &mut ledger, start.view(), 1).expect("finite start");
        let mut accepted: BTreeMap<&str, usize> = BTreeMap::new();
        for t in &out.accepted_transitions {
            *accepted.entry(t.action.as_str()).or_default() += 1;
        }
        println!("reverse_cycles: {reverse}");
        println!("best: {:.6}", out.best);
        println!("accepted: {accepted:?}");
    }
}
```

It prints `reverse_cycles`, the best energy, and the accepted count of each move. One start cannot rank two settings. Run many seeds and pair the runs by seed. [Hydrogen-bond cycle reversal](../explanation/water-cycle-reversal.md) describes the move. The rows of its size-and-seed comparison are not in the repository.

## See also

- [Rigid water moves](../reference/rigid-water-moves.md) for every move and setting.
- [Find a water cluster minimum](../tutorials/water-hopping.md) for a first run from the command line.
