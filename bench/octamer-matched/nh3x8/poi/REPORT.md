# Polish on improve, (NH3)8

Seeds 2000-2011, engine b35601b7, harness 0c3cfede. Twelve rows are in `results.csv`. `engine_sha` and `harness_sha` are the eight-character form.

8/12 hits. calls_to_hit median 331761.5. A miss is 332676.

seed 2000 hit 0 calls_to_hit 332676 charged 332675
seed 2001 hit 1 calls_to_hit 331190 charged 332627
seed 2002 hit 1 calls_to_hit 331232 charged 332666
seed 2003 hit 1 calls_to_hit 331241 charged 332656
seed 2004 hit 0 calls_to_hit 332676 charged 332651
seed 2005 hit 1 calls_to_hit 331576 charged 332675
seed 2006 hit 1 calls_to_hit 332181 charged 332675
seed 2007 hit 0 calls_to_hit 332676 charged 332675
seed 2008 hit 1 calls_to_hit 23693 charged 28031
seed 2009 hit 1 calls_to_hit 16633 charged 20300
seed 2010 hit 1 calls_to_hit 331947 charged 332675
seed 2011 hit 0 calls_to_hit 332676 charged 332656

`H2H_POLISH_ON_IMPROVE=1` sets `cfg.polish_on_improve`. The harness target on `cfg.target_energy` is -965.208734903136 eV. Resolved config sha256: 876927f0452637745d4bfe7b24ed773b1b091141e38954ee42f04c665eefbe27.

`calls_to_hit` is the ledger count at the first objective evaluation at or below that target. `recommended_molecular` installs a molecular library, so `CallWall::of` is Covalent. Polish-on-improve evaluations charge through `polish_answer_walled_at`: `polish_improved_answer` matches the wall at `src/methods/cluster_search.rs:2016` of b35601b7, and `led.charge` is at `src/methods/cluster_search.rs:600`. `Ledger::charge` increments `spent` at `src/methods/cluster_hopping.rs:884`. The run stores that `spent` on the next line of `charge`. `polish_calls` in the table is the polish-on-improve charge count. `charged` is the ledger total at stop.

Flag off, A ade36267 against B b35601b7 with the flag off, ABBA, seeds 2000-2001. The rows are in `aa-flag-off.csv`. Bit-identical on hit, calls_to_hit, total and polish calls, and best energy for both seeds. Resolved config sha256 identical for A and B: 6a61b1a66debbed4e27444724056bfb9159d11fd183b16029d69f74613322cab.

These figures are the values printed by `analyze.py`. The flag-off lines are the values printed by `run_aa.py`.

## CORRECTED 2026-11-29

The target string and the config sha256 above are the values of the runs
that were recorded. The harness Hartree factor is now 27.211386245988.
Recomputing every recorded row at tolerance zero does not change the hit
class. The recorded target string stays -965.208734903136.
