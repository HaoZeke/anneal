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

`calls_to_hit` is the ledger count at the first objective evaluation at or below that target. Polish-on-improve evaluations go through the same counter: `polish_answer_at` calls `ledger.charge` at `src/methods/cluster_search.rs:1977` of b35601b7, and `Ledger::charge` increments `spent` at `src/methods/cluster_hopping.rs:884`. The run stores that `spent` on the next line of `charge`. `polish_calls` in the table is the polish-on-improve charge count. `charged` is the ledger total at stop.

These figures are the values printed by `analyze.py`.
