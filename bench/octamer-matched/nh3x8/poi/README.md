# Polish on improve record

## Scope

1. All 12 rows, with seeds:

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

2. `calls_to_hit` is `Ledger::spent` at the first objective evaluation at or below the harness target. A miss is stored as 332676. `recommended_molecular` installs a molecular library, so `CallWall::of` is Covalent. Polish-on-improve evaluations charge on that ledger through `polish_answer_walled_at`: `polish_improved_answer` matches the wall at `src/methods/cluster_search.rs:2016` of b35601b7, and `led.charge` is at `src/methods/cluster_search.rs:600`. `Ledger::charge` does `self.spent += 1` at `src/methods/cluster_hopping.rs:884`.
