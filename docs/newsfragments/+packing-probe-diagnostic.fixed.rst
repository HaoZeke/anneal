The generic packing probe relaxes its candidates as diagnostic quenches.
Through ``search_from`` those quenches used the walk's own quench, so the
surface portfolio counted each probe screening pass as a hop of the held
block and each probe minimum as a block result. That moved the block
boundary and the reward of later blocks. ``search_from`` now honours
``Ledger::is_diagnostic_quench``: a diagnostic quench descends on the
plain surface and leaves the portfolio and the local-step decision with
the walk.
