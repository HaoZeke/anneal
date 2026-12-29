anneal-core now uses rgmin 2.3 and eindir-core 0.8.
A Rust project can use anneal-core together with rgmin 2.3 again.
Rust code that hands its own objective to anneal-core has to use eindir-core 0.8 too, where ``eindir_objective_t`` has the new field ``descriptor``.
The C interface of anneal-core does not change.
