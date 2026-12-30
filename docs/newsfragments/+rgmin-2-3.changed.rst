anneal-core now uses rgmin 2.3 and eindir-core 0.8.
A Rust project can use anneal-core together with rgmin 2.3 again.
Rust code that hands its own objective to anneal-core has to use eindir-core 0.8 too, where ``eindir_objective_t`` has the new field ``descriptor``.
The C interface of anneal-core does not change.
``anneal.Bounds`` and ``make_bounds`` raise ``BoundsError`` for an infinite side, an empty box and an infinite ``slack``.
Before, they built the box, and every search refused it when a side was infinite or the box was empty.
``Bounds.clip`` raises ``ValueError`` for a point of the wrong length, where it panicked before.
