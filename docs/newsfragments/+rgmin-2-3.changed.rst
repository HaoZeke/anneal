anneal-core now uses rgmin 2.3 and eindir-core 0.8.
A Rust project can use anneal-core together with rgmin 2.3 again.
Rust code that hands its own objective to anneal-core has to use eindir-core 0.8 too, where ``eindir_objective_t`` has the new field ``descriptor``.
The functions and types of the C header of anneal-core do not change.
The shared library also exports the C functions of eindir-core, and those are now the ones of 0.8: ``eindir_objective_t`` is 8 bytes longer, and ``eindir_objective_new`` returns null for a side that is infinite or not a number and for a pair out of order.
In Python, ``anneal.Bounds`` and ``make_bounds`` raise ``BoundsError`` for an infinite side, an empty box and an infinite ``slack``.
Before, they built such a box, and its ``contains`` and ``clip`` worked.
Every search refused a box with an infinite side or without dimensions, but the ``*_objective`` searches ran with an infinite ``slack``; pass a large finite one instead.
``Bounds.clip`` raises ``ValueError`` for a point of the wrong length, where it panicked before.
