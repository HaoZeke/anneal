Cap the ``rgmin`` dependency to ``>=2.1.0, <2.3`` in ``Cargo.toml`` so fresh downstream lockfiles stay on ``eindir-core`` 0.6 and do not pull ``rgmin`` 2.3's ``eindir-core`` 0.8 alongside it.
