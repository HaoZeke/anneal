``Metropolis``, ``GelmanRubin`` and ``rhat_series`` use the formulas of
``eindir-sample``.
A Metropolis probability can differ by one unit in the last place.
An ``f32`` probability can differ by more.
Its exponent is formed in double precision and rounded once.
``GelmanRubin::compute`` returns infinity for chains of unequal length.
