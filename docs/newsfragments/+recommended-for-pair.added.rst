``Config::recommended_for_pair`` applies ``Config::recommended`` at a
unit-depth pair potential's own length scale and unit depth, so
Lennard-Jones keeps the diameter the preset was measured in.
``h2h_morse`` uses it when ``H2H_PAIR_SCALE`` is ``1`` and keeps
``Config::recommended`` for every other state of that variable.
