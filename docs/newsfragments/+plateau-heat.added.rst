``Config::plateau_heat`` doubles the Metropolis temperature and the
lattice-exchange temperature on each escape plateau, up to four times
the preset, and returns both to the preset when a new lowest minimum
is recorded. The proposal step stays the configured length, the flag
defaults off so the walk keeps the preset temperatures, and
``h2h_gmin_proof``, ``h2h_morse`` and ``h2h_metal`` turn it on when
``H2H_PLATEAU_HEAT`` is ``1``.
