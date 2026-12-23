**Breaking:** ``PesExplorationConfig::saddle_time_step`` sets the opening time
step of the climb to a saddle. A literal that names every field needs the new
one. The default of 0.1 suits energies in eV and lengths in angstrom; a surface
in other units needs its own value. A climb along a stiff curved valley no
longer leaves the valley at its start.
