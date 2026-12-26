The GFN2 examples built on ``examples/common/rgpot_eindir.rs`` descend on the energy again.
``rgpot_xtb_force`` already writes the force, -dE/dx in eV/Å.
The callback had negated that buffer a second time before rgpot negated it to make the objective gradient, so every quench climbed.
The callback now publishes the engine force unchanged.
