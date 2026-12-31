``HmcTrajectory`` states how a Hamiltonian proposal moves.
``leapfrog``, ``omelyan`` and ``no_u_turn`` pick the map and its length.
``with_q`` picks q-Gaussian momentum.
Each of them checks its arguments and returns an ``InputError``.
