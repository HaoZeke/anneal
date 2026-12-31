``HmcSaSampler`` runs an ``HmcTrajectory`` on the kernels of
``eindir-sample``, and it covers the no-U-turn tree as well.
``HmcSaSampler::new`` and ``with_initial_pos`` return a ``Result``.
A tree depth has to lie in 1 to 20.
The same seed gives another ``run_hmc`` and ``try_hmc_sa`` run.
The portfolio also takes another path once its HMC arm has run.

An accepted step calls the objective once, where it called it twice.
A trajectory that ends outside the box costs no call at its end.
A gradient that is not finite ends the trajectory at once.
A temperature that is not finite and positive ends the run as an error.
Such a run went on before, with every step rejected.
A gradient of the wrong length is an ``InputError`` from ``try_hmc_sa``,
where it panicked before.
``run_hmc`` keeps its ``TypeError`` for one.
