The Hamiltonian proposal of the cluster search now uses the no-U-turn
sampler, step search and warmup of ``eindir-sample``.
A search with ``hmc`` set and the same seed takes another path.
The step size, acceptance, reach and charges per hop stay the same
within their spread over seeds.
A proposal that searches for its step charges one evaluation fewer.
Warmups of 1 to 9 hops follow the schedule of ``eindir-sample``.

Every search refuses a target acceptance outside (0, 1).
Every search refuses a tree depth above 20.
A gradient of the wrong length ends the search with
``HopStop::NoTrajectory``, where it panicked before.
A start without a finite gradient counts as a divergence, and the step
search waits for a start that has one.
