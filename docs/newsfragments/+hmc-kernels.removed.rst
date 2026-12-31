The modules ``hmc::integrator``, ``hmc::momentum`` and ``hmc::nuts`` are
gone, and ``HmcTrajectory`` replaces them.
The traits ``Momentum`` and ``HmcIntegrator`` go with their
implementations.
``NutsSaSampler``, ``NutsTransition`` and ``nuts_step`` are gone.
``LeapfrogResult`` and ``OMELYAN_LAMBDA`` are gone.
``HmcSaSampler::with_momentum`` is gone, and the fields of
``HmcSaSampler`` are private.
