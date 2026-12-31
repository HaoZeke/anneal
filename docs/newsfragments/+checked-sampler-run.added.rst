``Sampler::try_step`` is the checked form of ``Sampler::step``.
``try_run_rs`` is the checked form of ``run_rs``.
A sampler returns an ``InputError`` from ``try_step`` when no later step
can repair the failure.
``try_run_rs`` ends the run at that step and returns the error.
``run_rs`` panics with the text of the error.
Samplers that define only ``step`` need no change.
