The Rust searches have checked forms with the prefix ``try_``, such as ``try_projected_gradient_polish`` and ``Config::try_for_molecular``.
They return an ``InputError`` for a box, a start, a number or a count that the plain form panics or aborts on.
``try_search_box`` builds a box that every search accepts, and ``try_hmc_sa`` is the Hamiltonian search of ``anneal.run_hmc``.
