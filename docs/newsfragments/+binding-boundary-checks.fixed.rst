The C box search refuses a negative DLPack shape, misaligned data, an overflowing box width and a start that is not finite.
``anneal_box_options_default`` writes only the bytes its caller names in ``struct_size``, so the caller sets ``struct_size`` first.
``Config::validate`` reports a configuration the cluster search cannot run, and the search returns ``SearchError::InvalidConfig`` instead of panicking.
A NaN or infinite ``step0`` or ``grad_tol`` raises ``InvalidArgumentError``, and ``ras=True`` is refused for a ``Config`` with species or molecules.
