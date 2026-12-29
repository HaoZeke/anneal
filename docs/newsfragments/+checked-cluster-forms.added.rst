``Config::try_for_scales``, ``Config::try_with_species``, ``Config::try_with_rigid_bodies`` and ``Config::try_recommended_for_pair`` are the checked forms of the cluster presets.
``Config::try_update`` changes settings and keeps the change only when ``Config::check_settings`` finds every setting in its documented range.
The built-in potentials, the coordinate helpers of water and the annealing schedules and moves have ``try_`` forms that return an ``InputError``.
``InputError::MissingKernels`` and ``SearchError::InvalidInput`` are new.
