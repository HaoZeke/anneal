Rejected Python input now raises typed exceptions under ``anneal.AnnealError``, a subclass of ``ValueError``.
``anneal.Bounds`` checks its arrays and slack, ``Config.field_names()`` and ``Config.to_dict()`` read the resolved settings, and ``Ledger.quench_boundaries`` lists the recorded relaxation boundaries.
The C ABI gains ``anneal_box_options_default`` and ``anneal_box_minimize_ex`` for every box ensemble setting and its history and coverage counters.
``anneal_box_config_default`` now uses the Rust default budget of 8000 work units instead of 400.
