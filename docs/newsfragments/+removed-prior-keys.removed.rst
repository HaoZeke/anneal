``Config::prior_reseed``, ``Config::prior_growth``, ``Config::prior_core``,
``Config::prior_handover`` and ``Config::prior_motif`` are removed, and
``reseed_hops`` is removed from ``ContinuousSymmetry::Measure``.
The measure variant's field is ``interval``.
``REMOVED_PRIOR_KEYS`` lists those six names.
``Config`` and ``ContinuousSymmetry`` have no ``#[non_exhaustive]``
attribute, so a struct literal or a ``Measure`` pattern that names a
removed field fails to compile.
``Config::validate_toml_keys`` and ``Config::validate_json_keys`` return
``RemovedConfigKeyError`` when a document sets one of the six.
``RemovedConfigKeyError`` is exhaustive.
Its public fields are ``key: String`` and ``message: String``.
``key`` is the rejected key, path, switch, knockout or environment
variable, and ``message`` is the diagnostic ``Display`` writes.
A path ``reseed_hops`` or ``continuous_symmetry.reseed_hops`` says the
key was removed (inert since 1c1b1238) and that
``ContinuousSymmetry::Measure`` takes only ``interval``.
Each other removed key says the key was removed (inert since 1c1b1238)
and tells the caller to remove it, naming ``prior_soap`` as what remains.
Deserializing ``ContinuousSymmetry`` from TOML or JSON that sets
``reseed_hops`` fails, and the error text names ``reseed_hops`` and
says the key was removed.
``CampaignConfig::parse`` reports ``campaign file rejected`` followed by
that message.
``anneal.Config.validate_toml`` and ``anneal.Config.validate_json`` raise
``ValueError`` with the message.
A ``continuous_symmetry`` dict on ``anneal.Config`` that contains one of
the six keys raises ``ValueError`` saying the key was removed (inert
since 1c1b1238) and that ``ContinuousSymmetry::Measure`` takes only
``interval``.
Reading any of the six names on an ``anneal.Config`` raises
``AttributeError``.
``Config::parse_prior_switches`` returns ``PriorSwitches``, whose
fields are ``soap`` and ``all_off``.
``Config::check_removed_env`` and ``Config::check_removed_env_vars``
return ``RemovedConfigKeyError`` when ``H2H_HANDOVER``, ``PRIOR_RESEED``,
``PRIOR_GROWTH``, ``PRIOR_CORE``, ``PRIOR_HANDOVER`` or ``PRIOR_MOTIF``
has a trimmed value that contains a character. The message says the
environment variable was removed (inert since 1c1b1238) and tells the
caller to unset it.
``anneal.Config.parse_prior_switches`` raises ``ValueError`` for
``reseed``, ``prior_reseed``, ``growth``, ``prior_growth``, ``core``,
``prior_core``, ``handover``, ``prior_handover``, ``motif`` and
``prior_motif``. The message says the prior switch was removed (inert
since 1c1b1238) and names ``soap``, ``0``, ``none`` and ``1`` as the
supported tokens.
Passing one of the six names as a keyword to ``cluster_search`` raises
``TypeError``.
