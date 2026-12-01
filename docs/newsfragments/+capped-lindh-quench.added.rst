``Config::capped_lindh_quench`` is false in ``Config::with_scales``.
A search quench calls ``anc_quench::anc_minimize_watched`` with
``Config::record_gradient`` as the tolerance when the flag is true,
``Config::species`` is set, ``MoveLibrary::is_molecular`` is true, and
``MoveLibrary::is_rigid_body`` is false.
``cap_atoms`` shortens a trial so the longest atom move is at most the
trust radius, and that radius is at most ``anc_quench::MAX_ATOM_STEP``
(0.2).
``Outcome::branch_draws`` and ``ArchiveOutcome::branch_draws`` count the
fresh-start branches ``Config::branch_on_stall`` actually runs.
``Outcome::branch_spent`` and ``ArchiveOutcome::branch_spent`` count the
charged evaluations spent inside those branches.
``Config``, ``Outcome`` and ``ArchiveOutcome`` have no
``#[non_exhaustive]`` attribute and every field is ``pub``, so a struct
literal written out field by field has to name the fields added since
0.12.0, including ``capped_lindh_quench``, ``cap_escapes``,
``branch_draws`` and ``branch_spent``.
