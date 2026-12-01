``methods::surrogate_level::polish_tip4p_minima`` hops on TIP4P from a
Cartesian start with oxygen first, then polishes the lowest distinct
cages with ``anc_quench::anc_minimize``. The polish keeps up to ``keep``
cages, and one cage when ``keep`` is zero.
The TIP4P hop leaves the caller's ledger uncharged.
Each polish evaluation charges that ledger, and the polish stops when
``Ledger::remaining`` is zero.
The return value is ``SurrogatePolish``, with the cheap-model
``calls``, the cheap hop's ``wall_s``, the ``polished`` count, and the
lowest finished ``best_energy`` and ``best_state``.
