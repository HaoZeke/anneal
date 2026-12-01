``ChargeName`` names a ledger counter.
``Ledger::charges`` returns those counters as ``ChargeSplit``.
``ChargeSplit::named`` sums every counter except ``unnamed``.
``ChargeSplit::total`` adds ``unnamed`` to that sum.
``ChargeSplit::internal`` sums ``lattice``, ``reoccupy``, ``quench`` and
``settle``. Those four stay out of the Python objective.
``Ledger::with_charge_name`` records its body under the given name and
then restores the previous name. A nested call restores the outer name
first.
``ChargeSplit::absorb_paid`` merges another split for a paid count.
Units above that count are clipped from unnamed, then probe, reoccupy,
lattice, settle, quench, closure, check, full and screen.
A shortfall is added to unnamed.
``Ledger::assert_named_charges`` returns ``SearchError::UnnamedCharge``
when the unnamed count is above zero.
``Ledger::absorb_charges`` folds another ledger's spent into this one
through ``absorb_paid``, clipping that spent to the budget still
unpaid, and returns whether the side's spent was within
``Ledger::remaining``.
