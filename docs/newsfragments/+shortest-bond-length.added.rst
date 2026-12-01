``TRIPLE_BOND_FRACTION`` is 0.77.
``shortest_bond_length`` is that fraction of the summed covalent radii,
or the full sum when either atomic number is 1.
With species present, contact repair of a declared bond keeps the
distance when ``distance + 0.02`` is at least the greater of the bond
target and ``shortest_bond_length``, and otherwise moves the pair to
that greater length.
With no species present, a declared bond is kept when the distance is
at least ``bond_target``, and otherwise moved to ``bond_target``.
