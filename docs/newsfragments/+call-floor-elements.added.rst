``Config::call_floor_elements`` names each point's atomic number, and
``element_call_floor`` sets that pair's floor to 0.70 of the summed
covalent radii or to ``Config::call_floor``, whichever is larger.
Si-Si is 1.55 angstroms and C-C is 1.06 angstroms, and a count other
than the point count is refused.
``CallFloor`` holds that absolute floor and the optional element list.
``clears_call_floor`` reports whether every coordinate is finite and
every pair lies past a floor.
``open_call_floor`` separates pairs at or inside a floor along their
axis and returns whether the result clears the floor.
``CallFloor::of`` returns that floor when ``Config::call_floor`` is set,
carrying ``Config::call_floor_elements``.
``CallFloor::overlap`` uses ``OVERLAP_CALL_LIMIT`` (0.90) with no element
list.
``CallFloor::pair`` is the floor of one pair.
``CallFloor::clears`` reports whether every coordinate is finite and
every pair lies past its own floor.
``CallFloor::open`` separates pairs at or inside their floor and returns
whether the result clears.
