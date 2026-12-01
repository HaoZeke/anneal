``DEFAULT_HIT_TOL`` is 1.0e-3 and ``SEARCH_HIT_TOL`` is 1.0e-4.
``energy_hits`` is true when ``energy``, ``target`` and ``tol`` are
finite, ``tol`` is at least zero, and ``energy <= target + tol``.
Both constants and ``energy_hits`` live in ``target_tol``, and the crate
root re-exports them.
``anneal._core`` exposes them, and ``anneal`` imports them.
The Python ``energy_hits`` defaults ``tol`` to 1e-3.
