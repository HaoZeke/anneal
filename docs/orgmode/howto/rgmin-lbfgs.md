# Local polish through rgmin

## Local polish through rgmin

Cluster hopping relaxations use `anneal_core::methods::warm_lbfgs::WarmLbfgs`, a handle around `rgmin::Lbfgs`. The two-loop recursion, the 7.20 scale, and the strong Wolfe search live in rgmin. This crate keeps the forget / watch / budget controls the chain needs.

A `rgmin::Lbfgs::default()` takes no line search. It caps the longest displacement of an atom at 0.2 in the unit of the coordinates, which is a different fraction of a bond on every surface. `wolfe_lbfgs` in the same module selects the search, and every relaxation of this crate starts from it.

Box and portfolio polish still use the homemade bounded L-BFGS in `local_polish.rs` (Armijo backtrack, active-set projection). That is a different solver from the cluster quench. Do not expect a CUTEst hop to use `rgmin`.

The production choice is L-BFGS with strong Wolfe (Liu and Nocedal 1989; Nocedal and Wright 7.4 and algorithms 3.5–3.6). SciPy L-BFGS-B is the bound-constrained reference this handle was measured against. See the rgmin SOTA page in that crate's `docs/orgmode/reference/sota.org`.

On a non-reactive covalent library the cluster quench keeps each `WarmLbfgs` trial inside `bond_tolerance` times the covalent radii. An empty memory would otherwise open one coordinate unit along the steepest direction and stretch a declared bond past that check. The reduced preconditioned step skips this ceiling: its coordinates are not Cartesian lengths.
