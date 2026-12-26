# Local polish through rgmin

## Local polish through rgmin

Cluster hopping relaxations use `anneal_core::methods::warm_lbfgs::WarmLbfgs`, a handle around `rgmin::Lbfgs`. The two-loop recursion, the 7.20 scale, and the strong Wolfe search live in rgmin. This crate keeps the forget / watch / budget surface the chain needs.

A `rgmin::Lbfgs::default()` takes no line search. It caps the longest displacement of an atom at 0.2 in the unit of the coordinates, which is a different fraction of a bond on every surface. `wolfe_lbfgs` in the same module selects the search, and every relaxation of this crate starts from it.

Box and portfolio polish still use the homemade bounded L-BFGS in `local_polish.rs` (Armijo backtrack, active-set projection). That is a different solver from the cluster quench. Do not assume a CUTEst hop is `rgmin`.

The production choice is L-BFGS with strong Wolfe (Liu and Nocedal 1989; Nocedal and Wright 7.4 and algorithms 3.5–3.6). SciPy L-BFGS-B is the bound-constrained reference this handle was measured against. See the rgmin SOTA page in that crate's `docs/orgmode/reference/sota.org`.
