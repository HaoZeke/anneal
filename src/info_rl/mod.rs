//! Information-Theoretic Descriptor-RL Global Optimization (`info_rl`).
//!
//! A single unified, unit-free, chemistry-agnostic basin-hopping architecture
//! replacing ad-hoc size cutoffs, point-group projections, and fixed energy
//! scales with four mathematically grounded components whose key theorems are
//! formally machine-checked in Lean 4 (`proofs/lean/info_rl/`):
//!
//! - [`gibbs_kl`](crate::info_rl::gibbs_kl): Gibbs--KL variational temperature control (exact affine
//!   energy-scale invariance).
//! - [`cids`](crate::info_rl::cids): Contextual Cost-Aware Information-Directed Sampling (exact
//!   2-arm rational information-ratio minimization and budget-regret bound).
//! - [`renyi_bias`](crate::info_rl::renyi_bias): Scale-free Rényi-2 descriptor repulsion, Good--Turing
//!   novelty estimation, and Schur-complement GP mutual information archive
//!   (with optional `gpr_optim` `GprScalarSurrogate` backend).
//! - [`voi_screen`](crate::info_rl::voi_screen): Online conjugate Normal--Inverse-Gamma regression with
//!   exact Student-t Expected Value of Quench Continuation (`EVQC_nu`).
//! - [`descriptor`](crate::info_rl::descriptor): Fast scale-free point-cloud / rigid-body invariants plus
//!   a bridge to any [`crate::descriptor_space::DescriptorSpace`] (including
//!   PET-MAD internal neural representations).
//! - [`generic_moves`](crate::info_rl::generic_moves): Seven purely geometric, zero-chemistry move arms
//!   operating uniformly on `3N` point clouds and `6M` rigid-body ensembles.

pub mod cids;
pub mod descriptor;
pub mod engine;
pub mod generic_moves;
pub mod gibbs_kl;
pub mod renyi_bias;
pub mod voi_screen;

pub use cids::{ArmSelectionMode, CostIdsPolicy, solve_cids_distribution, solve_two_arm_cids};
pub use descriptor::{
    DescriptorEval, DescriptorMap, ProviderDescriptorMap, ScaleFreeMomentDescriptor,
    scale_free_descriptor,
};
pub use engine::{InfoRlConfig, InfoRlOutcome, run_info_rl};
pub use generic_moves::{GenericArm, propose_generic_move, separate_generic_contacts};
pub use gibbs_kl::{GibbsKlController, GibbsSolution, gibbs_kl_and_deriv, solve_gibbs_kl};
pub use renyi_bias::{ArchiveBasin, RenyiDescriptorArchive, VisitKind};
pub use voi_screen::{
    PartialQuenchFeatures, ScreenDecision, VoiQuenchScreen, evqc_student_t, student_t_cdf,
    student_t_pdf,
};
