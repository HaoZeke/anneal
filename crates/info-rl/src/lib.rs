#![warn(missing_docs)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]
#![allow(clippy::neg_cmp_op_on_partial_ord)]
//! Unit-free information-theoretic descriptor-RL primitives.
//!
//! - [`gibbs_kl`]: Gibbs--KL variational temperature control (exact affine
//!   energy-scale invariance).
//! - [`cids`]: Contextual Cost-Aware Information-Directed Sampling (exact
//!   2-arm rational information-ratio minimization and budget-regret bound).
//! - [`renyi_bias`]: Scale-free Rényi-2 descriptor repulsion, Good--Turing
//!   novelty estimation, and Schur-complement GP mutual information archive
//!   (with optional `gpr-surrogate` backend).
//! - [`voi_screen`]: Online conjugate Normal--Inverse-Gamma regression with
//!   exact Student-t Expected Value of Quench Continuation (`EVQC_nu`).
//! - [`descriptor`]: Fast scale-free point-cloud / rigid-body invariants plus
//!   an optional bridge to any `descriptor_space::DescriptorSpace`.
//! - [`generic_moves`]: Seven purely geometric, zero-chemistry move arms
//!   operating uniformly on `3N` point clouds and `6M` rigid-body ensembles.

/// Contextual cost-aware information-directed sampling policy.
pub mod cids;
/// Fast scale-free point-cloud invariants and optional descriptor-space bridge.
pub mod descriptor;
/// Seven purely geometric move arms for point clouds and rigid bodies.
pub mod generic_moves;
/// Gibbs--KL variational temperature controller.
pub mod gibbs_kl;
/// Scale-free Rényi-2 novelty archive and Schur-complement mutual information.
pub mod renyi_bias;
/// Online Normal--Inverse-Gamma regression and Student-t VoI quench screening.
pub mod voi_screen;

pub use cids::{ArmSelectionMode, CostIdsPolicy, solve_cids_distribution, solve_two_arm_cids};
#[cfg(feature = "descriptor-space")]
pub use descriptor::ProviderDescriptorMap;
pub use descriptor::{
    DescriptorEval, DescriptorMap, ScaleFreeMomentDescriptor, scale_free_descriptor,
};
pub use generic_moves::{GenericArm, propose_generic_move, separate_generic_contacts};
pub use gibbs_kl::{GibbsKlController, GibbsSolution, gibbs_kl_and_deriv, solve_gibbs_kl};
pub use renyi_bias::{ArchiveBasin, RenyiDescriptorArchive, VisitKind};
pub use voi_screen::{
    PartialQuenchFeatures, ScreenDecision, VoiQuenchScreen, evqc_student_t, student_t_cdf,
    student_t_pdf,
};
