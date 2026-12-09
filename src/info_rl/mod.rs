//! Information-Theoretic Descriptor-RL Global Optimization (`info_rl`).
//!
//! Re-exports the standalone [`::info_rl`] primitives (`gibbs_kl`, `cids`,
//! `renyi_bias`, `voi_screen`, `descriptor`, `generic_moves`) alongside the
//! `anneal-core` basin-hopping driver [`crate::info_rl::engine`].

pub use ::info_rl::{cids, descriptor, generic_moves, gibbs_kl, renyi_bias, voi_screen};
pub mod engine;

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
