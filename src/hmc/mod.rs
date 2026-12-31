//! Hamiltonian Monte Carlo inside SA (Method B Phase 1).
//!
//! [`HmcTrajectory`] is a leapfrog, Omelyan or no-U-turn trajectory with
//! Gaussian or q-Gaussian momentum, and [`HmcSaSampler`] steps it behind the
//! shared sampler trait. The kernels are those of [`eindir_sample`].
//!
//! [`crate::hmc::hop`] is a separate consumer of the same theory. It proposes
//! for the basin-hopping chain rather than stepping a continuous SA chain, so
//! it charges an evaluation ledger, carries Stan's full adaptation
//! (dual-averaged step size, windowed metric estimation) per chain, and hands
//! its endpoint to a quench instead of to an acceptance test. None of that fits
//! [`crate::sampler::Sampler`], whose `step` has nowhere to put a ledger.

pub mod hop;
pub mod metric;
pub mod sampler;

use eindir_sample::{EnergyCap, EnergySide};

use crate::error::InputError;

pub use hop::{HopConfig, HopDiagnostics};
pub use metric::MetricKind;
pub use sampler::{HmcSaSampler, HmcTrajectory, try_hmc_sa};

/// A failure of [`eindir_sample`] as this crate's error.
pub(crate) fn refused(err: eindir_sample::Error) -> InputError {
    crate::input::argument(err.to_string())
}

/// Stan's threshold on the energy error, read on both sides.
///
/// A pair driven deep into the `r^-12` wall passes it by far, so what
/// matters is that such a trajectory is counted, not the exact number.
pub(crate) fn energy_cap() -> Result<EnergyCap, eindir_sample::Error> {
    EnergyCap::new(eindir_sample::MAX_ENERGY_ERROR, EnergySide::Absolute)
}
