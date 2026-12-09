#![warn(missing_docs)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]
#![allow(clippy::neg_cmp_op_on_partial_ord)]
//! Gradient-enhanced Gaussian-process surrogates over invariant descriptors
//! and optional `gpr_optim` C-API bindings.

/// Optional `gpr_optim` gradient-enhanced and scalar Gaussian-process bindings.
#[cfg(feature = "gpr")]
pub mod gpr;
/// Gradient-enhanced Gaussian process over structures with a SOAP kernel.
pub mod soap_gp;

pub use soap_gp::*;

/// Standard normal density.
pub(crate) fn normal_pdf(z: f64) -> f64 {
    (-0.5 * z * z).exp() / (std::f64::consts::TAU).sqrt()
}

/// Standard normal cumulative distribution function.
pub(crate) fn normal_cdf(z: f64) -> f64 {
    0.5 * (1.0 + erf(z / std::f64::consts::SQRT_2))
}

/// Abramowitz and Stegun 7.1.26 error-function approximation.
fn erf(x: f64) -> f64 {
    let s = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-x * x).exp();
    s * y
}
