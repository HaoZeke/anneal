//! Pure-Rust bridge delegating `anneal`'s SOAP, ACE (\(\nu = 3\)), DECAF leader
//! clustering, and constrained Tikhonov Jacobian pullback to `rgdesc-core`.

use crate::soap::SoapSpec;
use ndarray::{Array2, ArrayView1, ArrayView2};
use rgdesc_core::{
    AceConfig, AceDescriptor, Aggregation, CellSpec, CutoffSmoothing, DescError, Descriptor,
    Normalization, PullbackConfig, PullbackConstraints, PullbackResult, RadialBasisKind,
    SoapConfig, SoapDescriptor, SystemView, leader_cluster, regularized_pullback,
};

/// Convert an `anneal::soap::SoapSpec` into an `rgdesc_core::SoapConfig`.
#[must_use]
pub fn soap_config_from_spec(spec: SoapSpec) -> SoapConfig {
    SoapConfig {
        cutoff: spec.rcut_nn,
        smoothing: CutoffSmoothing::ShiftedCosine {
            width: 0.15 * spec.rcut_nn,
        },
        radial_basis: RadialBasisKind::Gto,
        gaussian_width: 0.12 * spec.rcut_nn,
        max_radial: spec.n_max,
        max_angular: spec.l_max,
        include_l0: true,
        aggregation: Aggregation::PerAtom,
        normalization: Normalization::None,
        ..SoapConfig::default()
    }
}

/// Evaluate per-atom SOAP power spectra and dense analytic Jacobian `[N*d_atom, 3*N_mov]`.
pub fn eval_soap_with_jacobian(
    positions: &[[f64; 3]],
    species: Option<&[u32]>,
    moving_mask: Option<&[bool]>,
    spec: SoapSpec,
) -> Result<(Array2<f64>, Array2<f64>), DescError> {
    let sys = SystemView::new(positions, species, CellSpec::Free, moving_mask)?;
    let plan = SoapDescriptor::new(soap_config_from_spec(spec))?;
    let (flat, jac) = plan.compute_with_jacobian(&sys)?;
    let n = positions.len();
    let d_atom = flat.len().checked_div(n).unwrap_or(0);
    let mat = Array2::from_shape_vec((n, d_atom), flat)
        .map_err(|e| DescError::InvalidConfig(e.to_string()))?;
    Ok((mat, jac))
}

/// Evaluate ACE (\(\nu = 3\)) bispectrum and analytic Jacobian via `rgdesc-core`.
pub fn eval_ace_with_jacobian(
    positions: &[[f64; 3]],
    species: Option<&[u32]>,
    moving_mask: Option<&[bool]>,
    cfg: AceConfig,
) -> Result<(Vec<f64>, Array2<f64>), DescError> {
    let sys = SystemView::new(positions, species, CellSpec::Free, moving_mask)?;
    let plan = AceDescriptor::new(cfg)?;
    plan.compute_with_jacobian(&sys)
}

/// Constrained Tikhonov Jacobian pullback via `rgdesc-core` (with Strassen-Winograd fast GEMM).
pub fn pullback_step(
    jacobian: ArrayView2<'_, f64>,
    desired: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    frozen_coordinates: Vec<bool>,
    damping: f64,
    trust_radius: f64,
) -> Result<PullbackResult, DescError> {
    let constraints = PullbackConstraints {
        frozen_coordinates,
        rigid_group_labels: Vec::new(),
        remove_translation: true,
    };
    regularized_pullback(
        jacobian,
        desired,
        weights,
        None,
        &constraints,
        PullbackConfig {
            damping,
            trust_radius,
            length_scale: 1.0,
        },
    )
}

/// DECAF-style Euclidean leader clustering delegated to `rgdesc-core`.
pub fn cluster_descriptors(
    features: ArrayView2<'_, f64>,
    radius: f64,
) -> Result<Vec<usize>, DescError> {
    Ok(leader_cluster(features, radius)?.assignments)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    #[test]
    fn rgdesc_bridge_soap_ace_and_pullback_smoke() {
        let pos = [
            [0.0, 0.0, 0.0],
            [1.1, 0.2, 0.0],
            [0.4, 1.3, 0.5],
            [-0.8, 0.5, 1.1],
        ];
        let (mat, jac) = eval_soap_with_jacobian(&pos, None, None, SoapSpec::default()).unwrap();
        assert_eq!(mat.nrows(), 4);
        assert_eq!(jac.nrows(), mat.len());
        assert_eq!(jac.ncols(), 12);

        let desired = Array1::from_elem(jac.nrows(), 1e-3);
        let weights = Array1::ones(jac.nrows());
        let pb = pullback_step(
            jac.view(),
            desired.view(),
            weights.view(),
            vec![false; 12],
            1e-2,
            0.1,
        )
        .unwrap();
        assert_eq!(pb.step.len(), 12);
        assert!(pb.step.iter().all(|x| x.is_finite()));

        let (ace_vals, ace_jac) =
            eval_ace_with_jacobian(&pos, None, None, AceConfig::default()).unwrap();
        assert!(!ace_vals.is_empty());
        assert_eq!(ace_jac.ncols(), 12);
    }
}
