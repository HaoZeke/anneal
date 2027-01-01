//! Minimum-saddle-minimum exploration with rgmin and rgsaddle.
//!
//! The descriptor orders structural comparisons but never certifies identity.
//! A caller-supplied exact witness makes the final equivalence decision. This
//! keeps catalog admission independent of a fixed descriptor radius while the
//! same universal descriptor remains available for novelty and acquisition.

use std::fmt::Display;
#[cfg(feature = "rgsaddle")]
use std::sync::Mutex;

use ndarray::{Array1, ArrayView1};
#[cfg(feature = "rgsaddle")]
use ndarray::{Array2, ArrayView2};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
#[cfg(feature = "rgsaddle")]
use rgmin::{
    ApplyHessian, Control, EigenParams, EigensolverKind, FireKind, ManifoldKind, Method,
    NewtonKind, Oracle, PathSettings, Solver, StopNorm, lowest_mode,
};
use rgmin::{GradNorm, StationaryError};
pub use rgmin::{LowestCurvature, NegativeSpectrum, SolverIdentity, StationaryPoint, StopReason};
#[cfg(feature = "rgsaddle")]
use rgsaddle::internal::{CartAxis, Translation};
#[cfg(feature = "rgsaddle")]
pub use rgsaddle::{
    ChargedEvaluations, EdgeFailure, EdgeRecord, EdgeStage, EdgeStatus, EndRole, FiniteDifference,
    HessianSource, IrcDirection, ReactionCoordinate,
};
#[cfg(feature = "rgsaddle")]
use rgsaddle::{
    Constraints, EdgeRequest, EdgeStart, ForceGate, HessUpdate, IrcConfig, MinModeConfig,
    MinModeKind, MinModeSession, MinModeStatus, PointSurface, SaddleError, SaddleIndexCheck,
    SellaGeom, SellaSaddleConfig, SellaSaddleSession, edge_with_quench, exact_eigh,
    prfo_trust_region,
};
use serde::{Deserialize, Serialize};

/// How a branch of the intrinsic reaction coordinate takes its next point.
///
/// One type with and without the `rgsaddle` feature. A session copies it
/// into `rgsaddle::IrcKind` when that feature builds the integrator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IrcKind {
    /// Energy minimum on the sphere of one step about the last point, as in
    /// Sella (Hermes, Sargsyan, Najm and Zador, *J. Chem. Theory Comput.*
    /// **18**, 6974 (2022), doi:10.1021/acs.jctc.2c00395). The path error is
    /// first order in the step.
    #[default]
    SellaSphere,
    /// Energy minimum on the sphere of half a step about a pivot half a step
    /// down the gradient (Gonzalez and Schlegel, *J. Chem. Phys.* **90**,
    /// 2154 (1989), doi:10.1063/1.456010). The path error is second order in
    /// the step.
    Gs2,
    /// Ishida-Morokuma-Komornicki predictor-corrector.
    Morokuma,
}

#[cfg(feature = "rgsaddle")]
impl From<IrcKind> for rgsaddle::IrcKind {
    fn from(kind: IrcKind) -> Self {
        match kind {
            IrcKind::SellaSphere => Self::SellaSphere,
            IrcKind::Gs2 => Self::Gs2,
            IrcKind::Morokuma => Self::Morokuma,
        }
    }
}

use crate::curvature::{project_rigid_with, rigid_basis};
use crate::descriptor_space::{
    DescriptorError, DescriptorGeometry, DescriptorSpace, DescriptorVector,
};
#[cfg(feature = "rgsaddle")]
use crate::evaluation_budget::BudgetedSurface;
use crate::exact_identity::{self, Minimum, Place, Structure};
use crate::methods::warm_lbfgs::{lbfgs_identity, wolfe_lbfgs};

/// Energy and Cartesian-gradient evaluator used by all exploration stages.
pub trait PesSurface: Sync {
    /// Surface-specific evaluation failure.
    type Error: Display;

    /// Return energy and a gradient matching the Cartesian input dimension.
    fn evaluate(&self, coordinates: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Self::Error>;
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "rgsaddle")]
    use std::sync::Mutex;
    #[cfg(feature = "rgsaddle")]
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ndarray::{Array1, ArrayView1, array};

    #[cfg(feature = "rgsaddle")]
    use super::{
        EdgeRequest, EdgeStage, EdgeStatus, EndRole, FiniteDifference, HessianSource, IrcDirection,
        StationaryPoint, descend, descent, end_roles, irc_config, lowest_eigenpair, negative_modes,
        quench_towards, refine_cartesian_with_prfo, with_ends,
    };
    use super::{
        IrcKind, PesExplorationError, PesSurface, QuenchLimits, StopReason, lbfgs_identity,
        quench_minimum, quench_minimum_with_norm, relax, wolfe_lbfgs,
    };
    use super::{PesExplorationConfig, activation_basis, deflate_cartesian_mode, finest_irc_step};
    use crate::curvature::project_rigid_with;
    use crate::descriptor_space::DescriptorGeometry;
    use crate::evaluation_budget::BudgetedSurface;
    use rgmin::GradNorm;

    #[test]
    fn irc_kind_does_not_change_shape_with_the_feature() {
        let config = PesExplorationConfig {
            irc_kind: IrcKind::Morokuma,
            ..PesExplorationConfig::default()
        };
        assert_eq!(config.irc_kind, IrcKind::Morokuma);
        assert_eq!(
            PesExplorationConfig::default().irc_kind,
            IrcKind::SellaSphere
        );
    }

    #[test]
    #[cfg(feature = "rgsaddle")]
    fn irc_configuration_preserves_the_selected_rgsaddle_backend() {
        for (irc_kind, backend) in [
            (IrcKind::SellaSphere, rgsaddle::IrcKind::SellaSphere),
            (IrcKind::Gs2, rgsaddle::IrcKind::Gs2),
            (IrcKind::Morokuma, rgsaddle::IrcKind::Morokuma),
        ] {
            let config = PesExplorationConfig {
                irc_kind,
                ..PesExplorationConfig::default()
            };
            assert_eq!(irc_config(&config, 0.125).kind, backend);
        }
    }

    #[test]
    #[cfg(feature = "rgsaddle")]
    fn a_ride_leaves_the_count_of_negative_modes_to_the_whole_hessian() {
        let ride = super::min_mode_config(&PesExplorationConfig::default());
        assert!(ride.saddle_check.is_none());
    }

    #[test]
    #[cfg(feature = "rgsaddle")]
    fn a_ride_opens_with_the_configured_time_step() {
        let config = PesExplorationConfig {
            saddle_time_step: 0.03,
            ..PesExplorationConfig::default()
        };
        assert_eq!(super::min_mode_config(&config).time_step, 0.03);
    }

    #[test]
    #[cfg(feature = "rgsaddle")]
    fn a_time_step_that_cannot_move_a_ride_is_refused() {
        for saddle_time_step in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            let config = PesExplorationConfig {
                saddle_time_step,
                ..PesExplorationConfig::default()
            };
            assert!(matches!(
                config.validate(),
                Err(PesExplorationError::InvalidConfig("saddle time step"))
            ));
        }
    }

    /// `|x - 100|^2 / 2`.
    struct DistantBowl;

    impl PesSurface for DistantBowl {
        type Error = &'static str;

        fn evaluate(
            &self,
            coordinates: ArrayView1<f64>,
        ) -> Result<(f64, Array1<f64>), Self::Error> {
            let displacement = coordinates.mapv(|value| value - 100.0);
            Ok((0.5 * displacement.dot(&displacement), displacement))
        }
    }

    fn assert_at_the_distant_minimum(coordinates: &Array1<f64>) {
        assert!(
            coordinates.iter().all(|value| (value - 100.0).abs() < 1e-8),
            "stopped at {coordinates}"
        );
    }

    /// Forty steps of a fixed length of 0.2 would end 8 from the start.
    #[test]
    fn a_quench_takes_the_length_of_its_steps_from_the_surface() {
        let start = Array1::zeros(6);
        let plain = quench_minimum(&DistantBowl, start.view(), 40, 1e-9).unwrap();
        let certified =
            quench_minimum_with_norm(&DistantBowl, start.view(), 40, 1e-9, 1e-9).unwrap();
        assert_at_the_distant_minimum(&plain.point);
        assert_at_the_distant_minimum(&certified.point);
    }

    #[test]
    fn a_quench_records_its_stop_its_charge_and_its_solver() {
        let counted = BudgetedSurface::new(&DistantBowl, u64::MAX);
        let start = Array1::zeros(6);
        let minimum = quench_minimum(&counted, start.view(), 40, 1e-9).unwrap();
        assert_eq!(minimum.stop, StopReason::Converged);
        assert_eq!(minimum.evals as u64, counted.charged());
        assert_eq!(
            minimum.solver,
            lbfgs_identity(&wolfe_lbfgs(1e-9, GradNorm::Infinity), 40)
        );
    }

    #[test]
    fn a_quench_that_ends_early_says_what_was_missing() {
        // The line search opens at unit length and doubles it only until the
        // slope has dropped by a tenth, so one step ends far from a minimum
        // that is 245 away.
        let start = Array1::zeros(6);
        let limits = QuenchLimits::new(1, 1e-9, None).unwrap();
        let end = relax(&DistantBowl, start.view(), limits, |_| None).unwrap();
        assert_eq!(end.stop, StopReason::MaxIter);
        let refused = quench_minimum(&DistantBowl, start.view(), 1, 1e-9).unwrap_err();
        assert!(matches!(
            refused,
            PesExplorationError::QuenchNotConverged { max_gradient }
                if max_gradient == end.gradient_largest_component
        ));
    }

    #[test]
    fn controls_that_no_quench_can_satisfy_are_refused() {
        for (steps, component, norm) in [
            (0, 1e-6, None),
            (10, 0.0, None),
            (10, f64::NAN, None),
            (10, 1e-6, Some(-1.0)),
            (10, 1e-6, Some(f64::INFINITY)),
        ] {
            assert!(matches!(
                QuenchLimits::new(steps, component, norm),
                Err(PesExplorationError::InvalidConfig(
                    "minimum quench controls"
                ))
            ));
        }
    }

    /// A settled record at `coordinate` in every direction.
    #[cfg(feature = "rgsaddle")]
    fn known_minimum(coordinate: f64) -> StationaryPoint {
        StationaryPoint::new(
            0.0,
            Array1::from_elem(6, coordinate),
            Array1::zeros(6),
            StopReason::Converged,
            7,
            lbfgs_identity(&wolfe_lbfgs(1e-9, GradNorm::Infinity), 40),
        )
        .unwrap()
    }

    #[test]
    #[cfg(feature = "rgsaddle")]
    fn a_recognizing_quench_takes_the_length_of_its_steps_from_the_surface() {
        let limits = QuenchLimits::new(40, 1e-9, None).unwrap();
        let quenched = quench_towards(
            &DistantBowl,
            Array1::zeros(6).view(),
            &known_minimum(-100.0),
            |_, _| false,
            limits,
        )
        .unwrap();
        assert_at_the_distant_minimum(&quenched.point);
    }

    #[test]
    #[cfg(feature = "rgsaddle")]
    fn a_recognized_minimum_carries_the_charge_of_the_run_that_met_it() {
        let limits = QuenchLimits::new(40, 1e-9, None).unwrap();
        let known = known_minimum(100.0);
        let near = |left: ArrayView1<f64>, right: ArrayView1<f64>| {
            (&left - &right).iter().all(|value| value.abs() < 60.0)
        };
        for (start, evaluated) in [(0.0, true), (50.0, false)] {
            let counted = BudgetedSurface::new(&DistantBowl, u64::MAX);
            let start = Array1::from_elem(6, start);
            let met = quench_towards(&counted, start.view(), &known, near, limits).unwrap();
            assert_eq!(met.point, known.point);
            assert_eq!(met.evals as u64, counted.charged());
            assert_eq!(met.evals > 0, evaluated);
        }
    }

    /// Descent in steps of 0.1 from a saddle at zero whose path leaves along
    /// the first coordinate.
    #[cfg(feature = "rgsaddle")]
    fn descent_from_zero(
        dimension: usize,
        energy: f64,
        curvature: f64,
        config: &PesExplorationConfig,
    ) -> EdgeRequest {
        let mut mode = Array1::zeros(dimension);
        mode[0] = 1.0;
        let saddle = StationaryPoint::new(
            energy,
            Array1::zeros(dimension),
            Array1::zeros(dimension),
            StopReason::Converged,
            0,
            lbfgs_identity(&wolfe_lbfgs(1e-9, GradNorm::Infinity), 40),
        )
        .and_then(|saddle| saddle.with_lowest(curvature, mode))
        .and_then(|saddle| saddle.with_negative_count(1, 1e-6))
        .unwrap();
        descent(saddle, irc_config(config, 0.1), config)
    }

    #[cfg(feature = "rgsaddle")]
    struct FailingIrcSurface;

    #[cfg(feature = "rgsaddle")]
    struct CountingQuarticSaddle {
        evaluations: AtomicUsize,
    }

    #[cfg(feature = "rgsaddle")]
    #[derive(Default)]
    struct RecordingQuarticSaddle {
        evaluations: Mutex<Vec<Array1<f64>>>,
    }

    #[cfg(feature = "rgsaddle")]
    impl PesSurface for CountingQuarticSaddle {
        type Error = &'static str;

        fn evaluate(
            &self,
            coordinates: ArrayView1<f64>,
        ) -> Result<(f64, Array1<f64>), Self::Error> {
            self.evaluations.fetch_add(1, Ordering::Relaxed);
            let reaction = coordinates[0];
            let mut energy = (reaction * reaction - 1.0).powi(2);
            let mut gradient = Array1::zeros(coordinates.len());
            gradient[0] = 4.0 * reaction * (reaction * reaction - 1.0);
            for index in 1..coordinates.len() {
                let stiffness = 1.0 + index as f64 / coordinates.len() as f64;
                energy += 0.5 * stiffness * coordinates[index] * coordinates[index];
                gradient[index] = stiffness * coordinates[index];
            }
            Ok((energy, gradient))
        }
    }

    #[cfg(feature = "rgsaddle")]
    impl PesSurface for RecordingQuarticSaddle {
        type Error = &'static str;

        fn evaluate(
            &self,
            coordinates: ArrayView1<f64>,
        ) -> Result<(f64, Array1<f64>), Self::Error> {
            self.evaluations
                .lock()
                .unwrap()
                .push(coordinates.to_owned());
            let reaction = coordinates[0];
            let mut energy = (reaction * reaction - 1.0).powi(2);
            let mut gradient = Array1::zeros(coordinates.len());
            gradient[0] = 4.0 * reaction * (reaction * reaction - 1.0);
            for index in 1..coordinates.len() {
                energy += 0.5 * coordinates[index] * coordinates[index];
                gradient[index] = coordinates[index];
            }
            Ok((energy, gradient))
        }
    }

    #[cfg(feature = "rgsaddle")]
    impl PesSurface for FailingIrcSurface {
        type Error = &'static str;

        fn evaluate(
            &self,
            coordinates: ArrayView1<f64>,
        ) -> Result<(f64, Array1<f64>), Self::Error> {
            if coordinates[0] > 0.05 {
                return Err("branch left the valid domain");
            }
            let mut energy = -0.5 * coordinates[0] * coordinates[0];
            let mut gradient = Array1::zeros(coordinates.len());
            gradient[0] = -coordinates[0];
            for index in 1..coordinates.len() {
                energy += 0.5 * coordinates[index] * coordinates[index];
                gradient[index] = coordinates[index];
            }
            Ok((energy, gradient))
        }
    }

    #[test]
    #[cfg(feature = "rgsaddle")]
    fn cartesian_prfo_refines_the_selected_unstable_mode_without_dense_refreshes() {
        let surface = CountingQuarticSaddle {
            evaluations: AtomicUsize::new(0),
        };
        let mut start = Array1::from_elem(18, 0.08);
        start[0] = 0.4;
        let mut mode = Array1::zeros(18);
        mode[0] = 1.0;
        let config = PesExplorationConfig {
            prfo_steps: 80,
            saddle_force_tolerance: 1e-8,
            saddle_displacement: 0.08,
            maximum_move: 0.08,
            hessian_step: 1e-5,
            ..PesExplorationConfig::default()
        };

        let saddle = refine_cartesian_with_prfo(
            &surface,
            start.view(),
            Array1::ones(6).view(),
            mode.view(),
            -2.08,
            None,
            &config,
        )
        .unwrap();

        assert!(saddle.iter().all(|coordinate| coordinate.abs() < 1e-7));
        assert!(surface.evaluations.load(Ordering::Relaxed) < 100);
    }

    /// All six atoms are pulled about equally hard, so a radius for each atom
    /// instead of the whole step would let it go twice as far.
    #[test]
    #[cfg(feature = "rgsaddle")]
    fn the_first_prfo_step_of_several_atoms_ends_at_the_trust_radius() {
        let surface = RecordingQuarticSaddle::default();
        let mut start = Array1::from_elem(18, 1.0);
        start[0] = 0.4;
        let mut mode = Array1::zeros(18);
        mode[0] = 1.0;
        let config = PesExplorationConfig {
            prfo_steps: 1,
            saddle_displacement: 0.08,
            maximum_move: 0.08,
            ..PesExplorationConfig::default()
        };

        let outcome = refine_cartesian_with_prfo(
            &surface,
            start.view(),
            Array1::ones(6).view(),
            mode.view(),
            -2.08,
            None,
            &config,
        );
        assert!(outcome.is_err(), "one step cannot reach the saddle");

        // The evaluations before the last are the start and the probes for
        // its curvature. The solver looks for the length of the step to
        // within 1e-10 and then cuts it to the radius.
        let evaluations = surface.evaluations.lock().unwrap();
        let step = evaluations.last().unwrap() - &start;
        let length = step.dot(&step).sqrt();
        assert!(
            (length - 0.08).abs() < 1.1e-10,
            "the first step was {length}"
        );
    }

    #[test]
    #[cfg(feature = "rgsaddle")]
    fn every_irc_kind_rolls_each_branch_to_its_own_minimum() {
        let mode = array![1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        for irc_kind in [IrcKind::SellaSphere, IrcKind::Gs2, IrcKind::Morokuma] {
            let config = PesExplorationConfig {
                irc_kind,
                irc_steps: 40,
                quench_steps: 200,
                quench_gradient_tolerance: 1e-7,
                ..PesExplorationConfig::default()
            };
            let surface = RecordingQuarticSaddle::default();
            let (edge, passage) = descend(
                &BudgetedSurface::new(&surface, u64::MAX),
                None,
                &descent_from_zero(6, 1.0, -4.0, &config).with_masses(Array1::ones(2)),
                &known_minimum(0.0),
                |_, _| true,
                &config,
            );
            for (end, minimum) in passage.unwrap().ends.iter().zip([1.0, -1.0]) {
                let distance = &end.point - &(&mode * minimum);
                assert!(
                    distance.iter().all(|value| value.abs() < 1e-7),
                    "{irc_kind:?} ended at {} instead of {minimum}",
                    end.point
                );
            }
            assert_eq!(edge.unwrap().status, EdgeStatus::Joined);
        }
    }

    #[test]
    fn known_saddle_deflation_removes_the_previous_escape_direction() {
        let source = array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let avoided = array![0.2, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 1.0, 0.0];
        let mode = array![0.8, 0.3, 0.0, -0.4, -0.2, 0.0, -0.4, -0.1, 0.0];
        let deflated = deflate_cartesian_mode(
            source.view(),
            mode.view(),
            &[avoided.to_vec()],
            &[false; 3],
            DescriptorGeometry::finite(1.0).unwrap(),
        )
        .unwrap();
        let mut escape = &avoided - &source;
        project_rigid_with(&mut escape, &activation_basis(source.view(), None));
        escape /= escape.dot(&escape).sqrt();

        assert!(deflated.dot(&escape).abs() < 1e-10);
        assert!((deflated.dot(&deflated) - 1.0).abs() < 1e-12);
    }

    #[test]
    #[cfg(feature = "rgsaddle")]
    fn irc_surface_failure_identifies_the_branch_and_outer_step() {
        let config = PesExplorationConfig::default();
        let surface = BudgetedSurface::new(&FailingIrcSurface, u64::MAX);
        let (edge, passage) = descend(
            &surface,
            None,
            &descent_from_zero(6, 0.0, -1.0, &config).with_masses(Array1::ones(2)),
            &known_minimum(0.0),
            |_, _| true,
            &config,
        );

        let error = passage.unwrap_err().to_string();
        assert!(error.contains("forward path, step 1: "), "{error}");
        assert!(error.contains("branch left the valid domain"), "{error}");
        let edge = edge.unwrap();
        assert_eq!(edge.status, EdgeStatus::Failed);
        assert_eq!(edge.evals.path as u64, surface.charged());
        assert_eq!(edge.evals.total(), edge.evals.path);
        let failure = edge.failure.unwrap();
        assert_eq!(failure.stage, EdgeStage::Path);
        assert_eq!(failure.direction, Some(IrcDirection::Forward));
        assert_eq!(failure.step, Some(1));
    }

    #[test]
    #[cfg(feature = "rgsaddle")]
    fn a_path_that_cannot_start_keeps_its_saddle() {
        let config = PesExplorationConfig::default();
        let surface = BudgetedSurface::new(&FailingIrcSurface, u64::MAX);
        let request = descent_from_zero(6, 0.0, -1.0, &config).with_masses(array![1.0, 0.0]);
        let (edge, passage) = descend(
            &surface,
            None,
            &request,
            &known_minimum(0.0),
            |_, _| true,
            &config,
        );

        let error = passage.unwrap_err().to_string();
        assert!(error.contains("reverse path, step 1: "), "{error}");
        let edge = edge.unwrap();
        assert_eq!(edge.status, EdgeStatus::Failed);
        assert_eq!(edge.saddle.unwrap().point, Array1::<f64>::zeros(6));
        assert_eq!(edge.saddle_hessian, request.saddle_hessian);
        assert_eq!(edge.evals.total(), 0);
        assert_eq!(surface.charged(), 0);
    }

    /// `height ((x^2 - 1)^2 + (x + 1/2) y^2 + |z|^2 / 2)`, whose right end is a
    /// minimum and whose left end is a ridge: the path stays at `y = 0`.
    #[cfg(feature = "rgsaddle")]
    struct Ridge {
        height: f64,
    }

    #[cfg(feature = "rgsaddle")]
    impl PesSurface for Ridge {
        type Error = &'static str;

        fn evaluate(
            &self,
            coordinates: ArrayView1<f64>,
        ) -> Result<(f64, Array1<f64>), Self::Error> {
            let (x, y) = (coordinates[0], coordinates[1]);
            let rest = coordinates.dot(&coordinates) - x * x - y * y;
            let energy = (x * x - 1.0).powi(2) + (x + 0.5) * y * y + 0.5 * rest;
            let mut gradient = coordinates.to_owned();
            gradient[0] = 4.0 * x * (x * x - 1.0) + y * y;
            gradient[1] = 2.0 * (x + 0.5) * y;
            Ok((self.height * energy, gradient * self.height))
        }
    }

    /// The count sees the ridge whatever the unit of the energy is.
    #[test]
    #[cfg(feature = "rgsaddle")]
    fn an_end_on_a_ridge_is_no_minimum() {
        for height in [1.0, 1e-4] {
            let config = PesExplorationConfig {
                quench_gradient_tolerance: 1e-7 * height,
                negative_curvature_tolerance: 1e-6 * height,
                irc_force_tolerance: 0.05 * height,
                ..PesExplorationConfig::default()
            };
            let ridge = Ridge { height };
            let (edge, passage) = descend(
                &BudgetedSurface::new(&ridge, u64::MAX),
                None,
                &descent_from_zero(8, height, -4.0 * height, &config),
                &known_minimum(0.0),
                |_, _| true,
                &config,
            );
            assert!(
                matches!(
                    passage,
                    Err(PesExplorationError::NotMinimum { negative_modes: 1 })
                ),
                "{height:e}: {passage:?}"
            );
            let edge = edge.unwrap();
            assert_eq!(edge.status, EdgeStatus::Disconnected);
            assert_eq!(edge.ends, [EndRole::NegativeCurvature, EndRole::New]);
            // Resolved to a hundredth of the curvature at the saddle, which is 4.
            for (end, lowest) in edge.minima.iter().flatten().zip([-1.0, 1.0]) {
                let (curvature, _) = lowest_eigenpair(end).unwrap();
                assert!(
                    (curvature / height - lowest).abs() < 0.04,
                    "{curvature:e} at the height {height:e}"
                );
            }
        }
    }

    /// Neither end is the origin of the ride, so both are quenched again. Each
    /// is at its minimum already and keeps the count that belongs to it.
    #[test]
    #[cfg(feature = "rgsaddle")]
    fn an_end_that_stays_where_it_is_keeps_its_count() {
        let config = PesExplorationConfig {
            quench_gradient_tolerance: 1e-7,
            ..PesExplorationConfig::default()
        };
        let surface = RecordingQuarticSaddle::default();
        let request = descent_from_zero(6, 1.0, -4.0, &config).with_masses(Array1::ones(2));
        let descend_to = |origin_is_there: bool| {
            let (edge, passage) = descend(
                &BudgetedSurface::new(&surface, u64::MAX),
                None,
                &request,
                &known_minimum(0.0),
                |_, _| origin_is_there,
                &config,
            );
            (edge.unwrap(), passage.unwrap().ends)
        };
        let (_, settled) = descend_to(true);
        let (edge, quenched_again) = descend_to(false);
        for (end, first) in quenched_again.iter().zip(&settled) {
            assert_eq!(end.point, first.point);
            assert_eq!(negative_modes(end), Some(0));
            assert_eq!(end.lowest, first.lowest);
            // The second quench asks the surface at its start and for its
            // record.
            assert_eq!(end.evals, first.evals + 2);
        }

        let central = Some(HessianSource::Difference {
            scheme: FiniteDifference::Central,
            dr: config.hessian_step,
        });
        let edge = with_ends(edge, quenched_again, [EndRole::New; 2]).unwrap();
        assert_eq!(edge.saddle_hessian, central);
        assert_eq!(edge.end_hessians, [central; 2]);
        let elsewhere = [known_minimum(1.0), known_minimum(2.0)];
        let edge = with_ends(edge, elsewhere, [EndRole::New; 2]).unwrap();
        assert_eq!(edge.saddle_hessian, central);
        assert_eq!(edge.end_hessians, [None; 2]);
    }

    #[test]
    #[cfg(feature = "rgsaddle")]
    fn an_end_is_known_when_the_network_held_it_before_the_ride() {
        let known = |index| EndRole::Known { index };
        for (endpoints, rearranged, roles) in [
            ([0, 1], false, [known(1), known(0)]),
            ([0, 2], false, [EndRole::New, known(0)]),
            ([3, 2], false, [EndRole::New; 2]),
            ([1, 1], false, [known(1); 2]),
            ([2, 2], false, [EndRole::SameBasin; 2]),
            ([1, 1], true, [EndRole::New; 2]),
        ] {
            assert_eq!(
                end_roles(endpoints, 2, rearranged),
                roles,
                "{endpoints:?} {rearranged}"
            );
        }
    }

    #[test]
    fn molecular_irc_starts_at_the_finest_configured_resolution() {
        let config = PesExplorationConfig {
            branch_attempts: 4,
            branch_growth: 2.5,
            ..PesExplorationConfig::default()
        };

        let refined = finest_irc_step(0.2, &config).unwrap();

        assert!((refined - 0.0128).abs() < 1e-15);
    }

    /// The first evaluation of a descent is one step along the mode of the
    /// saddle, and so is the first one on the other side.
    #[cfg(feature = "rgsaddle")]
    fn assert_the_path_leaves_along_the_mode(
        request: impl FnOnce(&PesExplorationConfig) -> EdgeRequest,
    ) {
        let config = PesExplorationConfig {
            irc_kind: IrcKind::Morokuma,
            irc_steps: 40,
            quench_steps: 200,
            quench_gradient_tolerance: 1e-7,
            ..PesExplorationConfig::default()
        };
        let surface = RecordingQuarticSaddle::default();
        let (_, passage) = descend(
            &BudgetedSurface::new(&surface, u64::MAX),
            None,
            &request(&config),
            &known_minimum(0.0),
            |_, _| true,
            &config,
        );
        passage.unwrap();

        let evaluations = surface.evaluations.lock().unwrap();
        let reverse = evaluations.first().expect("a path evaluates the surface");
        let forward = evaluations.iter().find(|point| point[0] > 0.0);
        let forward = forward.expect("a path has two sides");
        assert!((reverse[0] + 0.1).abs() < 1e-12, "{reverse}");
        assert!((forward[0] - 0.1).abs() < 1e-12, "{forward}");
    }

    #[test]
    #[cfg(feature = "rgsaddle")]
    fn molecular_irc_starts_with_the_certified_mode_without_reestimating_it() {
        assert_the_path_leaves_along_the_mode(|config| {
            descent_from_zero(6, 1.0, -4.0, config).with_masses(Array1::ones(2))
        });
    }

    #[test]
    #[cfg(feature = "rgsaddle")]
    fn generic_irc_starts_in_five_dimensions_with_the_certified_mode() {
        assert_the_path_leaves_along_the_mode(|config| descent_from_zero(5, 1.0, -4.0, config));
    }
}

/// Species, boundary geometry, and caller domain carried by exact identity.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StructureContext {
    species: Option<Vec<u32>>,
    masses: Option<Vec<f64>>,
    geometry: Option<DescriptorGeometry>,
    identity_domain: Option<String>,
}

impl StructureContext {
    /// Construct an owned identity context for a stationary structure.
    pub fn new(
        species: Option<Vec<u32>>,
        geometry: Option<DescriptorGeometry>,
        identity_domain: Option<String>,
    ) -> Self {
        Self {
            species,
            masses: None,
            geometry,
            identity_domain,
        }
    }

    /// Ordered atomic numbers, when chemical identities are known.
    pub fn species(&self) -> Option<&[u32]> {
        self.species.as_deref()
    }

    /// Per-atom masses in the native PES unit system, when known.
    pub fn masses(&self) -> Option<&[f64]> {
        self.masses.as_deref()
    }

    /// Attach per-atom native masses to the identity and persistence context.
    pub fn with_masses(mut self, masses: Option<Vec<f64>>) -> Self {
        self.masses = masses;
        self
    }

    /// Descriptor geometry, including cell and periodic axes.
    pub fn geometry(&self) -> Option<DescriptorGeometry> {
        self.geometry
    }

    /// Caller-defined namespace preventing cross-system identity merges.
    pub fn identity_domain(&self) -> Option<&str> {
        self.identity_domain.as_deref()
    }

    /// `coordinates` in this context, the form an exact witness compares.
    pub fn view<'a>(&'a self, coordinates: ArrayView1<'a, f64>) -> StructureView<'a> {
        StructureView {
            coordinates,
            context: self,
        }
    }
}

/// Borrowed structure and identity metadata presented to an exact witness.
#[derive(Debug, Clone, Copy)]
pub struct StructureView<'a> {
    /// Cartesian coordinates.
    pub coordinates: ArrayView1<'a, f64>,
    /// Species, boundary geometry, and caller identity namespace.
    pub context: &'a StructureContext,
}

/// Exact relation between two stationary-structure representatives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExactStructureRelation {
    /// The structures are different stationary points.
    Distinct,
    /// The structures are the same representative within the witness tolerance.
    Equivalent,
    /// A non-identity atom permutation is required to establish equivalence.
    NontrivialPermutation(Vec<usize>),
}

impl ExactStructureRelation {
    /// Whether the relation belongs to one exact stationary-point identity.
    pub fn is_equivalent(&self) -> bool {
        !matches!(self, Self::Distinct)
    }

    /// Whether the relation certifies a quotient-space rearrangement.
    pub fn is_nontrivial_permutation(&self) -> bool {
        matches!(self, Self::NontrivialPermutation(_))
    }
}

/// Symmetry-aware final witness for structural identity.
pub trait ExactStructureWitness {
    /// Whether two Cartesian structures represent the same stationary point.
    fn equivalent(&self, left: ArrayView1<f64>, right: ArrayView1<f64>) -> bool;

    /// Exact relation between two Cartesian representatives.
    ///
    /// The default distinguishes identity from non-identity but does not claim
    /// a symmetry operation. Implementations backed by an exact matcher can
    /// return the atom permutation that certifies a quotient-space self-loop.
    fn relation(&self, left: ArrayView1<f64>, right: ArrayView1<f64>) -> ExactStructureRelation {
        if self.equivalent(left, right) {
            ExactStructureRelation::Equivalent
        } else {
            ExactStructureRelation::Distinct
        }
    }

    /// Whether two fully contextualized structures represent one identity.
    ///
    /// The default rejects species, cell/PBC, or identity-domain mismatches
    /// before applying the coordinate witness. Implementations may override
    /// this method to canonicalize symmetry-equivalent cells or domains.
    fn equivalent_structures(&self, left: StructureView<'_>, right: StructureView<'_>) -> bool {
        left.context == right.context && self.equivalent(left.coordinates, right.coordinates)
    }

    /// Exact relation between two fully contextualized representatives.
    fn relation_structures(
        &self,
        left: StructureView<'_>,
        right: StructureView<'_>,
    ) -> ExactStructureRelation {
        if left.context == right.context {
            self.relation(left.coordinates, right.coordinates)
        } else {
            ExactStructureRelation::Distinct
        }
    }
}

impl<F> ExactStructureWitness for F
where
    F: for<'a, 'b> Fn(ArrayView1<'a, f64>, ArrayView1<'b, f64>) -> bool,
{
    fn equivalent(&self, left: ArrayView1<f64>, right: ArrayView1<f64>) -> bool {
        self(left, right)
    }
}

/// Lowest-mode ride used to approach a saddle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RideMethod {
    /// Jónsson dimer rotation with finite-difference Hessian actions.
    Dimer,
    /// Matrix-free Lanczos estimate of the lowest Hessian mode.
    Lanczos,
}

impl RideMethod {
    #[cfg(feature = "rgsaddle")]
    fn min_mode(self) -> MinModeKind {
        match self {
            Self::Dimer => MinModeKind::Dimer,
            Self::Lanczos => MinModeKind::Lanczos,
        }
    }
}

/// Sign of a deterministic transition-search initialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RideModeDirection {
    /// Reverse the generated mode.
    Negative,
    /// Use the generated mode as sampled.
    Positive,
}

impl RideModeDirection {
    fn sign(self) -> f64 {
        match self {
            Self::Negative => -1.0,
            Self::Positive => 1.0,
        }
    }
}

fn ranked_seed(seed: u64, rank: u16) -> u64 {
    let mut mixed = seed ^ (u64::from(rank) + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    mixed ^ (mixed >> 31)
}

fn normalized_gaussian(
    dimension: usize,
    seed: u64,
    rank: u16,
) -> Result<Array1<f64>, PesExplorationError> {
    if dimension == 0 {
        return Err(PesExplorationError::InvalidShape(
            "ride dimension must be nonempty",
        ));
    }
    let mut rng = StdRng::seed_from_u64(ranked_seed(seed, rank));
    let mode = Array1::from_shape_simple_fn(dimension, || {
        let sample: f64 = StandardNormal.sample(&mut rng);
        sample
    });
    normalize_mode(mode.view())
}

/// Generate a deterministic normalized Gaussian mode for an arbitrary-N surface.
pub fn gaussian_nd_mode(
    dimension: usize,
    seed: u64,
    rank: u16,
    direction: RideModeDirection,
) -> Result<Array1<f64>, PesExplorationError> {
    Ok(normalized_gaussian(dimension, seed, rank)? * direction.sign())
}

/// Generate one direction from a seeded orthonormal basis block in arbitrary N.
///
/// Ranks `0..dimension` cover one Gaussian-distributed orthonormal basis before
/// the next independently seeded block begins. This preserves isotropy while
/// preventing a finite ride portfolio from repeatedly sampling nearly parallel
/// directions. The direction sign is applied after orthogonalization.
pub fn orthonormal_nd_mode(
    dimension: usize,
    seed: u64,
    rank: u16,
    direction: RideModeDirection,
) -> Result<Array1<f64>, PesExplorationError> {
    if dimension == 0 {
        return Err(PesExplorationError::InvalidShape(
            "ride dimension must be nonempty",
        ));
    }
    let rank = usize::from(rank);
    let block = rank / dimension;
    let selected = rank % dimension;
    let block_rank = u16::try_from(block).map_err(|_| {
        PesExplorationError::InvalidShape("ride mode block exceeds the supported rank")
    })?;
    let mut rng = StdRng::seed_from_u64(ranked_seed(seed ^ 0xa076_1d64_78bd_642f, block_rank));
    let mut basis = Vec::<Array1<f64>>::with_capacity(selected + 1);
    for basis_index in 0..=selected {
        let mut candidate = Array1::from_shape_simple_fn(dimension, || {
            let sample: f64 = StandardNormal.sample(&mut rng);
            sample
        });
        for _ in 0..2 {
            for previous in &basis {
                let projection = candidate.dot(previous);
                candidate.scaled_add(-projection, previous);
            }
        }
        let norm = candidate.dot(&candidate).sqrt();
        if !norm.is_finite() || norm <= 1e-12 {
            candidate.fill(0.0);
            candidate[(basis_index + block) % dimension] = 1.0;
            for previous in &basis {
                let projection = candidate.dot(previous);
                candidate.scaled_add(-projection, previous);
            }
        }
        basis.push(normalize_mode(candidate.view())?);
    }
    let selected = basis.pop().ok_or_else(|| {
        PesExplorationError::Saddle("selected basis direction is missing".to_owned())
    })?;
    Ok(selected * direction.sign())
}

fn translation_basis(atom_count: usize) -> Vec<Array1<f64>> {
    let mut basis = Vec::with_capacity(3);
    let scale = (atom_count as f64).sqrt().recip();
    for axis in 0..3 {
        let mut translation = Array1::zeros(3 * atom_count);
        for atom in 0..atom_count {
            translation[3 * atom + axis] = scale;
        }
        basis.push(translation);
    }
    basis
}

/// Generate an atom-local Gaussian mode with physical constraints applied.
///
/// Gaussian components are attenuated by scaled minimum-image distance from
/// `representative_atom`. Fully mobile finite clusters lose translations and
/// rotations; periodic structures lose translations only. Frozen atoms remain
/// exactly stationary and make the external constraints authoritative instead
/// of applying whole-structure rigid-motion projection.
#[allow(clippy::too_many_arguments)]
pub fn localized_cartesian_mode(
    coordinates: ArrayView1<f64>,
    representative_atom: usize,
    frozen_atoms: &[bool],
    geometry: DescriptorGeometry,
    localization_radius: f64,
    seed: u64,
    rank: u16,
    direction: RideModeDirection,
) -> Result<Array1<f64>, PesExplorationError> {
    if coordinates.is_empty() || !coordinates.len().is_multiple_of(3) {
        return Err(PesExplorationError::InvalidShape(
            "coordinates must be nonempty 3N Cartesian",
        ));
    }
    if coordinates.iter().any(|value| !value.is_finite()) {
        return Err(PesExplorationError::InvalidShape(
            "coordinates are nonfinite",
        ));
    }
    let atom_count = coordinates.len() / 3;
    if frozen_atoms.len() != atom_count {
        return Err(PesExplorationError::InvalidShape(
            "frozen mask must contain one value per atom",
        ));
    }
    if representative_atom >= atom_count {
        return Err(PesExplorationError::InvalidShape(
            "representative atom is outside the structure",
        ));
    }
    if frozen_atoms[representative_atom] {
        return Err(PesExplorationError::InvalidShape(
            "representative atom is frozen",
        ));
    }
    if !localization_radius.is_finite() || localization_radius <= 0.0 {
        return Err(PesExplorationError::InvalidConfig(
            "mode localization radius",
        ));
    }

    let mut mode = normalized_gaussian(coordinates.len(), seed, rank)?;
    let target = [
        coordinates[3 * representative_atom],
        coordinates[3 * representative_atom + 1],
        coordinates[3 * representative_atom + 2],
    ];
    let radius_squared = localization_radius * localization_radius;
    for atom in 0..atom_count {
        if frozen_atoms[atom] {
            mode[3 * atom] = 0.0;
            mode[3 * atom + 1] = 0.0;
            mode[3 * atom + 2] = 0.0;
            continue;
        }
        let displacement = geometry.displacement([
            coordinates[3 * atom] - target[0],
            coordinates[3 * atom + 1] - target[1],
            coordinates[3 * atom + 2] - target[2],
        ]);
        let distance_squared = displacement
            .iter()
            .map(|component| component * component)
            .sum::<f64>();
        let weight = rgsafemath_core::exp_certified(-0.5 * distance_squared / radius_squared);
        for axis in 0..3 {
            mode[3 * atom + axis] *= weight;
        }
    }

    if frozen_atoms.iter().all(|frozen| !frozen) {
        let basis = if geometry.periodic().iter().any(|periodic| *periodic) {
            translation_basis(atom_count)
        } else {
            rigid_basis(coordinates)
        };
        project_rigid_with(&mut mode, &basis);
    }
    let mode = normalize_mode(mode.view())?;
    Ok(mode * direction.sign())
}

/// Remove escape directions leading to already certified saddles.
///
/// Every avoided saddle is expressed in the same labeled Cartesian frame as
/// `coordinates`. Minimum-image displacements are projected onto the live
/// free-coordinate tangent space and orthonormalized before they are removed
/// from `mode`. If the supplied mode lies entirely in the known subspace, the
/// largest remaining canonical tangent direction provides a deterministic
/// replacement.
pub fn deflate_cartesian_mode(
    coordinates: ArrayView1<f64>,
    mode: ArrayView1<f64>,
    avoided_saddles: &[Vec<f64>],
    frozen_atoms: &[bool],
    geometry: DescriptorGeometry,
) -> Result<Array1<f64>, PesExplorationError> {
    if coordinates.is_empty()
        || !coordinates.len().is_multiple_of(3)
        || mode.len() != coordinates.len()
        || frozen_atoms.len() * 3 != coordinates.len()
    {
        return Err(PesExplorationError::InvalidShape(
            "known-saddle deflation needs matching 3N coordinates",
        ));
    }
    let constraints = activation_basis(coordinates, Some((frozen_atoms, geometry.periodic())));
    let mut deflated = mode.to_owned();
    project_rigid_with(&mut deflated, &constraints);
    let mut known_directions = Vec::<Array1<f64>>::new();
    for saddle in avoided_saddles {
        if saddle.len() != coordinates.len() || saddle.iter().any(|value| !value.is_finite()) {
            return Err(PesExplorationError::InvalidShape(
                "known saddle must match the source coordinates",
            ));
        }
        let mut direction = Array1::zeros(coordinates.len());
        for atom in 0..frozen_atoms.len() {
            let displacement = geometry.displacement([
                saddle[3 * atom] - coordinates[3 * atom],
                saddle[3 * atom + 1] - coordinates[3 * atom + 1],
                saddle[3 * atom + 2] - coordinates[3 * atom + 2],
            ]);
            for axis in 0..3 {
                direction[3 * atom + axis] = displacement[axis];
            }
        }
        project_rigid_with(&mut direction, &constraints);
        for known in &known_directions {
            direction -= &(known * direction.dot(known));
        }
        let norm = direction.dot(&direction).sqrt();
        if norm > 1e-10 {
            known_directions.push(direction / norm);
        }
    }
    for known in &known_directions {
        deflated -= &(known * deflated.dot(known));
    }
    let mut norm = deflated.dot(&deflated).sqrt();
    if norm <= 1e-10 {
        let mut replacement = None::<(f64, Array1<f64>)>;
        for coordinate in 0..coordinates.len() {
            let mut candidate = Array1::zeros(coordinates.len());
            candidate[coordinate] = 1.0;
            project_rigid_with(&mut candidate, &constraints);
            for known in &known_directions {
                candidate -= &(known * candidate.dot(known));
            }
            let candidate_norm = candidate.dot(&candidate).sqrt();
            if replacement
                .as_ref()
                .is_none_or(|(best_norm, _)| candidate_norm > *best_norm)
            {
                replacement = Some((candidate_norm, candidate));
            }
        }
        let Some((replacement_norm, candidate)) = replacement else {
            return Err(PesExplorationError::InvalidShape(
                "known saddles span every free Cartesian direction",
            ));
        };
        if replacement_norm <= 1e-10 {
            return Err(PesExplorationError::InvalidShape(
                "known saddles span every free Cartesian direction",
            ));
        }
        deflated = candidate;
        norm = replacement_norm;
    }
    Ok(deflated / norm)
}

/// Controls for one minimum--saddle--minimum connection attempt.
#[derive(Debug, Clone)]
pub struct PesExplorationConfig {
    /// Lowest-mode algorithm.
    pub ride_method: RideMethod,
    /// Maximum rgmin L-BFGS iterations for each minimum certification.
    pub quench_steps: usize,
    /// Maximum rgsaddle lowest-mode steps.
    pub saddle_steps: usize,
    /// Force threshold for handing minimum-mode following to P-RFO.
    pub minimum_mode_force_tolerance: f64,
    /// Maximum rgsaddle IRC outer points per direction.
    pub irc_steps: usize,
    /// Maximum Sella P-RFO refinement steps.
    pub prfo_steps: usize,
    /// Number of expanding activation shells probed before minimum-mode following.
    pub activation_attempts: usize,
    /// Multiplicative radius increase while leaving the convex basin.
    pub activation_growth: f64,
    /// rgmin FIRE steps in the perpendicular hyperplane at each shell.
    pub activation_relaxation_steps: usize,
    /// Infinity-norm gradient threshold for a certified minimum.
    pub quench_gradient_tolerance: f64,
    /// Optional Euclidean gradient-norm certification threshold.
    ///
    /// The infinity-norm threshold remains the rgmin stopping target. This
    /// second gate lets a receiving-side force contract certify the measured
    /// endpoint when numerical force noise prevents the optimizer from
    /// reaching its stricter component target.
    pub quench_gradient_norm_tolerance: Option<f64>,
    /// Force threshold for the saddle sessions.
    pub saddle_force_tolerance: f64,
    /// Displacement from the quenched minimum along the supplied mode.
    pub saddle_displacement: f64,
    /// Curvature must be below the negative of this value.
    pub negative_curvature_tolerance: f64,
    /// Finite-difference step of the Hessian, with which the negative
    /// curvatures of a saddle and of both ends of its path are counted.
    pub hessian_step: f64,
    /// Maximum Cartesian move used by minimum-mode and IRC steppers.
    pub maximum_move: f64,
    /// Opening time step of the climb, in length over the square root of
    /// energy.
    ///
    /// The climb is integrated by FIRE 2.0 (Guénolé et al., Comput. Mater.
    /// Sci. 175, 109584 (2020), doi:10.1016/j.commatsci.2020.109584) with
    /// unit masses: its first move is the force times the square of this
    /// value, and its time step grows to at most 2.5 times this value. A mode
    /// of curvature `k` is integrated stably below `2 / sqrt(k)`. The default
    /// suits energies in eV and lengths in angstrom; a surface in other units
    /// needs its own value.
    pub saddle_time_step: f64,
    /// IRC outer radius in the selected coordinate metric.
    pub irc_step: f64,
    /// Established rgsaddle IRC integration backend.
    pub irc_kind: IrcKind,
    /// Resolution levels used to choose the molecular IRC launch radius.
    pub branch_attempts: usize,
    /// Reciprocal molecular IRC refinement factor.
    pub branch_growth: f64,
    /// IRC force threshold before endpoint quenching.
    pub irc_force_tolerance: f64,
    /// Refine the lowest-mode candidate with Sella order-1 P-RFO.
    pub refine_with_prfo: bool,
}

impl Default for PesExplorationConfig {
    fn default() -> Self {
        Self {
            ride_method: RideMethod::Dimer,
            quench_steps: 1_000,
            saddle_steps: 1_000,
            minimum_mode_force_tolerance: 1e-3,
            irc_steps: 200,
            prfo_steps: 300,
            activation_attempts: 4,
            activation_growth: 2.0,
            activation_relaxation_steps: 3,
            quench_gradient_tolerance: 1e-6,
            quench_gradient_norm_tolerance: None,
            saddle_force_tolerance: 1e-3,
            saddle_displacement: 0.1,
            negative_curvature_tolerance: 1e-6,
            hessian_step: 1e-4,
            maximum_move: 0.2,
            saddle_time_step: 0.1,
            irc_step: 0.1,
            irc_kind: IrcKind::SellaSphere,
            branch_attempts: 4,
            branch_growth: 2.0,
            irc_force_tolerance: 0.05,
            refine_with_prfo: true,
        }
    }
}

impl PesExplorationConfig {
    #[cfg(feature = "rgsaddle")]
    fn validate(&self) -> Result<(), PesExplorationError> {
        if self.quench_steps == 0
            || self.saddle_steps == 0
            || self.irc_steps == 0
            || self.prfo_steps == 0
            || self.activation_attempts == 0
            || self.activation_relaxation_steps == 0
            || self.branch_attempts == 0
        {
            return Err(PesExplorationError::InvalidConfig(
                "iteration limits must be positive",
            ));
        }
        for (name, value) in [
            ("quench gradient tolerance", self.quench_gradient_tolerance),
            (
                "minimum-mode force tolerance",
                self.minimum_mode_force_tolerance,
            ),
            ("saddle force tolerance", self.saddle_force_tolerance),
            ("saddle displacement", self.saddle_displacement),
            ("activation growth", self.activation_growth),
            ("Hessian finite-difference step", self.hessian_step),
            ("maximum move", self.maximum_move),
            ("saddle time step", self.saddle_time_step),
            ("IRC step", self.irc_step),
            ("branch growth", self.branch_growth),
            ("IRC force tolerance", self.irc_force_tolerance),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(PesExplorationError::InvalidConfig(name));
            }
        }
        if self.activation_growth <= 1.0 {
            return Err(PesExplorationError::InvalidConfig(
                "activation growth must exceed one",
            ));
        }
        if self.branch_growth <= 1.0 {
            return Err(PesExplorationError::InvalidConfig(
                "branch growth must exceed one",
            ));
        }
        if !self.negative_curvature_tolerance.is_finite() || self.negative_curvature_tolerance < 0.0
        {
            return Err(PesExplorationError::InvalidConfig(
                "negative curvature tolerance",
            ));
        }
        if self
            .quench_gradient_norm_tolerance
            .is_some_and(|tolerance| !tolerance.is_finite() || tolerance <= 0.0)
        {
            return Err(PesExplorationError::InvalidConfig(
                "quench gradient-norm tolerance",
            ));
        }
        Ok(())
    }
}

/// Numerical stage that must converge before a saddle can be certified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaddleConvergenceStage {
    /// Minimum-mode following along the activated unstable direction.
    MinimumMode,
    /// Sella partitioned rational-function refinement.
    Prfo,
    /// Independent force check at the proposed saddle coordinates.
    ForceCertification,
}

impl Display for SaddleConvergenceStage {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::MinimumMode => "minimum-mode ride",
            Self::Prfo => "Sella P-RFO refinement",
            Self::ForceCertification => "receiving-side force certification",
        })
    }
}

/// Failure that prevents one connection from becoming catalog evidence.
#[derive(Debug, thiserror::Error)]
pub enum PesExplorationError {
    /// Coordinates, masses, species, or a mode have incompatible dimensions.
    #[error("invalid PES exploration shape: {0}")]
    InvalidShape(&'static str),
    /// A configuration field violates its numerical domain.
    #[error("invalid PES exploration configuration: {0}")]
    InvalidConfig(&'static str),
    /// The user surface rejected an evaluation.
    #[error("PES evaluation failed: {0}")]
    Surface(String),
    /// A surface returned a malformed or nonfinite value/gradient pair.
    #[error("PES evaluation returned {0}")]
    InvalidEvaluation(&'static str),
    /// rgmin stopped without satisfying the minimum force condition.
    #[error("rgmin quench stopped at gradient infinity norm {max_gradient}")]
    QuenchNotConverged {
        /// Final infinity norm.
        max_gradient: f64,
    },
    /// A saddle-search or certification stage stopped before its force condition.
    #[error("{stage} stopped before convergence")]
    SaddleNotConverged {
        /// Saddle stage that stopped.
        stage: SaddleConvergenceStage,
    },
    /// The activation ray did not reach negative directional curvature.
    #[error(
        "activation ray did not escape the convex basin; lowest directional curvature {lowest_curvature}"
    )]
    ActivationNotEscaped {
        /// Lowest directional curvature observed across all activation radii.
        lowest_curvature: f64,
    },
    /// Minimum-mode following ended without retaining an unstable mode.
    #[error("minimum-mode ride lost negative curvature; final curvature {curvature}")]
    MinimumModeLostCurvature {
        /// Curvature reported at the force-converged minimum-mode candidate.
        curvature: f64,
    },
    /// The stationary candidate is not an index-one saddle.
    #[error(
        "stationary candidate has index {negative_modes} and lowest curvature {lowest_curvature}"
    )]
    NotFirstOrder {
        /// Number of eigenvalues below the negative-curvature tolerance.
        negative_modes: usize,
        /// Lowest certified Hessian eigenvalue.
        lowest_curvature: f64,
    },
    /// Both IRC branches resolved to one exact minimum.
    #[error("forward and reverse IRC branches resolved to one minimum")]
    CollapsedConnection,
    /// A one-sided minimum-mode ride did not reconnect to its source basin.
    #[error("saddle descent endpoints do not contain the source minimum")]
    DisconnectedConnection,
    /// A stationary point with unstable directions was offered as a minimum.
    #[error("a stationary point with {negative_modes} negative curvatures is no minimum")]
    NotMinimum {
        /// Number of negative curvatures counted at the point.
        negative_modes: usize,
    },
    /// Universal descriptor evaluation or comparison failed.
    #[error(transparent)]
    Descriptor(#[from] DescriptorError),
    /// The values do not form a record of a stationary point.
    #[error("invalid stationary point: {0}")]
    Stationary(#[from] StationaryError),
    /// rgsaddle session failure.
    #[error("rgsaddle failed: {0}")]
    Saddle(String),
    /// Saddle sessions are compiled only with the `rgsaddle` feature.
    #[error("rgsaddle feature is not enabled")]
    SaddleUnavailable,
}

/// Lowest Hessian eigenvalue at a classified point with its mode, `None` when
/// the record has no spectrum.
pub fn lowest_eigenpair(point: &StationaryPoint) -> Option<(f64, &Array1<f64>)> {
    match &point.lowest {
        LowestCurvature::Computed { eigenvalue, mode } => Some((*eigenvalue, mode)),
        _ => None,
    }
}

/// Number of negative Hessian eigenvalues at a classified point, `None` when
/// they were not counted.
pub fn negative_modes(point: &StationaryPoint) -> Option<usize> {
    match point.negative {
        NegativeSpectrum::Computed { count, .. } => Some(count),
        _ => None,
    }
}

/// One local minimum of a structure network.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct MinimumRecord {
    /// Stable index in the owning [`PesNetwork`].
    pub id: usize,
    /// Energy, Cartesian coordinates and gradient at the minimum, with the
    /// quench that found it.
    pub stationary: StationaryPoint,
    /// Species, cell/PBC, and system namespace used for exact identity.
    pub context: StructureContext,
    /// Universal descriptor used for retrieval and novelty.
    pub descriptor: DescriptorVector,
}

impl Structure for MinimumRecord {
    fn distance(&self, other: &Self) -> Result<f64, DescriptorError> {
        self.descriptor.distance(&other.descriptor)
    }

    fn is_same<W: ExactStructureWitness + ?Sized>(&self, other: &Self, witness: &W) -> bool {
        witness.equivalent_structures(
            self.context.view(self.stationary.point.view()),
            other.context.view(other.stationary.point.view()),
        )
    }
}

impl Minimum for MinimumRecord {
    fn energy(&self) -> f64 {
        self.stationary.value
    }
}

/// Result of exact-witness minimum admission.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MinimumAdmission {
    /// Stable minimum index.
    pub id: usize,
    /// Whether a new exact structural identity entered the network.
    pub is_new: bool,
    /// Nearest descriptor distance before the exact witness decision.
    pub nearest_descriptor_distance: Option<f64>,
}

impl MinimumAdmission {
    /// The admission of minimum `id`, which was at `place` before it.
    pub(crate) fn new(id: usize, place: Place) -> Self {
        Self {
            id,
            is_new: place.same.is_none(),
            nearest_descriptor_distance: place.nearest,
        }
    }
}

/// Surface evaluations of the three stages of a ride.
///
/// One type with and without the `rgsaddle` feature. A build with it copies
/// `rgsaddle::ChargedEvaluations` into this one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RideCharge {
    /// From the start of the ride to the certified saddle. The quench of the
    /// start is part of it.
    pub search: u64,
    /// Both branches of the reaction path.
    pub path: u64,
    /// The quenches of both ends, the counts of their negative curvatures, and
    /// the quenches that look for the origin of the ride at one of them.
    pub quench: u64,
}

impl RideCharge {
    /// The evaluations of all stages.
    pub fn total(&self) -> u64 {
        self.search + self.path + self.quench
    }
}

#[cfg(feature = "rgsaddle")]
impl From<ChargedEvaluations> for RideCharge {
    fn from(evals: ChargedEvaluations) -> Self {
        Self {
            search: evals.search as u64,
            path: evals.path as u64,
            quench: evals.quench as u64,
        }
    }
}

/// One index-one saddle and its two quenched IRC endpoints.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SaddleConnection {
    /// Stable index in the owning [`PesNetwork`].
    pub id: usize,
    /// Minimum from which the mode ride started.
    pub origin: usize,
    /// Exact-witness endpoint minimum indices, forward then reverse.
    pub endpoints: [usize; 2],
    /// Energy, Cartesian coordinates and gradient at the saddle, with its
    /// lowest eigenpair ([`lowest_eigenpair`]) and the number of its negative
    /// eigenvalues ([`negative_modes`]).
    ///
    /// The gradient has no component along a frozen coordinate or a rigid
    /// motion. `evals` counts the search from the quenched origin to the
    /// certified saddle, and `solver` is the last stage of that search.
    pub saddle: StationaryPoint,
    /// Species, cell/PBC, and system namespace used for exact identity.
    pub context: StructureContext,
    /// Descriptor retained for saddle deduplication and novelty.
    pub descriptor: DescriptorVector,
    /// Lowest-mode ride used for this connection.
    pub ride_method: RideMethod,
    /// Whether each IRC session met its own endpoint force condition, forward
    /// then reverse.
    pub irc_at_minimum: [bool; 2],
    /// Evaluations of the ride that found the connection first.
    pub charge: RideCharge,
}

impl Structure for SaddleConnection {
    fn distance(&self, other: &Self) -> Result<f64, DescriptorError> {
        self.descriptor.distance(&other.descriptor)
    }

    fn is_same<W: ExactStructureWitness + ?Sized>(&self, other: &Self, witness: &W) -> bool {
        join_the_same(self.endpoints, other.endpoints)
            && witness.equivalent_structures(
                self.context.view(self.saddle.point.view()),
                other.context.view(other.saddle.point.view()),
            )
    }
}

/// Whether two connections join the same two minima, in either direction.
fn join_the_same(left: [usize; 2], right: [usize; 2]) -> bool {
    left == right || left == [right[1], right[0]]
}

/// Result and exact potential charge of one budgeted ridge ride.
#[derive(Debug)]
#[non_exhaustive]
pub struct ConnectionAttempt<C> {
    /// Certified connection or the scientific failure returned by the ride.
    pub connection: Result<C, PesExplorationError>,
    /// PES evaluations accepted by the hard counter.
    pub charged_evaluations: u64,
    /// Whether the ride attempted an evaluation beyond its assigned slice.
    pub budget_exhausted: bool,
    /// The edge, or how far the search for it came: the saddle, both ends
    /// with their barriers, the reaction path between them, the evaluations
    /// of each stage, and the error that stopped a stage.
    ///
    /// Both ends stand in the order of [`EdgeRecord`], reverse then forward.
    /// [`EndRole::Known`] is the index of a minimum that the network held
    /// before the ride. The evaluations add up to
    /// [`Self::charged_evaluations`]. `None` when the arguments of the ride
    /// were refused.
    #[cfg(feature = "rgsaddle")]
    pub edge: Option<EdgeRecord>,
}

impl<C> ConnectionAttempt<C> {
    /// A ride that ended with `error` before it asked the surface.
    fn refused(error: PesExplorationError) -> Self {
        Self {
            connection: Err(error),
            charged_evaluations: 0,
            budget_exhausted: false,
            #[cfg(feature = "rgsaddle")]
            edge: None,
        }
    }
}

/// A search that found no edge, kept as evidence in the network.
#[cfg(feature = "rgsaddle")]
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct FailedSearch {
    /// Minimum of the network from which the search left. `None` when the
    /// start of the ride did not quench, or not into a minimum of the network.
    pub origin: Option<usize>,
    /// How far the search came, without its reaction path, which only
    /// [`ConnectionAttempt::edge`] has. No end was compared with the network.
    pub edge: EdgeRecord,
}

#[cfg(feature = "rgsaddle")]
impl FailedSearch {
    /// The evidence in `edge`, `None` for an edge and for a path from one
    /// minimum to itself.
    fn of(edge: Option<&EdgeRecord>, origin: impl FnOnce() -> Option<usize>) -> Option<Self> {
        let edge = edge
            .filter(|edge| matches!(edge.status, EdgeStatus::Failed | EdgeStatus::Disconnected))?;
        let mut edge = edge.clone();
        edge.path = None;
        Some(Self {
            origin: origin(),
            edge,
        })
    }
}

/// Attempt to connect two structures.
pub type CartesianConnectionAttempt = ConnectionAttempt<SaddleConnection>;

/// Attempt to connect two points of an arbitrary-dimensional surface.
pub type NdConnectionAttempt = ConnectionAttempt<NdSaddleConnection>;

/// Exact stationary-point graph accumulated across ride attempts.
#[derive(Debug, Clone, Default)]
pub struct PesNetwork {
    minima: Vec<MinimumRecord>,
    saddles: Vec<SaddleConnection>,
    unresolved_saddles: Vec<SaddleConnection>,
    #[cfg(feature = "rgsaddle")]
    failed_searches: Vec<FailedSearch>,
}

impl PesNetwork {
    /// Empty stationary-point graph.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of exact-witness minimum identities.
    pub fn minimum_count(&self) -> usize {
        self.minima.len()
    }

    /// Number of exact-witness saddle identities.
    pub fn saddle_count(&self) -> usize {
        self.saddles.len()
    }

    /// Stored minima in stable admission order.
    pub fn minima(&self) -> &[MinimumRecord] {
        &self.minima
    }

    /// Stored saddle connections in stable admission order.
    pub fn saddles(&self) -> &[SaddleConnection] {
        &self.saddles
    }

    /// Index-one saddles whose downhill branches did not define a new edge.
    pub fn unresolved_saddles(&self) -> &[SaddleConnection] {
        &self.unresolved_saddles
    }

    /// Searches that ended without an edge, in the order of the rides.
    #[cfg(feature = "rgsaddle")]
    pub fn failed_searches(&self) -> &[FailedSearch] {
        &self.failed_searches
    }

    #[cfg(any(feature = "catalog", test))]
    pub(crate) fn from_records(
        minima: Vec<MinimumRecord>,
        saddles: Vec<SaddleConnection>,
        unresolved_saddles: Vec<SaddleConnection>,
    ) -> Self {
        Self {
            minima,
            saddles,
            unresolved_saddles,
            #[cfg(feature = "rgsaddle")]
            failed_searches: Vec::new(),
        }
    }

    /// Admit a certified minimum without applying a descriptor cutoff.
    ///
    /// A point whose run did not settle is refused, and so is a point with a
    /// counted negative curvature.
    pub fn admit_minimum<W: ExactStructureWitness + ?Sized>(
        &mut self,
        stationary: StationaryPoint,
        descriptor: DescriptorVector,
        witness: &W,
    ) -> Result<MinimumAdmission, PesExplorationError> {
        self.admit_minimum_with_context(
            stationary,
            descriptor,
            StructureContext::default(),
            witness,
        )
    }

    /// Admit a certified minimum with its complete exact-identity context.
    ///
    /// The conditions are those of [`Self::admit_minimum`].
    pub fn admit_minimum_with_context<W: ExactStructureWitness + ?Sized>(
        &mut self,
        stationary: StationaryPoint,
        descriptor: DescriptorVector,
        context: StructureContext,
        witness: &W,
    ) -> Result<MinimumAdmission, PesExplorationError> {
        let candidate = MinimumRecord {
            id: self.minima.len(),
            stationary: as_minimum(stationary)?,
            context,
            descriptor,
        };
        let (id, place) = exact_identity::admit(&mut self.minima, candidate, witness)?;
        self.minima[id].id = id;
        Ok(MinimumAdmission::new(id, place))
    }

    #[cfg(feature = "rgsaddle")]
    fn admit_saddle<W: ExactStructureWitness + ?Sized>(
        &mut self,
        mut candidate: SaddleConnection,
        witness: &W,
    ) -> Result<SaddleConnection, DescriptorError> {
        let place = exact_identity::find(&self.saddles, &candidate, witness)?;
        if let Some(index) = place.same {
            return Ok(self.saddles[index].clone());
        }
        candidate.id = self.saddles.len();
        self.saddles.push(candidate.clone());
        Ok(candidate)
    }

    #[cfg(feature = "rgsaddle")]
    fn retain_unresolved_saddle(&mut self, mut candidate: SaddleConnection) {
        candidate.id = self.unresolved_saddles.len();
        self.unresolved_saddles.push(candidate);
    }
}

/// One local minimum of an arbitrary-dimensional point surface.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct NdMinimumRecord {
    /// Stable index in the owning [`NdPesNetwork`].
    pub id: usize,
    /// Value, native coordinates and gradient at the minimum, with the quench
    /// that found it.
    pub stationary: StationaryPoint,
}

impl Structure for NdMinimumRecord {
    fn distance(&self, other: &Self) -> Result<f64, DescriptorError> {
        Ok(euclidean_distance(
            self.stationary.point.view(),
            other.stationary.point.view(),
        ))
    }

    fn is_same<W: ExactStructureWitness + ?Sized>(&self, other: &Self, witness: &W) -> bool {
        witness.equivalent(self.stationary.point.view(), other.stationary.point.view())
    }
}

impl Minimum for NdMinimumRecord {
    fn energy(&self) -> f64 {
        self.stationary.value
    }
}

/// Result of exact-witness minimum admission on one N-dimensional surface.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NdMinimumAdmission {
    /// Stable minimum index.
    pub id: usize,
    /// Whether a new exact point identity entered the network.
    pub is_new: bool,
    /// Nearest coordinate distance before the exact witness decision.
    pub nearest_coordinate_distance: Option<f64>,
}

/// One certified index-one connection on an arbitrary-dimensional surface.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct NdSaddleConnection {
    /// Stable index in the owning [`NdPesNetwork`].
    pub id: usize,
    /// Minimum from which the mode ride started.
    pub origin: usize,
    /// Exact-witness endpoint minimum indices, positive then negative branch.
    pub endpoints: [usize; 2],
    /// Value, native coordinates and gradient at the saddle, with its lowest
    /// eigenpair ([`lowest_eigenpair`]) and the number of its negative
    /// eigenvalues ([`negative_modes`]).
    ///
    /// `evals` counts the search from the quenched origin to the certified
    /// saddle, and `solver` is the last stage of that search.
    pub saddle: StationaryPoint,
    /// Lowest-mode solver used for this connection.
    pub ride_method: RideMethod,
    /// Whether each branch of the reaction path met its own force condition,
    /// positive then negative.
    pub irc_at_minimum: [bool; 2],
    /// Evaluations of the ride that found the connection first.
    pub charge: RideCharge,
}

/// Exact stationary-point graph for a single arbitrary-dimensional surface.
///
/// Point coordinates are used only to order exact-witness checks. The graph
/// has no atom, species, Cartesian-geometry, or universal-descriptor contract,
/// and it is never comparable with a graph belonging to another surface.
#[derive(Debug, Clone, Default)]
pub struct NdPesNetwork {
    minima: Vec<NdMinimumRecord>,
    saddles: Vec<NdSaddleConnection>,
    saddle_visits: Vec<u64>,
    unresolved_saddles: Vec<NdSaddleConnection>,
    unresolved_saddle_visits: Vec<u64>,
    #[cfg(feature = "rgsaddle")]
    failed_searches: Vec<FailedSearch>,
}

impl NdPesNetwork {
    /// Empty stationary-point graph for one point surface.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of exact-witness minimum identities.
    pub fn minimum_count(&self) -> usize {
        self.minima.len()
    }

    /// Number of exact-witness saddle identities.
    pub fn saddle_count(&self) -> usize {
        self.saddles.len()
    }

    /// Exact connected and unresolved saddle observations, including repeats.
    pub fn saddle_observations(&self) -> u64 {
        self.saddle_visits
            .iter()
            .chain(&self.unresolved_saddle_visits)
            .copied()
            .sum()
    }

    /// Exact saddle identities occurring once in the combined saddle sample.
    pub fn saddle_singletons(&self) -> u64 {
        self.saddle_visits
            .iter()
            .chain(&self.unresolved_saddle_visits)
            .filter(|visits| **visits == 1)
            .count() as u64
    }

    /// Stored minima in stable admission order.
    pub fn minima(&self) -> &[NdMinimumRecord] {
        &self.minima
    }

    /// Stored saddle connections in stable admission order.
    pub fn saddles(&self) -> &[NdSaddleConnection] {
        &self.saddles
    }

    /// Index-one saddles whose downhill branches collapsed to one minimum.
    pub fn unresolved_saddles(&self) -> &[NdSaddleConnection] {
        &self.unresolved_saddles
    }

    /// Searches that ended without an edge, in the order of the rides.
    #[cfg(feature = "rgsaddle")]
    pub fn failed_searches(&self) -> &[FailedSearch] {
        &self.failed_searches
    }

    /// Admit a certified minimum using the network's exact witness.
    ///
    /// A point whose run did not settle is refused, and so is a point with a
    /// counted negative curvature.
    pub fn admit_minimum<W: ExactStructureWitness + ?Sized>(
        &mut self,
        stationary: StationaryPoint,
        witness: &W,
    ) -> Result<NdMinimumAdmission, PesExplorationError> {
        let candidate = NdMinimumRecord {
            id: self.minima.len(),
            stationary: as_minimum(stationary)?,
        };
        let (id, place) = exact_identity::admit(&mut self.minima, candidate, witness)?;
        self.minima[id].id = id;
        Ok(NdMinimumAdmission {
            id,
            is_new: place.same.is_none(),
            nearest_coordinate_distance: place.nearest,
        })
    }

    #[cfg(feature = "rgsaddle")]
    fn admit_saddle<W: ExactStructureWitness + ?Sized>(
        &mut self,
        mut candidate: NdSaddleConnection,
        witness: &W,
    ) -> NdSaddleConnection {
        let same = self.saddles.iter().position(|known| {
            join_the_same(known.endpoints, candidate.endpoints)
                && witness.equivalent(known.saddle.point.view(), candidate.saddle.point.view())
        });
        if let Some(index) = same {
            self.saddle_visits[index] = self.saddle_visits[index].saturating_add(1);
            return self.saddles[index].clone();
        }
        candidate.id = self.saddles.len();
        self.saddles.push(candidate.clone());
        self.saddle_visits.push(1);
        candidate
    }

    #[cfg(feature = "rgsaddle")]
    fn retain_unresolved_saddle<W: ExactStructureWitness + ?Sized>(
        &mut self,
        mut candidate: NdSaddleConnection,
        witness: &W,
    ) {
        let same = self.unresolved_saddles.iter().position(|known| {
            witness.equivalent(known.saddle.point.view(), candidate.saddle.point.view())
        });
        if let Some(index) = same {
            self.unresolved_saddle_visits[index] =
                self.unresolved_saddle_visits[index].saturating_add(1);
            return;
        }
        candidate.id = self.unresolved_saddles.len();
        self.unresolved_saddles.push(candidate);
        self.unresolved_saddle_visits.push(1);
    }
}

/// A surface as the sessions of rgsaddle ask it.
#[cfg(feature = "rgsaddle")]
struct SaddleSurface<'a, S: ?Sized> {
    surface: &'a S,
    /// Atoms that do not move and periodic axes of a structure whose rigid
    /// motions a session leaves out. `None` keeps every direction.
    cartesian_index: Option<(&'a [bool], [bool; 3])>,
}

#[cfg(feature = "rgsaddle")]
impl<'a, S: ?Sized> SaddleSurface<'a, S> {
    fn new(surface: &'a S) -> Self {
        Self {
            surface,
            cartesian_index: None,
        }
    }
}

#[cfg(feature = "rgsaddle")]
impl<S> PointSurface for SaddleSurface<'_, S>
where
    S: PesSurface + ?Sized,
{
    fn eval(&self, coordinates: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        checked_evaluate(self.surface, coordinates).map_err(|error| stage_error(&error))
    }

    fn excluded_modes(&self, coordinates: ArrayView1<f64>) -> Result<Array2<f64>, SaddleError> {
        let basis = activation_basis(coordinates, self.cartesian_index);
        let shape = (basis.len(), coordinates.len());
        Ok(Array2::from_shape_fn(shape, |(row, column)| {
            basis[row][column]
        }))
    }
}

/// A surface without a force on the atoms that a structure holds.
///
/// Every stage of a ride moves along the gradient, so these atoms stay where
/// they are whether the surface knows about them or not.
#[cfg(feature = "rgsaddle")]
struct HeldSurface<'a, S: ?Sized> {
    surface: &'a S,
    /// One entry per atom, true for one that does not move. Empty when every
    /// atom is free.
    frozen_atoms: &'a [bool],
}

#[cfg(feature = "rgsaddle")]
impl<S> PesSurface for HeldSurface<'_, S>
where
    S: PesSurface + ?Sized,
{
    type Error = S::Error;

    fn evaluate(&self, coordinates: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Self::Error> {
        let (energy, mut gradient) = self.surface.evaluate(coordinates)?;
        for (component, held) in gradient.iter_mut().zip(per_coordinate(self.frozen_atoms)) {
            if held {
                *component = 0.0;
            }
        }
        Ok((energy, gradient))
    }
}

/// A mask of atoms as one of Cartesian coordinates.
#[cfg(feature = "rgsaddle")]
fn per_coordinate(atoms: &[bool]) -> impl Iterator<Item = bool> + '_ {
    atoms.iter().flat_map(|&atom| [atom; 3])
}

/// `error` as the reason why a stage of a search stops.
#[cfg(feature = "rgsaddle")]
fn stage_error(error: &PesExplorationError) -> SaddleError {
    match error {
        PesExplorationError::Surface(reason) => SaddleError::Surface(reason.clone()),
        PesExplorationError::InvalidEvaluation(_) => SaddleError::Surface(error.to_string()),
        PesExplorationError::Saddle(reason) => SaddleError::Solver(reason.clone()),
        _ => SaddleError::Solver(error.to_string()),
    }
}

fn checked_evaluate<S: PesSurface + ?Sized>(
    surface: &S,
    coordinates: ArrayView1<f64>,
) -> Result<(f64, Array1<f64>), PesExplorationError> {
    let (energy, gradient) = surface
        .evaluate(coordinates)
        .map_err(|error| PesExplorationError::Surface(error.to_string()))?;
    if !energy.is_finite() {
        return Err(PesExplorationError::InvalidEvaluation("a nonfinite energy"));
    }
    if gradient.len() != coordinates.len() {
        return Err(PesExplorationError::InvalidEvaluation(
            "a gradient with the wrong dimension",
        ));
    }
    if gradient.iter().any(|value| !value.is_finite()) {
        return Err(PesExplorationError::InvalidEvaluation(
            "a nonfinite gradient",
        ));
    }
    Ok((energy, gradient))
}

#[cfg(feature = "rgsaddle")]
fn max_abs(values: ArrayView1<f64>) -> f64 {
    values.iter().map(|value| value.abs()).fold(0.0, f64::max)
}

#[cfg(feature = "rgsaddle")]
fn emit_pes_trace(event: serde_json::Value) {
    if std::env::var_os("ANNEAL_PES_TRACE").is_some() {
        eprintln!("{event}");
    }
}

/// Dense receiving-side Hessian eigensystem and stationary-point index.
#[derive(Debug, Clone)]
pub struct StationaryIndex {
    /// Hessian eigenvalues in ascending order.
    pub eigenvalues: Array1<f64>,
    /// Normalized eigenvector belonging to the lowest eigenvalue.
    pub lowest_mode: Array1<f64>,
    /// Number of eigenvalues below `-negative_tolerance`.
    pub negative_modes: usize,
    /// How far below zero an eigenvalue has to be to count as negative.
    pub negative_tolerance: f64,
}

impl StationaryIndex {
    /// `point` with the lowest eigenpair and the count of this index.
    ///
    /// The index has to belong to `point`. A minimum or a saddle that a
    /// caller classified this way carries its evidence into a network.
    pub fn attach(&self, point: StationaryPoint) -> Result<StationaryPoint, PesExplorationError> {
        Ok(point
            .with_lowest(self.eigenvalues[0], self.lowest_mode.clone())?
            .with_negative_count(self.negative_modes, self.negative_tolerance)?)
    }
}

#[cfg(feature = "rgsaddle")]
fn finite_difference_hessian<S: PesSurface + ?Sized>(
    surface: &S,
    coordinates: ArrayView1<f64>,
    step: f64,
) -> Result<Array2<f64>, PesExplorationError> {
    if coordinates.is_empty() {
        return Err(PesExplorationError::InvalidShape(
            "stationary coordinates must be nonempty",
        ));
    }
    if coordinates.iter().any(|value| !value.is_finite()) {
        return Err(PesExplorationError::InvalidShape(
            "stationary coordinates are nonfinite",
        ));
    }
    if !step.is_finite() || step <= 0.0 {
        return Err(PesExplorationError::InvalidConfig(
            "Hessian finite-difference step",
        ));
    }

    let dimension = coordinates.len();
    let mut hessian = Array2::zeros((dimension, dimension));
    for column in 0..dimension {
        let mut plus = coordinates.to_owned();
        let mut minus = coordinates.to_owned();
        plus[column] += step;
        minus[column] -= step;
        let (_, plus_gradient) = checked_evaluate(surface, plus.view())?;
        let (_, minus_gradient) = checked_evaluate(surface, minus.view())?;
        for row in 0..dimension {
            hessian[(row, column)] = (plus_gradient[row] - minus_gradient[row]) / (2.0 * step);
        }
    }
    for row in 0..dimension {
        for column in 0..row {
            let symmetric = 0.5 * (hessian[(row, column)] + hessian[(column, row)]);
            hessian[(row, column)] = symmetric;
            hessian[(column, row)] = symmetric;
        }
    }
    Ok(hessian)
}

#[cfg(feature = "rgsaddle")]
fn index_hessian(
    hessian: Array2<f64>,
    negative_tolerance: f64,
) -> Result<StationaryIndex, PesExplorationError> {
    if !negative_tolerance.is_finite() || negative_tolerance < 0.0 {
        return Err(PesExplorationError::InvalidConfig(
            "negative curvature tolerance",
        ));
    }

    let (eigenvalues, eigenvectors) = exact_eigh(hessian.view())
        .map_err(|error| PesExplorationError::Saddle(error.to_string()))?;
    let mut order = (0..eigenvalues.len()).collect::<Vec<_>>();
    order.sort_by(|&left, &right| eigenvalues[left].total_cmp(&eigenvalues[right]));
    let eigenvalues = Array1::from_iter(order.iter().map(|&index| eigenvalues[index]));
    let lowest_mode = match order.first().copied() {
        Some(index) => eigenvectors.column(index).to_owned(),
        None => {
            return Err(PesExplorationError::InvalidShape(
                "stationary Hessian has no eigenvalues",
            ));
        }
    };
    let negative_modes = eigenvalues
        .iter()
        .filter(|eigenvalue| **eigenvalue < -negative_tolerance)
        .count();
    Ok(StationaryIndex {
        lowest_mode,
        eigenvalues,
        negative_modes,
        negative_tolerance,
    })
}

/// Certify a stationary-point index from central differences of PES gradients.
///
/// This arbitrary-dimensional form counts every native coordinate. Atomistic
/// callers with rigid or frozen directions use [`stationary_index_cartesian`].
#[cfg(feature = "rgsaddle")]
pub fn stationary_index<S: PesSurface + ?Sized>(
    surface: &S,
    coordinates: ArrayView1<f64>,
    step: f64,
    negative_tolerance: f64,
) -> Result<StationaryIndex, PesExplorationError> {
    index_hessian(
        finite_difference_hessian(surface, coordinates, step)?,
        negative_tolerance,
    )
}

/// Certify the index on the free Cartesian tangent space of one atomic system.
///
/// Frozen coordinates are removed exactly. An unconstrained finite system also
/// removes translation and rotation, while an unconstrained periodic system
/// removes translation. The projected directions remain as numerical zero
/// eigenvalues and therefore cannot masquerade as unstable physical modes.
#[cfg(feature = "rgsaddle")]
pub fn stationary_index_cartesian<S: PesSurface + ?Sized>(
    surface: &S,
    coordinates: ArrayView1<f64>,
    frozen_atoms: &[bool],
    periodic: [bool; 3],
    step: f64,
    negative_tolerance: f64,
) -> Result<StationaryIndex, PesExplorationError> {
    if !coordinates.len().is_multiple_of(3) {
        return Err(PesExplorationError::InvalidShape(
            "Cartesian coordinates must have dimension 3N",
        ));
    }
    let atom_count = coordinates.len() / 3;
    if frozen_atoms.len() != atom_count {
        return Err(PesExplorationError::InvalidShape(
            "frozen mask must contain one value per atom",
        ));
    }

    let constraints = activation_basis(coordinates, Some((frozen_atoms, periodic)));
    let mut hessian = finite_difference_hessian(surface, coordinates, step)?;
    for column in 0..hessian.ncols() {
        let mut projected = hessian.column(column).to_owned();
        project_rigid_with(&mut projected, &constraints);
        hessian.column_mut(column).assign(&projected);
    }
    for row in 0..hessian.nrows() {
        let mut projected = hessian.row(row).to_owned();
        project_rigid_with(&mut projected, &constraints);
        hessian.row_mut(row).assign(&projected);
    }
    for row in 0..hessian.nrows() {
        for column in 0..row {
            let symmetric = 0.5 * (hessian[(row, column)] + hessian[(column, row)]);
            hessian[(row, column)] = symmetric;
            hessian[(column, row)] = symmetric;
        }
    }
    index_hessian(hessian, negative_tolerance)
}

/// When a quench ends and which end is a minimum.
#[derive(Debug, Clone, Copy)]
struct QuenchLimits {
    /// Largest number of steps.
    steps: usize,
    /// rgmin stops once every gradient component is below this value.
    component: f64,
    /// Euclidean norm of the gradient that is enough where the noise of the
    /// surface keeps a component above its limit.
    norm: Option<f64>,
}

impl QuenchLimits {
    fn new(steps: usize, component: f64, norm: Option<f64>) -> Result<Self, PesExplorationError> {
        let positive = |value: f64| value.is_finite() && value > 0.0;
        if steps == 0 || !positive(component) || norm.is_some_and(|norm| !positive(norm)) {
            return Err(PesExplorationError::InvalidConfig(
                "minimum quench controls",
            ));
        }
        Ok(Self {
            steps,
            component,
            norm,
        })
    }

    #[cfg(feature = "rgsaddle")]
    fn of(config: &PesExplorationConfig) -> Self {
        Self {
            steps: config.quench_steps,
            component: config.quench_gradient_tolerance,
            norm: config.quench_gradient_norm_tolerance,
        }
    }

    /// Why a run of `steps` steps that ended at `point` stopped there.
    fn stop(&self, point: &StationaryPoint, steps: usize) -> StopReason {
        if point.gradient_largest_component < self.component {
            StopReason::Converged
        } else if self
            .norm
            .is_some_and(|norm| point.gradient_euclidean <= norm)
        {
            StopReason::NoiseFloor
        } else if steps == self.steps {
            StopReason::MaxIter
        } else {
            StopReason::LineSearchFailed
        }
    }
}

/// Relax `start` with the L-BFGS of rgmin and record the point it ends at.
///
/// The pairs of the quasi-Newton model begin and end with this call, so no
/// curvature passes from one basin, or from one surface, to another. The
/// value and the gradient of the record come from an evaluation of their own.
/// `recognise` sees every accepted point; a minimum it returns ends the run
/// and is the result, charged with the evaluations of this run.
///
/// The error is the first failure of the surface. A run that ends without a
/// certificate has a record too, and its stop says so.
fn relax<'a, S: PesSurface + ?Sized>(
    surface: &S,
    start: ArrayView1<f64>,
    limits: QuenchLimits,
    mut recognise: impl FnMut(ArrayView1<f64>) -> Option<&'a StationaryPoint>,
) -> Result<StationaryPoint, PesExplorationError> {
    let mut optimizer = wolfe_lbfgs(limits.component, GradNorm::Infinity);
    let solver = lbfgs_identity(&optimizer, limits.steps);
    let mut failure = None;
    let mut evals = 0;
    let mut steps = 0;
    let mut known = None;
    let (_, coordinates, _, _) = optimizer.minimize_recognized(
        start,
        limits.steps,
        |trial| {
            evals += 1;
            match checked_evaluate(surface, trial) {
                Ok(value_gradient) => Some(value_gradient),
                Err(error) => {
                    failure.get_or_insert(error);
                    None
                }
            }
        },
        |_, _, trial| {
            steps += 1;
            known = recognise(trial);
            known.map(|minimum| (minimum.value, minimum.point.clone()))
        },
    );
    if let Some(error) = failure {
        return Err(error);
    }
    if let Some(minimum) = known {
        let mut minimum = minimum.clone();
        minimum.evals = evals;
        return Ok(minimum);
    }
    let (value, gradient) = checked_evaluate(surface, coordinates.view())?;
    evals += 1;
    let mut end = StationaryPoint::new(
        value,
        coordinates,
        gradient,
        StopReason::Iterating,
        evals,
        solver,
    )?;
    end.stop = limits.stop(&end, steps);
    Ok(end)
}

/// `end`, unless its run stopped before the gradient was small enough.
fn settled(end: StationaryPoint) -> Result<StationaryPoint, PesExplorationError> {
    if end.stop == StopReason::Iterating || end.stop.is_unmet() {
        return Err(PesExplorationError::QuenchNotConverged {
            max_gradient: end.gradient_largest_component,
        });
    }
    Ok(end)
}

/// `point`, unless it did not settle or has a counted negative curvature.
fn as_minimum(point: StationaryPoint) -> Result<StationaryPoint, PesExplorationError> {
    let point = settled(point)?;
    match negative_modes(&point) {
        Some(negative_modes) if negative_modes > 0 => {
            Err(PesExplorationError::NotMinimum { negative_modes })
        }
        _ => Ok(point),
    }
}

/// Quench an arbitrary-dimensional PES point with rgmin L-BFGS.
///
/// The returned point must satisfy the requested Cartesian infinity-norm
/// gradient condition; exhausting the iteration limit is an explicit error.
/// The record charges every evaluation of the quench, the one that certifies
/// the returned point included.
pub fn quench_minimum<S: PesSurface + ?Sized>(
    surface: &S,
    start: ArrayView1<f64>,
    steps: usize,
    gradient_tolerance: f64,
) -> Result<StationaryPoint, PesExplorationError> {
    let limits = QuenchLimits::new(steps, gradient_tolerance, None)?;
    settled(relax(surface, start, limits, |_| None)?)
}

/// Quench an arbitrary-dimensional PES point with a strict rgmin target and
/// an independent Euclidean force-norm certification gate.
///
/// The component tolerance controls rgmin. The returned point is accepted if
/// its measured gradient satisfies either that infinity-norm target or the
/// supplied Euclidean norm contract. In the second case the record stops at
/// [`StopReason::NoiseFloor`].
pub fn quench_minimum_with_norm<S: PesSurface + ?Sized>(
    surface: &S,
    start: ArrayView1<f64>,
    steps: usize,
    gradient_tolerance: f64,
    gradient_norm_tolerance: f64,
) -> Result<StationaryPoint, PesExplorationError> {
    let limits = QuenchLimits::new(steps, gradient_tolerance, Some(gradient_norm_tolerance))?;
    settled(relax(surface, start, limits, |_| None)?)
}

/// Quench `start`, or return `known` once the run is at the same structure.
///
/// A start that is `known` already costs no evaluation.
#[cfg(feature = "rgsaddle")]
fn quench_towards<S: PesSurface + ?Sized>(
    surface: &S,
    start: ArrayView1<f64>,
    known: &StationaryPoint,
    same: impl Fn(ArrayView1<f64>, ArrayView1<f64>) -> bool,
    limits: QuenchLimits,
) -> Result<StationaryPoint, PesExplorationError> {
    let recognise = |point: ArrayView1<f64>| same(known.point.view(), point).then_some(known);
    if let Some(minimum) = recognise(start) {
        let mut minimum = minimum.clone();
        minimum.evals = 0;
        return Ok(minimum);
    }
    settled(relax(surface, start, limits, recognise)?)
}

/// Find the origin of a ride at one end of its path.
///
/// When neither quenched end is the origin, the origin is quenched again and
/// then both ends, each until it is at the origin or at its own minimum. The
/// limits are those of the ride: a gradient smaller by the square root of the
/// machine epsilon is out of reach for a cluster, and a connection that
/// exists would be lost. The count of negative curvatures belongs to one
/// point, so an end keeps it only where it is.
#[cfg(feature = "rgsaddle")]
fn reconcile_source_connection<S: PesSurface + ?Sized>(
    surface: &S,
    origin: StationaryPoint,
    ends: [StationaryPoint; 2],
    same: impl Fn(ArrayView1<f64>, ArrayView1<f64>) -> bool,
    config: &PesExplorationConfig,
) -> Result<(StationaryPoint, [StationaryPoint; 2]), PesExplorationError> {
    if ends
        .iter()
        .any(|end| same(origin.point.view(), end.point.view()))
    {
        return Ok((origin, ends));
    }
    let limits = QuenchLimits::of(config);
    // The second run starts where the first one ended: both are charged.
    let resumed = |first: StationaryPoint, second: StationaryPoint| {
        let evals = first.evals + second.evals;
        let stayed = first.point == second.point;
        let mut point = if stayed { first } else { second };
        point.evals = evals;
        point
    };
    let second = settled(relax(surface, origin.point.view(), limits, |_| None)?)?;
    let origin = resumed(origin, second);
    let quench_end = |end: StationaryPoint| {
        let second = quench_towards(surface, end.point.view(), &origin, &same, limits)?;
        Ok::<_, PesExplorationError>(resumed(end, second))
    };
    let [first, second] = ends;
    let ends = [quench_end(first)?, quench_end(second)?];
    Ok((origin, ends))
}

#[cfg(feature = "rgsaddle")]
fn min_mode_config(config: &PesExplorationConfig) -> MinModeConfig {
    let mut min_mode = MinModeConfig::default()
        .with_kind(config.ride_method.min_mode())
        .with_force_tol(if config.refine_with_prfo {
            config.minimum_mode_force_tolerance
        } else {
            config.saddle_force_tolerance
        })
        .with_max_move(config.maximum_move)
        .with_time_step(config.saddle_time_step);
    // `stationary_index` counts the negative modes of the refined saddle
    // from its whole Hessian. The session's own count would spend surface
    // evaluations on the unrefined point and nothing here reads it.
    min_mode.saddle_check = None;
    min_mode
}

#[cfg(feature = "rgsaddle")]
fn sorted_eigensystem(
    hessian: ArrayView2<'_, f64>,
) -> Result<(Array1<f64>, Array2<f64>), PesExplorationError> {
    if hessian.nrows() != hessian.ncols() || hessian.is_empty() {
        return Err(PesExplorationError::InvalidShape(
            "Hessian must be nonempty and square",
        ));
    }
    let (eigenvalues, eigenvectors) =
        exact_eigh(hessian).map_err(|error| PesExplorationError::Saddle(error.to_string()))?;
    let mut order = (0..eigenvalues.len()).collect::<Vec<_>>();
    order.sort_by(|&left, &right| eigenvalues[left].total_cmp(&eigenvalues[right]));
    let sorted_values = Array1::from_iter(order.iter().map(|&index| eigenvalues[index]));
    let mut sorted_vectors = Array2::zeros(eigenvectors.raw_dim());
    for (column, &index) in order.iter().enumerate() {
        sorted_vectors
            .column_mut(column)
            .assign(&eigenvectors.column(index));
    }
    Ok((sorted_values, sorted_vectors))
}

#[cfg(feature = "rgsaddle")]
fn nd_prfo_model<S: PesSurface + ?Sized>(
    surface: &S,
    coordinates: ArrayView1<f64>,
    config: &PesExplorationConfig,
) -> Result<(Array1<f64>, Array1<f64>, Array2<f64>), PesExplorationError> {
    let (_, gradient) = checked_evaluate(surface, coordinates)?;
    let hessian = finite_difference_hessian(surface, coordinates, config.hessian_step)?;
    let (eigenvalues, eigenvectors) = sorted_eigensystem(hessian.view())?;
    Ok((gradient, eigenvalues, eigenvectors))
}

#[cfg(feature = "rgsaddle")]
fn nd_prfo_increment(
    gradient: &Array1<f64>,
    eigenvalues: &Array1<f64>,
    eigenvectors: &Array2<f64>,
    dimension: usize,
    config: &PesExplorationConfig,
) -> Result<Array1<f64>, PesExplorationError> {
    let step = prfo_trust_region(eigenvalues, eigenvectors, gradient, 1, config.maximum_move);
    if step.len() != dimension || step.iter().any(|value| !value.is_finite()) {
        return Err(PesExplorationError::Saddle(
            "P-RFO returned an invalid N-D step".into(),
        ));
    }
    Ok(step)
}

#[cfg(feature = "rgsaddle")]
fn refine_nd_with_prfo<S: PesSurface + ?Sized>(
    surface: &S,
    start: ArrayView1<f64>,
    config: &PesExplorationConfig,
) -> Result<Array1<f64>, PesExplorationError> {
    let mut coordinates = start.to_owned();
    for _ in 0..config.prfo_steps {
        let (gradient, eigenvalues, eigenvectors) =
            nd_prfo_model(surface, coordinates.view(), config)?;
        if max_abs(gradient.view()) <= config.saddle_force_tolerance {
            return Ok(coordinates);
        }
        let step = nd_prfo_increment(
            &gradient,
            &eigenvalues,
            &eigenvectors,
            coordinates.len(),
            config,
        )?;
        coordinates += &step;
    }
    Err(PesExplorationError::SaddleNotConverged {
        stage: SaddleConvergenceStage::Prfo,
    })
}

/// Lowest eigenvalue and mode of a recorded saddle of first order.
#[cfg(feature = "rgsaddle")]
fn unstable_mode(saddle: &StationaryPoint) -> Result<(f64, &Array1<f64>), PesExplorationError> {
    match (negative_modes(saddle), lowest_eigenpair(saddle)) {
        (Some(1), Some(lowest)) => Ok(lowest),
        (Some(negative_modes), Some((lowest_curvature, _))) => {
            Err(PesExplorationError::NotFirstOrder {
                negative_modes,
                lowest_curvature,
            })
        }
        _ => Err(PesExplorationError::InvalidShape(
            "a saddle needs its lowest mode",
        )),
    }
}

#[cfg(feature = "rgsaddle")]
fn unstable_coordinate_error(
    gradient: ArrayView1<f64>,
    mode: ArrayView1<f64>,
    curvature: f64,
) -> Result<f64, PesExplorationError> {
    let error = (gradient.dot(&mode) / curvature).abs();
    if !error.is_finite() {
        return Err(PesExplorationError::InvalidEvaluation(
            "a nonfinite unstable-coordinate stationarity error",
        ));
    }
    Ok(error)
}

#[cfg(feature = "rgsaddle")]
fn center_nd_irc_saddle<S: PesSurface + ?Sized>(
    surface: &S,
    start: ArrayView1<f64>,
    config: &PesExplorationConfig,
) -> Result<Array1<f64>, PesExplorationError> {
    let mut coordinates = start.to_owned();
    for iteration in 0..config.prfo_steps {
        let (gradient, eigenvalues, eigenvectors) =
            nd_prfo_model(surface, coordinates.view(), config)?;
        let negative_modes = eigenvalues
            .iter()
            .filter(|value| **value < -config.negative_curvature_tolerance)
            .count();
        let curvature = eigenvalues[0];
        if negative_modes != 1 {
            return Err(PesExplorationError::NotFirstOrder {
                negative_modes,
                lowest_curvature: curvature,
            });
        }
        let mode = eigenvectors.column(0);
        let coordinate_error = unstable_coordinate_error(gradient.view(), mode, curvature)?;
        emit_pes_trace(serde_json::json!({
            "kind": "pes_stage",
            "stage": "irc_center",
            "iteration": iteration,
            "unstable_coordinate_error": coordinate_error,
            "irc_step": config.irc_step,
            "lowest_curvature": curvature,
        }));
        if coordinate_error < config.irc_step {
            return Ok(coordinates);
        }
        let step = nd_prfo_increment(
            &gradient,
            &eigenvalues,
            &eigenvectors,
            coordinates.len(),
            config,
        )?;
        coordinates += &step;
    }
    Err(PesExplorationError::SaddleNotConverged {
        stage: SaddleConvergenceStage::Prfo,
    })
}

#[cfg(feature = "rgsaddle")]
fn cartesian_sella_free_dimension(
    dimension: usize,
    cartesian_index: Option<(&[bool], [bool; 3])>,
) -> Result<usize, PesExplorationError> {
    let free = match cartesian_index {
        None => dimension,
        Some((frozen_atoms, _)) if frozen_atoms.iter().any(|frozen| *frozen) => {
            dimension.saturating_sub(3 * frozen_atoms.iter().filter(|frozen| **frozen).count())
        }
        Some((_, periodic)) if periodic.iter().any(|axis| *axis) => dimension.saturating_sub(3),
        Some(_) if dimension >= 9 => dimension.saturating_sub(6),
        Some(_) => dimension,
    };
    if free == 0 {
        return Err(PesExplorationError::InvalidShape(
            "Cartesian constraints remove every coordinate",
        ));
    }
    Ok(free)
}

#[cfg(feature = "rgsaddle")]
fn cartesian_sella_session(
    config: SellaSaddleConfig,
    start: ArrayView1<f64>,
    masses: ArrayView1<f64>,
    cartesian_index: Option<(&[bool], [bool; 3])>,
) -> Result<SellaSaddleSession, PesExplorationError> {
    let atom_count = start.len() / 3;
    let result = match cartesian_index {
        None => SellaSaddleSession::on(
            config,
            start.to_owned(),
            masses.to_owned(),
            SellaGeom::Kind(ManifoldKind::Euclidean),
        ),
        Some((frozen_atoms, _)) if frozen_atoms.iter().any(|frozen| *frozen) => {
            let mut chart = Constraints::new(atom_count)
                .map_err(|error| PesExplorationError::Saddle(error.to_string()))?;
            for (atom, frozen) in frozen_atoms.iter().copied().enumerate() {
                if frozen {
                    for axis in CartAxis::ALL {
                        let coordinate = Translation::new(vec![atom], axis)
                            .map_err(|error| PesExplorationError::Saddle(error.to_string()))?;
                        chart
                            .fix_translation(coordinate, start, None)
                            .map_err(|error| PesExplorationError::Saddle(error.to_string()))?;
                    }
                }
            }
            SellaSaddleSession::with_chart(config, start.to_owned(), masses.to_owned(), chart)
        }
        Some((_, periodic)) if periodic.iter().any(|axis| *axis) => {
            let mut chart = Constraints::new(atom_count)
                .map_err(|error| PesExplorationError::Saddle(error.to_string()))?;
            chart
                .fix_com(start)
                .map_err(|error| PesExplorationError::Saddle(error.to_string()))?;
            SellaSaddleSession::with_chart(config, start.to_owned(), masses.to_owned(), chart)
        }
        Some(_) => SellaSaddleSession::new(config, start.to_owned(), masses.to_owned()),
    };
    result.map_err(|error| PesExplorationError::Saddle(error.to_string()))
}

#[cfg(feature = "rgsaddle")]
fn refine_cartesian_with_prfo<S: PesSurface + ?Sized>(
    surface: &S,
    start: ArrayView1<f64>,
    masses: ArrayView1<f64>,
    initial_mode: ArrayView1<f64>,
    initial_curvature: f64,
    cartesian_index: Option<(&[bool], [bool; 3])>,
    config: &PesExplorationConfig,
) -> Result<Array1<f64>, PesExplorationError> {
    let free_dimension = cartesian_sella_free_dimension(start.len(), cartesian_index)?;
    let initial_trust = config.saddle_displacement.min(config.maximum_move);
    // The session multiplies `delta` by the free dimension, so the whole step
    // starts within `initial_trust`. That radius is at most `maximum_move`,
    // which the session would take for a small system and replace by a bound
    // on each atom: a longer step once there are several atoms.
    let sella_config = SellaSaddleConfig::default()
        .with_delta(initial_trust / free_dimension as f64)
        .with_force_tol(config.saddle_force_tolerance)
        .with_force_gate(ForceGate::LinfNorm)
        .with_order(1)
        .with_small_system_atom_ceiling(false);
    let mut session = cartesian_sella_session(sella_config, start, masses, cartesian_index)?;
    session.set_update(HessUpdate::TsBfgs);
    session
        .seed_mode(initial_mode, initial_curvature)
        .map_err(|error| PesExplorationError::Saddle(error.to_string()))?;
    let adapter = SaddleSurface::new(surface);
    for iteration in 0..config.prfo_steps {
        let report = session
            .step(&adapter)
            .map_err(|error| PesExplorationError::Saddle(error.to_string()))?;
        emit_pes_trace(serde_json::json!({
            "kind": "pes_stage",
            "stage": "prfo",
            "backend": "rgsaddle-sella",
            "status": if report.at_saddle { "converged" } else { "running" },
            "iteration": iteration,
            "energy": report.energy,
            "maximum_gradient": report.max_force,
            "rho": report.rho,
            "trust_radius": report.delta,
            "free_dimension": free_dimension,
            "seed_curvature": initial_curvature,
        }));
        if report.at_saddle {
            return Ok(session.position().to_owned());
        }
    }
    Err(PesExplorationError::SaddleNotConverged {
        stage: SaddleConvergenceStage::Prfo,
    })
}

/// The stepper of the last stage of a saddle search, which decides where the
/// saddle is: the P-RFO refinement, or the FIRE climb without it.
///
/// rgmin has no name for a step that climbs along one mode. The rational
/// function and the FIRE equations are those of the named methods.
#[cfg(feature = "rgsaddle")]
fn saddle_identity(config: &PesExplorationConfig) -> SolverIdentity {
    let control = Control::default()
        .with_gtol(config.saddle_force_tolerance)
        .with_stop_norm(StopNorm::Inf)
        .with_maxmove(config.maximum_move);
    let (method, control) = if config.refine_with_prfo {
        (
            Method::newton(NewtonKind::Rfo),
            control.with_maxiter(config.prfo_steps),
        )
    } else {
        (
            Method::fire(FireKind::V2),
            control
                .with_maxiter(config.saddle_steps)
                .with_istep(config.saddle_time_step),
        )
    };
    SolverIdentity::new(method, PathSettings::from_control(control))
}

/// Record the stationary point that a saddle search found at `coordinates`.
///
/// The force and the number of negative curvatures come from evaluations of
/// their own. Both leave out frozen coordinates and rigid motion. The number
/// can be any: a descent starts only where it is one. `origin` is the charge
/// at which the search began.
#[cfg(feature = "rgsaddle")]
fn certify_saddle<S: PesSurface + ?Sized>(
    surface: &BudgetedSurface<'_, S>,
    coordinates: Array1<f64>,
    cartesian_index: Option<(&[bool], [bool; 3])>,
    origin: u64,
    config: &PesExplorationConfig,
) -> Result<StationaryPoint, PesExplorationError> {
    let (energy, mut gradient) = checked_evaluate(surface, coordinates.view())?;
    let basis = activation_basis(coordinates.view(), cartesian_index);
    project_activation_vector(&mut gradient, &basis);
    if max_abs(gradient.view()) > config.saddle_force_tolerance {
        return Err(PesExplorationError::SaddleNotConverged {
            stage: SaddleConvergenceStage::ForceCertification,
        });
    }
    let index = match cartesian_index {
        Some((frozen_atoms, periodic)) => stationary_index_cartesian(
            surface,
            coordinates.view(),
            frozen_atoms,
            periodic,
            config.hessian_step,
            config.negative_curvature_tolerance,
        )?,
        None => stationary_index(
            surface,
            coordinates.view(),
            config.hessian_step,
            config.negative_curvature_tolerance,
        )?,
    };
    index.attach(StationaryPoint::new(
        energy,
        coordinates,
        gradient,
        StopReason::Converged,
        (surface.charged() - origin) as usize,
        saddle_identity(config),
    )?)
}

#[cfg(feature = "rgsaddle")]
fn irc_config(config: &PesExplorationConfig, branch_step: f64) -> IrcConfig {
    IrcConfig::default()
        .with_dx(branch_step)
        .with_force_tol(config.irc_force_tolerance)
        .with_kind(config.irc_kind.into())
}

/// The descent from `saddle` on both sides of its path.
///
/// The negative curvatures of both ends are counted with the difference and
/// the tolerance that [`certify_saddle`] used for the saddle, and with at most
/// as many of these differences: one for each coordinate. Fewer are enough
/// once the residual of the lowest curvature is small.
#[cfg(feature = "rgsaddle")]
fn descent(saddle: StationaryPoint, irc: IrcConfig, config: &PesExplorationConfig) -> EdgeRequest {
    let (scheme, dr) = (FiniteDifference::Central, config.hessian_step);
    let check = SaddleIndexCheck::default();
    // The residual of the default suits curvatures of about one. The one of
    // the saddle says how much smaller those of a flat surface are.
    let scale = lowest_eigenpair(&saddle).map_or(1.0, |(curvature, _)| {
        curvature.abs().clamp(f64::EPSILON, 1.0)
    });
    let check = check
        .with_difference(scheme)
        .with_dr(dr)
        .with_negative_tol(config.negative_curvature_tolerance)
        .with_residual_tol(check.residual_tol * scale)
        .with_max_actions(saddle.point.len().max(check.block));
    EdgeRequest::saddle(saddle)
        .with_saddle_hessian(HessianSource::Difference { scheme, dr })
        .with_saddle_check(check)
        .with_irc(irc)
        .with_path_steps(config.irc_steps)
}

fn normalize_mode(mode: ArrayView1<f64>) -> Result<Array1<f64>, PesExplorationError> {
    if mode.iter().any(|value| !value.is_finite()) {
        return Err(PesExplorationError::InvalidShape("mode is nonfinite"));
    }
    let norm = mode.iter().map(|value| value * value).sum::<f64>().sqrt();
    if norm <= 1e-14 {
        return Err(PesExplorationError::InvalidShape("mode has zero norm"));
    }
    Ok(mode.mapv(|value| value / norm))
}

#[cfg(any(test, feature = "rgsaddle"))]
fn refine_irc_step(step: f64, config: &PesExplorationConfig) -> Result<f64, PesExplorationError> {
    let next = step / config.branch_growth;
    if !next.is_finite() || next <= 0.0 {
        return Err(PesExplorationError::InvalidEvaluation(
            "an invalid refined IRC radius",
        ));
    }
    Ok(next)
}

#[cfg(any(test, feature = "rgsaddle"))]
fn finest_irc_step(
    initial_step: f64,
    config: &PesExplorationConfig,
) -> Result<f64, PesExplorationError> {
    (1..config.branch_attempts).try_fold(initial_step, |step, _| refine_irc_step(step, config))
}

#[cfg(feature = "rgsaddle")]
fn directional_curvature<S: PesSurface + ?Sized>(
    surface: &S,
    coordinates: ArrayView1<f64>,
    mode: ArrayView1<f64>,
    step: f64,
) -> Result<f64, PesExplorationError> {
    let mode = normalize_mode(mode)?;
    let plus = &coordinates + &(&mode * step);
    let minus = &coordinates - &(&mode * step);
    let (_, plus_gradient) = checked_evaluate(surface, plus.view())?;
    let (_, minus_gradient) = checked_evaluate(surface, minus.view())?;
    let hessian_mode = (&plus_gradient - &minus_gradient) / (2.0 * step);
    let curvature = mode.dot(&hessian_mode);
    if !curvature.is_finite() {
        return Err(PesExplorationError::InvalidEvaluation(
            "a nonfinite directional curvature",
        ));
    }
    Ok(curvature)
}

/// Orthonormal directions in which a structure does not move or its energy
/// does not change: the frozen coordinates, without them the translations of a
/// periodic structure, or the translations and rotations of a finite one.
///
/// Empty when every coordinate is free (`None`).
fn activation_basis(
    coordinates: ArrayView1<f64>,
    cartesian_index: Option<(&[bool], [bool; 3])>,
) -> Vec<Array1<f64>> {
    let Some((frozen_atoms, periodic)) = cartesian_index else {
        return Vec::new();
    };
    let mut basis = Vec::new();
    for (atom, frozen) in frozen_atoms.iter().copied().enumerate() {
        if frozen {
            for axis in 0..3 {
                let mut coordinate = Array1::zeros(coordinates.len());
                coordinate[3 * atom + axis] = 1.0;
                basis.push(coordinate);
            }
        }
    }
    if basis.is_empty() {
        basis = if periodic.iter().any(|axis| *axis) {
            translation_basis(coordinates.len() / 3)
        } else {
            rigid_basis(coordinates)
        };
    }
    basis
}

#[cfg(feature = "rgsaddle")]
fn project_activation_vector(values: &mut Array1<f64>, basis: &[Array1<f64>]) {
    if !basis.is_empty() {
        project_rigid_with(values, basis);
    }
}

#[cfg(feature = "rgsaddle")]
struct ActivationHessian<'a, S: PesSurface + ?Sized> {
    surface: &'a S,
    gradient: Array1<f64>,
    step: f64,
    basis: Vec<Array1<f64>>,
    failure: Mutex<Option<PesExplorationError>>,
}

#[cfg(feature = "rgsaddle")]
impl<S: PesSurface + ?Sized> ApplyHessian for ActivationHessian<'_, S> {
    fn apply_hessian(&self, coordinates: ArrayView1<f64>, mode: ArrayView1<f64>) -> Array1<f64> {
        let mut mode = mode.to_owned();
        project_activation_vector(&mut mode, &self.basis);
        let mode = match normalize_mode(mode.view()) {
            Ok(mode) => mode,
            Err(error) => {
                *self
                    .failure
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(error);
                return Array1::zeros(coordinates.len());
            }
        };
        let shifted = &coordinates + &(&mode * self.step);
        let (_, shifted_gradient) = match checked_evaluate(self.surface, shifted.view()) {
            Ok(value) => value,
            Err(error) => {
                *self
                    .failure
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(error);
                return Array1::zeros(coordinates.len());
            }
        };
        let mut hessian_mode = (&shifted_gradient - &self.gradient) / self.step;
        project_activation_vector(&mut hessian_mode, &self.basis);
        hessian_mode
    }
}

#[cfg(feature = "rgsaddle")]
fn lowest_activation_mode<S: PesSurface + ?Sized>(
    surface: &S,
    coordinates: ArrayView1<f64>,
    seed: ArrayView1<f64>,
    cartesian_index: Option<(&[bool], [bool; 3])>,
    config: &PesExplorationConfig,
) -> Result<(f64, Array1<f64>), PesExplorationError> {
    let (_, gradient) = checked_evaluate(surface, coordinates)?;
    let basis = activation_basis(coordinates, cartesian_index);
    let mut seed = seed.to_owned();
    project_activation_vector(&mut seed, &basis);
    let seed = normalize_mode(seed.view())?;
    let hessian = ActivationHessian {
        surface,
        gradient,
        step: config.hessian_step,
        basis,
        failure: Mutex::new(None),
    };
    let params = EigenParams::default()
        .with_kind(EigensolverKind::Lanczos)
        .with_krylov(coordinates.len().min(12));
    let result = lowest_mode(&hessian, coordinates, seed.view(), &params);
    let failure = hessian
        .failure
        .lock()
        .map_err(|_| PesExplorationError::Saddle("activation failure lock poisoned".into()))?
        .take();
    if let Some(error) = failure {
        return Err(error);
    }
    let result = result.map_err(|error| {
        PesExplorationError::Saddle(format!("activation Lanczos failed: {error}"))
    })?;
    let mut mode = result.vector;
    project_activation_vector(&mut mode, &hessian.basis);
    let mode = normalize_mode(mode.view())?;
    let curvature = directional_curvature(surface, coordinates, mode.view(), config.hessian_step)?;
    Ok((curvature, mode))
}

#[cfg(feature = "rgsaddle")]
fn relax_activation_shell<S: PesSurface + ?Sized>(
    surface: &S,
    origin: ArrayView1<f64>,
    push_mode: ArrayView1<f64>,
    target_radius: f64,
    mut coordinates: Array1<f64>,
    cartesian_index: Option<(&[bool], [bool; 3])>,
    config: &PesExplorationConfig,
) -> Result<Array1<f64>, PesExplorationError> {
    let failure = Mutex::new(None);
    let push_mode = push_mode.to_owned();
    let oracle =
        Oracle::unbounded(
            coordinates.len(),
            |position: ArrayView1<f64>| match checked_evaluate(surface, position) {
                Ok((energy, mut gradient)) => {
                    let basis = activation_basis(position, cartesian_index);
                    project_activation_vector(&mut gradient, &basis);
                    let parallel = gradient.dot(&push_mode);
                    gradient -= &(&push_mode * parallel);
                    (energy, gradient)
                }
                Err(error) => {
                    *failure
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(error);
                    (f64::INFINITY, Array1::zeros(position.len()))
                }
            },
        );
    // A shell takes only a few moves. The first one is a quarter of the force,
    // and none is longer than a quarter of the largest move of the climb.
    let control = Control::default()
        .with_maxiter(usize::MAX)
        .with_gtol(0.0)
        .with_istep(0.5)
        .with_maxmove(0.25 * config.maximum_move);
    let mut solver = Solver::new(Method::fire(FireKind::V2), control, coordinates.len());
    for _ in 0..config.activation_relaxation_steps {
        let step = solver.step(&oracle, &mut coordinates);
        if let Some(error) = failure
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            return Err(error);
        }
        step.map_err(|error| {
            PesExplorationError::Saddle(format!("activation relaxation failed: {error}"))
        })?;
        let axial = (&coordinates - &origin).dot(&push_mode);
        coordinates += &(&push_mode * (target_radius - axial));
    }
    Ok(coordinates)
}

#[cfg(feature = "rgsaddle")]
struct ActivationStart {
    coordinates: Array1<f64>,
    mode: Array1<f64>,
}

#[cfg(feature = "rgsaddle")]
fn bowl_breakout<S: PesSurface + ?Sized>(
    surface: &S,
    origin: ArrayView1<f64>,
    mode: ArrayView1<f64>,
    cartesian_index: Option<(&[bool], [bool; 3])>,
    config: &PesExplorationConfig,
) -> Result<ActivationStart, PesExplorationError> {
    let push_mode = normalize_mode(mode)?;
    let mut eigenmode = push_mode.clone();
    let mut trial = origin.to_owned();
    let mut radius = config.saddle_displacement;
    let mut lowest_curvature = f64::INFINITY;
    for _ in 0..config.activation_attempts {
        let axial = (&trial - &origin).dot(&push_mode);
        trial += &(&push_mode * (radius - axial));
        trial = relax_activation_shell(
            surface,
            origin,
            push_mode.view(),
            radius,
            trial,
            cartesian_index,
            config,
        )?;
        let (curvature, mode) = lowest_activation_mode(
            surface,
            trial.view(),
            eigenmode.view(),
            cartesian_index,
            config,
        )?;
        lowest_curvature = lowest_curvature.min(curvature);
        if curvature < -config.negative_curvature_tolerance {
            return Ok(ActivationStart {
                coordinates: trial,
                mode,
            });
        }
        eigenmode = mode;
        radius *= config.activation_growth;
        if !radius.is_finite() {
            return Err(PesExplorationError::InvalidEvaluation(
                "a nonfinite activation radius",
            ));
        }
    }
    Err(PesExplorationError::ActivationNotEscaped { lowest_curvature })
}

fn euclidean_distance(left: ArrayView1<f64>, right: ArrayView1<f64>) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - right) * (left - right))
        .sum::<f64>()
        .sqrt()
}

/// A saddle between two minima that no network has seen yet. Both ends stand
/// in the order forward, reverse.
#[cfg(feature = "rgsaddle")]
#[derive(Debug)]
struct Passage {
    /// The quenched start of the ride.
    origin: StationaryPoint,
    saddle: StationaryPoint,
    ends: [StationaryPoint; 2],
    /// Whether each branch of the path met its own force condition.
    at_minimum: [bool; 2],
    charge: RideCharge,
}

/// The connection that a network made of a [`Passage`].
#[cfg(feature = "rgsaddle")]
struct Joined<C> {
    connection: Result<C, PesExplorationError>,
    /// What each end is, reverse then forward as in [`EdgeRecord`].
    ends: [EndRole; 2],
}

/// What each end of an edge is, reverse then forward.
///
/// `forward` and `reverse` are the minima that a network of `stored` minima
/// found at the ends. `rearranged` says that one minimum is at both of them
/// with its atoms exchanged.
#[cfg(feature = "rgsaddle")]
fn end_roles([forward, reverse]: [usize; 2], stored: usize, rearranged: bool) -> [EndRole; 2] {
    if rearranged && forward == reverse {
        // One index on both ends would say that the path came back to its
        // start. It joins two labellings of one structure.
        return [EndRole::New; 2];
    }
    [reverse, forward].map(|index| {
        if index < stored {
            EndRole::Known { index }
        } else if forward == reverse {
            EndRole::SameBasin
        } else {
            EndRole::New
        }
    })
}

/// The record of a ride that `failure` stopped before its descent, after
/// `searched` evaluations.
#[cfg(feature = "rgsaddle")]
fn unfinished_edge(
    saddle: Option<StationaryPoint>,
    searched: u64,
    failure: EdgeFailure,
) -> Option<EdgeRecord> {
    let evals = ChargedEvaluations::new(searched as usize, 0, 0);
    let edge = EdgeRecord::new(saddle, [None, None], [EndRole::NotConverged; 2], evals).ok()?;
    Some(edge.with_failure(failure))
}

/// `edge` with the minima `forward` and `reverse` in their `roles`, reverse
/// then forward.
#[cfg(feature = "rgsaddle")]
fn with_ends(
    edge: EdgeRecord,
    [forward, reverse]: [StationaryPoint; 2],
    roles: [EndRole; 2],
) -> Result<EdgeRecord, PesExplorationError> {
    let minima = [reverse, forward];
    // An end that moved on has no count any more.
    let mut hessians = edge.end_hessians;
    for (hessian, minimum) in hessians.iter_mut().zip(&minima) {
        *hessian = hessian.filter(|_| negative_modes(minimum).is_some());
    }
    let joined = EdgeRecord::new(edge.saddle, minima.map(Some), roles, edge.evals)
        .map_err(|error| PesExplorationError::Saddle(error.to_string()))?
        .with_hessians(edge.saddle_hessian, hessians);
    Ok(match edge.path {
        Some(path) => joined.with_path(path, edge.at_minimum),
        None => joined,
    })
}

/// The saddle of a descent and the minima at both ends, forward then reverse,
/// or what the descent lacks.
#[cfg(feature = "rgsaddle")]
fn settled_ends(
    edge: &EdgeRecord,
) -> Result<(StationaryPoint, [StationaryPoint; 2]), PesExplorationError> {
    if let Some(failure) = &edge.failure {
        return Err(PesExplorationError::Saddle(failure.to_string()));
    }
    let Some(saddle) = &edge.saddle else {
        return Err(PesExplorationError::InvalidShape(
            "a descent needs a saddle",
        ));
    };
    // rgsaddle descends only from a saddle of first order.
    unstable_mode(saddle)?;
    match &edge.minima {
        [Some(reverse), Some(forward)] => Ok((
            saddle.clone(),
            [as_minimum(forward.clone())?, as_minimum(reverse.clone())?],
        )),
        _ => Err(PesExplorationError::DisconnectedConnection),
    }
}

/// Follow the reaction path from the saddle of `request` down on both sides,
/// quench both ends, count their negative curvatures, and look for `origin` at
/// one of them.
///
/// The count leaves out the directions of `cartesian_index`, as the one of the
/// saddle does. A path along a symmetric ridge can end on another saddle, and
/// only the count tells that from a minimum. The record says how far the
/// descent came. Its evaluations are those of the whole ride, and its roles
/// name no minimum of a network.
#[cfg(feature = "rgsaddle")]
fn descend<S: PesSurface + ?Sized>(
    surface: &BudgetedSurface<'_, S>,
    cartesian_index: Option<(&[bool], [bool; 3])>,
    request: &EdgeRequest,
    origin: &StationaryPoint,
    same: impl Fn(ArrayView1<f64>, ArrayView1<f64>) -> bool,
    config: &PesExplorationConfig,
) -> (Option<EdgeRecord>, Result<Passage, PesExplorationError>) {
    let limits = QuenchLimits::of(config);
    let searched = surface.charged();
    let mut followed = None;
    let mut refused = None;
    let found = edge_with_quench(
        &SaddleSurface {
            surface,
            cartesian_index,
        },
        request,
        // The witness of the network compares the ends afterwards.
        |_, _| false,
        |_, end| {
            followed.get_or_insert_with(|| surface.charged());
            relax(surface, end, limits, |_| None).map_err(|error| {
                let reason = stage_error(&error);
                refused = Some(error);
                reason
            })
        },
    );
    let mut edge = match found {
        Ok(edge) => edge,
        // No branch could start, so the surface was not asked.
        Err(error) => {
            let saddle = match &request.start {
                EdgeStart::Saddle(saddle) => Some(StationaryPoint::clone(saddle)),
                _ => None,
            };
            let failure = EdgeFailure::path(IrcDirection::Reverse, 1, error);
            let error = PesExplorationError::Saddle(failure.to_string());
            let edge = unfinished_edge(saddle, searched, failure)
                .map(|edge| edge.with_hessians(request.saddle_hessian, [None; 2]));
            return (edge, Err(error));
        }
    };
    let found = match refused {
        Some(error) => Err(error),
        None => settled_ends(&edge),
    };
    let found = found.and_then(|(saddle, ends)| {
        let (origin, ends) =
            reconcile_source_connection(surface, origin.clone(), ends, same, config)?;
        Ok((origin, saddle, ends))
    });
    let charged = surface.charged();
    let followed = followed.unwrap_or(charged);
    edge.evals = ChargedEvaluations::new(
        searched as usize,
        (followed - searched) as usize,
        (charged - followed) as usize,
    );
    let [reverse, forward] = edge.at_minimum;
    let passage = found.map(|(origin, saddle, ends)| Passage {
        origin,
        saddle,
        ends,
        at_minimum: [forward, reverse],
        charge: edge.evals.into(),
    });
    (Some(edge), passage)
}

/// Search one connection from `start` and record how far the search came.
///
/// `search` finds a saddle from the quenched start and says how the path
/// leaves it. `same` tells whether two points are one structure. `join` enters
/// what was found into a network. The second result is the quenched start.
#[cfg(feature = "rgsaddle")]
fn ride<S, C>(
    surface: &BudgetedSurface<'_, S>,
    start: ArrayView1<f64>,
    cartesian_index: Option<(&[bool], [bool; 3])>,
    config: &PesExplorationConfig,
    search: impl FnOnce(&StationaryPoint) -> Result<EdgeRequest, PesExplorationError>,
    same: impl Fn(ArrayView1<f64>, ArrayView1<f64>) -> bool,
    join: impl FnOnce(Passage) -> Result<Joined<C>, PesExplorationError>,
) -> (ConnectionAttempt<C>, Option<StationaryPoint>)
where
    S: PesSurface + ?Sized,
{
    let mut origin = None;
    let mut edge = None;
    let connection = (|| -> Result<C, PesExplorationError> {
        let quenched = settled(relax(surface, start, QuenchLimits::of(config), |_| None)?)?;
        let quenched = origin.insert(quenched);
        let request = search(quenched)?;
        let (found, passage) = descend(surface, cartesian_index, &request, quenched, same, config);
        edge = found;
        let passage = passage?;
        let ends = passage.ends.clone();
        let joined = join(passage)?;
        edge = edge
            .take()
            .map(|edge| with_ends(edge, ends, joined.ends))
            .transpose()?;
        joined.connection
    })();
    if let Err(error) = &connection {
        let mut failure = EdgeFailure::search(stage_error(error));
        edge = match edge {
            None => unfinished_edge(None, surface.charged(), failure),
            // Both ends settled, but could not be compared with the origin or
            // with the network.
            Some(edge) if edge.status == EdgeStatus::Joined => {
                failure.stage = EdgeStage::Quench;
                Some(edge.with_failure(failure))
            }
            edge => edge,
        };
    }
    if let Some(edge) = &edge {
        emit_pes_trace(serde_json::json!({
            "kind": "pes_stage",
            "stage": "edge",
            "status": format!("{:?}", edge.status),
            "ends": edge.ends.map(|role| format!("{role:?}")),
            "barriers": edge.barriers,
            "at_minimum": edge.at_minimum,
            "path_arc": edge.path.as_ref().map(|path| &path.arc),
            "path_energy": edge.path.as_ref().map(|path| &path.energy),
            "evaluations": RideCharge::from(edge.evals),
            "error": edge.failure.as_ref().map(ToString::to_string),
        }));
    }
    let attempt = ConnectionAttempt {
        connection,
        charged_evaluations: surface.charged(),
        budget_exhausted: surface.exhausted(),
        edge,
    };
    (attempt, origin)
}

/// Quench a point, ride one supplied mode to an index-one saddle, and quench
/// both downhill branches on an arbitrary-dimensional surface.
///
/// This path has no atomistic descriptor, mass, species, or 3N requirement.
/// rgsaddle follows both branches of the reaction path in the Euclidean
/// metric of the coordinates, rgmin quenches their ends, and an end with a
/// negative curvature is [`PesExplorationError::NotMinimum`]. An atomistic
/// caller uses [`discover_mode_connection`] to select the mass-weighted rigid
/// quotient instead.
///
/// Without the `rgsaddle` feature the call returns
/// [`PesExplorationError::SaddleUnavailable`].
pub fn discover_nd_connection<S, W>(
    surface: &S,
    network: &mut NdPesNetwork,
    start: ArrayView1<f64>,
    mode: ArrayView1<f64>,
    config: &PesExplorationConfig,
    witness: &W,
) -> Result<NdSaddleConnection, PesExplorationError>
where
    S: PesSurface + ?Sized,
    W: ExactStructureWitness + ?Sized,
{
    discover_nd_connection_with_budget(surface, network, start, mode, config, witness, u64::MAX)
        .connection
}

/// Run one N-dimensional ridge ride under a hard PES-evaluation boundary.
///
/// Calls refused at the boundary are not charged. The supplied network keeps
/// any certified minima or unresolved saddle evidence accumulated before a
/// scientific failure, and how far a failed search came, so a hybrid explorer
/// can reuse the evidence.
///
/// Without the `rgsaddle` feature the connection is
/// [`PesExplorationError::SaddleUnavailable`] and nothing is charged.
pub fn discover_nd_connection_with_budget<S, W>(
    surface: &S,
    network: &mut NdPesNetwork,
    start: ArrayView1<f64>,
    mode: ArrayView1<f64>,
    config: &PesExplorationConfig,
    witness: &W,
    maximum_evaluations: u64,
) -> NdConnectionAttempt
where
    S: PesSurface + ?Sized,
    W: ExactStructureWitness + ?Sized,
{
    ride_nd(
        surface,
        network,
        start,
        mode,
        config,
        witness,
        maximum_evaluations,
    )
}

/// Quench a basin, ride one supplied mode, roll both IRC branches, and admit
/// the resulting exact minimum and saddle identities.
///
/// Without the `rgsaddle` feature the call returns
/// [`PesExplorationError::SaddleUnavailable`].
#[allow(clippy::too_many_arguments)]
pub fn discover_mode_connection<S, W>(
    surface: &S,
    descriptor_space: &DescriptorSpace,
    network: &mut PesNetwork,
    start: ArrayView1<f64>,
    masses: ArrayView1<f64>,
    mode: ArrayView1<f64>,
    species: Option<&[u32]>,
    config: &PesExplorationConfig,
    witness: &W,
) -> Result<SaddleConnection, PesExplorationError>
where
    S: PesSurface + ?Sized,
    W: ExactStructureWitness + ?Sized,
{
    ride_structure(
        surface,
        descriptor_space,
        network,
        start,
        None,
        mode,
        &ride_context(descriptor_space, species, masses),
        config,
        witness,
        u64::MAX,
    )
    .connection
}

/// Discover an atomistic connection and certify its index only on free modes.
///
/// The descriptor geometry determines whether rotations are rigid symmetries.
/// The atoms in `frozen_atoms` stay where `start` has them in every stage, also
/// when the surface reports a force on them. This is the production path for
/// finite clusters, molecules, and periodic surfaces. The native
/// [`discover_mode_connection`] path remains available for Cartesian-shaped
/// mathematical surfaces whose coordinates do not obey atomistic symmetries.
///
/// Without the `rgsaddle` feature the call returns
/// [`PesExplorationError::SaddleUnavailable`].
#[allow(clippy::too_many_arguments)]
pub fn discover_cartesian_mode_connection<S, W>(
    surface: &S,
    descriptor_space: &DescriptorSpace,
    network: &mut PesNetwork,
    start: ArrayView1<f64>,
    masses: ArrayView1<f64>,
    frozen_atoms: &[bool],
    mode: ArrayView1<f64>,
    species: Option<&[u32]>,
    config: &PesExplorationConfig,
    witness: &W,
) -> Result<SaddleConnection, PesExplorationError>
where
    S: PesSurface + ?Sized,
    W: ExactStructureWitness + ?Sized,
{
    discover_cartesian_mode_connection_with_budget(
        surface,
        descriptor_space,
        network,
        start,
        masses,
        frozen_atoms,
        mode,
        species,
        config,
        witness,
        u64::MAX,
    )
    .connection
}

/// Run one atomistic ridge ride under a hard PES-evaluation boundary.
///
/// This preserves the Cartesian free-mode projection, receiving-side index
/// certification, mass-weighted IRC, invariant descriptors, and exact identity
/// witness of [`discover_cartesian_mode_connection`]. Calls refused at the
/// boundary are not charged.
///
/// Without the `rgsaddle` feature the connection is
/// [`PesExplorationError::SaddleUnavailable`] and nothing is charged.
#[allow(clippy::too_many_arguments)]
pub fn discover_cartesian_mode_connection_with_budget<S, W>(
    surface: &S,
    descriptor_space: &DescriptorSpace,
    network: &mut PesNetwork,
    start: ArrayView1<f64>,
    masses: ArrayView1<f64>,
    frozen_atoms: &[bool],
    mode: ArrayView1<f64>,
    species: Option<&[u32]>,
    config: &PesExplorationConfig,
    witness: &W,
    maximum_evaluations: u64,
) -> CartesianConnectionAttempt
where
    S: PesSurface + ?Sized,
    W: ExactStructureWitness + ?Sized,
{
    ride_structure(
        surface,
        descriptor_space,
        network,
        start,
        Some(frozen_atoms),
        mode,
        &ride_context(descriptor_space, species, masses),
        config,
        witness,
        maximum_evaluations,
    )
}

/// Run one budgeted atomistic ridge ride in a caller-owned identity domain.
///
/// The context supplies the species, masses, descriptor geometry, and system
/// namespace stored on every admitted minimum and saddle. This keeps records
/// from distinct PES invocations non-interchangeable even when their Cartesian
/// shapes happen to be equivalent.
///
/// Without the `rgsaddle` feature the connection is
/// [`PesExplorationError::SaddleUnavailable`] and nothing is charged.
#[allow(clippy::too_many_arguments)]
pub fn discover_cartesian_mode_connection_in_context_with_budget<S, W>(
    surface: &S,
    descriptor_space: &DescriptorSpace,
    network: &mut PesNetwork,
    start: ArrayView1<f64>,
    frozen_atoms: &[bool],
    mode: ArrayView1<f64>,
    context: &StructureContext,
    config: &PesExplorationConfig,
    witness: &W,
    maximum_evaluations: u64,
) -> CartesianConnectionAttempt
where
    S: PesSurface + ?Sized,
    W: ExactStructureWitness + ?Sized,
{
    ride_structure(
        surface,
        descriptor_space,
        network,
        start,
        Some(frozen_atoms),
        mode,
        context,
        config,
        witness,
        maximum_evaluations,
    )
}

/// Context of a structure that its caller describes by species and masses.
fn ride_context(
    descriptor_space: &DescriptorSpace,
    species: Option<&[u32]>,
    masses: ArrayView1<f64>,
) -> StructureContext {
    StructureContext::new(
        species.map(<[u32]>::to_vec),
        descriptor_space.geometry(),
        None,
    )
    .with_masses(Some(masses.to_vec()))
}

/// Where minimum-mode following ended, and the mode it followed.
#[cfg(feature = "rgsaddle")]
struct Climb {
    coordinates: Array1<f64>,
    mode: Array1<f64>,
    curvature: f64,
}

/// Leave the basin of `origin` along `mode`, then follow the softest mode
/// uphill.
#[cfg(feature = "rgsaddle")]
fn climb<S: PesSurface + ?Sized>(
    surface: &S,
    origin: &StationaryPoint,
    mode: ArrayView1<f64>,
    cartesian_index: Option<(&[bool], [bool; 3])>,
    config: &PesExplorationConfig,
) -> Result<Climb, PesExplorationError> {
    let mode = normalize_mode(mode)?;
    let activation = bowl_breakout(
        surface,
        origin.point.view(),
        mode.view(),
        cartesian_index,
        config,
    )?;
    let mut session = MinModeSession::new(
        min_mode_config(config),
        activation.coordinates,
        activation.mode,
    )
    .map_err(|error| PesExplorationError::Saddle(error.to_string()))?;
    let report = session
        .run(&SaddleSurface::new(surface), config.saddle_steps)
        .map_err(|error| PesExplorationError::Saddle(error.to_string()))?;
    emit_pes_trace(serde_json::json!({
        "kind": "pes_stage",
        "stage": "minimum_mode",
        "status": format!("{:?}", report.status),
        "method": format!("{:?}", config.ride_method),
        "iteration": report.iteration,
        "maximum_gradient": report.max_force,
        "lowest_curvature": report.curvature,
        "rotations": report.rotations,
    }));
    if report.status != MinModeStatus::Converged {
        return Err(PesExplorationError::SaddleNotConverged {
            stage: SaddleConvergenceStage::MinimumMode,
        });
    }
    if report.curvature >= -config.negative_curvature_tolerance {
        return Err(PesExplorationError::MinimumModeLostCurvature {
            curvature: report.curvature,
        });
    }
    Ok(Climb {
        coordinates: session.position().to_owned(),
        mode: session.mode().to_owned(),
        curvature: report.curvature,
    })
}

/// Refuse the arguments of [`ride_nd`] that no ride can start from.
#[cfg(feature = "rgsaddle")]
fn check_nd_ride(
    start: ArrayView1<f64>,
    mode: ArrayView1<f64>,
    config: &PesExplorationConfig,
) -> Result<(), PesExplorationError> {
    config.validate()?;
    if start.is_empty() {
        return Err(PesExplorationError::InvalidShape(
            "point coordinates must be nonempty",
        ));
    }
    if mode.len() != start.len() {
        return Err(PesExplorationError::InvalidShape(
            "mode must match the point dimension",
        ));
    }
    Ok(())
}

/// The ride of [`discover_nd_connection_with_budget`].
#[cfg(feature = "rgsaddle")]
fn ride_nd<S, W>(
    surface: &S,
    network: &mut NdPesNetwork,
    start: ArrayView1<f64>,
    mode: ArrayView1<f64>,
    config: &PesExplorationConfig,
    witness: &W,
    maximum_evaluations: u64,
) -> NdConnectionAttempt
where
    S: PesSurface + ?Sized,
    W: ExactStructureWitness + ?Sized,
{
    if let Err(error) = check_nd_ride(start, mode, config) {
        return ConnectionAttempt::refused(error);
    }
    let surface = &BudgetedSurface::new(surface, maximum_evaluations);

    let search = |origin: &StationaryPoint| {
        let quenched = surface.charged();
        let mut coordinates = climb(surface, origin, mode, None, config)?.coordinates;
        if config.refine_with_prfo {
            coordinates = refine_nd_with_prfo(surface, coordinates.view(), config)?;
        }
        let mut saddle = certify_saddle(surface, coordinates, None, quenched, config)?;
        let off_center = match unstable_mode(&saddle) {
            Ok((curvature, mode)) => {
                unstable_coordinate_error(saddle.gradient.view(), mode.view(), curvature)?
                    >= config.irc_step
            }
            // No path starts here.
            Err(_) => false,
        };
        if off_center {
            let centered = center_nd_irc_saddle(surface, saddle.point.view(), config)?;
            saddle = certify_saddle(surface, centered, None, quenched, config)?;
        }
        let irc = irc_config(config, config.irc_step).with_force_gate(ForceGate::LinfNorm);
        Ok(descent(saddle, irc, config))
    };
    let join = |passage: Passage| {
        let [positive, negative] = &passage.ends;
        let rearranged = witness
            .relation(positive.point.view(), negative.point.view())
            .is_nontrivial_permutation();
        let stored = network.minimum_count();
        let origin = network.admit_minimum(passage.origin, witness)?.id;
        let [positive, negative] = passage.ends;
        let endpoints = [
            network.admit_minimum(positive, witness)?.id,
            network.admit_minimum(negative, witness)?.id,
        ];
        let candidate = NdSaddleConnection {
            id: usize::MAX,
            origin,
            endpoints,
            saddle: passage.saddle,
            ride_method: config.ride_method,
            irc_at_minimum: passage.at_minimum,
            charge: passage.charge,
        };
        let connection = if endpoints[0] == endpoints[1] && !rearranged {
            network.retain_unresolved_saddle(candidate, witness);
            Err(PesExplorationError::CollapsedConnection)
        } else {
            Ok(network.admit_saddle(candidate, witness))
        };
        Ok(Joined {
            connection,
            ends: end_roles(endpoints, stored, rearranged),
        })
    };
    let same = |left: ArrayView1<f64>, right: ArrayView1<f64>| witness.equivalent(left, right);
    let (attempt, origin) = ride(surface, start, None, config, search, same, join);

    let failed = FailedSearch::of(attempt.edge.as_ref(), || {
        let candidate = NdMinimumRecord {
            id: usize::MAX,
            stationary: origin?,
        };
        let place = exact_identity::find(&network.minima, &candidate, witness);
        place.ok()?.same
    });
    network.failed_searches.extend(failed);
    attempt
}

/// The ride of [`discover_nd_connection_with_budget`] in a build without
/// saddle sessions.
#[cfg(not(feature = "rgsaddle"))]
fn ride_nd<S, W>(
    _: &S,
    _: &mut NdPesNetwork,
    _: ArrayView1<f64>,
    _: ArrayView1<f64>,
    _: &PesExplorationConfig,
    _: &W,
    _: u64,
) -> NdConnectionAttempt
where
    S: PesSurface + ?Sized,
    W: ExactStructureWitness + ?Sized,
{
    ConnectionAttempt::refused(PesExplorationError::SaddleUnavailable)
}

/// What a ride on a structure needs to know about its atoms.
#[cfg(feature = "rgsaddle")]
struct Atoms<'a> {
    masses: ArrayView1<'a, f64>,
    /// Atoms that do not move and periodic axes. `None` when every coordinate
    /// of a Cartesian-shaped surface is free.
    cartesian_index: Option<(&'a [bool], [bool; 3])>,
    /// Length of the first step of the reaction path.
    irc_step: f64,
}

/// Refuse the arguments of [`ride_structure`] that no ride can start from.
#[cfg(feature = "rgsaddle")]
fn check_structure_ride<'a>(
    descriptor_space: &DescriptorSpace,
    start: ArrayView1<f64>,
    frozen_atoms: Option<&'a [bool]>,
    mode: ArrayView1<f64>,
    context: &'a StructureContext,
    config: &PesExplorationConfig,
) -> Result<Atoms<'a>, PesExplorationError> {
    let Some(masses) = context.masses().map(ArrayView1::from) else {
        return Err(PesExplorationError::InvalidShape(
            "atomistic context must contain one mass per atom",
        ));
    };
    if context.geometry() != descriptor_space.geometry() {
        return Err(PesExplorationError::InvalidShape(
            "atomistic context geometry must match the descriptor space",
        ));
    }
    let cartesian_index = match (frozen_atoms, context.geometry()) {
        (None, _) => None,
        (Some(frozen_atoms), Some(geometry)) => Some((frozen_atoms, geometry.periodic())),
        (Some(_), None) => {
            return Err(PesExplorationError::InvalidConfig(
                "atomistic descriptor geometry",
            ));
        }
    };
    config.validate()?;
    if start.is_empty() || !start.len().is_multiple_of(3) {
        return Err(PesExplorationError::InvalidShape(
            "coordinates must be nonempty 3N Cartesian",
        ));
    }
    if masses.len() * 3 != start.len() {
        return Err(PesExplorationError::InvalidShape(
            "masses must contain one value per atom",
        ));
    }
    if mode.len() != start.len() {
        return Err(PesExplorationError::InvalidShape(
            "mode must match the Cartesian dimension",
        ));
    }
    if context
        .species()
        .is_some_and(|species| species.len() * 3 != start.len())
    {
        return Err(PesExplorationError::InvalidShape(
            "species must contain one value per atom",
        ));
    }
    if frozen_atoms.is_some_and(|frozen_atoms| frozen_atoms.len() * 3 != start.len()) {
        return Err(PesExplorationError::InvalidShape(
            "frozen mask must contain one value per atom",
        ));
    }
    Ok(Atoms {
        masses,
        cartesian_index,
        irc_step: finest_irc_step(config.irc_step, config)?,
    })
}

/// The ride of every connection on a structure.
///
/// `frozen_atoms` marks the atoms that a physical structure holds; its
/// periodic axes are those of the context. With `None` every coordinate of a
/// Cartesian-shaped surface is free.
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "rgsaddle")]
fn ride_structure<S, W>(
    surface: &S,
    descriptor_space: &DescriptorSpace,
    network: &mut PesNetwork,
    start: ArrayView1<f64>,
    frozen_atoms: Option<&[bool]>,
    mode: ArrayView1<f64>,
    context: &StructureContext,
    config: &PesExplorationConfig,
    witness: &W,
    maximum_evaluations: u64,
) -> CartesianConnectionAttempt
where
    S: PesSurface + ?Sized,
    W: ExactStructureWitness + ?Sized,
{
    let atoms =
        match check_structure_ride(descriptor_space, start, frozen_atoms, mode, context, config) {
            Ok(atoms) => atoms,
            Err(error) => return ConnectionAttempt::refused(error),
        };
    let Atoms {
        masses,
        cartesian_index,
        irc_step,
    } = atoms;
    let held = HeldSurface {
        surface,
        frozen_atoms: frozen_atoms.unwrap_or_default(),
    };
    let surface = &BudgetedSurface::new(&held, maximum_evaluations);

    let search = |origin: &StationaryPoint| {
        let quenched = surface.charged();
        let climbed = climb(surface, origin, mode, cartesian_index, config)?;
        let coordinates = if config.refine_with_prfo {
            refine_cartesian_with_prfo(
                surface,
                climbed.coordinates.view(),
                masses,
                climbed.mode.view(),
                climbed.curvature,
                cartesian_index,
                config,
            )?
        } else {
            climbed.coordinates
        };
        let saddle = certify_saddle(surface, coordinates, cartesian_index, quenched, config)?;
        let held =
            frozen_atoms.map(|atoms| per_coordinate(atoms).map(u8::from).collect::<Vec<_>>());
        let periodic = cartesian_index.map_or([false; 3], |(_, periodic)| periodic);
        Ok(descent(saddle, irc_config(config, irc_step), config)
            .with_masses(masses.to_owned())
            .with_frozen(held)
            .with_pbc(periodic))
    };
    let describe = |stationary: &StationaryPoint| {
        descriptor_space.describe(stationary.point.view(), context.species())
    };
    let join = |passage: Passage| {
        let origin_descriptor = describe(&passage.origin)?;
        let [forward, reverse] = &passage.ends;
        let end_descriptors = [describe(forward)?, describe(reverse)?];
        let rearranged = witness
            .relation_structures(
                context.view(forward.point.view()),
                context.view(reverse.point.view()),
            )
            .is_nontrivial_permutation();
        let stored = network.minimum_count();
        let mut admit = |stationary, descriptor| {
            network
                .admit_minimum_with_context(stationary, descriptor, context.clone(), witness)
                .map(|admission| admission.id)
        };
        let origin = admit(passage.origin, origin_descriptor)?;
        let [forward, reverse] = passage.ends;
        let [forward_descriptor, reverse_descriptor] = end_descriptors;
        let endpoints = [
            admit(forward, forward_descriptor)?,
            admit(reverse, reverse_descriptor)?,
        ];
        let candidate = SaddleConnection {
            id: usize::MAX,
            origin,
            endpoints,
            descriptor: describe(&passage.saddle)?,
            saddle: passage.saddle,
            context: context.clone(),
            ride_method: config.ride_method,
            irc_at_minimum: passage.at_minimum,
            charge: passage.charge,
        };
        let connection = if endpoints[0] == endpoints[1] && !rearranged {
            network.retain_unresolved_saddle(candidate);
            Err(PesExplorationError::CollapsedConnection)
        } else {
            Ok(network.admit_saddle(candidate, witness)?)
        };
        Ok(Joined {
            connection,
            ends: end_roles(endpoints, stored, rearranged),
        })
    };
    let same = |left: ArrayView1<f64>, right: ArrayView1<f64>| {
        witness.equivalent_structures(context.view(left), context.view(right))
    };
    let (attempt, origin) = ride(surface, start, cartesian_index, config, search, same, join);

    let failed = FailedSearch::of(attempt.edge.as_ref(), || {
        let stationary = origin?;
        let candidate = MinimumRecord {
            id: usize::MAX,
            descriptor: describe(&stationary).ok()?,
            stationary,
            context: context.clone(),
        };
        let place = exact_identity::find(&network.minima, &candidate, witness);
        place.ok()?.same
    });
    network.failed_searches.extend(failed);
    attempt
}

/// The ride of every connection on a structure, in a build without saddle
/// sessions.
#[allow(clippy::too_many_arguments)]
#[cfg(not(feature = "rgsaddle"))]
fn ride_structure<S, W>(
    _: &S,
    _: &DescriptorSpace,
    _: &mut PesNetwork,
    _: ArrayView1<f64>,
    _: Option<&[bool]>,
    _: ArrayView1<f64>,
    _: &StructureContext,
    _: &PesExplorationConfig,
    _: &W,
    _: u64,
) -> CartesianConnectionAttempt
where
    S: PesSurface + ?Sized,
    W: ExactStructureWitness + ?Sized,
{
    ConnectionAttempt::refused(PesExplorationError::SaddleUnavailable)
}

/// Certify a stationary-point index from central differences of PES gradients.
///
/// The `rgsaddle` feature is off in this build. The call returns
/// [`PesExplorationError::SaddleUnavailable`].
#[cfg(not(feature = "rgsaddle"))]
pub fn stationary_index<S: PesSurface + ?Sized>(
    surface: &S,
    coordinates: ArrayView1<f64>,
    step: f64,
    negative_tolerance: f64,
) -> Result<StationaryIndex, PesExplorationError> {
    let _ = (surface, coordinates, step, negative_tolerance);
    Err(PesExplorationError::SaddleUnavailable)
}

/// Certify the index on the free Cartesian tangent space of one atomic system.
///
/// The `rgsaddle` feature is off in this build. The call returns
/// [`PesExplorationError::SaddleUnavailable`].
#[cfg(not(feature = "rgsaddle"))]
pub fn stationary_index_cartesian<S: PesSurface + ?Sized>(
    surface: &S,
    coordinates: ArrayView1<f64>,
    frozen_atoms: &[bool],
    periodic: [bool; 3],
    step: f64,
    negative_tolerance: f64,
) -> Result<StationaryIndex, PesExplorationError> {
    let _ = (
        surface,
        coordinates,
        frozen_atoms,
        periodic,
        step,
        negative_tolerance,
    );
    Err(PesExplorationError::SaddleUnavailable)
}
