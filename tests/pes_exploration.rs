use std::convert::Infallible;
#[cfg(feature = "rgsaddle")]
use std::sync::atomic::{AtomicU64, Ordering};

use anneal_core::descriptor_space::{DescriptorGeometry, universal_descriptor_space};
use anneal_core::pes_exploration::{
    ExactStructureWitness, PesNetwork, PesSurface, SolverIdentity, StationaryPoint, StopReason,
    StructureContext, quench_minimum_with_norm,
};
#[cfg(feature = "rgsaddle")]
use anneal_core::pes_exploration::{
    PesExplorationConfig, RideMethod, discover_cartesian_mode_connection,
    discover_cartesian_mode_connection_with_budget, discover_mode_connection, lowest_eigenpair,
    negative_modes, stationary_index, stationary_index_cartesian,
};
use ndarray::{Array1, ArrayView1};
#[cfg(feature = "rgsaddle")]
use ndarray::{array, s};

#[cfg(feature = "rgsaddle")]
struct DoubleWell;

#[cfg(feature = "rgsaddle")]
impl PesSurface for DoubleWell {
    type Error = Infallible;

    fn evaluate(&self, coordinates: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Self::Error> {
        let reaction = coordinates[0];
        let mut energy = (reaction * reaction - 1.0).powi(2);
        let mut gradient = Array1::zeros(coordinates.len());
        gradient[0] = 4.0 * reaction * (reaction * reaction - 1.0);
        for index in 1..coordinates.len() {
            energy += coordinates[index] * coordinates[index];
            gradient[index] = 2.0 * coordinates[index];
        }
        Ok((energy, gradient))
    }
}

#[cfg(feature = "rgsaddle")]
struct LastCoordinateDoubleWell;

#[cfg(feature = "rgsaddle")]
impl PesSurface for LastCoordinateDoubleWell {
    type Error = Infallible;

    fn evaluate(&self, coordinates: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Self::Error> {
        let reaction_index = coordinates.len() - 1;
        let reaction = coordinates[reaction_index];
        let mut energy = (reaction * reaction - 1.0).powi(2);
        let mut gradient = Array1::zeros(coordinates.len());
        gradient[reaction_index] = 4.0 * reaction * (reaction * reaction - 1.0);
        for index in 0..reaction_index {
            energy += coordinates[index] * coordinates[index];
            gradient[index] = 2.0 * coordinates[index];
        }
        Ok((energy, gradient))
    }
}

struct NumericalForceFloor;

impl PesSurface for NumericalForceFloor {
    type Error = Infallible;

    fn evaluate(&self, coordinates: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Self::Error> {
        Ok((0.0, Array1::from_elem(coordinates.len(), 2e-6)))
    }
}

#[cfg(feature = "rgsaddle")]
struct ComponentwiseConvergedSaddle;

#[cfg(feature = "rgsaddle")]
impl PesSurface for ComponentwiseConvergedSaddle {
    type Error = Infallible;

    fn evaluate(&self, coordinates: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Self::Error> {
        let reaction = coordinates[0];
        let shell = 1.0 - reaction * reaction;
        let shell_squared = shell * shell;
        let shell_derivative = -4.0 * reaction * shell;
        let tilt = 8e-4;
        let transverse_curvature = 1e-5;
        let mut energy = shell_squared;
        let mut gradient = Array1::zeros(coordinates.len());
        gradient[0] = shell_derivative;
        for index in 1..=2 {
            let transverse = coordinates[index];
            energy += 0.5 * transverse_curvature * transverse * transverse
                + tilt * transverse * shell_squared;
            gradient[0] += tilt * transverse * shell_derivative;
            gradient[index] = transverse_curvature * transverse + tilt * shell_squared;
        }
        for index in 3..coordinates.len() {
            energy += coordinates[index] * coordinates[index];
            gradient[index] = 2.0 * coordinates[index];
        }
        Ok((energy, gradient))
    }
}

#[cfg(feature = "rgsaddle")]
struct IndexTwoSaddle;

#[cfg(feature = "rgsaddle")]
impl PesSurface for IndexTwoSaddle {
    type Error = Infallible;

    fn evaluate(&self, coordinates: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Self::Error> {
        let mut energy = -coordinates[0] * coordinates[0] - 2.0 * coordinates[1] * coordinates[1];
        let mut gradient = Array1::zeros(coordinates.len());
        gradient[0] = -2.0 * coordinates[0];
        gradient[1] = -4.0 * coordinates[1];
        for index in 2..coordinates.len() {
            energy += coordinates[index] * coordinates[index];
            gradient[index] = 2.0 * coordinates[index];
        }
        Ok((energy, gradient))
    }
}

#[cfg(feature = "rgsaddle")]
struct RadialPairBarrier;

#[cfg(feature = "rgsaddle")]
impl PesSurface for RadialPairBarrier {
    type Error = Infallible;

    fn evaluate(&self, coordinates: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Self::Error> {
        let displacement = [
            coordinates[3] - coordinates[0],
            coordinates[4] - coordinates[1],
            coordinates[5] - coordinates[2],
        ];
        let distance = displacement
            .iter()
            .map(|component| component * component)
            .sum::<f64>()
            .sqrt();
        let shifted = distance - 1.0;
        let energy = (shifted * shifted - 0.25).powi(2);
        let radial_gradient = 4.0 * shifted * (shifted * shifted - 0.25);
        let mut gradient = Array1::zeros(6);
        for axis in 0..3 {
            let component = radial_gradient * displacement[axis] / distance;
            gradient[axis] = -component;
            gradient[3 + axis] = component;
        }
        Ok((energy, gradient))
    }
}

#[cfg(feature = "rgsaddle")]
struct CountingRadialPairBarrier {
    calls: AtomicU64,
}

#[cfg(feature = "rgsaddle")]
impl CountingRadialPairBarrier {
    fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
        }
    }

    fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }
}

#[cfg(feature = "rgsaddle")]
impl PesSurface for CountingRadialPairBarrier {
    type Error = Infallible;

    fn evaluate(&self, coordinates: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Self::Error> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        RadialPairBarrier.evaluate(coordinates)
    }
}

/// Two atoms with a barrier between them along `x`. Their forces are opposite:
/// the surface knows of no atom that a caller holds.
#[cfg(feature = "rgsaddle")]
struct LinePairBarrier;

#[cfg(feature = "rgsaddle")]
impl PesSurface for LinePairBarrier {
    type Error = Infallible;

    fn evaluate(&self, coordinates: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Self::Error> {
        let apart = |axis: usize| coordinates[3 + axis] - coordinates[axis];
        let shifted = apart(0) - 1.0;
        let energy = (shifted * shifted - 0.25).powi(2) + apart(1).powi(2) + apart(2).powi(2);
        let along = [
            4.0 * shifted * (shifted * shifted - 0.25),
            2.0 * apart(1),
            2.0 * apart(2),
        ];
        let gradient = along.map(|component| -component).into_iter().chain(along);
        Ok((energy, gradient.collect()))
    }
}

#[cfg(feature = "rgsaddle")]
struct FrozenContaminatedIndex;

#[cfg(feature = "rgsaddle")]
impl PesSurface for FrozenContaminatedIndex {
    type Error = Infallible;

    fn evaluate(&self, coordinates: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Self::Error> {
        let signs = [-1.0, 1.0, 1.0, -2.0, 1.0, 1.0];
        let energy = coordinates
            .iter()
            .zip(signs)
            .map(|(coordinate, sign)| sign * coordinate * coordinate)
            .sum();
        let gradient = Array1::from_iter(
            coordinates
                .iter()
                .zip(signs)
                .map(|(coordinate, sign)| 2.0 * sign * coordinate),
        );
        Ok((energy, gradient))
    }
}

struct CartesianWitness {
    tolerance: f64,
}

impl ExactStructureWitness for CartesianWitness {
    fn equivalent(&self, left: ArrayView1<f64>, right: ArrayView1<f64>) -> bool {
        left.iter()
            .zip(right)
            .map(|(left, right)| (left - right) * (left - right))
            .sum::<f64>()
            .sqrt()
            <= self.tolerance
    }
}

#[cfg(feature = "rgsaddle")]
#[test]
fn rgmin_rgsaddle_connection_finds_both_double_well_minima() {
    let descriptor_space = universal_descriptor_space(DescriptorGeometry::finite(1.0).unwrap());
    let mut network = PesNetwork::new();
    let config = PesExplorationConfig {
        ride_method: RideMethod::Dimer,
        quench_steps: 300,
        saddle_steps: 500,
        irc_steps: 80,
        quench_gradient_tolerance: 1e-7,
        saddle_force_tolerance: 1e-5,
        saddle_displacement: 0.25,
        refine_with_prfo: true,
        ..PesExplorationConfig::default()
    };
    let mut start = Array1::zeros(6);
    start[0] = -0.82;
    start[1] = 0.06;
    let mut mode = Array1::zeros(6);
    mode[0] = 1.0;

    let connection = discover_mode_connection(
        &DoubleWell,
        &descriptor_space,
        &mut network,
        start.view(),
        Array1::from_vec(vec![1.0, 1.0]).view(),
        mode.view(),
        Some(&[1, 1]),
        &config,
        &CartesianWitness { tolerance: 1e-4 },
    )
    .unwrap();

    assert_eq!(network.minimum_count(), 2);
    assert_eq!(network.saddle_count(), 1);
    assert_ne!(connection.endpoints[0], connection.endpoints[1]);
    assert_eq!(negative_modes(&connection.saddle), Some(1));
    assert!(lowest_eigenpair(&connection.saddle).unwrap().0 < 0.0);
    assert!(connection.saddle.value > 0.9);
    let (_, saddle_gradient) = DoubleWell.evaluate(connection.saddle.point.view()).unwrap();
    let receiving_force = saddle_gradient
        .iter()
        .map(|value| value.abs())
        .fold(0.0, f64::max);
    assert!((connection.saddle.gradient_largest_component - receiving_force).abs() < 1e-12);
    for minimum in network.minima() {
        let minimum = &minimum.stationary;
        assert!(minimum.value < 1e-10);
        assert!((minimum.point[0].abs() - 1.0).abs() < 1e-5);
        assert!(minimum.gradient_largest_component < config.quench_gradient_tolerance);
    }
}

#[cfg(feature = "rgsaddle")]
#[test]
fn prfo_handoff_preserves_a_nonleading_unstable_mode() {
    let descriptor_space = universal_descriptor_space(DescriptorGeometry::finite(1.0).unwrap());
    let mut network = PesNetwork::new();
    let config = PesExplorationConfig {
        ride_method: RideMethod::Lanczos,
        quench_steps: 300,
        saddle_steps: 500,
        minimum_mode_force_tolerance: 5e-1,
        irc_steps: 80,
        prfo_steps: 50,
        quench_gradient_tolerance: 1e-7,
        saddle_force_tolerance: 1e-7,
        saddle_displacement: 0.25,
        refine_with_prfo: true,
        ..PesExplorationConfig::default()
    };
    let mut start = Array1::zeros(6);
    start[0] = 0.06;
    start[5] = -0.82;
    let mut mode = Array1::zeros(6);
    mode[5] = 1.0;

    let connection = discover_mode_connection(
        &LastCoordinateDoubleWell,
        &descriptor_space,
        &mut network,
        start.view(),
        Array1::from_vec(vec![1.0, 1.0]).view(),
        mode.view(),
        Some(&[1, 1]),
        &config,
        &CartesianWitness { tolerance: 1e-4 },
    )
    .unwrap();

    assert_eq!(negative_modes(&connection.saddle), Some(1));
    assert!(connection.saddle.point[5].abs() < 1e-6);
    assert!(connection.saddle.gradient_largest_component <= config.saddle_force_tolerance);
    assert_eq!(network.minimum_count(), 2);
}

#[test]
fn quench_certification_accepts_a_measured_force_floor_inside_the_norm_gate() {
    let minimum =
        quench_minimum_with_norm(&NumericalForceFloor, Array1::zeros(3).view(), 4, 1e-6, 1e-5)
            .unwrap();

    assert!(minimum.gradient_largest_component > 1e-6);
    assert_eq!(minimum.gradient, Array1::from_elem(3, 2e-6));
    assert!(minimum.gradient_euclidean < 1e-5);
    assert_eq!(minimum.stop, StopReason::NoiseFloor);
}

#[cfg(feature = "rgsaddle")]
#[test]
fn prfo_refinement_uses_the_receivers_componentwise_force_gate() {
    let descriptor_space = universal_descriptor_space(DescriptorGeometry::finite(1.0).unwrap());
    let mut network = PesNetwork::new();
    let config = PesExplorationConfig {
        ride_method: RideMethod::Dimer,
        quench_steps: 500,
        saddle_steps: 800,
        irc_steps: 120,
        prfo_steps: 1,
        quench_gradient_tolerance: 1e-3,
        saddle_force_tolerance: 1e-3,
        saddle_displacement: 0.25,
        refine_with_prfo: true,
        ..PesExplorationConfig::default()
    };
    let mut start = Array1::zeros(6);
    start[0] = -0.82;
    let mut mode = Array1::zeros(6);
    mode[0] = 1.0;

    let connection = discover_mode_connection(
        &ComponentwiseConvergedSaddle,
        &descriptor_space,
        &mut network,
        start.view(),
        Array1::from_vec(vec![1.0, 1.0]).view(),
        mode.view(),
        Some(&[1, 1]),
        &config,
        &CartesianWitness { tolerance: 1e-3 },
    )
    .unwrap();

    assert_eq!(negative_modes(&connection.saddle), Some(1));
    assert!(connection.saddle.gradient_largest_component <= config.saddle_force_tolerance);
}

#[cfg(feature = "rgsaddle")]
#[test]
fn constrained_atomistic_connection_certifies_only_free_modes() {
    let descriptor_space = universal_descriptor_space(DescriptorGeometry::finite(1.0).unwrap());
    let mut network = PesNetwork::new();
    let config = PesExplorationConfig {
        ride_method: RideMethod::Dimer,
        quench_steps: 300,
        saddle_steps: 600,
        irc_steps: 100,
        quench_gradient_tolerance: 1e-8,
        saddle_force_tolerance: 1e-5,
        saddle_displacement: 0.1,
        negative_curvature_tolerance: 1e-7,
        hessian_step: 1e-5,
        maximum_move: 0.1,
        irc_step: 0.05,
        refine_with_prfo: false,
        ..PesExplorationConfig::default()
    };
    let start = array![-0.25, 0.0, 0.0, 0.25, 0.0, 0.0];
    let mode = array![-1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

    let connection = discover_cartesian_mode_connection(
        &RadialPairBarrier,
        &descriptor_space,
        &mut network,
        start.view(),
        array![1.0, 1.0].view(),
        &[false, false],
        mode.view(),
        Some(&[1, 1]),
        &config,
        &CartesianWitness { tolerance: 1e-4 },
    )
    .unwrap();

    assert_eq!(negative_modes(&connection.saddle), Some(1));
    assert_eq!(network.minimum_count(), 2);
    assert_eq!(network.saddle_count(), 1);
}

#[cfg(feature = "rgsaddle")]
#[test]
fn atomistic_ride_has_a_hard_pes_call_boundary() {
    let descriptor_space = universal_descriptor_space(DescriptorGeometry::finite(1.0).unwrap());
    let surface = CountingRadialPairBarrier::new();
    let mut network = PesNetwork::new();
    let config = PesExplorationConfig {
        quench_steps: 300,
        saddle_steps: 600,
        irc_steps: 100,
        quench_gradient_tolerance: 1e-8,
        saddle_force_tolerance: 1e-5,
        saddle_displacement: 0.1,
        negative_curvature_tolerance: 1e-7,
        hessian_step: 1e-5,
        maximum_move: 0.1,
        irc_step: 0.05,
        refine_with_prfo: false,
        ..PesExplorationConfig::default()
    };
    let start = array![-0.25, 0.0, 0.0, 0.25, 0.0, 0.0];
    let mode = array![-1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

    let attempt = discover_cartesian_mode_connection_with_budget(
        &surface,
        &descriptor_space,
        &mut network,
        start.view(),
        array![1.0, 1.0].view(),
        &[false, false],
        mode.view(),
        Some(&[1, 1]),
        &config,
        &CartesianWitness { tolerance: 1e-4 },
        1,
    );

    assert!(attempt.connection.is_err());
    assert!(attempt.budget_exhausted);
    assert_eq!(attempt.charged_evaluations, 1);
    assert_eq!(surface.calls(), 1);
}

#[cfg(feature = "rgsaddle")]
#[test]
fn budgeted_atomistic_ride_preserves_free_mode_index_certification() {
    let descriptor_space = universal_descriptor_space(DescriptorGeometry::finite(1.0).unwrap());
    let surface = CountingRadialPairBarrier::new();
    let mut network = PesNetwork::new();
    let config = PesExplorationConfig {
        ride_method: RideMethod::Dimer,
        quench_steps: 300,
        saddle_steps: 600,
        irc_steps: 100,
        quench_gradient_tolerance: 1e-8,
        saddle_force_tolerance: 1e-5,
        saddle_displacement: 0.1,
        negative_curvature_tolerance: 1e-7,
        hessian_step: 1e-5,
        maximum_move: 0.1,
        irc_step: 0.05,
        refine_with_prfo: false,
        ..PesExplorationConfig::default()
    };
    let start = array![-0.25, 0.0, 0.0, 0.25, 0.0, 0.0];
    let mode = array![-1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

    let attempt = discover_cartesian_mode_connection_with_budget(
        &surface,
        &descriptor_space,
        &mut network,
        start.view(),
        array![1.0, 1.0].view(),
        &[false, false],
        mode.view(),
        Some(&[1, 1]),
        &config,
        &CartesianWitness { tolerance: 1e-4 },
        10_000,
    );

    assert!(!attempt.budget_exhausted);
    assert_eq!(attempt.charged_evaluations, surface.calls());
    assert!(attempt.charged_evaluations <= 10_000);
    let connection = attempt.connection.unwrap();
    assert_eq!(negative_modes(&connection.saddle), Some(1));
    assert_eq!(network.minimum_count(), 2);
    assert_eq!(network.saddle_count(), 1);
}

/// The first atom keeps the bits of the start in every stage of the ride. The
/// second one goes over the barrier of `(s^2 - 1/4)^2` at `s = 0`, from the
/// distance 1/2 to 3/2.
#[cfg(feature = "rgsaddle")]
#[test]
fn a_ride_holds_its_frozen_atoms_against_the_force_of_the_surface() {
    let descriptor_space = universal_descriptor_space(DescriptorGeometry::finite(1.0).unwrap());
    let mut network = PesNetwork::new();
    let config = PesExplorationConfig {
        quench_gradient_tolerance: 1e-8,
        saddle_force_tolerance: 1e-6,
        saddle_displacement: 0.1,
        irc_step: 0.05,
        ..PesExplorationConfig::default()
    };
    let start = array![0.1, -0.2, 0.3, 0.72, -0.15, 0.34];

    let attempt = discover_cartesian_mode_connection_with_budget(
        &LinePairBarrier,
        &descriptor_space,
        &mut network,
        start.view(),
        array![1.0, 1.0].view(),
        &[true, false],
        array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0].view(),
        Some(&[1, 1]),
        &config,
        &CartesianWitness { tolerance: 1e-4 },
        u64::MAX,
    );

    let saddle = attempt.connection.unwrap().saddle;
    let path = attempt.edge.unwrap().path.unwrap();
    let minima = || network.minima().iter().map(|minimum| &minimum.stationary);
    let held = start.slice(s![..3]);
    let points = minima().map(|minimum| &minimum.point).chain(&path.points);
    for point in points.chain([&saddle.point]) {
        assert_eq!(point.slice(s![..3]), held);
    }
    let mut distances: Vec<f64> = minima()
        .map(|minimum| minimum.point[3] - minimum.point[0])
        .collect();
    distances.sort_by(f64::total_cmp);
    // The remaining force over the curvature is the distance to the exact
    // point. The curvature along `x` is 2 at the minima and -1 at the saddle,
    // and constant to one per cent over that distance.
    let near = |found: f64, exact: f64, force: f64, curvature: f64| {
        (found - exact).abs() <= 1.01 * force / curvature
    };
    let quenched = config.quench_gradient_tolerance;
    assert_eq!(distances.len(), 2);
    assert!(near(distances[0], 0.5, quenched, 2.0));
    assert!(near(distances[1], 1.5, quenched, 2.0));
    let climbed = saddle.point[3] - saddle.point[0];
    assert!(near(climbed, 1.0, config.saddle_force_tolerance, 1.0));
    assert!((saddle.value - 0.0625).abs() < 1e-12);
}

#[cfg(feature = "rgsaddle")]
#[test]
fn finite_difference_index_counts_every_unstable_mode() {
    let report = stationary_index(&IndexTwoSaddle, Array1::zeros(6).view(), 1e-4, 1e-7).unwrap();

    assert_eq!(report.negative_modes, 2);
    assert!((report.eigenvalues[0] + 4.0).abs() < 1e-8);
    assert!((report.eigenvalues[1] + 2.0).abs() < 1e-8);
    assert!(report.eigenvalues[2] > 1.9);
}

#[cfg(feature = "rgsaddle")]
#[test]
fn cartesian_index_excludes_finite_cluster_rigid_modes() {
    let coordinates = Array1::from_vec(vec![-0.5, 0.0, 0.0, 0.5, 0.0, 0.0]);
    let report = stationary_index_cartesian(
        &RadialPairBarrier,
        coordinates.view(),
        &[false, false],
        [false; 3],
        1e-4,
        1e-7,
    )
    .unwrap();

    assert_eq!(report.negative_modes, 1);
    assert!((report.eigenvalues[0] + 2.0).abs() < 1e-6);
    assert!(report.lowest_mode[0] * report.lowest_mode[3] < 0.0);
}

#[cfg(feature = "rgsaddle")]
#[test]
fn cartesian_index_excludes_frozen_surface_coordinates() {
    let report = stationary_index_cartesian(
        &FrozenContaminatedIndex,
        Array1::zeros(6).view(),
        &[true, false],
        [true; 3],
        1e-4,
        1e-7,
    )
    .unwrap();

    assert_eq!(report.negative_modes, 1);
    assert!(
        report
            .lowest_mode
            .iter()
            .take(3)
            .all(|component| component.abs() < 1e-12)
    );
    assert!(report.eigenvalues[0] < -3.9);
}

/// A minimum with the given value and gradient at `point`.
fn converged(value: f64, point: Array1<f64>, gradient: Array1<f64>) -> StationaryPoint {
    let solver = SolverIdentity::new(
        rgmin::Method::lbfgs(),
        rgmin::PathSettings::from_control(rgmin::Control::default()),
    );
    StationaryPoint::new(value, point, gradient, StopReason::Converged, 1, solver).unwrap()
}

#[test]
fn descriptor_distance_orders_checks_but_exact_witness_decides_identity() {
    let descriptor_space = universal_descriptor_space(DescriptorGeometry::finite(1.0).unwrap());
    let mut network = PesNetwork::new();
    let witness = CartesianWitness { tolerance: 1e-6 };
    let first = network
        .admit_minimum(
            converged(
                -1.0,
                Array1::from_vec(vec![0.0, 0.0, 0.0]),
                Array1::zeros(3),
            ),
            descriptor_space
                .describe(Array1::from_vec(vec![0.0, 0.0, 0.0]).view(), Some(&[1]))
                .unwrap(),
            &witness,
        )
        .unwrap();
    let distinct = network
        .admit_minimum(
            converged(
                -1.0,
                Array1::from_vec(vec![1e-4, 0.0, 0.0]),
                Array1::zeros(3),
            ),
            descriptor_space
                .describe(Array1::from_vec(vec![1e-4, 0.0, 0.0]).view(), Some(&[1]))
                .unwrap(),
            &witness,
        )
        .unwrap();
    let duplicate = network
        .admit_minimum(
            converged(
                -1.0,
                Array1::from_vec(vec![0.0, 0.0, 0.0]),
                Array1::zeros(3),
            ),
            descriptor_space
                .describe(Array1::from_vec(vec![0.0, 0.0, 0.0]).view(), Some(&[1]))
                .unwrap(),
            &witness,
        )
        .unwrap();

    assert!(first.is_new);
    assert!(distinct.is_new);
    assert_ne!(first.id, distinct.id);
    assert!(!duplicate.is_new);
    assert_eq!(duplicate.id, first.id);
    assert_eq!(distinct.nearest_descriptor_distance, Some(0.0));
}

#[test]
fn exact_admission_preserves_species_and_identity_domain() {
    let geometry = DescriptorGeometry::finite(1.0).unwrap();
    let descriptor_space = universal_descriptor_space(geometry);
    let coordinates = Array1::from_vec(vec![0.0, 0.0, 0.0, 1.2, 0.0, 0.0]);
    let witness = CartesianWitness { tolerance: 1e-6 };
    let mut network = PesNetwork::new();

    let carbon_oxygen = StructureContext::new(
        Some(vec![6, 8]),
        Some(geometry),
        Some("molecular-test".into()),
    );
    let oxygen_carbon = StructureContext::new(
        Some(vec![8, 6]),
        Some(geometry),
        Some("molecular-test".into()),
    );
    let other_domain = StructureContext::new(
        Some(vec![6, 8]),
        Some(geometry),
        Some("surface-test".into()),
    );

    let first = network
        .admit_minimum_with_context(
            converged(-1.0, coordinates.clone(), Array1::zeros(6)),
            descriptor_space
                .describe(coordinates.view(), carbon_oxygen.species())
                .unwrap(),
            carbon_oxygen.clone(),
            &witness,
        )
        .unwrap();
    let swapped = network
        .admit_minimum_with_context(
            converged(-1.0, coordinates.clone(), Array1::zeros(6)),
            descriptor_space
                .describe(coordinates.view(), oxygen_carbon.species())
                .unwrap(),
            oxygen_carbon,
            &witness,
        )
        .unwrap();
    let different_system = network
        .admit_minimum_with_context(
            converged(-1.0, coordinates.clone(), Array1::zeros(6)),
            descriptor_space
                .describe(coordinates.view(), other_domain.species())
                .unwrap(),
            other_domain,
            &witness,
        )
        .unwrap();
    let duplicate = network
        .admit_minimum_with_context(
            converged(-1.0, coordinates.clone(), Array1::zeros(6)),
            descriptor_space
                .describe(coordinates.view(), carbon_oxygen.species())
                .unwrap(),
            carbon_oxygen,
            &witness,
        )
        .unwrap();

    assert!(first.is_new);
    assert!(swapped.is_new);
    assert!(different_system.is_new);
    assert!(!duplicate.is_new);
    assert_eq!(duplicate.id, first.id);
    assert_eq!(network.minimum_count(), 3);
}
