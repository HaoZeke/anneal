#![cfg(all(feature = "rgsaddle", feature = "catalog"))]

use std::collections::BTreeMap;
use std::convert::Infallible;

use anneal_core::descriptor_space::{DescriptorGeometry, universal_descriptor_space};
use anneal_core::pes_db::{PesNetworkDatabase, PesProvenance, PesUnits};
use anneal_core::pes_exploration::{
    ExactStructureWitness, PesExplorationConfig, PesExplorationError, PesNetwork, PesSurface,
    RideMethod, discover_mode_connection, negative_modes,
};
use ndarray::{Array1, ArrayView1};
use rgmin::Method;

struct DoubleWell;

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

struct CartesianWitness;

impl ExactStructureWitness for CartesianWitness {
    fn equivalent(&self, left: ArrayView1<f64>, right: ArrayView1<f64>) -> bool {
        left.iter()
            .zip(right)
            .map(|(left, right)| (left - right).powi(2))
            .sum::<f64>()
            .sqrt()
            < 1e-5
    }
}

/// The saddle of the double well from a ride that takes the two wells for one
/// structure, then both minima with that saddle between them. A search ends
/// with P-RFO steps, or with the FIRE climb when `refine_with_prfo` is false.
fn network(refine_with_prfo: bool) -> (PesNetwork, anneal_core::descriptor_space::DescriptorSpace) {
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
        refine_with_prfo,
        ..PesExplorationConfig::default()
    };
    let mut start = Array1::zeros(6);
    start[0] = -0.82;
    start[1] = 0.06;
    let mut mode = Array1::zeros(6);
    mode[0] = 1.0;
    let mirrored = |left: ArrayView1<f64>, right: ArrayView1<f64>| {
        (left[0].abs() - right[0].abs()).abs() < 1e-5
    };
    let witnesses: [&dyn ExactStructureWitness; 2] = [&mirrored, &CartesianWitness];
    let [collapsed, joined] = witnesses.map(|witness| {
        discover_mode_connection(
            &DoubleWell,
            &descriptor_space,
            &mut network,
            start.view(),
            Array1::from_vec(vec![1.0, 1.0]).view(),
            mode.view(),
            Some(&[1, 1]),
            &config,
            witness,
        )
    });
    assert!(matches!(
        collapsed,
        Err(PesExplorationError::CollapsedConnection)
    ));
    joined.unwrap();
    (network, descriptor_space)
}

fn provenance() -> PesProvenance {
    PesProvenance {
        campaign: "pes-db-contract".into(),
        replica: 3,
        event_sequence: 17,
        potential: serde_json::json!({"type": "analytic-double-well", "version": 1}),
        exploration: serde_json::json!({"ride": "dimer", "hessian_step": 1e-4}),
        software: BTreeMap::from([
            ("anneal-core".into(), env!("CARGO_PKG_VERSION").into()),
            (
                "rgsaddle".into(),
                "3015f68b12ebac9b7950469efa86d0f1ecfa001d".into(),
            ),
        ]),
        units: PesUnits::new(2.5, 0.0103, 1.0, "sigma", "epsilon", "reduced-mass").unwrap(),
    }
}

#[test]
fn network_descriptors_reproduce_from_exact_records() {
    let (network, descriptor_space) = network(true);
    for minimum in network.minima() {
        let reproduced = descriptor_space
            .describe(minimum.stationary.point.view(), minimum.context.species())
            .unwrap();
        assert_eq!(
            reproduced, minimum.descriptor,
            "minimum {} descriptor is not bound to its retained coordinates",
            minimum.id
        );
    }
    for saddle in network.saddles() {
        let reproduced = descriptor_space
            .describe(saddle.saddle.point.view(), saddle.context.species())
            .unwrap();
        assert_eq!(
            reproduced, saddle.descriptor,
            "saddle {} descriptor is not bound to its retained coordinates",
            saddle.id
        );
    }
}

#[test]
fn readcon_db_round_trips_minima_saddles_descriptors_and_provenance() {
    let directory = tempfile::tempdir().unwrap();
    let database = PesNetworkDatabase::open(directory.path()).unwrap();
    for (snapshot, refine_with_prfo) in [(11, true), (12, false)] {
        let (network, descriptor_space) = network(refine_with_prfo);
        let receipt = database
            .write_snapshot(snapshot, &network, &provenance())
            .unwrap();
        let loaded = database.read_snapshot(snapshot, &descriptor_space).unwrap();

        assert_eq!(receipt.frame_hashes.len(), 4);
        assert_eq!(loaded.frame_hashes, receipt.frame_hashes);
        assert_eq!(loaded.provenance, provenance());
        assert_eq!(loaded.network.minimum_count(), network.minimum_count());
        assert_eq!(loaded.network.saddle_count(), 1);
        assert_eq!(loaded.network.unresolved_saddles().len(), 1);

        for (stored, original) in loaded.network.minima().iter().zip(network.minima()) {
            assert_eq!(stored.id, original.id);
            assert_eq!(stored.stationary, original.stationary);
            assert_eq!(stored.context, original.context);
            assert_eq!(stored.descriptor, original.descriptor);
        }
        let connections = |network: &PesNetwork| {
            let unresolved = network.unresolved_saddles();
            [network.saddles()[0].clone(), unresolved[0].clone()]
        };
        for (stored, original) in connections(&loaded.network)
            .iter()
            .zip(&connections(&network))
        {
            assert_eq!(stored.id, original.id);
            assert_eq!(stored.origin, original.origin);
            assert_eq!(stored.endpoints, original.endpoints);
            assert_eq!(stored.saddle, original.saddle);
            assert_eq!(negative_modes(&stored.saddle), Some(1));
            assert_eq!(
                matches!(stored.saddle.solver.method, Method::Newton { .. }),
                refine_with_prfo
            );
            assert_eq!(stored.context, original.context);
            assert_eq!(stored.descriptor, original.descriptor);
            assert_eq!(stored.ride_method, original.ride_method);
            assert_eq!(stored.irc_at_minimum, original.irc_at_minimum);
            assert_eq!(stored.charge, original.charge);
        }
    }
}

#[test]
fn readcon_db_rejects_a_descriptor_geometry_mismatch() {
    let (network, _) = network(true);
    let directory = tempfile::tempdir().unwrap();
    let database = PesNetworkDatabase::open(directory.path()).unwrap();
    database.write_snapshot(9, &network, &provenance()).unwrap();
    let incompatible = universal_descriptor_space(DescriptorGeometry::finite(2.0).unwrap());

    let error = database.read_snapshot(9, &incompatible).unwrap_err();
    assert!(error.to_string().contains("descriptor payload"));
}
