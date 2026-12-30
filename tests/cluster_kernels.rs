//! Exercise the published library without its unit-test configuration.
//! This process owns the kernel override, so no other test can install one.

use anneal_core::potentials::{
    BinaryLennardJones, ClusterKernels, Gupta, PairPotential, install_cluster_kernels,
};
use ndarray::{Array1, ArrayView1, s};

fn check((energy, gradient): (f64, Array1<f64>), expected: f64, reference: &[f64]) {
    assert_eq!(energy.to_bits(), expected.to_bits());
    assert_eq!(gradient.len(), reference.len());
    for (component, target) in gradient.iter().zip(reference) {
        assert_eq!(component.to_bits(), target.to_bits());
    }
}

#[test]
fn cluster_kernels_work_out_of_the_box_and_accept_a_caller_table() {
    let xyz = [0.0, 0.1, -0.2, 1.25, -0.25, 0.5, 0.25, 1.0, 0.125];
    let padded = Array1::from_iter(xyz.iter().flat_map(|&v| [v, f64::NAN]));
    let lj = PairPotential::lennard_jones(3);
    let morse = PairPotential::morse(3, 6.0);
    let binary = BinaryLennardJones::new(2, 1, 1.0, 0.75, 0.8, 1.0, 1.1, 1.2);
    let zinc = Gupta::zinc(3);
    for x in [ArrayView1::from(&xyz[..]), padded.slice(s![..;2])] {
        let mut energy = 0.0;
        let mut gradient = [0.0; 9];
        rgpot_pair::cluster_lj(&xyz, &mut energy, &mut gradient);
        check(lj.value_and_gradient(x), energy, &gradient);
        rgpot_pair::cambridge_morse(&xyz, 6.0, &mut energy, &mut gradient);
        check(morse.value_and_gradient(x), energy, &gradient);
        let energy = rgpot_pair::binary_lj(
            2,
            [1.0, 0.75, 0.8],
            [1.0, 1.1, 1.2],
            0.0,
            &xyz,
            &mut gradient,
        );
        check(binary.value_and_gradient(x), energy, &gradient);
        let mut energy = 0.0;
        rgpot_pair::gupta(
            &xyz,
            &[0, 0, 0],
            1,
            &[0.1477],
            &[0.8900],
            &[9.689],
            &[4.602],
            &[1.0],
            &mut energy,
            &mut gradient,
        );
        check(zinc.try_value_and_gradient(x).unwrap(), energy, &gradient);
    }

    // A strided view must use the same installed kernel as a contiguous one.
    install_cluster_kernels(ClusterKernels::new(
        |coords, energy, gradient| {
            *energy = coords.iter().sum();
            gradient.fill(1.0);
        },
        rgpot_pair::cambridge_morse,
        rgpot_pair::gupta,
        rgpot_pair::binary_lj,
    ));
    for x in [ArrayView1::from(&xyz[..]), padded.slice(s![..;2])] {
        check(lj.value_and_gradient(x), xyz.iter().sum(), &[1.0; 9]);
    }
}
