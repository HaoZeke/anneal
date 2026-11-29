// Copyright (c) anneal developers

//! anneal's own sketch-map pieces against the `landfold` crate.
//!
//! anneal carries the switch, farthest-point landmarks, classical MDS and the
//! landmark stress in `src/methods/sketchmap.rs`, `src/landfold.rs` and
//! `src/catalog/occupancy.rs`. The `landfold` crate has the same methods.
//! Each test runs both on one input, prints the largest difference after
//! `parity:` and asserts a bound well above it, so a drift between the two
//! shows up here and the numbers can be read from `--nocapture`.
//!
//! What agrees to rounding: the switch and its slope, the landmark order,
//! the Torgerson spectrum and coordinates of the block eigensolve, and the
//! stress of a fitted map. What does not: the two power-iteration eigensolves
//! stop after 80 steps whatever the residual, and the optimizers differ, so
//! two fits of one book end in different minima of the same stress.

use anneal_core::catalog::{OccupancyFold, occupancy_map_fold};
use anneal_core::landfold::{
    LandfoldConfig, LandfoldMetric, Switch, classical_mds, farthest_point_landmarks, landfold,
};
use anneal_core::methods::sketchmap::{SketchMap2d, pairwise_l2, sigmoid_switch};
use ndarray::{Array1, Array2};

use ::landfold::cg::CgOpts;
use ::landfold::{Euclid, IterOpts, L1, Stress, Transfer};

/// SplitMix64 (Steele, Lea and Flood 2014), mapped to `[0, 1)`.
struct SplitMix(u64);

impl SplitMix {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// `n` rows in a box whose side along axis `k` is `scales[k]`.
fn cloud(n: usize, scales: &[f64], seed: u64) -> Vec<Vec<f64>> {
    let mut rng = SplitMix(seed);
    (0..n)
        .map(|_| scales.iter().map(|s| s * (rng.unit() - 0.5)).collect())
        .collect()
}

fn as_array(rows: &[Vec<f64>]) -> Array2<f64> {
    let width = rows[0].len();
    Array2::from_shape_fn((rows.len(), width), |(i, k)| rows[i][k])
}

fn distance_matrix(rows: &[Vec<f64>], metric: LandfoldMetric) -> Array2<f64> {
    let n = rows.len();
    let mut dist = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in (i + 1)..n {
            let d = metric.distance(&rows[i], &rows[j]);
            dist[[i, j]] = d;
            dist[[j, i]] = d;
        }
    }
    dist
}

/// Largest coordinate difference of two planar maps after each axis of
/// `other` takes the sign that best matches `reference`. An eigenvector is
/// defined up to its sign.
fn axis_signed_gap(reference: &[[f64; 2]], other: &Array2<f64>) -> f64 {
    let mut gap = 0.0_f64;
    for axis in 0..2 {
        let dot: f64 = reference
            .iter()
            .enumerate()
            .map(|(i, p)| p[axis] * other[[i, axis]])
            .sum();
        let sign = if dot < 0.0 { -1.0 } else { 1.0 };
        for (i, p) in reference.iter().enumerate() {
            gap = gap.max((p[axis] - sign * other[[i, axis]]).abs());
        }
    }
    gap
}

fn extent(xy: &[[f64; 2]]) -> f64 {
    xy.iter()
        .flat_map(|p| [p[0].abs(), p[1].abs()])
        .fold(0.0, f64::max)
}

#[test]
fn the_switch_is_the_xsigmoid_transfer() {
    let cases = [
        (1.0, 4.0, 2.0),
        (1.0, 2.0, 2.0),
        (0.37, 2.0, 4.0),
        (2.5, 3.0, 5.0),
        (1.0, 2.0, 6.0),
        (0.8, 6.0, 12.0),
    ];
    let mut value_gap_sketch = 0.0_f64;
    let mut value_gap_switch = 0.0_f64;
    let mut slope_gap = 0.0_f64;
    for (sigma, a, b) in cases {
        let switch = Switch::new(sigma, a, b).unwrap();
        let transfer = Transfer::xsigmoid(sigma, a, b).unwrap();
        // r from 1e-3 sigma to about 150 sigma, 4000 points.
        for step in 0..4000 {
            let r = sigma * 1e-3 * 1.003_f64.powi(step);
            let (crate_value, crate_slope) = transfer.fdf(r);
            let (value, slope) = switch.value_and_slope(r);
            let sketch = sigmoid_switch(r, sigma, a, b);
            value_gap_sketch = value_gap_sketch.max((sketch - crate_value).abs());
            value_gap_switch = value_gap_switch.max((value - crate_value).abs());
            let scale = crate_slope.abs().max(f64::MIN_POSITIVE);
            slope_gap = slope_gap.max((slope - crate_slope).abs() / scale);
        }
        assert_eq!(switch.value(0.0), transfer.f(0.0));
        assert_eq!(sigmoid_switch(0.0, sigma, a, b), transfer.f(0.0));
    }
    eprintln!(
        "parity: switch value, sketchmap against crate, max abs {value_gap_sketch:.3e}; \
         landfold.rs against crate, max abs {value_gap_switch:.3e}; \
         slope, landfold.rs against crate, max rel {slope_gap:.3e}"
    );
    assert!(value_gap_sketch <= 1e-12, "{value_gap_sketch}");
    assert!(value_gap_switch <= 1e-12, "{value_gap_switch}");
    assert!(slope_gap <= 1e-9, "{slope_gap}");
}

#[test]
fn the_switch_domains_differ_at_a_equal_one() {
    // The crate takes a >= 1; landfold.rs needs a > 1; the sketchmap
    // function takes any a > 0 and answers zero for what it rejects.
    assert!(Transfer::xsigmoid(1.0, 1.0, 2.0).is_ok());
    assert!(Switch::new(1.0, 1.0, 2.0).is_err());
    assert!(Transfer::xsigmoid(1.0, 0.5, 2.0).is_err());
    assert!(sigmoid_switch(1.0, 1.0, 0.5, 2.0) > 0.0);
    assert_eq!(sigmoid_switch(1.0, -1.0, 4.0, 2.0), 0.0);
    assert!(Transfer::xsigmoid(-1.0, 4.0, 2.0).is_err());
}

#[test]
fn farthest_point_landmarks_pick_the_same_rows() {
    let rows = cloud(300, &[3.0, 2.0, 1.0, 1.0, 0.5, 0.25], 11);
    let points = as_array(&rows);
    let count = 40;

    let arrays: Vec<Array1<f64>> = rows.iter().map(|r| Array1::from_vec(r.clone())).collect();
    let sketch = anneal_core::methods::farthest_point_landmarks(&arrays, count);
    let own = farthest_point_landmarks(&rows, count, 0, LandfoldMetric::L2);
    let theirs = ::landfold::farthest_point(points.view(), &Euclid, count, None, 0).unwrap();
    assert_eq!(sketch, own.indices);
    assert_eq!(own.indices, theirs.index);

    let own = farthest_point_landmarks(&rows, count, 17, LandfoldMetric::L1);
    let theirs = ::landfold::farthest_point(points.view(), &L1, count, None, 17).unwrap();
    assert_eq!(own.indices, theirs.index);
    eprintln!("parity: farthest-point order, {count} of 300 rows, identical in L2 and L1");
}

#[test]
fn farthest_point_landmarks_differ_on_duplicate_rows() {
    // Five distinct rows, each four times. landfold.rs stops once every row
    // coincides with a landmark; the other two fill the count with copies.
    let distinct = cloud(5, &[1.0, 1.0, 1.0], 5);
    let rows: Vec<Vec<f64>> = (0..20).map(|i| distinct[i % 5].clone()).collect();
    let points = as_array(&rows);
    let arrays: Vec<Array1<f64>> = rows.iter().map(|r| Array1::from_vec(r.clone())).collect();

    let own = farthest_point_landmarks(&rows, 10, 0, LandfoldMetric::L2);
    let sketch = anneal_core::methods::farthest_point_landmarks(&arrays, 10);
    let theirs = ::landfold::farthest_point(points.view(), &Euclid, 10, None, 0).unwrap();
    assert_eq!(own.indices.len(), 5);
    assert_eq!(sketch.len(), 10);
    assert_eq!(theirs.index.len(), 10);
    assert_eq!(&sketch[..5], &own.indices[..]);
    assert_eq!(&theirs.index[..5], &own.indices[..]);
    // More landmarks than rows: the crate refuses, anneal takes every row.
    assert!(::landfold::farthest_point(points.view(), &Euclid, 21, None, 0).is_err());
    assert_eq!(
        anneal_core::methods::farthest_point_landmarks(&arrays, 21).len(),
        20
    );
}

#[test]
fn block_classical_mds_matches_the_dense_eigensolve() {
    let rows = cloud(60, &[3.0, 2.0, 1.0, 0.5, 0.25], 23);
    let dist = distance_matrix(&rows, LandfoldMetric::L2);
    let flat: Vec<f64> = dist.iter().copied().collect();

    let (own_xy, own_spectrum) = classical_mds(&flat, 60, 7);
    let (their_xy, report) = ::landfold::classical_mds(dist.view(), 2).unwrap();
    let spectrum_gap = (0..2)
        .map(|k| (own_spectrum[k] - report.eigenvalues[k]).abs() / report.eigenvalues[k])
        .fold(0.0, f64::max);
    let coordinate_gap = axis_signed_gap(&own_xy, &their_xy) / extent(&own_xy);
    eprintln!(
        "parity: classical MDS, landfold.rs block iteration against crate dense eigensolve, \
         eigenvalues max rel {spectrum_gap:.3e}, coordinates max abs over extent {coordinate_gap:.3e}"
    );
    assert!(spectrum_gap <= 1e-9, "{spectrum_gap}");
    assert!(coordinate_gap <= 1e-7, "{coordinate_gap}");
}

#[test]
fn power_iteration_mds_stays_below_the_dense_spectrum() {
    // Two more copies of classical MDS take the top two eigenpairs by 80
    // steps of deflated power iteration, whatever the residual: the private
    // one of `SketchMap2d::fit` and the one of the occupancy map. A Rayleigh
    // quotient cannot exceed the largest eigenvalue, so that is the bound;
    // the distance to the converged map is printed, not bounded.
    let rows = cloud(48, &[3.0, 2.0, 1.0, 0.5], 31);
    let points = as_array(&rows);

    // `fit` with no descent step returns the centred MDS of the switched
    // distances, with sigma the median distance and exponents (4, 2).
    let sketch = SketchMap2d::fit(points.view(), 0, 0.05).unwrap();
    let mut switched = pairwise_l2(points.view());
    switched.mapv_inplace(|d| sigmoid_switch(d, sketch.sigma_high, 4.0, 2.0));
    let (their_xy, report) = ::landfold::classical_mds(switched.view(), 2).unwrap();
    let sketch_xy: Vec<[f64; 2]> = (0..48)
        .map(|i| [sketch.embedded[[i, 0]], sketch.embedded[[i, 1]]])
        .collect();
    let rayleigh: f64 = sketch_xy.iter().map(|p| p[0] * p[0]).sum();
    let sketch_gap = axis_signed_gap(&sketch_xy, &their_xy) / extent(&sketch_xy);
    eprintln!(
        "parity: classical MDS of switched distances, sketchmap power iteration against crate, \
         leading eigenvalue ratio {:.12}, coordinates max abs over extent {sketch_gap:.3e}",
        rayleigh / report.eigenvalues[0]
    );
    assert!(rayleigh <= report.eigenvalues[0] * (1.0 + 1e-9));
    assert!(sketch_gap.is_finite());

    // The occupancy map without a switch is Torgerson of the L1 distances.
    let (occupancy_xy, occupancy_spectrum) =
        occupancy_map_fold(&rows, OccupancyFold::Identity).unwrap();
    let l1 = distance_matrix(&rows, LandfoldMetric::L1);
    let (their_xy, report) = ::landfold::classical_mds(l1.view(), 2).unwrap();
    let occupancy_gap = axis_signed_gap(&occupancy_xy, &their_xy) / extent(&occupancy_xy);
    eprintln!(
        "parity: classical MDS of L1 distances, occupancy power iteration against crate, \
         eigenvalue ratios {:.12} and {:.12}, coordinates max abs over extent {occupancy_gap:.3e}",
        occupancy_spectrum[0] / report.eigenvalues[0],
        occupancy_spectrum[1] / report.eigenvalues[1]
    );
    assert!(occupancy_spectrum[0] <= report.eigenvalues[0] * (1.0 + 1e-9));
    assert!(occupancy_gap.is_finite());
}

#[test]
fn the_fitted_stress_is_the_crate_stress_and_the_minima_differ() {
    let rows = cloud(160, &[3.0, 2.0, 1.0, 1.0], 41);
    let config = LandfoldConfig {
        landmarks: 40,
        seed: 3,
        metric: LandfoldMetric::L2,
        ..LandfoldConfig::default()
    };
    let fold = landfold(&rows, &config).unwrap();
    let m = fold.landmarks.len();
    assert_eq!(m, 40);

    let landmark_rows: Vec<Vec<f64>> = fold.landmarks.iter().map(|&i| rows[i].clone()).collect();
    let hd = distance_matrix(&landmark_rows, LandfoldMetric::L2);
    let high = fold.map.high();
    let low = fold.map.low();
    let transfer_high =
        Transfer::xsigmoid(high.sigma(), high.exponents()[0], high.exponents()[1]).unwrap();
    let transfer_low =
        Transfer::xsigmoid(low.sigma(), low.exponents()[0], low.exponents()[1]).unwrap();
    let fhd = hd.mapv(|d| transfer_high.f(d));
    let weights = Array1::from_vec(fold.map.weights().to_vec());
    assert!(
        weights.iter().any(|&w| w != weights[0]),
        "the Voronoi weights should not all be equal on this book"
    );

    // One objective: the crate's stress at anneal's landmark map.
    let stress = Stress::new(
        hd.clone(),
        fhd,
        transfer_low.clone(),
        0.0,
        Some(weights.clone()),
        None,
    )
    .unwrap();
    let packed: Array1<f64> = fold
        .map
        .landmark_xy()
        .iter()
        .flat_map(|p| [p[0], p[1]])
        .collect();
    let at_own = stress.eval(packed.view(), 2);
    let objective_gap = (at_own.value - fold.stress).abs() / fold.stress;
    let gradient_norm = at_own.grad.dot(&at_own.grad).sqrt();
    eprintln!(
        "parity: stress of anneal's fitted landmarks, anneal {:.15e}, crate {:.15e}, rel {objective_gap:.3e}; \
         crate gradient norm there {gradient_norm:.3e}",
        fold.stress, at_own.value
    );
    assert!(objective_gap <= 1e-10, "{objective_gap}");

    // Two optimizers: the crate's conjugate gradient from its own classical
    // MDS start, and from anneal's map.
    let options = IterOpts {
        tfun_hd: transfer_high,
        tfun_ld: transfer_low,
        cg: CgOpts {
            maxiter: 2000,
            ..CgOpts::default()
        },
        ..IterOpts::default()
    };
    let landmark_points = as_array(&landmark_rows);
    let (cold, _) = ::landfold::embed(
        landmark_points.view(),
        &Euclid,
        &options,
        None,
        Some(weights.view()),
        Some(hd.view()),
    )
    .unwrap();
    let start = Array2::from_shape_fn((m, 2), |(i, k)| fold.map.landmark_xy()[i][k]);
    let (warm, _) = ::landfold::embed(
        landmark_points.view(),
        &Euclid,
        &options,
        Some(start.view()),
        Some(weights.view()),
        Some(hd.view()),
    )
    .unwrap();
    eprintln!(
        "parity: minimised stress, anneal mixing homotopy with grid {:.9e}, \
         crate conjugate gradient from classical MDS {:.9e}, \
         crate conjugate gradient from anneal's map {:.9e}",
        fold.stress, cold.stress, warm.stress
    );
    assert!(cold.stress.is_finite() && cold.stress >= 0.0);
    assert!(
        warm.stress <= fold.stress * (1.0 + 1e-6),
        "descent from anneal's map raised the stress: {} against {}",
        warm.stress,
        fold.stress
    );
}
