//! Minima, saddles and edges on surfaces whose stationary points are known.
//!
//! The model surfaces have them in closed form or in the literature, seven
//! Lennard-Jones atoms from an exhaustive search, and an atom on a held
//! periodic layer by symmetry. Every search runs on a surface that counts its
//! calls, and the record of the search has to charge exactly these.
#![cfg(feature = "rgsaddle")]

use std::convert::Infallible;
use std::f64::consts::TAU;
use std::sync::atomic::{AtomicU64, Ordering};

use anneal_core::descriptor_space::{DescriptorGeometry, universal_descriptor_space};
use anneal_core::pes_exploration::{
    CartesianConnectionAttempt, ConnectionAttempt, EdgeRecord, EdgeStage, EdgeStatus, EndRole,
    ExactStructureWitness, NdConnectionAttempt, NdPesNetwork, PesExplorationConfig,
    PesExplorationError, PesNetwork, PesSurface, RideCharge, RideMethod, RideModeDirection,
    StationaryPoint, StopReason, discover_cartesian_mode_connection_with_budget,
    discover_nd_connection_with_budget, localized_cartesian_mode, lowest_eigenpair, negative_modes,
    quench_minimum, stationary_index, stationary_index_cartesian,
};
use anneal_core::potentials::PairPotential;
use ndarray::{Array1, ArrayView1, array, s};
use rgsaddle::{
    EdgeRequest, FiniteDifference, IrcConfig, PointSurface, SaddleError, SaddleIndexCheck,
};

/// A surface that counts how often it was asked.
struct Counted<'a, S> {
    surface: &'a S,
    calls: AtomicU64,
}

impl<'a, S> Counted<'a, S> {
    fn new(surface: &'a S) -> Self {
        let calls = AtomicU64::new(0);
        Self { surface, calls }
    }

    fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }
}

impl<S: PesSurface> PesSurface for Counted<'_, S> {
    type Error = S::Error;

    fn evaluate(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Self::Error> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.surface.evaluate(x)
    }
}

impl<S: PesSurface<Error = Infallible>> PointSurface for Counted<'_, S> {
    fn eval(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), SaddleError> {
        let Ok(found) = self.evaluate(x);
        Ok(found)
    }
}

fn distance(left: ArrayView1<f64>, right: ArrayView1<f64>) -> f64 {
    let between = &left - &right;
    between.dot(&between).sqrt()
}

/// Whether two points are one stationary point. Different ones are more than
/// a tenth apart on every surface here, and a search ends within a part in
/// ten thousand.
fn near(left: ArrayView1<f64>, right: ArrayView1<f64>) -> bool {
    distance(left, right) < 1e-4
}

/// A stationary point that is known without a search, and how far from it a
/// search may end.
struct Known {
    point: Array1<f64>,
    value: f64,
    reach: f64,
    error: f64,
    /// Size of the curvature closest to zero, where it is known.
    softest: Option<f64>,
}

impl Known {
    /// The point for a search that ends where no component of the gradient is
    /// larger than `force`.
    ///
    /// Close to the point the gradient is the curvature times the distance,
    /// so the distance is at most the length of the gradient over the size of
    /// the `softest` curvature, and the value is off by at most half of their
    /// product. The curvatures here change by less than one per cent on this
    /// way. The rest is the rounding of a sum of a few numbers of order one.
    fn within(force: f64, point: Array1<f64>, value: f64, softest: f64) -> Self {
        let softest = softest.abs();
        let gradient = (point.len() as f64).sqrt() * force;
        let reach = 1.01 * gradient / softest;
        let error = 0.5 * reach * gradient + 1e-14;
        Self {
            point,
            value,
            reach,
            error,
            softest: Some(softest),
        }
    }

    #[track_caller]
    fn check(&self, found: &StationaryPoint) {
        let apart = distance(self.point.view(), found.point.view());
        assert!(
            apart <= self.reach,
            "{} is {apart:e} from {}, more than {:e}",
            found.point,
            self.point,
            self.reach
        );
        let error = (self.value - found.value).abs();
        assert!(
            error <= self.error,
            "the value at {} is off by {error:e}, more than {:e}",
            self.point,
            self.error
        );
    }

    /// Check a minimum whose negative curvatures were counted. The count
    /// resolves the lowest curvature to 1e-2.
    #[track_caller]
    fn check_minimum(&self, found: &StationaryPoint) {
        self.check(found);
        assert_eq!(negative_modes(found), Some(0));
        let (lowest, _) = lowest_eigenpair(found).unwrap();
        let softest = self.softest.unwrap_or(lowest.abs());
        assert!(
            (lowest - softest).abs() <= 1e-2 * (1.0 + softest),
            "the lowest curvature at {} is {lowest}, not {softest}",
            self.point
        );
    }
}

/// The saddle and both ends say where their curvatures come from.
#[track_caller]
fn assert_one_hessian(edge: &EdgeRecord) {
    let hessian = edge.saddle_hessian;
    assert!(hessian.is_some());
    assert_eq!(edge.end_hessians, [hessian; 2]);
}

/// Check the index, the ends and both barriers of an edge over `saddle`.
#[track_caller]
fn assert_joins(edge: &EdgeRecord, saddle: &Known, [left, right]: [&Known; 2]) {
    assert_eq!(edge.status, EdgeStatus::Joined);
    assert_eq!(edge.at_minimum, [true; 2]);
    assert_one_hessian(edge);
    let found = edge.saddle.as_ref().unwrap();
    saddle.check(found);
    assert_eq!(negative_modes(found), Some(1));
    let [reverse, forward] = edge.minima.each_ref().map(|end| end.as_ref().unwrap());
    let from_reverse = |known: &Known| distance(reverse.point.view(), known.point.view());
    let ends = if from_reverse(left) < from_reverse(right) {
        [left, right]
    } else {
        [right, left]
    };
    for ((end, known), barrier) in [reverse, forward].into_iter().zip(ends).zip(edge.barriers) {
        known.check_minimum(end);
        let error = (barrier.unwrap() - (saddle.value - known.value)).abs();
        assert!(
            error <= saddle.error + known.error,
            "barrier off by {error:e}"
        );
    }
}

/// A search charges every call that reached the surface, each to one stage.
#[track_caller]
fn assert_charges<C>(attempt: &ConnectionAttempt<C>, calls: u64) {
    assert_eq!(attempt.charged_evaluations, calls);
    let edge = attempt.edge.as_ref().unwrap();
    assert_eq!(RideCharge::from(edge.evals).total(), calls);
}

/// Rides over one model surface, with the network that they fill.
struct Rides<'a, S> {
    surface: &'a S,
    config: PesExplorationConfig,
    network: NdPesNetwork,
}

impl<'a, S: PesSurface> Rides<'a, S> {
    fn new(surface: &'a S, config: PesExplorationConfig) -> Self {
        Self {
            surface,
            config,
            network: NdPesNetwork::new(),
        }
    }

    fn ride(
        &mut self,
        start: &Array1<f64>,
        mode: &Array1<f64>,
        budget: u64,
    ) -> NdConnectionAttempt {
        let surface = Counted::new(self.surface);
        let attempt = discover_nd_connection_with_budget(
            &surface,
            &mut self.network,
            start.view(),
            mode.view(),
            &self.config,
            &near,
            budget,
        );
        assert_charges(&attempt, surface.calls());
        attempt
    }

    /// The edge of a ride that connects. Its ends have to be what the network
    /// made of them.
    #[track_caller]
    fn edge(&mut self, start: &Array1<f64>, mode: &Array1<f64>) -> EdgeRecord {
        let held = self.network.minimum_count();
        let attempt = self.ride(start, mode, u64::MAX);
        let [forward, reverse] = attempt.connection.unwrap().endpoints;
        let edge = attempt.edge.unwrap();
        for ((end, role), index) in edge.minima.iter().zip(edge.ends).zip([reverse, forward]) {
            let stored = &self.network.minima()[index].stationary;
            assert!(near(
                stored.point.view(),
                end.as_ref().unwrap().point.view()
            ));
            let expected = if index < held {
                EndRole::Known { index }
            } else {
                EndRole::New
            };
            assert_eq!(role, expected);
        }
        edge
    }
}

/// A tilted double well, `height (x^2 - 1)^2 + tilt x`.
struct Well {
    height: f64,
    tilt: f64,
}

impl Well {
    fn value(&self, x: f64) -> f64 {
        self.height * (x * x - 1.0).powi(2) + self.tilt * x
    }

    fn slope(&self, x: f64) -> f64 {
        4.0 * self.height * x * (x * x - 1.0) + self.tilt
    }

    fn curvature(&self, x: f64) -> f64 {
        4.0 * self.height * (3.0 * x * x - 1.0)
    }

    /// The left minimum, the top and the right minimum: the three roots of
    /// `x^3 - x + tilt / (4 height)` in their trigonometric form.
    fn stationary(&self) -> [f64; 3] {
        let angle = (-1.5 * 3.0_f64.sqrt() * self.tilt / (4.0 * self.height)).acos();
        [2.0, 1.0, 0.0].map(|turn| 2.0 / 3.0_f64.sqrt() * ((angle - turn * TAU) / 3.0).cos())
    }
}

/// Places of a coordinate in [`Well::stationary`].
const LEFT: usize = 0;
const TOP: usize = 1;
const RIGHT: usize = 2;

/// A multiwell in three coordinates: 8 minima, 12 saddles of first order, 6
/// of second order and one maximum.
struct Wells;

impl Wells {
    const ALONG: [Well; 3] = [
        Well {
            height: 1.0,
            tilt: 0.1,
        },
        Well {
            height: 0.7,
            tilt: -0.15,
        },
        Well {
            height: 0.5,
            tilt: 0.05,
        },
    ];

    /// The place of each coordinate in the 8 minima.
    fn minima() -> impl Iterator<Item = [usize; 3]> {
        (0..8).map(|code| [code & 1, code >> 1 & 1, code >> 2].map(|right| [LEFT, RIGHT][right]))
    }

    fn curvatures(point: &Array1<f64>) -> [f64; 3] {
        std::array::from_fn(|axis| Self::ALONG[axis].curvature(point[axis]))
    }

    /// The stationary point with every coordinate at its place, for a search
    /// that ends below `force`.
    fn known(places: [usize; 3], force: f64) -> Known {
        let along = Self::ALONG.iter().zip(places);
        let point: Array1<f64> = along
            .map(|(well, place)| well.stationary()[place])
            .collect();
        let Ok((value, _)) = Wells.evaluate(point.view());
        let softest = Self::curvatures(&point)
            .map(f64::abs)
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        Known::within(force, point, value, softest)
    }

    fn config() -> PesExplorationConfig {
        PesExplorationConfig {
            quench_gradient_tolerance: 1e-7,
            saddle_force_tolerance: 1e-6,
            saddle_displacement: 0.2,
            irc_step: 0.08,
            ..PesExplorationConfig::default()
        }
    }
}

impl PesSurface for Wells {
    type Error = Infallible;

    fn evaluate(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Infallible> {
        let along = || Self::ALONG.iter().zip(x);
        let value = along().map(|(well, &x)| well.value(x)).sum();
        Ok((value, along().map(|(well, &x)| well.slope(x)).collect()))
    }
}

/// The surface of Mueller and Brown, Theor. Chim. Acta 53, 75 (1979),
/// doi:10.1007/BF00547608, in units of 100 of its own.
struct MuellerBrown;

impl MuellerBrown {
    /// A stationary point as it is printed, to three decimals.
    fn printed(x: f64, y: f64, value: f64) -> Known {
        let rounding = 0.5e-3;
        Known {
            point: array![x, y],
            value: value / 100.0,
            reach: 2.0_f64.sqrt() * rounding,
            error: rounding / 100.0,
            softest: None,
        }
    }
}

impl PesSurface for MuellerBrown {
    type Error = Infallible;

    fn evaluate(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Infallible> {
        // Weight, the coefficients of dx^2, dx dy and dy^2, and the centre.
        let terms = [
            [-2.0, -1.0, 0.0, -10.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0, -10.0, 0.0, 0.5],
            [-1.7, -6.5, 11.0, -6.5, -0.5, 1.5],
            [0.15, 0.7, 0.6, 0.7, -1.0, 1.0],
        ];
        let mut value = 0.0;
        let mut gradient = Array1::zeros(2);
        for [weight, a, b, c, x0, y0] in terms {
            let (dx, dy) = (x[0] - x0, x[1] - y0);
            let term = weight * (a * dx * dx + b * dx * dy + c * dy * dy).exp();
            value += term;
            gradient[0] += term * (2.0 * a * dx + b * dy);
            gradient[1] += term * (b * dx + 2.0 * c * dy);
        }
        Ok((value, gradient))
    }
}

/// A ring with its bottom on one side and its only saddle on the other. On
/// the axis `y = 0` it is [`Ring::AXIS`].
struct Ring;

impl Ring {
    const AXIS: Well = Well {
        height: 2.0,
        tilt: 0.2,
    };

    /// The stationary point at `x` on the axis. The curvature along the ring
    /// is the softer one there: `8 (x^2 - 1) = -tilt / x`.
    fn known(x: f64, force: f64) -> Known {
        let softest = Self::AXIS.tilt / x;
        Known::within(force, array![x, 0.0], Self::AXIS.value(x), softest)
    }
}

impl PesSurface for Ring {
    type Error = Infallible;

    fn evaluate(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Infallible> {
        let Well { height, tilt } = Self::AXIS;
        let excess = x.dot(&x) - 1.0;
        let mut gradient = &x * (4.0 * height * excess);
        gradient[0] += tilt;
        Ok((height * excess * excess + tilt * x[0], gradient))
    }
}

/// `(x^2 - 1)^2 + (x + 1/2) y^2 + y^4`. The right well is a minimum. The left
/// one is a ridge at `y = 0`, with a minimum on either side.
struct Ridge;

impl PesSurface for Ridge {
    type Error = Infallible;

    fn evaluate(&self, point: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Infallible> {
        let (x, y) = (point[0], point[1]);
        let (well, bend) = (x * x - 1.0, x + 0.5);
        let value = well * well + bend * y * y + y.powi(4);
        let gradient = array![4.0 * x * well + y * y, 2.0 * bend * y + 4.0 * y.powi(3)];
        Ok((value, gradient))
    }
}

#[test]
fn the_index_tells_the_minima_of_a_multiwell_from_its_saddles() {
    let (force, step) = (1e-7, 1e-4);
    let mut network = NdPesNetwork::new();
    for code in 0..27 {
        let places = [code / 9, code / 3 % 3, code % 3];
        let tops = places.iter().filter(|&&place| place == TOP).count();
        let known = Wells::known(places, force);
        let surface = Counted::new(&Wells);
        let found = quench_minimum(&surface, known.point.view(), 10, force).unwrap();
        known.check(&found);
        assert_eq!(found.evals as u64, surface.calls());

        let index = stationary_index(&surface, found.point.view(), step, 1e-6).unwrap();
        let found = index.attach(found).unwrap();
        assert_eq!(negative_modes(&found), Some(tops));
        // A central difference of the cubic slope is off by `4 height step^2`.
        let lowest = Wells::curvatures(&known.point)
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        let (measured, _) = lowest_eigenpair(&found).unwrap();
        assert!((measured - lowest).abs() <= 4.1 * step * step);

        let admitted = network.admit_minimum(found, &near);
        if tops == 0 {
            assert!(admitted.unwrap().is_new);
        } else {
            assert!(matches!(
                admitted,
                Err(PesExplorationError::NotMinimum { negative_modes }) if negative_modes == tops
            ));
        }
    }
    assert_eq!(network.minimum_count(), 8);
}

#[test]
fn starts_in_one_basin_agree_on_its_minimum() {
    let force = 1e-7;
    let mut network = NdPesNetwork::new();
    for (minimum, places) in Wells::minima().enumerate() {
        let known = Wells::known(places, force);
        for (attempt, corner) in Wells::minima().enumerate() {
            let offset = corner.map(|side| 0.25 * (side as f64 - 1.0));
            let start = &known.point + &Array1::from_iter(offset);
            let surface = Counted::new(&Wells);
            let found = quench_minimum(&surface, start.view(), 100, force).unwrap();
            known.check(&found);
            assert_eq!(found.evals as u64, surface.calls());

            let certificate = (found.format, found.stop, found.solver.clone());
            let admission = network.admit_minimum(found, &near).unwrap();
            assert_eq!(admission.id, minimum);
            assert_eq!(admission.is_new, attempt == 0);
            let stored = &network.minima()[minimum].stationary;
            assert_eq!(
                certificate,
                (stored.format, StopReason::Converged, stored.solver.clone())
            );
        }
    }
    assert_eq!(network.minimum_count(), 8);
}

/// Every minimum has a saddle over each of its three walls, so 24 rides see
/// each of the 12 saddles from both sides.
#[test]
fn the_edges_of_a_multiwell_have_their_saddles_ends_and_barriers() {
    let config = Wells::config();
    let (quenched, climbed) = (
        config.quench_gradient_tolerance,
        config.saddle_force_tolerance,
    );
    let mut rides = Rides::new(&Wells, config);
    for from in Wells::minima() {
        for axis in 0..3 {
            let (mut over, mut to) = (from, from);
            over[axis] = TOP;
            to[axis] = LEFT + RIGHT - from[axis];
            let saddle = Wells::known(over, climbed);
            let [from, to] = [from, to].map(|places| Wells::known(places, quenched));
            // Neither the start nor the direction of the ride is an exact one.
            let start = &from.point + 0.1;
            let mode = &to.point - &from.point + 0.2;
            assert_joins(&rides.edge(&start, &mode), &saddle, [&from, &to]);
        }
    }
    let network = &rides.network;
    assert_eq!(network.minimum_count(), 8);
    assert_eq!(network.saddle_count(), 12);
    assert_eq!(network.saddle_observations(), 24);
    assert_eq!(network.saddle_singletons(), 0);
    assert!(network.unresolved_saddles().is_empty());
    assert!(network.failed_searches().is_empty());
}

#[test]
fn the_saddles_of_mueller_and_brown_join_their_minima() {
    let minima = [
        MuellerBrown::printed(-0.558, 1.442, -146.700),
        MuellerBrown::printed(-0.050, 0.467, -80.768),
        MuellerBrown::printed(0.623, 0.028, -108.167),
    ];
    let saddles = [
        MuellerBrown::printed(-0.822, 0.624, -40.665),
        MuellerBrown::printed(0.212, 0.293, -72.249),
    ];
    for ride_method in [RideMethod::Dimer, RideMethod::Lanczos] {
        let config = PesExplorationConfig {
            ride_method,
            saddle_force_tolerance: 1e-6,
            activation_relaxation_steps: 8,
            irc_step: 0.03,
            irc_force_tolerance: 0.01,
            ..PesExplorationConfig::default()
        };
        let mut rides = Rides::new(&MuellerBrown, config);
        // From both sides of each saddle, in directions of whole twelfths.
        for (from, twelfths, saddle) in [(0, 10, 0), (1, 6, 0), (1, 10, 1), (2, 4, 1)] {
            let angle = TAU * f64::from(twelfths) / 12.0;
            let mode = array![angle.cos(), angle.sin()];
            let edge = rides.edge(&minima[from].point, &mode);
            assert_joins(
                &edge,
                &saddles[saddle],
                [&minima[saddle], &minima[saddle + 1]],
            );
        }
        let network = &rides.network;
        assert_eq!(network.minimum_count(), 3);
        assert_eq!(network.saddle_count(), 2);
        assert_eq!(network.saddle_observations(), 4);
        assert_eq!(network.saddle_singletons(), 0);
    }
}

/// A start and a direction over the highest wall of [`Wells`].
fn over_the_highest_wall() -> [Array1<f64>; 2] {
    [Wells::known([LEFT; 3], 0.0).point, array![1.0, 0.1, 0.1]]
}

#[test]
fn every_evaluation_belongs_to_one_stage_of_the_ride() {
    let [start, mode] = over_the_highest_wall();
    let mut rides = Rides::new(&Wells, Wells::config());
    let whole = rides.ride(&start, &mode, u64::MAX);
    let connection = whole.connection.unwrap();
    let charge = connection.charge;
    assert_eq!(charge.total(), whole.charged_evaluations);
    // An end has the charge of its quench and of its count.
    let ends = whole.edge.unwrap().minima;
    let spent: usize = ends.iter().flatten().map(|end| end.evals).sum();
    assert_eq!(charge.quench, spent as u64);
    let stored = serde_json::to_string(&charge).unwrap();
    assert_eq!(serde_json::from_str::<RideCharge>(&stored).unwrap(), charge);

    for (budget, stage) in [
        (charge.search - 1, EdgeStage::Search),
        (charge.search + 1, EdgeStage::Path),
        (charge.search + charge.path + 1, EdgeStage::Quench),
        // Within the count at the second end.
        (charge.total() - 1, EdgeStage::Quench),
    ] {
        let attempt = rides.ride(&start, &mode, budget);
        assert!(attempt.connection.is_err());
        assert!(attempt.budget_exhausted);
        assert_eq!(attempt.charged_evaluations, budget);
        let edge = attempt.edge.unwrap();
        assert_eq!(edge.status, EdgeStatus::Failed);
        assert_eq!(edge.failure.unwrap().stage, stage);
        let spent = RideCharge::from(edge.evals);
        assert_eq!(spent.search, budget.min(charge.search));
        assert_eq!(spent.path, (budget - spent.search).min(charge.path));
    }
    let kept = rides.network.failed_searches();
    assert_eq!(kept.len(), 4);
    assert!(
        kept.iter()
            .all(|search| search.origin == Some(connection.origin))
    );
    assert_eq!(rides.network.saddle_observations(), 1);
}

#[test]
fn a_search_that_finds_no_edge_stays_in_the_network() {
    let [start, mode] = over_the_highest_wall();
    let mut rides = Rides::new(&Wells, Wells::config());
    let connection = rides.ride(&start, &mode, u64::MAX).connection.unwrap();

    // Two steps are too few for a climb, and one for the quench of an end.
    // The start is at its minimum already.
    rides.config.saddle_steps = 2;
    let climb = rides.ride(&start, &mode, u64::MAX);
    assert!(
        matches!(
            climb.connection,
            Err(PesExplorationError::SaddleNotConverged { .. })
        ),
        "{:?}",
        climb.connection
    );
    assert!(climb.edge.unwrap().saddle.is_none());

    rides.config = PesExplorationConfig {
        quench_steps: 1,
        ..Wells::config()
    };
    let descent = rides.ride(&start, &mode, u64::MAX);
    assert!(
        matches!(
            descent.connection,
            Err(PesExplorationError::QuenchNotConverged { .. })
        ),
        "{:?}",
        descent.connection
    );
    let edge = descent.edge.unwrap();
    assert_eq!(edge.ends, [EndRole::NotConverged; 2]);
    assert!(edge.path.is_some());

    let kept: Vec<_> = rides
        .network
        .failed_searches()
        .iter()
        .map(|search| (search.origin, search.edge.status))
        .collect();
    let origin = Some(connection.origin);
    assert_eq!(
        kept,
        [
            (origin, EdgeStatus::Failed),
            (origin, EdgeStatus::Disconnected)
        ]
    );
}

#[test]
fn a_path_back_to_its_own_minimum_is_a_duplicate() {
    // Along the ring a climb from the minimum would leave it: its half of the
    // ring is convex. The first displacement goes across the middle instead,
    // beside the axis, on which the search would not see the other direction.
    let config = PesExplorationConfig {
        quench_gradient_tolerance: 1e-7,
        saddle_force_tolerance: 1e-6,
        saddle_displacement: 1.9,
        irc_step: 0.08,
        ..PesExplorationConfig::default()
    };
    let [bottom, _, top] = Ring::AXIS.stationary();
    let minimum = Ring::known(bottom, config.quench_gradient_tolerance);
    let saddle = Ring::known(top, config.saddle_force_tolerance);
    let mut rides = Rides::new(&Ring, config);
    for (mode, role) in [
        (array![1.0, 0.05], EndRole::SameBasin),
        (array![1.0, -0.05], EndRole::Known { index: 0 }),
    ] {
        let attempt = rides.ride(&minimum.point, &mode, u64::MAX);
        assert!(
            matches!(
                attempt.connection,
                Err(PesExplorationError::CollapsedConnection)
            ),
            "{:?}",
            attempt.connection
        );
        let edge = attempt.edge.unwrap();
        assert_eq!(edge.status, EdgeStatus::Duplicate);
        assert_eq!(edge.ends, [role; 2]);
        saddle.check(edge.saddle.as_ref().unwrap());
        for end in &edge.minima {
            minimum.check_minimum(end.as_ref().unwrap());
        }
    }
    assert_eq!(rides.network.minimum_count(), 1);
    assert_eq!(rides.network.saddle_count(), 0);
    assert_eq!(rides.network.unresolved_saddles().len(), 1);
    assert_eq!(rides.network.saddle_observations(), 2);
    assert!(rides.network.failed_searches().is_empty());
}

/// The path and the quench stay at `y = 0`, where the ridge has no force.
#[test]
fn a_path_that_ends_on_a_ridge_finds_no_minimum_there() {
    let config = Wells::config();
    let force = config.quench_gradient_tolerance;
    let mut rides = Rides::new(&Ridge, config);
    let attempt = rides.ride(&array![1.0, 0.0], &array![-1.0, 0.0], u64::MAX);
    assert!(
        matches!(
            attempt.connection,
            Err(PesExplorationError::NotMinimum { negative_modes: 1 })
        ),
        "{:?}",
        attempt.connection
    );
    let edge = attempt.edge.unwrap();
    assert_eq!(edge.status, EdgeStatus::Disconnected);
    assert_one_hessian(&edge);
    let is_ridge = |role: &EndRole| *role == EndRole::NegativeCurvature;
    let ridge = edge.ends.iter().position(is_ridge).unwrap();
    assert_eq!(edge.ends[1 - ridge], EndRole::New);
    assert_eq!(edge.barriers[ridge], None);
    let [ridge, minimum] = [ridge, 1 - ridge].map(|end| edge.minima[end].as_ref().unwrap());
    Known::within(force, array![-1.0, 0.0], 0.0, 1.0).check(ridge);
    Known::within(force, array![1.0, 0.0], 0.0, 3.0).check_minimum(minimum);
    assert_eq!(negative_modes(ridge), Some(1));

    let network = &rides.network;
    assert_eq!(network.minimum_count(), 0);
    let kept = network.failed_searches();
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].edge.ends, edge.ends);
}

/// Rides on one structure of atoms with unit masses.
struct Structure<'a, S, W> {
    surface: &'a S,
    geometry: DescriptorGeometry,
    frozen: Vec<bool>,
    witness: W,
    config: PesExplorationConfig,
}

impl<S, W> Structure<'_, S, W>
where
    S: PesSurface<Error = Infallible>,
    W: ExactStructureWitness,
{
    fn masses(&self) -> Array1<f64> {
        Array1::ones(self.frozen.len())
    }

    fn ride(
        &self,
        network: &mut PesNetwork,
        start: &Array1<f64>,
        mode: &Array1<f64>,
    ) -> CartesianConnectionAttempt {
        let surface = Counted::new(self.surface);
        let attempt = discover_cartesian_mode_connection_with_budget(
            &surface,
            &universal_descriptor_space(self.geometry),
            network,
            start.view(),
            self.masses().view(),
            &self.frozen,
            mode.view(),
            None,
            &self.config,
            &self.witness,
            u64::MAX,
        );
        assert_charges(&attempt, surface.calls());
        attempt
    }

    /// The edge that rgsaddle finds from the saddle of `record` alone.
    fn follow(&self, record: &EdgeRecord) -> EdgeRecord {
        let config = &self.config;
        let irc = IrcConfig::default()
            .with_kind(config.irc_kind.into())
            .with_dx(config.irc_step)
            .with_force_tol(config.irc_force_tolerance);
        let quench = rgmin::Control::default()
            .with_stop_norm(rgmin::StopNorm::Inf)
            .with_gtol(config.quench_gradient_tolerance)
            .with_maxiter(config.quench_steps);
        let held: Vec<u8> = self
            .frozen
            .iter()
            .flat_map(|&atom| [u8::from(atom); 3])
            .collect();
        let check = SaddleIndexCheck::default()
            .with_difference(FiniteDifference::Central)
            .with_dr(config.hessian_step)
            .with_negative_tol(config.negative_curvature_tolerance);
        let request = EdgeRequest::saddle(record.saddle.clone().unwrap())
            .with_saddle_hessian(record.saddle_hessian)
            .with_saddle_check(check)
            .with_irc(irc)
            .with_path_steps(config.irc_steps)
            .with_masses(self.masses())
            .with_quench(quench)
            .with_frozen(held)
            .with_pbc(self.geometry.periodic());
        let same = |left: &StationaryPoint, right: &StationaryPoint| {
            self.witness
                .equivalent(left.point.view(), right.point.view())
        };
        rgsaddle::edge(&Counted::new(self.surface), &request, same).unwrap()
    }

    /// Ride twice, follow the record once, and compare all three.
    #[track_caller]
    fn assert_repeats(&self, start: &Array1<f64>, mode: &Array1<f64>) -> EdgeRecord {
        let ride = || {
            let attempt = self.ride(&mut PesNetwork::new(), start, mode);
            attempt.edge.unwrap()
        };
        let edge = ride();
        assert_eq!(edge.status, EdgeStatus::Joined);
        assert_eq!(format!("{edge:?}"), format!("{:?}", ride()));

        let path = edge.path.as_ref().unwrap();
        let saddle = path.arc.iter().position(|&arc| arc == 0.0).unwrap();
        for (step, (point, &energy)) in path.points.iter().zip(&path.energy).enumerate() {
            let Ok((value, _)) = self.surface.evaluate(point.view());
            assert_eq!(value, energy);
            assert!(step == saddle || energy < path.energy[saddle]);
        }

        let again = self.follow(&edge);
        assert_eq!(again.status, EdgeStatus::Joined);
        assert_one_hessian(&again);
        assert_eq!(again.path.as_ref(), Some(path));
        assert_eq!(again.at_minimum, edge.at_minimum);
        // Both quenches end above the minimum by at most half the squared
        // gradient over the softest curvature, which is larger than one half
        // for every structure here.
        let gradient = self.config.quench_gradient_tolerance;
        let above = 1.01 * start.len() as f64 * gradient * gradient;
        for (left, right) in edge.barriers.into_iter().zip(again.barriers) {
            assert!((left.unwrap() - right.unwrap()).abs() <= above + 1e-13);
        }
        for (left, right) in edge.minima.iter().zip(&again.minima) {
            let [left, right] = [left, right].map(|end| end.as_ref().unwrap().point.view());
            assert!(self.witness.equivalent(left, right));
        }
        edge
    }
}

/// Whether two clusters have the same distances between their atoms.
fn congruent(left: ArrayView1<f64>, right: ArrayView1<f64>) -> bool {
    let distances = |x: ArrayView1<f64>| {
        let atoms = x.len() / 3;
        let place = |atom: usize| x.slice_move(s![3 * atom..3 * atom + 3]);
        let mut distances: Vec<f64> = (0..atoms)
            .flat_map(|i| (0..i).map(move |j| distance(place(i), place(j))))
            .collect();
        distances.sort_by(f64::total_cmp);
        distances
    };
    let (left, right) = (distances(left), distances(right));
    left.iter()
        .zip(&right)
        .all(|(left, right)| (left - right).abs() < 1e-4)
}

/// Seven Lennard-Jones atoms in reduced units.
fn seven_atoms<W>(surface: &PairPotential, witness: W) -> Structure<'_, PairPotential, W> {
    Structure {
        surface,
        geometry: DescriptorGeometry::finite(1.0).unwrap(),
        frozen: vec![false; 7],
        witness,
        config: PesExplorationConfig {
            quench_gradient_tolerance: 1e-5,
            saddle_force_tolerance: 1e-5,
            saddle_time_step: 0.05,
            saddle_steps: 1500,
            irc_steps: 300,
            irc_step: 0.0125,
            branch_attempts: 1,
            ..PesExplorationConfig::default()
        },
    }
}

/// Close to the lowest minimum of seven atoms: a ring of five between two.
fn pentagonal_bipyramid() -> Array1<f64> {
    let ring = (0..5).flat_map(|corner| {
        let angle = TAU * f64::from(corner) / 5.0;
        [0.953 * angle.cos(), 0.953 * angle.sin(), 0.0]
    });
    ring.chain([0.0, 0.0, 0.588, 0.0, 0.0, -0.588]).collect()
}

/// A mode around one atom of the bipyramid.
fn local_mode(start: &Array1<f64>, seed: u16) -> Array1<f64> {
    localized_cartesian_mode(
        start.view(),
        usize::from(seed) % 7,
        &[false; 7],
        DescriptorGeometry::finite(1.0).unwrap(),
        0.8,
        11,
        seed,
        RideModeDirection::Positive,
    )
    .unwrap()
}

/// `x` turned and shifted, every coordinate off by up to 0.02, with the atoms
/// in reverse order.
fn disguised(x: &Array1<f64>) -> Array1<f64> {
    let (sin, cos) = 0.7_f64.sin_cos();
    Array1::from_shape_fn(x.len(), |k| {
        let from = x.len() - 3 - 3 * (k / 3);
        let turned = [
            cos * x[from] - sin * x[from + 1],
            sin * x[from] + cos * x[from + 1],
            x[from + 2],
        ];
        turned[k % 3] + 0.5 + 0.02 * (k as f64).sin()
    })
}

/// Seven atoms have four minima and twelve saddles between them (Doye, Miller
/// and Wales, J. Chem. Phys. 111, 8417 (1999), doi:10.1063/1.480217).
fn assert_rides_find_the_minima_of_seven_atoms<W: ExactStructureWitness>(witness: W) {
    let minima = [-16.505384, -15.935043, -15.593211, -15.533060];
    let surface = PairPotential::lennard_jones(7);
    let cluster = seven_atoms(&surface, witness);
    let start = pentagonal_bipyramid();
    let mut network = PesNetwork::new();
    for seed in 0..24 {
        let attempt = cluster.ride(&mut network, &start, &local_mode(&start, seed));
        if attempt.connection.is_ok() {
            let edge = attempt.edge.unwrap();
            assert_eq!(edge.status, EdgeStatus::Joined);
            assert_one_hessian(&edge);
            assert_eq!(negative_modes(edge.saddle.as_ref().unwrap()), Some(1));
            assert!(edge.barriers.iter().all(|height| height.unwrap() > 0.0));
            // The four minima are stiffer than 12 in every direction, and no
            // count sees a rigid motion, which has no curvature.
            for end in edge.minima.iter().flatten() {
                assert_eq!(negative_modes(end), Some(0));
                assert!(lowest_eigenpair(end).unwrap().0 > 12.0);
            }
        }
    }
    assert!(network.saddle_count() + network.unresolved_saddles().len() <= 12);
    let mut found: Vec<f64> = network
        .minima()
        .iter()
        .map(|minimum| minimum.stationary.value)
        .collect();
    found.sort_by(f64::total_cmp);
    assert_eq!(found.len(), minima.len());
    for (found, printed) in found.into_iter().zip(minima) {
        assert!((found - printed).abs() <= 0.5e-6, "{found} for {printed}");
    }

    // A copy that no label, place or bit has in common relaxes to the same
    // minimum, with the same certificate.
    let config = &cluster.config;
    let force = config.quench_gradient_tolerance;
    for minimum in network.minima().to_vec() {
        let start = disguised(&minimum.stationary.point);
        let copy = quench_minimum(&surface, start.view(), config.quench_steps, force).unwrap();
        let index = stationary_index_cartesian(
            &surface,
            copy.point.view(),
            &cluster.frozen,
            [false; 3],
            config.hessian_step,
            config.negative_curvature_tolerance,
        )
        .unwrap();
        // Behind the six rigid motions, which have no curvature.
        let softest = index.eigenvalues[6];
        let above = 0.5 * 1.01 * start.len() as f64 * force * force / softest;
        let copy = index.attach(copy).unwrap();
        assert_eq!(negative_modes(&copy), Some(0));
        let known = &minimum.stationary;
        assert!((copy.value - known.value).abs() <= above + 1e-13);
        assert_eq!(copy.format, known.format);
        assert_eq!(copy.stop, known.stop);
        assert_eq!(copy.solver, known.solver);
        let descriptor = universal_descriptor_space(cluster.geometry)
            .describe(copy.point.view(), None)
            .unwrap();
        let context = minimum.context.clone();
        let admission = network
            .admit_minimum_with_context(copy, descriptor, context, &cluster.witness)
            .unwrap();
        assert_eq!((admission.id, admission.is_new), (minimum.id, false));
    }
    assert_eq!(network.minimum_count(), minima.len());
}

#[test]
fn rides_find_the_minima_of_seven_atoms() {
    assert_rides_find_the_minima_of_seven_atoms(congruent);
}

#[cfg(feature = "ira")]
#[test]
fn the_exact_oracle_keeps_the_minima_of_seven_atoms_apart() {
    assert_rides_find_the_minima_of_seven_atoms(anneal_core::shape::IraStructureWitness {
        kmax_factor: 1.8,
        radius: 0.1,
    });
}

#[test]
fn the_record_of_an_edge_of_seven_atoms_can_be_followed_again() {
    let surface = PairPotential::lennard_jones(7);
    let cluster = seven_atoms(&surface, congruent);
    let start = pentagonal_bipyramid();
    cluster.assert_repeats(&start, &local_mode(&start, 0));
}

/// One atom over a held square layer that repeats along `x` and `y`.
///
/// A pair at the distance `r < 2` has the energy `3 u^4 - 2 u^3` with
/// `u = 1 - r^2 / 4`, which is lowest, -1/16, at `r^2 = 2`. The surface
/// reports the forces on the layer as well.
struct Layer;

impl Layer {
    const SPACING: f64 = 1.2;
    /// Side of the cell, which has two atoms of the layer along each axis.
    const SIDE: f64 = 2.4;

    /// The energy of a pair and its derivative by the squared distance.
    fn pair(squared: f64) -> (f64, f64) {
        let u = (1.0 - 0.25 * squared).max(0.0);
        (
            u * u * u * (3.0 * u - 2.0),
            -0.25 * u * u * (12.0 * u - 6.0),
        )
    }

    /// The layer with the atom at `place`.
    fn with_atom(place: [f64; 3]) -> Array1<f64> {
        let a = Self::SPACING;
        let layer = [0.0, 0.0, 0.0, a, 0.0, 0.0, 0.0, a, 0.0, a, a, 0.0];
        layer.into_iter().chain(place).collect()
    }

    /// The atom between four atoms of the layer. It touches all of them at
    /// their best distance, and no other one is within reach. The curvatures
    /// are 1.08, 1.08 and 3.84.
    fn hollow(x: f64, force: f64) -> Known {
        let half = 0.5 * Self::SPACING;
        let height = (2.0 - 2.0 * half * half).sqrt();
        Known::within(force, Self::with_atom([x, half, height]), -0.25, 1.08)
    }

    /// The atom between two atoms of the layer, with four more within reach.
    /// Symmetry holds it there along `x` and `y`, and its height is where the
    /// six pairs balance. The curvatures are -1.29, 0.61 and 2.23.
    fn bridge(force: f64) -> Known {
        let half = 0.5 * Self::SPACING;
        let pairs = |squared: f64| {
            let near = Self::pair(half * half + squared);
            let far = Self::pair(5.0 * half * half + squared);
            (2.0 * near.0 + 4.0 * far.0, 2.0 * near.1 + 4.0 * far.1)
        };
        // The near pairs push the atom up at the lower end and are at their
        // best distance at the upper one, where the far pairs pull it down.
        let (mut low, mut high) = (1.0, 2.0 - half * half);
        for _ in 0..60 {
            let middle = 0.5 * (low + high);
            if pairs(middle).1 < 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        let point = Self::with_atom([Self::SPACING, half, low.sqrt()]);
        Known::within(force, point, pairs(low).0, 0.6)
    }
}

impl PesSurface for Layer {
    type Error = Infallible;

    fn evaluate(&self, x: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Infallible> {
        let atom = x.len() - 3;
        let mut value = 0.0;
        let mut gradient = Array1::zeros(x.len());
        for site in (0..atom).step_by(3) {
            let apart = |axis: usize| x[atom + axis] - x[site + axis];
            let nearest = |apart: f64| apart - Self::SIDE * (apart / Self::SIDE).round();
            for image in 0..9 {
                let shift = |step: i32| Self::SIDE * f64::from(step - 1);
                let between = [
                    nearest(apart(0)) + shift(image / 3),
                    nearest(apart(1)) + shift(image % 3),
                    apart(2),
                ];
                let (pair, slope) = Self::pair(between.iter().map(|d| d * d).sum());
                value += pair;
                for (axis, component) in between.into_iter().enumerate() {
                    gradient[atom + axis] += 2.0 * slope * component;
                    gradient[site + axis] -= 2.0 * slope * component;
                }
            }
        }
        Ok((value, gradient))
    }
}

#[test]
fn an_atom_hops_over_the_bridge_of_a_held_periodic_layer() {
    let force = 1e-5;
    let a = Layer::SPACING;
    let cell = [Layer::SIDE, 0.0, 0.0, 0.0, Layer::SIDE, 0.0, 0.0, 0.0, 10.0];
    let layer = Structure {
        surface: &Layer,
        geometry: DescriptorGeometry::new(1.0, Some(cell), [true, true, false]).unwrap(),
        frozen: vec![true, true, true, true, false],
        witness: near,
        config: PesExplorationConfig {
            quench_gradient_tolerance: force,
            saddle_force_tolerance: force,
            irc_step: 0.05,
            branch_attempts: 1,
            irc_force_tolerance: 0.01,
            ..PesExplorationConfig::default()
        },
    };
    let start = Layer::with_atom([0.55 * a, 0.46 * a, 1.1]);
    let mut mode = Array1::zeros(start.len());
    mode[12] = 1.0;

    let edge = layer.assert_repeats(&start, &mode);
    let hollows = [0.5 * a, 1.5 * a].map(|x| Layer::hollow(x, force));
    assert_joins(&edge, &Layer::bridge(force), hollows.each_ref());
    let ends = edge.minima.iter().flatten().chain(&edge.saddle);
    let places = ends.map(|found| &found.point);
    for place in places.chain(&edge.path.as_ref().unwrap().points) {
        assert_eq!(place.slice(s![..12]), start.slice(s![..12]));
    }
}
