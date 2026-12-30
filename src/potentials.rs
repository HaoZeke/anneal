//! Cluster potentials as objectives.
//!
//! A cluster example that defines its own energy and gradient as loose
//! functions makes the potential an implementation detail of a
//! demonstration: not reusable, not tested, and not the potential any
//! consumer of this crate would actually run. A campaign reported against a
//! potential written inside its own example is reporting on something no one
//! else can obtain.
//!
//! These are [`Objective`] and [`Gradient`] implementations instead, so the
//! cluster driver takes them by the same trait it takes anything else, and
//! [`crate::methods::cluster_search`] can be handed a potential from rgpot
//! without knowing the difference.
//!
//! They are reference implementations. rgpot is where potentials belong, and it
//! reaches this crate as an `eindir_objective_t`; what these are for is to be a
//! second implementation of the same functions, so the two can be checked
//! against each other. Two independent implementations agreeing to six decimals
//! says more about both than either says alone.

use eindir_core::Objective;
use eindir_core::bounds::Bounds;
use eindir_core::gradient::{DifferentiableObjective, Gradient};
use ndarray::{Array1, ArrayView1};
use std::sync::OnceLock;

use crate::error::InputError;
use crate::input::argument;

/// The rgpot free-cluster kernels, in the signatures of `rgpot_pair`.
///
/// The standalone library takes the kernels at run time. The wheel and
/// the test harness link the same release of `rgpot_pair`.
/// Every binary in this repository installs them with
/// [install_rgpot_kernels!](crate::install_rgpot_kernels); the wheel
/// installs them when the module loads. Without them, Lennard-Jones and
/// Morse run the pair loop in [`PairPotential::value_and_gradient`] and
/// [`gupta::Gupta`] refuses to evaluate.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct ClusterKernels {
    /// `rgpot_pair::cluster_lj`.
    pub cluster_lj: fn(&[f64], &mut f64, &mut [f64]),
    /// `rgpot_pair::cambridge_morse`.
    pub cambridge_morse: fn(&[f64], f64, &mut f64, &mut [f64]),
    /// `rgpot_pair::gupta`.
    #[allow(clippy::type_complexity)]
    pub gupta:
        fn(&[f64], &[u8], usize, &[f64], &[f64], &[f64], &[f64], &[f64], &mut f64, &mut [f64]),
    /// `rgpot_pair::binary_lj`. Species A is the first `n_a` atoms.
    /// `eps` and `sig` are AA, AB, BB. A cutoff that is not positive keeps
    /// every pair, which is the Cambridge cluster potential.
    pub binary_lj: fn(usize, [f64; 3], [f64; 3], f64, &[f64], &mut [f64]) -> f64,
}

impl ClusterKernels {
    /// Builds one installable kernel table.
    pub const fn new(
        cluster_lj: fn(&[f64], &mut f64, &mut [f64]),
        cambridge_morse: fn(&[f64], f64, &mut f64, &mut [f64]),
        #[allow(clippy::type_complexity)] gupta: fn(
            &[f64],
            &[u8],
            usize,
            &[f64],
            &[f64],
            &[f64],
            &[f64],
            &[f64],
            &mut f64,
            &mut [f64],
        ),
        binary_lj: fn(usize, [f64; 3], [f64; 3], f64, &[f64], &mut [f64]) -> f64,
    ) -> Self {
        Self {
            cluster_lj,
            cambridge_morse,
            gupta,
            binary_lj,
        }
    }
}

static CLUSTER_KERNELS: OnceLock<ClusterKernels> = OnceLock::new();

/// Install the kernels for this process. The first installation wins.
pub fn install_cluster_kernels(kernels: ClusterKernels) {
    let _ = CLUSTER_KERNELS.set(kernels);
}

/// The installed kernels, if any. The crate's own tests take `rgpot_pair`.
pub fn cluster_kernels() -> Option<&'static ClusterKernels> {
    #[cfg(test)]
    install_cluster_kernels(ClusterKernels::new(
        rgpot_pair::cluster_lj,
        rgpot_pair::cambridge_morse,
        rgpot_pair::gupta,
        rgpot_pair::binary_lj,
    ));
    CLUSTER_KERNELS.get()
}

/// Install the kernels of `rgpot_pair`, a dependency of the calling crate.
#[macro_export]
macro_rules! install_rgpot_kernels {
    () => {{
        $crate::potentials::install_cluster_kernels($crate::potentials::ClusterKernels::new(
            ::rgpot_pair::cluster_lj,
            ::rgpot_pair::cambridge_morse,
            ::rgpot_pair::gupta,
            ::rgpot_pair::binary_lj,
        ));
    }};
}

/// The box `[-extent, extent]` with `per_point` numbers for each of `n` points.
fn cluster_box(n: usize, per_point: usize, extent: f64) -> Result<Bounds<f64>, InputError> {
    state_memory(n, 2 * per_point)?;
    let dim = per_point * n;
    Ok(Bounds::new(
        Array1::from_elem(dim, -extent),
        Array1::from_elem(dim, extent),
        0.0,
    ))
}

/// Ask the allocator for `numbers` floats for each of `n` points.
fn state_memory(n: usize, numbers: usize) -> Result<(), InputError> {
    let len = crate::memory::state_len(n, numbers).map_err(|_| {
        argument(format!(
            "n = {n} is too large: {numbers}*n does not fit in a machine word"
        ))
    })?;
    crate::memory::reserve_vectors(len, 1)
        .map_err(|err| InputError::Memory(format!("n = {n} needs {len} numbers: {err}")))
}

/// Points of a cluster made of two kinds.
fn total(first: usize, second: usize) -> Result<usize, InputError> {
    first.checked_add(second).ok_or_else(|| {
        argument(format!(
            "{first} + {second} points do not fit in a machine word"
        ))
    })
}

fn check_rho(kind: PairKind) -> Result<(), InputError> {
    match kind {
        PairKind::Morse { rho } if !(rho.is_finite() && rho > 0.0) => {
            Err(argument("rho must be finite and positive"))
        }
        _ => Ok(()),
    }
}

fn check_state(label: &str, len: usize, expected: usize) -> Result<(), InputError> {
    if len == expected {
        return Ok(());
    }
    Err(argument(format!(
        "{label} requires a vector of length {expected}, got {len}"
    )))
}

/// The value of a checked constructor for its panicking form.
#[track_caller]
fn built<T>(checked: Result<T, InputError>) -> T {
    checked.unwrap_or_else(|err| panic!("{err}"))
}

/// A pairwise cluster potential over `n` free points in three dimensions.
///
/// The state is a flat `3n` vector, point-major, which is what the cluster
/// driver and the shape machinery both assume.
#[derive(Debug, Clone)]
pub struct PairPotential {
    /// Points in a configuration.
    pub n_points: usize,
    kind: PairKind,
    bounds: Bounds<f64>,
}

/// Which pair form a [`PairPotential`] carries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PairKind {
    /// `4 (r^-12 - r^-6)`, depth 1 at `r = 2^(1/6)`.
    LennardJones,
    /// `e^{rho (1 - r)} (e^{rho (1 - r)} - 2)`, depth 1 at `r = 1`.
    ///
    /// Doye and Wales' form with `epsilon = 1` and `r_0 = 1`, so `rho` is the
    /// only parameter and sets the range of the force. Their published global
    /// minima are in these units.
    Morse {
        /// Range parameter; larger is shorter ranged.
        rho: f64,
    },
}

/// The value and the Hessian share the radial derivative. The cluster
/// kernel uses the same exponential for its energy and forces.
#[inline]
fn morse_terms(rho: f64, r2: f64) -> (f64, f64) {
    let r = r2.sqrt();
    let a = rgsafemath_core::exp_certified(rho * (1.0 - r));
    (a, 2.0 * rho * (a - a * a) / r)
}

impl PairKind {
    /// Separation at the pair minimum, which sets the natural length scale.
    pub fn r_min(&self) -> f64 {
        match self {
            PairKind::LennardJones => libm::pow(2.0, 1.0 / 6.0),
            PairKind::Morse { .. } => 1.0,
        }
    }

    /// Energy of a second neighbour in a close packing.
    ///
    /// The neighbour sits at √2 times the pair minimum. A long-ranged well
    /// is still bound there; a short-ranged one is not. The threshold used
    /// by a search is a fraction of the well depth, not a cluster size.
    pub fn second_neighbour_energy(&self) -> f64 {
        let distance = std::f64::consts::SQRT_2 * self.r_min();
        self.pair(distance * distance).0
    }

    /// The Lennard-Jones diameter whose pair minimum is this one's,
    /// `r_min / 2^(1/6)`: exactly 1 for Lennard-Jones, 0.891 for Morse.
    ///
    /// The cluster presets are written in Lennard-Jones diameters, so this is
    /// the length to hand [`crate::methods::cluster_hopping::Config::recommended_with_scales`].
    pub fn length_scale(&self) -> f64 {
        self.r_min() / 2.0_f64.powf(1.0 / 6.0)
    }

    /// Pair energy and `(dV/dr) / r` at squared separation `r2`.
    ///
    /// The derivative is returned divided by `r` because every caller
    /// multiplies it by the separation vector, and dividing once here avoids a
    /// square root in the Lennard-Jones case entirely.
    #[inline]
    pub fn pair(&self, r2: f64) -> (f64, f64) {
        match self {
            PairKind::LennardJones => {
                let inv2 = 1.0 / r2;
                let inv6 = inv2 * inv2 * inv2;
                let inv12 = inv6 * inv6;
                (4.0 * (inv12 - inv6), -24.0 * inv2 * (2.0 * inv12 - inv6))
            }
            PairKind::Morse { rho } => {
                let (a, radial) = morse_terms(*rho, r2);
                // V = a^2 - 2a and dV/dr = 2 rho (a - a^2), which vanishes at
                // r = 1 where a = 1.
                (a * (a - 2.0), radial)
            }
        }
    }

    /// `d2V/dr2` and `(dV/dr) / r` at squared separation `r2`.
    ///
    /// The two numbers a second-derivative block needs and nothing else. For a
    /// pair term the exact Hessian of `V(|x_i - x_j|)` is
    ///
    /// ```text
    /// A = V''(r) u u^T + (V'(r)/r) (I - u u^T),   H = [[A, -A], [-A, A]]
    /// ```
    ///
    /// so the radial curvature acts along the pair and the transverse curvature,
    /// which is what a rigid rotation of the pair costs, is set by the tension
    /// `V'(r)/r` alone. That second piece is exactly what the stretch-only model
    /// operator in [`crate::model_hessian`] leaves out.
    ///
    /// Lennard-Jones: `V'' = r^-2 (624 r^-12 - 168 r^-6)`, which is written in
    /// inverse powers so the routine takes no square root.
    ///
    /// Morse: with `a = e^{rho (1 - r)}`, `V'' = 2 rho^2 (2 a^2 - a)`.
    #[inline]
    pub fn pair_curvature(&self, r2: f64) -> (f64, f64) {
        match self {
            PairKind::LennardJones => {
                let inv2 = 1.0 / r2;
                let inv6 = inv2 * inv2 * inv2;
                let inv12 = inv6 * inv6;
                (
                    inv2 * (624.0 * inv12 - 168.0 * inv6),
                    -24.0 * inv2 * (2.0 * inv12 - inv6),
                )
            }
            PairKind::Morse { rho } => {
                let (a, radial) = morse_terms(*rho, r2);
                (2.0 * rho * rho * (2.0 * a * a - a), radial)
            }
        }
    }
}

impl PairPotential {
    /// A potential over `n_points` points, in a box of half-width `extent`.
    ///
    /// The bounds are the search domain the objective declares, not a physical
    /// container: a cluster is unbounded, and what keeps it together is the
    /// potential. They are set wide enough that a compact structure never
    /// touches them.
    ///
    /// # Panics
    ///
    /// On fewer than two points, on more than the allocator can hold and on a
    /// negative `extent`. A `rho` or an `extent` that is no usable number is
    /// taken as it is. [`Self::try_new`] returns an error for all of these.
    pub fn new(n_points: usize, kind: PairKind, extent: f64) -> Self {
        built(Self::build(n_points, kind, extent))
    }

    /// Checked form of [`Self::new`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] for fewer than two points or for a `rho` or an
    /// `extent` that is not finite and positive, and [`InputError::Memory`]
    /// for more points than the allocator can hold.
    ///
    /// ```
    /// use anneal_core::InputError;
    /// use anneal_core::potentials::{PairKind, PairPotential};
    /// assert!(PairPotential::try_new(13, PairKind::LennardJones, 9.0).is_ok());
    /// let refused = PairPotential::try_new(13, PairKind::LennardJones, f64::NAN);
    /// assert!(matches!(refused, Err(InputError::Argument(_))));
    /// ```
    pub fn try_new(n_points: usize, kind: PairKind, extent: f64) -> Result<Self, InputError> {
        crate::input::least(n_points, 2, Self::TOO_FEW)?;
        check_rho(kind)?;
        if !(extent.is_finite() && extent > 0.0) {
            return Err(argument("extent must be finite and positive"));
        }
        Self::build(n_points, kind, extent)
    }

    const TOO_FEW: &str = "a pair potential needs at least two points";

    fn build(n_points: usize, kind: PairKind, extent: f64) -> Result<Self, InputError> {
        crate::input::least(n_points, 2, Self::TOO_FEW)?;
        Ok(Self {
            n_points,
            kind,
            bounds: cluster_box(n_points, 3, extent)?,
        })
    }

    /// Lennard-Jones over `n_points`, with a domain scaled to the size.
    ///
    /// # Panics
    ///
    /// As [`Self::new`]. [`Self::try_lennard_jones`] returns an error.
    pub fn lennard_jones(n_points: usize) -> Self {
        Self::new(
            n_points,
            PairKind::LennardJones,
            Self::extent_for(n_points, PairKind::LennardJones),
        )
    }

    /// Checked form of [`Self::lennard_jones`].
    ///
    /// # Errors
    ///
    /// As [`Self::try_new`].
    pub fn try_lennard_jones(n_points: usize) -> Result<Self, InputError> {
        let kind = PairKind::LennardJones;
        Self::try_new(n_points, kind, Self::extent_for(n_points, kind))
    }

    /// Checked form of [`Self::morse`].
    ///
    /// # Errors
    ///
    /// As [`Self::try_new`].
    pub fn try_morse(n_points: usize, rho: f64) -> Result<Self, InputError> {
        let kind = PairKind::Morse { rho };
        Self::try_new(n_points, kind, Self::extent_for(n_points, kind))
    }

    /// Morse over `n_points` at range `rho`.
    ///
    /// # Panics
    ///
    /// As [`Self::new`]. [`Self::try_morse`] returns an error, also for a
    /// `rho` that is not finite and positive.
    pub fn morse(n_points: usize, rho: f64) -> Self {
        let kind = PairKind::Morse { rho };
        Self::new(n_points, kind, Self::extent_for(n_points, kind))
    }

    /// Morse global minima from the Cambridge Cluster Database, in units of
    /// the pair well depth.
    ///
    /// The bold entries of Doye and Wales' table
    /// (`jon/structures/Morse/tables.html`). The global minimum changes
    /// structure along a row: for 55 atoms it is 55A at `rho = 3`, the Mackay
    /// icosahedron 55B at 6 and 10, and 55C at 14, where 55D lies 0.1277
    /// above it. `rho` is matched to the nearest half.
    pub fn ccd_morse_minimum(n_points: usize, rho: f64) -> Option<f64> {
        Some(match ((rho * 2.0).round() as i64, n_points) {
            (6, 55) => -417.918562,
            (12, 38) => -157.477108,
            (12, 55) => -250.286609,
            (12, 75) => -351.472365,
            (20, 38) => -145.849817,
            (20, 55) => -225.814286,
            (20, 75) => -322.643558,
            (28, 38) => -144.321054,
            (28, 55) => -220.646208,
            (28, 75) => -318.407330,
            _ => return None,
        })
    }

    /// A domain that comfortably holds a compact cluster of this size.
    ///
    /// A close-packed cluster of `n` points has a radius of order
    /// `n^(1/3)` times the pair separation; four times that is loose enough
    /// that the bound is never the thing shaping the answer.
    fn extent_for(n_points: usize, kind: PairKind) -> f64 {
        4.0 * kind.r_min() * (n_points as f64).cbrt()
    }

    /// The pair form.
    pub fn kind(&self) -> PairKind {
        self.kind
    }

    /// Checked form of [`Self::value_and_gradient`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] when `x` has another length than the state.
    pub fn try_value_and_gradient(
        &self,
        x: ArrayView1<f64>,
    ) -> Result<(f64, Array1<f64>), InputError> {
        check_state("PairPotential", x.len(), 3 * self.n_points)?;
        Ok(self.value_and_gradient(x))
    }

    /// Energy and gradient in one pass.
    ///
    /// Fused because a cluster search spends its budget here: the pair loop is
    /// the same for both, so computing them separately doubles the cost of
    /// every relaxation step. A contiguous cluster uses the rgpot all-pairs
    /// kernel, which is that walk with no cutoff, when [`ClusterKernels`]
    /// are installed.
    ///
    /// # Panics
    ///
    /// When `x` has another length than `3 * n_points`.
    /// [`Self::try_value_and_gradient`] returns an error.
    pub fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let n = self.n_points;
        assert_eq!(
            x.len(),
            3 * n,
            "PairPotential expects {} coordinates, got {}",
            3 * n,
            x.len()
        );
        let mut e = 0.0;
        let mut g = Array1::zeros(x.len());
        if let Some(coordinates) = x.as_slice()
            && coordinates.len() == 3 * n
            && let Some(kernels) = cluster_kernels()
        {
            let mut energy = 0.0;
            let mut gradient = vec![0.0; 3 * n];
            // The slice is exactly 3n coordinates. The kernel writes one
            // energy and 3n force slots.
            match self.kind {
                PairKind::LennardJones => {
                    (kernels.cluster_lj)(coordinates, &mut energy, &mut gradient);
                }
                PairKind::Morse { rho } => {
                    (kernels.cambridge_morse)(coordinates, rho, &mut energy, &mut gradient);
                }
            }
            return (energy, Array1::from_vec(gradient));
        }
        for i in 0..n {
            for j in (i + 1)..n {
                let d = [
                    x[3 * i] - x[3 * j],
                    x[3 * i + 1] - x[3 * j + 1],
                    x[3 * i + 2] - x[3 * j + 2],
                ];
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if r2 <= 0.0 {
                    continue;
                }
                let (v, coef) = self.kind.pair(r2);
                e += v;
                for k in 0..3 {
                    g[3 * i + k] = coef.mul_add(d[k], g[3 * i + k]);
                    g[3 * j + k] = (-coef).mul_add(d[k], g[3 * j + k]);
                }
            }
        }
        (e, g)
    }
}

impl Objective<f64> for PairPotential {
    fn dim(&self) -> usize {
        3 * self.n_points
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        self.value_and_gradient(x).0
    }
}

impl Gradient<f64> for PairPotential {
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        self.value_and_gradient(x).1
    }

    fn dim(&self) -> usize {
        3 * self.n_points
    }
}

impl DifferentiableObjective<f64> for PairPotential {
    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        PairPotential::value_and_gradient(self, x)
    }
}

mod binary_lj;
mod gmin_tip4p;
mod gupta;
mod sutton_chen;
mod tip4p;
pub use binary_lj::BinaryLennardJones;
pub use gmin_tip4p::{
    C6 as GMIN_TIP4P_C6, C12 as GMIN_TIP4P_C12, COULOMB as GMIN_TIP4P_COULOMB, GminAngleAxisFile,
    GminTip4p, block_from_gmin_file, block_from_interleaved_gmin, energy_ohh, gmin_coords_text,
    gmin_water_geometry, interleaved_gmin_from_block, kj_per_kcal,
    reference_sites as gmin_tip4p_sites, rigid_from_ohh, try_block_from_interleaved_gmin,
    try_energy_ohh, try_interleaved_gmin_from_block, try_rigid_from_ohh,
};
pub use gupta::{COPPER_Z, GOLD_Z, Gupta, PLATINUM_Z};
pub use sutton_chen::{SuttonChen, SuttonChenFamily};
// The rigid orientation move composes through this name. The helper
// stays on the chart so that move and the potential share one Rodrigues
// product. A target that does not include the move still has to compile.
#[cfg_attr(not(test), allow(unused_imports))]
pub(crate) use tip4p::compose_rotation;
pub use tip4p::{
    COULOMB, EPSILON, HOH_DEG, Q_H, Q_M, R_OH, R_OM, SIGMA, Tip4pCluster, ccd_tip4p_minimum,
    fold_rotation_vectors, jorgensen_dimer, random_cluster as random_tip4p_cluster,
    wales_hodges_minimum,
};
pub(crate) use tip4p::{mat_vec, rotation_matrix, rotation_vector};

impl crate::pes_exploration::PesSurface for PairPotential {
    type Error = std::convert::Infallible;

    fn evaluate(&self, coordinates: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Self::Error> {
        Ok(self.value_and_gradient(coordinates))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morse_value_force_and_curvature_match_the_installed_kernel() {
        for rho in [3.0, 6.0, 10.0, 14.0] {
            let kind = PairKind::Morse { rho };
            for step in 1..=1024 {
                let r = f64::from(step) / 256.0;
                let r2 = r * r;
                let (energy, radial, curvature) = rgpot_pair::morse_unit(rho, r2);
                let (value, gradient) = kind.pair(r2);
                let (second, first) = kind.pair_curvature(r2);
                assert_eq!(
                    [value, gradient, second, first].map(f64::to_bits),
                    [energy, radial, curvature, radial].map(f64::to_bits),
                    "rho={rho}, r={r}"
                );
            }
        }
    }

    #[test]
    fn contiguous_pair_kernel_matches_the_ordered_reference_bit_for_bit() {
        fn reference(potential: &PairPotential, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
            let mut energy = 0.0;
            let mut gradient = Array1::zeros(x.len());
            for i in 0..potential.n_points {
                for j in (i + 1)..potential.n_points {
                    let d = [
                        x[3 * i] - x[3 * j],
                        x[3 * i + 1] - x[3 * j + 1],
                        x[3 * i + 2] - x[3 * j + 2],
                    ];
                    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if r2 <= 0.0 {
                        continue;
                    }
                    let (value, coefficient) = potential.kind.pair(r2);
                    energy += value;
                    for k in 0..3 {
                        gradient[3 * i + k] = coefficient.mul_add(d[k], gradient[3 * i + k]);
                        gradient[3 * j + k] = (-coefficient).mul_add(d[k], gradient[3 * j + k]);
                    }
                }
            }
            (energy, gradient)
        }

        let x = Array1::from_shape_fn(21, |index| {
            let point = index / 3;
            let axis = index % 3;
            ((point * 17 + axis * 11 + 3) as f64).sin() + point as f64 * 0.37
        });
        for potential in [
            PairPotential::lennard_jones(7),
            PairPotential::morse(7, 6.0),
        ] {
            let expected = reference(&potential, x.view());
            let observed = potential.value_and_gradient(x.view());
            assert_eq!(observed.0.to_bits(), expected.0.to_bits());
            for (actual, reference) in observed.1.iter().zip(expected.1.iter()) {
                assert_eq!(actual.to_bits(), reference.to_bits());
            }
        }
    }

    /// A coordinate that is not a number makes the energy not a number, as
    /// the ordered walk does. Skipping that pair would score a broken
    /// geometry as a finite energy.
    #[test]
    fn a_nan_coordinate_gives_a_nan_energy() {
        for potential in [
            PairPotential::lennard_jones(3),
            PairPotential::morse(3, 6.0),
        ] {
            let mut x = Array1::from(vec![0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.0, 1.1, 0.0]);
            x[4] = f64::NAN;
            let (energy, gradient) = potential.value_and_gradient(x.view());
            assert!(energy.is_nan(), "{:?} energy {energy}", potential.kind);
            assert!(gradient[3].is_nan());
        }
    }

    /// The database's 55-atom Morse structures relax to its table energies,
    /// each at the range where it is the global minimum.
    #[test]
    fn database_morse_minima_reproduce_the_table() {
        let relax = |text: &str, rho: f64| {
            let x: Array1<f64> = text
                .lines()
                .skip(1)
                .flat_map(str::split_whitespace)
                .map(|t| t.parse::<f64>().expect("coordinate"))
                .collect();
            assert_eq!(x.len(), 165);
            let p = PairPotential::morse(55, rho);
            let mut opt = crate::methods::warm_lbfgs::WarmLbfgs::default();
            opt.gtol = 1e-9;
            opt.minimize(x.view(), 20_000, |y| Some(p.value_and_gradient(y)))
                .0
        };
        let a = include_str!("../tests/fixtures/morse-55A.txt");
        let b = include_str!("../tests/fixtures/morse-55B.txt");
        let c = include_str!("../tests/fixtures/morse-55C.txt");
        for (text, rho) in [(a, 3.0), (b, 6.0), (b, 10.0), (c, 14.0)] {
            let e = relax(text, rho);
            let want = PairPotential::ccd_morse_minimum(55, rho).expect("table row");
            assert!((e - want).abs() < 1e-6, "rho {rho}: {e} against {want}");
        }
        let d = relax(include_str!("../tests/fixtures/morse-55D.txt"), 14.0);
        assert!((d + 220.518533).abs() < 1e-6, "55D at rho 14 is {d}");
    }

    /// Two points at the pair minimum: energy is minus the well depth and the
    /// force vanishes. Fixes depth, position and the sign of the derivative
    /// together, for both forms.
    #[test]
    fn a_pair_at_its_minimum_has_unit_depth_and_no_force() {
        for kind in [PairKind::LennardJones, PairKind::Morse { rho: 6.0 }] {
            let p = PairPotential::new(2, kind, 10.0);
            let r = kind.r_min();
            let x = Array1::from(vec![0.0, 0.0, 0.0, r, 0.0, 0.0]);
            let (e, g) = p.value_and_gradient(x.view());
            assert!((e + 1.0).abs() < 1e-9, "{kind:?} depth {e}");
            for v in g.iter() {
                assert!(v.abs() < 1e-7, "{kind:?} force {v} at the minimum");
            }
        }
    }

    /// The gradient against a central difference of the energy it
    /// differentiates, which is the part a published energy table cannot check.
    #[test]
    fn the_gradient_matches_a_finite_difference() {
        for kind in [PairKind::LennardJones, PairKind::Morse { rho: 10.0 }] {
            let n = 5;
            let p = PairPotential::new(n, kind, 10.0);
            let mut x = Array1::<f64>::zeros(3 * n);
            for i in 0..n {
                let a = i as f64 * 1.31;
                x[3 * i] = 1.15 * a.cos();
                x[3 * i + 1] = 1.15 * a.sin();
                x[3 * i + 2] = 0.37 * (i % 3) as f64;
            }
            let (_, g) = p.value_and_gradient(x.view());
            let h = 1e-6;
            for k in 0..(3 * n) {
                let mut plus = x.clone();
                let mut minus = x.clone();
                plus[k] += h;
                minus[k] -= h;
                let num = (p.eval(plus.view()) - p.eval(minus.view())) / (2.0 * h);
                assert!(
                    (g[k] - num).abs() < 1e-4 * (1.0 + num.abs()),
                    "{kind:?} coordinate {k}: analytic {} against numeric {num}",
                    g[k]
                );
            }
        }
    }

    /// The range parameter narrows the well without moving it or changing its
    /// depth, which is the property that makes Morse a family rather than one
    /// more potential.
    #[test]
    fn the_morse_range_narrows_the_well_without_moving_it() {
        let soft = PairPotential::morse(2, 3.0);
        let hard = PairPotential::morse(2, 14.0);
        let at_min = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        assert!((soft.eval(at_min.view()) + 1.0).abs() < 1e-9);
        assert!((hard.eval(at_min.view()) + 1.0).abs() < 1e-9);

        let far = Array1::from(vec![0.0, 0.0, 0.0, 1.4, 0.0, 0.0]);
        let e_soft = soft.eval(far.view());
        let e_hard = hard.eval(far.view());
        assert!(e_hard > e_soft, "short range should bind less at 1.4 r0");
        assert!(e_hard.abs() < 0.02, "at rho = 14 the pair is nearly free");
        let long = PairKind::Morse { rho: 6.0 }.second_neighbour_energy();
        let short = PairKind::Morse { rho: 14.0 }.second_neighbour_energy();
        assert!(long < -0.05, "rho = 6 still binds a second neighbour");
        assert!(short > -0.05, "rho = 14 does not");
    }

    /// The Morse second neighbour sits at √2, where the pair is
    /// `a (a - 2)` with `a = e^{rho (1 - √2)}`. Bound by a twentieth of the
    /// well up to `rho = ln(1 / (1 - √0.95)) / (√2 - 1) ≈ 8.875`.
    #[test]
    fn the_second_neighbour_gate_closes_near_rho_8_9() {
        let energy = |rho: f64| PairKind::Morse { rho }.second_neighbour_energy();
        assert!(energy(8.8) < -0.05);
        assert!(energy(8.95) > -0.05);
        assert!(
            (energy(0.0) + 1.0).abs() < 1e-15,
            "rho = 0 is flat at the well depth"
        );
        assert!(energy(f64::NAN).is_nan());
        assert!(
            !(energy(f64::NAN) < -0.05),
            "an unknown range leaves the gate shut"
        );
    }

    /// The gate on its own does not separate Lennard-Jones from long-ranged
    /// Morse: the presets leave [`Config::long_ranged`] off for it.
    ///
    /// [`Config::long_ranged`]: crate::methods::cluster_hopping::Config::long_ranged
    #[test]
    fn lennard_jones_binds_its_second_neighbour() {
        let lj = PairKind::LennardJones.second_neighbour_energy();
        assert!((lj + 0.234_375).abs() < 1e-12, "4 (1/256 - 1/16), got {lj}");
        assert!(lj < -0.05);
        assert!(!crate::methods::cluster_hopping::Config::recommended(38).long_ranged);
        assert!(!crate::methods::cluster_hopping::Config::for_cluster(38).long_ranged);
    }

    proptest::proptest! {
        #[test]
        fn a_longer_morse_range_binds_the_second_neighbour_harder(
            rho in 0.01f64..40.0,
            step in 0.0f64..10.0,
        ) {
            let near = PairKind::Morse { rho }.second_neighbour_energy();
            let far = PairKind::Morse { rho: rho + step }.second_neighbour_energy();
            proptest::prop_assert!(near <= far, "rho {} at {}, rho {} at {}", rho, near, rho + step, far);
            proptest::prop_assert!(near > -1.0 && near < 0.0);
        }
    }

    /// The length scale puts each pair minimum at the Lennard-Jones `2^(1/6)`
    /// in its own units, whatever the range.
    #[test]
    fn the_length_scale_maps_each_minimum_onto_the_lennard_jones_one() {
        assert_eq!(PairKind::LennardJones.length_scale(), 1.0);
        for rho in [3.0, 6.0, 10.0, 14.0] {
            let kind = PairKind::Morse { rho };
            let s = kind.length_scale();
            assert!((kind.r_min() / s - 2.0_f64.powf(1.0 / 6.0)).abs() < 1e-15);
            assert!((s - 0.890_898_718_140_339_3).abs() < 1e-15);
        }
    }

    /// Objective and Gradient have to agree with the fused routine, or a caller
    /// reaching through the traits gets different numbers from one reaching
    /// through the struct.
    #[test]
    fn the_trait_methods_agree_with_the_fused_one() {
        let p = PairPotential::lennard_jones(4);
        let x = Array1::from(vec![
            0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.55, 0.95, 0.0, 0.55, 0.32, 0.9,
        ]);
        let (e, g) = p.value_and_gradient(x.view());
        assert_eq!(e, p.eval(x.view()));
        assert_eq!(g, p.grad(x.view()));
        assert_eq!(Objective::dim(&p), 12);
        assert_eq!(Gradient::dim(&p), 12);
    }

    /// A half turn must come back on its own axis. The skew part of the
    /// matrix vanishes there, so a recovery that reads the axis from the skew
    /// part alone loses it.
    #[test]
    fn a_half_turn_about_y_keeps_its_axis() {
        let pi = std::f64::consts::PI;
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let composed = compose_rotation(identity, [0.0, pi, 0.0]);
        assert!(composed[0].abs() < 1e-8, "{composed:?}");
        assert!(composed[2].abs() < 1e-8, "{composed:?}");
        assert!(
            (composed[1].abs() - pi).abs() < 1e-8,
            "half turn about y came back as {composed:?}"
        );
    }

    /// The composed vector has to rotate a point the same way as applying
    /// the increment after the original rotation.
    #[test]
    fn composed_rotation_matches_the_matrix_product() {
        let omega = [0.35, -0.2, 0.55];
        let increment = super::tip4p::rotation_matrix([0.4, 0.15, -0.25]);
        let composed = compose_rotation(increment, omega);
        let point = [0.2, -0.7, 1.1];
        let expected = super::tip4p::mat_vec(
            increment,
            super::tip4p::mat_vec(super::tip4p::rotation_matrix(omega), point),
        );
        let got = super::tip4p::mat_vec(super::tip4p::rotation_matrix(composed), point);
        for (left, right) in got.iter().zip(expected.iter()) {
            assert!(
                (left - right).abs() < 1e-9,
                "composed {got:?} against product {expected:?}"
            );
        }
    }

    #[test]
    fn pair_potential_is_the_atomistic_pes_surface() {
        let p = PairPotential::lennard_jones(3);
        let x = Array1::from(vec![0.0, 0.0, 0.0, 1.1, 0.0, 0.0, 0.55, 0.95, 0.0]);
        let expected = p.value_and_gradient(x.view());
        let observed = crate::pes_exploration::PesSurface::evaluate(&p, x.view()).unwrap();

        assert_eq!(observed, expected);
    }
}
