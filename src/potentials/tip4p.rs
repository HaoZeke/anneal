//! Rigid Jorgensen TIP4P water as a cluster objective.
//!
//! Each molecule is a rigid body. The state is `6 n` coordinates, molecule
//! major: the `n` centres of mass, then an exponential-map rotation vector
//! `ω` for each molecule. `R(ω) = exp([ω]×)` via Rodrigues' formula. That
//! chart is a local diffeomorphism for `|ω| < 2π`, so the energy has a
//! gradient with respect to the rotation coordinates. A unit quaternion
//! would need a projected gradient on `S³`; the exponential map keeps the
//! dimension at six per molecule and matches the hopping chain's
//! three-coordinates-per-point layout on the translational half of the
//! state.
//!
//! Site geometry and parameters follow Jorgensen, Chandrasekhar, Madura,
//! Impey and Klein, *J. Chem. Phys.* **79**, 926 (1983). There is no cutoff:
//! every intermolecular pair contributes. Energy is in kJ/mol. The analytic
//! gradient is assembled from site forces and torques: the centre-of-mass
//! block is the total force, and `∂E/∂ω = J_l(ω)ᵀ Σ (R s) × (∂E/∂r)` with
//! the left Jacobian of the exponential map (spatial angular velocity).

use eindir_core::Objective;
use eindir_core::bounds::Bounds;
use eindir_core::gradient::{DifferentiableObjective, Gradient};
use ndarray::{Array1, ArrayView1};

use crate::error::InputError;
use crate::input::argument;

/// O–H bond length, angstrom.
pub const R_OH: f64 = 0.9572;
/// H–O–H angle, degrees.
pub const HOH_DEG: f64 = 104.52;
/// Dummy-site distance from oxygen along the HOH bisector, angstrom.
pub const R_OM: f64 = 0.15;
/// Hydrogen charge, elementary charges.
pub const Q_H: f64 = 0.52;
/// M-site charge, elementary charges.
pub const Q_M: f64 = -1.04;
/// Oxygen Lennard-Jones well depth, kJ/mol.
///
/// Jorgensen et al. give the oxygen pair as `A = 600e3` kcal/mol Å^12 and
/// `C = 610` kcal/mol Å^6. The kcal-to-kJ factor converts them to GMIN's
/// `C12` and `C6`.
/// The well depth is `C6² / 4 C12`. A rounded 0.6485 would leave every
/// cluster minimum about 1.3e-3 kJ/mol per molecule above the database
/// energies.
pub const EPSILON: f64 =
    super::gmin_tip4p::C6 * super::gmin_tip4p::C6 / (4.0 * super::gmin_tip4p::C12);
/// Oxygen Lennard-Jones diameter, `(C12 / C6)^(1/6)`, angstrom.
pub const SIGMA: f64 = 3.153_577_941_976_495;
/// Coulomb constant, kJ/mol Å e⁻², the value GMIN computes TIP4P with.
pub const COULOMB: f64 = super::gmin_tip4p::COULOMB;
/// Oxygen mass used to place the centre of mass, u.
const MASS_O: f64 = 15.9994;
/// Hydrogen mass used to place the centre of mass, u.
const MASS_H: f64 = 1.008;

/// Putative TIP4P global minima in kJ/mol for 2 to 21 molecules.
///
/// `scripts/tip4p_ccd_table.py` reads the Energy line of each Cambridge
/// structure file and writes `data/tip4p_ccd.csv`. Wales and Hodges,
/// *Chem. Phys. Lett.* **286**, 65
/// (1998). These are the energies this potential reproduces at the database
/// coordinates.
pub fn ccd_tip4p_minimum(n_molecules: usize) -> Option<f64> {
    for line in include_str!("../../data/tip4p_ccd.csv").lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('n') {
            continue;
        }
        let mut cols = line.split(',');
        let n: usize = cols.next()?.parse().ok()?;
        if n == n_molecules {
            return cols.next()?.parse().ok();
        }
    }
    None
}

/// Wales and Hodges, *Chem. Phys. Lett.* **286**, 65 (1998), putative
/// TIP4P global minima in kJ/mol, as [`ccd_tip4p_minimum`] gives them.
///
/// The paper's two-decimal values put the 8, 12, 20 and 21 minima 1.68e-3,
/// 1.76e-3, 1.25e-3 and 2.57e-3 kJ/mol below the database energies, up to
/// 2.57e-3 at N = 21, so a hit test against them is not a test against the
/// database. The 15-molecule minimum was missing.
pub fn wales_hodges_minimum(n_molecules: usize) -> Option<f64> {
    ccd_tip4p_minimum(n_molecules)
}

/// Rigid TIP4P cluster of `n_molecules` waters.
#[derive(Debug, Clone)]
pub struct Tip4pCluster {
    /// Waters in the cluster.
    pub n_molecules: usize,
    bounds: Bounds<f64>,
    /// Body-frame site positions relative to the centre of mass: O, H, H, M.
    body: [[f64; 3]; 4],
}

const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[derive(Clone, Copy)]
struct PlacedMolecule {
    sites: [[f64; 3]; 4],
    rotation: [[f64; 3]; 3],
    jacobian_t: [[f64; 3]; 3],
}

const LABEL: &str = "Tip4pCluster";

impl Tip4pCluster {
    /// A cluster of `n_molecules` rigid TIP4P waters.
    ///
    /// # Panics
    ///
    /// On fewer than two molecules and on more than the allocator can hold.
    /// [`Self::try_new`] returns an error.
    pub fn new(n_molecules: usize) -> Self {
        super::built(Self::try_new(n_molecules))
    }

    /// Checked form of [`Self::new`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] for fewer than two molecules and
    /// [`InputError::Memory`] for more than the allocator can hold.
    pub fn try_new(n_molecules: usize) -> Result<Self, InputError> {
        crate::input::least(
            n_molecules,
            2,
            "a TIP4P cluster needs at least two molecules",
        )?;
        let extent = 4.0 * SIGMA * rgsafemath_core::cbrt_certified(n_molecules as f64);
        Ok(Self {
            n_molecules,
            bounds: super::cluster_box(n_molecules, 6, extent)?,
            body: body_sites(),
        })
    }

    /// Coordinate dimension: three centre-of-mass and three rotation numbers
    /// per molecule.
    pub fn dim_coords(&self) -> usize {
        6 * self.n_molecules
    }

    /// O-H-H geometry in the objective's center-of-mass rotation chart.
    pub fn rigid_geometry(&self) -> crate::rigid_body::RigidBodyGeometry {
        crate::rigid_body::RigidBodyGeometry::new_bonded(
            self.body[..3].to_vec(),
            vec![8, 1, 1],
            vec![[0, 1], [0, 2]],
        )
        .unwrap_or_else(|err| panic!("water has finite O-H-H geometry: {err}"))
    }

    /// Fold every rotation vector into the ball of radius `π`.
    ///
    /// `R(ω)` is `2π`-periodic along a ray. Keeping the chart in the
    /// principal ball keeps the right Jacobian away from the singularities
    /// at `|ω| = 2π k`.
    ///
    /// # Panics
    ///
    /// When `x` is shorter than the state. [`Self::try_fold_rotations`]
    /// returns an error.
    pub fn fold_rotations(&self, x: &mut [f64]) {
        fold_rotation_vectors(self.n_molecules, x);
    }

    /// Checked form of [`Self::fold_rotations`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] when `x` has another length than the state.
    pub fn try_fold_rotations(&self, x: &mut [f64]) -> Result<(), InputError> {
        super::check_state(LABEL, x.len(), self.dim_coords())?;
        self.fold_rotations(x);
        Ok(())
    }

    /// Checked form of [`Self::molecule_sites`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] when `x` has another length than the state
    /// and when there is no molecule `i`.
    pub fn try_molecule_sites(
        &self,
        x: ArrayView1<f64>,
        i: usize,
    ) -> Result<[[f64; 3]; 4], InputError> {
        super::check_state(LABEL, x.len(), self.dim_coords())?;
        if i >= self.n_molecules {
            return Err(argument(format!(
                "molecule index {i} out of range for {} molecules",
                self.n_molecules
            )));
        }
        Ok(self.molecule_sites(x, i))
    }

    /// Lab-frame sites for molecule `i`: O, H, H, M.
    ///
    /// # Panics
    ///
    /// When there is no molecule `i` or `x` is too short to hold it.
    /// [`Self::try_molecule_sites`] returns an error.
    pub fn molecule_sites(&self, x: ArrayView1<f64>, i: usize) -> [[f64; 3]; 4] {
        let n = self.n_molecules;
        let com = [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
        let w = [x[3 * n + 3 * i], x[3 * n + 3 * i + 1], x[3 * n + 3 * i + 2]];
        let rot = rotation_matrix(w);
        let mut sites = [[0.0; 3]; 4];
        for (s, body) in sites.iter_mut().zip(self.body.iter()) {
            let p = mat_vec(rot, *body);
            *s = [com[0] + p[0], com[1] + p[1], com[2] + p[2]];
        }
        sites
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
        super::check_state(LABEL, x.len(), self.dim_coords())?;
        Ok(self.value_and_gradient(x))
    }

    /// Energy and rigid-body gradient in one pass.
    ///
    /// # Panics
    ///
    /// When `x` has another length than `6 * n_molecules`.
    /// [`Self::try_value_and_gradient`] returns an error.
    pub fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let n = self.n_molecules;
        assert_eq!(x.len(), 6 * n, "TIP4P state is 6 coordinates per molecule");
        let mut placed = vec![
            PlacedMolecule {
                sites: [[0.0; 3]; 4],
                rotation: IDENTITY,
                jacobian_t: IDENTITY,
            };
            n
        ];
        for i in 0..n {
            let com = [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
            let w = [x[3 * n + 3 * i], x[3 * n + 3 * i + 1], x[3 * n + 3 * i + 2]];
            let (rotation, jacobian_t) = rotation_and_left_jacobian_t(w);
            placed[i].rotation = rotation;
            placed[i].jacobian_t = jacobian_t;
            for (s, body) in placed[i].sites.iter_mut().zip(self.body.iter()) {
                let p = mat_vec(rotation, *body);
                *s = [com[0] + p[0], com[1] + p[1], com[2] + p[2]];
            }
        }

        let mut energy = 0.0;
        let mut force = vec![[[0.0; 3]; 4]; n];
        let charges = [0.0, Q_H, Q_H, Q_M];
        for i in 0..n {
            for j in (i + 1)..n {
                let d = [
                    placed[i].sites[0][0] - placed[j].sites[0][0],
                    placed[i].sites[0][1] - placed[j].sites[0][1],
                    placed[i].sites[0][2] - placed[j].sites[0][2],
                ];
                let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if r2 > 0.0 {
                    let inv2 = SIGMA * SIGMA / r2;
                    let inv6 = inv2 * inv2 * inv2;
                    let inv12 = inv6 * inv6;
                    energy += 4.0 * EPSILON * (inv12 - inv6);
                    let coef = -24.0 * EPSILON / r2 * (2.0 * inv12 - inv6);
                    for k in 0..3 {
                        force[i][0][k] += coef * d[k];
                        force[j][0][k] -= coef * d[k];
                    }
                }
                for a in 1..4 {
                    for b in 1..4 {
                        let d = [
                            placed[i].sites[a][0] - placed[j].sites[b][0],
                            placed[i].sites[a][1] - placed[j].sites[b][1],
                            placed[i].sites[a][2] - placed[j].sites[b][2],
                        ];
                        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                        if r2 <= 0.0 {
                            continue;
                        }
                        let r = r2.sqrt();
                        let qq = COULOMB * charges[a] * charges[b];
                        energy += qq / r;
                        let coef = -qq / (r2 * r);
                        for k in 0..3 {
                            force[i][a][k] += coef * d[k];
                            force[j][b][k] -= coef * d[k];
                        }
                    }
                }
            }
        }

        let mut g = Array1::zeros(6 * n);
        for i in 0..n {
            let mut torque = [0.0; 3];
            for a in 0..4 {
                for k in 0..3 {
                    g[3 * i + k] += force[i][a][k];
                }
                let rel = mat_vec(placed[i].rotation, self.body[a]);
                let t = cross(rel, force[i][a]);
                for k in 0..3 {
                    torque[k] += t[k];
                }
            }
            let gw = mat_vec(placed[i].jacobian_t, torque);
            for k in 0..3 {
                g[3 * n + 3 * i + k] = gw[k];
            }
        }
        (energy, g)
    }
}

impl Objective<f64> for Tip4pCluster {
    fn dim(&self) -> usize {
        self.dim_coords()
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        self.value_and_gradient(x).0
    }
}

impl Gradient<f64> for Tip4pCluster {
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        self.value_and_gradient(x).1
    }

    fn dim(&self) -> usize {
        self.dim_coords()
    }
}

impl DifferentiableObjective<f64> for Tip4pCluster {
    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        Tip4pCluster::value_and_gradient(self, x)
    }
}

impl crate::pes_exploration::PesSurface for Tip4pCluster {
    type Error = std::convert::Infallible;

    fn evaluate(&self, coordinates: ArrayView1<f64>) -> Result<(f64, Array1<f64>), Self::Error> {
        Ok(self.value_and_gradient(coordinates))
    }
}

/// Random compact cluster: centres of mass at liquid-like density, random
/// orientations in the principal rotation ball.
pub fn random_cluster<R: rand::Rng + ?Sized>(n_molecules: usize, rng: &mut R) -> Array1<f64> {
    let radius = 1.35 * 2.75 * rgsafemath_core::cbrt_certified(n_molecules as f64);
    let min_sep = 2.70;
    let mut coms: Vec<[f64; 3]> = Vec::with_capacity(n_molecules);
    let mut tries = 0;
    while coms.len() < n_molecules && tries < 40_000 {
        tries += 1;
        let mut v = [0.0; 3];
        let mut norm = 0.0;
        for k in 0..3 {
            let u1: f64 = rng.random::<f64>().max(1e-12);
            let u2: f64 = rng.random::<f64>();
            v[k] = (-2.0 * rgsafemath_core::ln_certified(u1)).sqrt()
                * rgsafemath_core::cos_certified(std::f64::consts::TAU * u2);
            norm += v[k] * v[k];
        }
        let norm = norm.sqrt().max(1e-12);
        let r = radius * rgsafemath_core::cbrt_certified(rng.random::<f64>());
        let p = [v[0] / norm * r, v[1] / norm * r, v[2] / norm * r];
        if coms.iter().all(|q| {
            let d0 = p[0] - q[0];
            let d1 = p[1] - q[1];
            let d2 = p[2] - q[2];
            (d0 * d0 + d1 * d1 + d2 * d2).sqrt() >= min_sep
        }) {
            coms.push(p);
        }
    }
    assert_eq!(
        coms.len(),
        n_molecules,
        "could not place {n_molecules} waters without overlap"
    );
    let pot = Tip4pCluster::new(n_molecules.max(2));
    let mut x = Array1::zeros(6 * n_molecules);
    for (i, p) in coms.iter().enumerate() {
        for k in 0..3 {
            x[3 * i + k] = p[k];
        }
        let outward = {
            let nrm = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            if nrm > 1e-8 {
                [p[0] / nrm, p[1] / nrm, p[2] / nrm]
            } else {
                [0.0, 0.0, 1.0]
            }
        };
        let body = body_sites();
        let bisector = [body[3][0], body[3][1], body[3][2]];
        let aligned = rotation_taking(bisector, outward);
        let mut best_w = rotation_vector(aligned);
        let mut best_sep = 0.0_f64;
        for trial in 0..8 {
            let w = if trial == 0 {
                best_w
            } else {
                [
                    rng.random_range(-std::f64::consts::PI..std::f64::consts::PI),
                    rng.random_range(-std::f64::consts::PI..std::f64::consts::PI),
                    rng.random_range(-std::f64::consts::PI..std::f64::consts::PI),
                ]
            };
            for k in 0..3 {
                x[3 * n_molecules + 3 * i + k] = w[k];
            }
            let sep = min_new_site_separation(&pot, x.view(), i);
            if sep > best_sep {
                best_sep = sep;
                best_w = w;
            }
        }
        for k in 0..3 {
            x[3 * n_molecules + 3 * i + k] = best_w[k];
        }
    }
    if let Some(slice) = x.as_slice_mut() {
        fold_rotation_vectors(n_molecules, slice);
    } else {
        let mut owned = x.to_vec();
        fold_rotation_vectors(n_molecules, &mut owned);
        x.assign(&Array1::from(owned));
    }
    x
}

fn min_new_site_separation(pot: &Tip4pCluster, x: ArrayView1<f64>, i: usize) -> f64 {
    let sites_i = pot.molecule_sites(x, i);
    let mut best = f64::INFINITY;
    for j in 0..i {
        let sites_j = pot.molecule_sites(x, j);
        for a in 0..4 {
            for b in 0..4 {
                let d0 = sites_i[a][0] - sites_j[b][0];
                let d1 = sites_i[a][1] - sites_j[b][1];
                let d2 = sites_i[a][2] - sites_j[b][2];
                best = best.min((d0 * d0 + d1 * d1 + d2 * d2).sqrt());
            }
        }
    }
    if best.is_infinite() { 1.0 } else { best }
}

/// Fold each exponential-map rotation vector into the ball of radius `π`.
///
/// # Panics
///
/// When `x` is shorter than `6 * n_molecules`.
/// [`Tip4pCluster::try_fold_rotations`] returns an error.
pub fn fold_rotation_vectors(n_molecules: usize, x: &mut [f64]) {
    fold_rotations(n_molecules, x);
}

/// Jorgensen linear dimer: donor O at the origin, acceptor O on `+z` at
/// 2.75 Å, acceptor plane perpendicular to the donor plane, bisector
/// tilted 46° from the O-O axis (Cs, Jorgensen Table II).
pub fn jorgensen_dimer() -> Array1<f64> {
    let body = body_sites();
    let oh = [
        body[1][0] - body[0][0],
        body[1][1] - body[0][1],
        body[1][2] - body[0][2],
    ];
    let donor_r = rotation_taking(oh, [0.0, 0.0, 1.0]);
    let donor_w = rotation_vector(donor_r);
    let donor_o = mat_vec(donor_r, body[0]);
    let donor_com = [-donor_o[0], -donor_o[1], -donor_o[2]];

    let tilt = 46.0_f64.to_radians();
    let acc_r = mat_mul(
        rotation_matrix([0.0, 0.0, std::f64::consts::FRAC_PI_2]),
        rotation_matrix([tilt, 0.0, 0.0]),
    );
    let acc_o = mat_vec(acc_r, body[0]);
    let acc_com = [-acc_o[0], -acc_o[1], 2.75 - acc_o[2]];
    let acc_w = rotation_vector(acc_r);

    let mut x = Array1::zeros(12);
    for k in 0..3 {
        x[k] = donor_com[k];
        x[3 + k] = acc_com[k];
        x[6 + k] = donor_w[k];
        x[9 + k] = acc_w[k];
    }
    x
}

fn body_sites() -> [[f64; 3]; 4] {
    let half = (HOH_DEG * 0.5).to_radians();
    let (s, c) = rgsafemath_core::sincos_certified(half);
    let h1 = [R_OH * s, 0.0, R_OH * c];
    let h2 = [-R_OH * s, 0.0, R_OH * c];
    let m = [0.0, 0.0, R_OM];
    let o = [0.0, 0.0, 0.0];
    let mass = MASS_O + 2.0 * MASS_H;
    let com_z = 2.0 * MASS_H * h1[2] / mass;
    [
        [o[0], o[1], o[2] - com_z],
        [h1[0], h1[1], h1[2] - com_z],
        [h2[0], h2[1], h2[2] - com_z],
        [m[0], m[1], m[2] - com_z],
    ]
}

/// Fold each rotation vector into the ball of radius `π`.
///
/// A vector of length `θ` turns by `θ` about its axis, so `θ - 2πk` about
/// the same axis is the same rotation. The fewest turns that bring the
/// length to `π` or under are taken at once. Taking them one at a time
/// never ended for a length that is not finite, and for a length beyond
/// 2^53 turns one more turn changed nothing. A vector that is not finite
/// has no rotation to fold and is left as it is; the caller refuses it.
fn fold_rotations(n: usize, x: &mut [f64]) {
    for i in 0..n {
        let b = 3 * n + 3 * i;
        let w = [x[b], x[b + 1], x[b + 2]];
        let theta =
            rgsafemath_core::hypot_certified(rgsafemath_core::hypot_certified(w[0], w[1]), w[2]);
        if !theta.is_finite() || theta <= std::f64::consts::PI {
            continue;
        }
        let turns = ((theta - std::f64::consts::PI) / std::f64::consts::TAU).ceil();
        let scale = 1.0 - turns * std::f64::consts::TAU / theta;
        x[b] = w[0] * scale;
        x[b + 1] = w[1] * scale;
        x[b + 2] = w[2] * scale;
    }
}

fn hat(w: [f64; 3]) -> [[f64; 3]; 3] {
    [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]]
}

fn mat_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

fn mat_add(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][j] + b[i][j];
        }
    }
    c
}

fn mat_scale(s: f64, a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = s * a[i][j];
        }
    }
    c
}

pub(crate) fn mat_vec(a: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

fn mat_transpose(a: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn rotation_and_left_jacobian_t(w: [f64; 3]) -> ([[f64; 3]; 3], [[f64; 3]; 3]) {
    let theta2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    if theta2 < 1e-16 {
        return (IDENTITY, IDENTITY);
    }
    let theta = theta2.sqrt();
    let k = hat(w);
    let k2 = mat_mul(k, k);
    let (sin, cos) = rgsafemath_core::sincos_certified(theta);
    let rotation_slope = if theta < 1e-4 {
        1.0 - theta2 / 6.0
    } else {
        sin / theta
    };
    let jacobian_slope = if theta < 1e-4 {
        0.5 - theta2 / 24.0
    } else {
        (1.0 - cos) / theta2
    };
    let jacobian_curvature = if theta < 1e-4 {
        1.0 / 6.0 - theta2 / 120.0
    } else {
        (theta - sin) / (theta2 * theta)
    };
    let rotation = mat_add(
        IDENTITY,
        mat_add(mat_scale(rotation_slope, k), mat_scale(jacobian_slope, k2)),
    );
    let jacobian = mat_add(
        IDENTITY,
        mat_add(
            mat_scale(jacobian_slope, k),
            mat_scale(jacobian_curvature, k2),
        ),
    );
    (rotation, mat_transpose(jacobian))
}

pub(crate) fn rotation_matrix(w: [f64; 3]) -> [[f64; 3]; 3] {
    let theta2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    if theta2 < 1e-16 {
        return IDENTITY;
    }
    let theta = theta2.sqrt();
    let k = hat(w);
    let k2 = mat_mul(k, k);
    let (sin, cos) = rgsafemath_core::sincos_certified(theta);
    let a = if theta < 1e-4 {
        1.0 - theta2 / 6.0
    } else {
        sin / theta
    };
    let b = if theta < 1e-4 {
        0.5 - theta2 / 24.0
    } else {
        (1.0 - cos) / theta2
    };
    mat_add(IDENTITY, mat_add(mat_scale(a, k), mat_scale(b, k2)))
}

/// Left Jacobian transpose of the exponential map.
///
/// `dR = [J_l(ω) dω]× R`, so the spatial torque `τ = Σ (R s) × (∂E/∂r)`
/// pulls back as `∂E/∂ω = J_lᵀ τ`.
pub(crate) fn left_jacobian_t(w: [f64; 3]) -> [[f64; 3]; 3] {
    let theta2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    if theta2 < 1e-16 {
        return IDENTITY;
    }
    let theta = theta2.sqrt();
    let k = hat(w);
    let k2 = mat_mul(k, k);
    let (sin, cos) = rgsafemath_core::sincos_certified(theta);
    let alpha = if theta < 1e-4 {
        0.5 - theta2 / 24.0
    } else {
        (1.0 - cos) / theta2
    };
    let beta = if theta < 1e-4 {
        1.0 / 6.0 - theta2 / 120.0
    } else {
        (theta - sin) / (theta2 * theta)
    };
    // J_l = I + α [ω]× + β [ω]×²
    let jl = mat_add(IDENTITY, mat_add(mat_scale(alpha, k), mat_scale(beta, k2)));
    mat_transpose(jl)
}

fn rotation_taking(from: [f64; 3], to: [f64; 3]) -> [[f64; 3]; 3] {
    let nf = (from[0] * from[0] + from[1] * from[1] + from[2] * from[2])
        .sqrt()
        .max(1e-15);
    let nt = (to[0] * to[0] + to[1] * to[1] + to[2] * to[2])
        .sqrt()
        .max(1e-15);
    let a = [from[0] / nf, from[1] / nf, from[2] / nf];
    let b = [to[0] / nt, to[1] / nt, to[2] / nt];
    let c = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    if c > 1.0 - 1e-14 {
        return IDENTITY;
    }
    if c < -1.0 + 1e-14 {
        let mut axis = cross(a, [1.0, 0.0, 0.0]);
        let n2 = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
        if n2 < 1e-12 {
            axis = cross(a, [0.0, 1.0, 0.0]);
        }
        let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        return rotation_matrix([
            axis[0] / n * std::f64::consts::PI,
            axis[1] / n * std::f64::consts::PI,
            axis[2] / n * std::f64::consts::PI,
        ]);
    }
    let v = cross(a, b);
    let k = hat(v);
    let k2 = mat_mul(k, k);
    mat_add(IDENTITY, mat_add(k, mat_scale(1.0 / (1.0 + c), k2)))
}

/// Left-multiply `omega`'s rotation by `increment` and return the composed vector.
///
/// A rigid orientation step calls this so the hop and the potential share
/// one Rodrigues product.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn compose_rotation(increment: [[f64; 3]; 3], omega: [f64; 3]) -> [f64; 3] {
    rotation_vector(mat_mul(increment, rotation_matrix(omega)))
}

pub(crate) fn rotation_vector(r: [[f64; 3]; 3]) -> [f64; 3] {
    let tr = r[0][0] + r[1][1] + r[2][2];
    let cos = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0);
    let theta = rgsafemath_core::acos_certified(cos);
    if theta < 1e-12 {
        return [0.0, 0.0, 0.0];
    }
    // Near a half turn the skew part of R vanishes, so the axis is read
    // from n n^T = (R + I) / 2 instead of from R - R^T.
    if theta > std::f64::consts::PI - 1e-6 {
        let mut axis = [
            (r[0][0] + 1.0).max(0.0).sqrt(),
            (r[1][1] + 1.0).max(0.0).sqrt(),
            (r[2][2] + 1.0).max(0.0).sqrt(),
        ];
        let dominant = if axis[0] >= axis[1] && axis[0] >= axis[2] {
            0
        } else if axis[1] >= axis[2] {
            1
        } else {
            2
        };
        if dominant == 0 {
            axis[1] = axis[1].copysign(r[0][1]);
            axis[2] = axis[2].copysign(r[0][2]);
        } else if dominant == 1 {
            axis[0] = axis[0].copysign(r[1][0]);
            axis[2] = axis[2].copysign(r[1][2]);
        } else {
            axis[0] = axis[0].copysign(r[2][0]);
            axis[1] = axis[1].copysign(r[2][1]);
        }
        let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2])
            .sqrt()
            .max(1e-15);
        return [
            axis[0] / norm * theta,
            axis[1] / norm * theta,
            axis[2] / norm * theta,
        ];
    }
    let s = 2.0 * rgsafemath_core::sin_certified(theta);
    [
        (r[2][1] - r[1][2]) / s * theta,
        (r[0][2] - r[2][0]) / s * theta,
        (r[1][0] - r[0][1]) / s * theta,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bias::BasinBias;
    use crate::methods::cluster_hopping::{ClusterFingerprint, Config, Ledger, run_with_bias};
    use crate::methods::warm_lbfgs::WarmLbfgs;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    /// The fold once subtracted a turn at a time. An angle that is not
    /// finite never reached the ball, and one beyond 2^53 turns did not
    /// move when a turn was subtracted, so either spun forever.
    fn folds_within(seconds: u64, w: [f64; 3]) -> Option<Vec<f64>> {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut x = vec![0.0; 6];
            x[3..6].copy_from_slice(&w);
            fold_rotation_vectors(1, &mut x);
            let _ = tx.send(x);
        });
        rx.recv_timeout(std::time::Duration::from_secs(seconds))
            .ok()
    }

    #[test]
    fn folding_an_angle_that_cannot_be_folded_returns() {
        for w in [
            [f64::NAN, 0.0, 0.0],
            [0.0, f64::INFINITY, 0.0],
            [0.0, 0.0, f64::NEG_INFINITY],
            [1.0e300, 0.0, 0.0],
            [1.0e17, 1.0e17, 0.0],
            [1.0e12, 0.0, 0.0],
        ] {
            let folded =
                folds_within(10, w).unwrap_or_else(|| panic!("fold of {w:?} did not return"));
            let theta = folded[3..6].iter().map(|v| v * v).sum::<f64>().sqrt();
            if w.iter().all(|v| v.is_finite()) {
                assert!(theta <= std::f64::consts::PI + 1.0e-9, "{w:?} -> {theta}");
            } else {
                assert!(
                    folded[3..6].iter().any(|v| !v.is_finite()),
                    "a non-finite rotation is reported as it came: {folded:?}"
                );
            }
        }
    }

    #[test]
    fn folding_keeps_the_rotation_it_was_given() {
        let reference = |mut w: [f64; 3]| {
            loop {
                let theta = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
                if theta <= std::f64::consts::PI || theta == 0.0 {
                    return w;
                }
                let scale = 1.0 - 2.0 * std::f64::consts::PI / theta;
                w = [w[0] * scale, w[1] * scale, w[2] * scale];
            }
        };
        for w in [
            [0.1, 0.2, 0.3],
            [3.0, 0.2, 0.1],
            [4.0, -1.0, 2.0],
            [0.0, 7.0, 0.0],
            [12.0, 5.0, -9.0],
            [-30.0, 11.0, 4.0],
        ] {
            let folded = folds_within(10, w).expect("returns");
            let expected = reference(w);
            for k in 0..3 {
                assert!(
                    (folded[3 + k] - expected[k]).abs() < 1.0e-12,
                    "{w:?}: {folded:?} vs {expected:?}"
                );
            }
        }
    }

    #[test]
    fn fused_rotation_and_jacobian_are_bit_identical() {
        for w in [
            [0.0, 0.0, 0.0],
            [1.0e-7, -2.0e-7, 3.0e-7],
            [1.0e-3, -2.0e-3, 3.0e-3],
            [0.31, -0.47, 0.83],
            [2.7, -0.2, 0.1],
        ] {
            let expected_rotation = rotation_matrix(w);
            let expected_jacobian = left_jacobian_t(w);
            let (rotation, jacobian) = rotation_and_left_jacobian_t(w);
            for row in 0..3 {
                for column in 0..3 {
                    assert_eq!(
                        rotation[row][column].to_bits(),
                        expected_rotation[row][column].to_bits()
                    );
                    assert_eq!(
                        jacobian[row][column].to_bits(),
                        expected_jacobian[row][column].to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn the_jorgensen_dimer_sits_near_minus_twenty_six() {
        let pot = Tip4pCluster::new(2);
        let x = jorgensen_dimer();
        let e = pot.eval(x.view());
        assert!(
            (e + 26.07).abs() < 0.15,
            "TIP4P dimer at the linear Jorgensen geometry is {e} kJ/mol, expected near -26.08"
        );
    }

    #[test]
    fn the_rigid_body_gradient_matches_a_finite_difference() {
        let pot = Tip4pCluster::new(3);
        let mut x = Array1::<f64>::zeros(18);
        let places = [[0.0, 0.0, 0.0], [2.85, 0.15, 0.05], [1.35, 2.55, -0.20]];
        for i in 0..3 {
            for k in 0..3 {
                x[3 * i + k] = places[i][k];
            }
            x[9 + 3 * i] = 0.31 * (i as f64 + 1.0);
            x[9 + 3 * i + 1] = -0.17 * (i as f64 + 0.4);
            x[9 + 3 * i + 2] = 0.22 * (i as f64 - 0.6);
        }
        let (_, g) = pot.value_and_gradient(x.view());
        let h = 1e-6;
        for k in 0..18 {
            let mut plus = x.clone();
            let mut minus = x.clone();
            plus[k] += h;
            minus[k] -= h;
            let num = (pot.eval(plus.view()) - pot.eval(minus.view())) / (2.0 * h);
            let denom = 1.0 + num.abs();
            let rel = (g[k] - num).abs() / denom;
            assert!(
                rel < 1e-6,
                "coordinate {k}: analytic {} against numeric {num}, relative {rel}",
                g[k]
            );
        }
    }

    #[test]
    fn the_energy_is_the_gmin_parameter_set() {
        // GminTip4p reproduces the database minima; see its fixture test.
        let mut rng = StdRng::seed_from_u64(9);
        for n in [2usize, 6, 15] {
            let pot = Tip4pCluster::new(n);
            let x = random_cluster(n, &mut rng);
            let mut ohh = Vec::with_capacity(9 * n);
            for i in 0..n {
                for site in &pot.molecule_sites(x.view(), i)[..3] {
                    ohh.extend_from_slice(site);
                }
            }
            let e = pot.eval(x.view());
            let gmin = crate::potentials::energy_ohh(&ohh);
            assert!(
                (e - gmin).abs() < 1e-9 * (1.0 + gmin.abs()),
                "{n} waters: {e} against the GMIN set {gmin}"
            );
        }
    }

    #[test]
    fn the_reference_table_is_the_database_header() {
        for (text, n) in [
            (include_str!("../../tests/fixtures/tip4p-10.xyz"), 10),
            (include_str!("../../tests/fixtures/tip4p-15.xyz"), 15),
            (include_str!("../../tests/fixtures/tip4p-20.xyz"), 20),
        ] {
            let header: f64 = text
                .lines()
                .nth(1)
                .and_then(|l| l.split('=').nth(1))
                .and_then(|v| v.split_whitespace().next())
                .and_then(|v| v.parse().ok())
                .expect("energy line");
            assert_eq!(ccd_tip4p_minimum(n), Some(header));
        }
        assert!((2..=21).all(|n| ccd_tip4p_minimum(n).is_some()));
        assert_eq!(ccd_tip4p_minimum(22), None);
    }

    #[test]
    fn the_trait_methods_agree_with_the_fused_one() {
        let pot = Tip4pCluster::new(2);
        let x = jorgensen_dimer();
        let (e, g) = pot.value_and_gradient(x.view());
        assert_eq!(e, pot.eval(x.view()));
        assert_eq!(g, pot.grad(x.view()));
        assert_eq!(Objective::dim(&pot), 12);
        assert_eq!(Gradient::dim(&pot), 12);
    }

    #[test]
    fn the_hexamer_search_reaches_the_wales_hodges_minimum() {
        let pot = Tip4pCluster::new(6);
        let cfg = Config::for_tip4p(6);
        let target = wales_hodges_minimum(6).expect("hexamer table");
        let mut hits = 0usize;
        let mut bests = [f64::INFINITY; 4];
        for seed in 0u64..4 {
            let mut rng = StdRng::seed_from_u64(seed.wrapping_mul(0x9E3779B97F4A7C15) + 3);
            let start = random_cluster(6, &mut rng);
            let mut ledger = Ledger::new(40_000);
            let mut opt = WarmLbfgs::default();
            let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, iters: usize| {
                opt.forget();
                let (f, mut xr, _) = opt.minimize(x, iters, |v| {
                    if !led.charge() {
                        return None;
                    }
                    Some(pot.value_and_gradient(v))
                });
                pot.fold_rotations(xr.as_slice_mut().expect("contiguous"));
                (f, xr)
            };
            let mut bias = BasinBias::new(
                ClusterFingerprint::of_config(&cfg, &start),
                cfg.merge_radius,
                cfg.bias_height,
                cfg.bias_gamma,
            );
            let out = run_with_bias(
                &cfg,
                start.view(),
                &mut ledger,
                &mut relax,
                None,
                &mut bias,
                &mut rng,
            )
            .expect("finite start");
            bests[seed as usize] = out.best;
            if crate::energy_hits(out.best, target, 0.01) {
                hits += 1;
            }
        }
        assert!(
            hits >= 3,
            "hexamer search reached {target} on {hits}/4 seeds, bests {bests:?}"
        );
    }
}
