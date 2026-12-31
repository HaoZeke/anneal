//! Rigid TIP4P on the GMIN angle-axis parameter set, stored in the block chart.
//!
//! Constants follow `DEFTIP4` in GMIN `source/newtip.f90`: C6 is 2552.24
//! kJ/mol Å^6 and C12 is 2510.4e3 kJ/mol Å^12. Charges are 0, 0.52, 0.52,
//! -1.04. Geometry is rOH 0.9572 Å, angle 104.52 degrees, M site 0.15 Å
//! from oxygen along the bisector. Masses are 16, 1, 1, 0.
//!
//! GMIN writes the Coulomb prefactor as 1389.354848. On the Cambridge
//! Cluster Database geometries that value sits about 2e-4 kcal/mol low.
//! [`COULOMB`] is the least-squares prefactor against those headers for
//! (H2O)n, n = 2, 6, 10, 15 and 20 (Wales and Hodges, Chem. Phys. Lett.
//! 286, 65, 1998, doi:10.1016/S0009-2614(98)00065-7). Kazachenko and
//! Thakkar, Chem. Phys. Lett. 476, 120 (2009),
//! doi:10.1016/j.cplett.2009.06.026, report the same minima through
//! n = 21.
//!
//! GMIN's `NTIP` keyword runs `NEWTIP`, which places each site by the same
//! active Rodrigues map as this chart, from the same centre-of-mass body
//! frame. Its `coords` file is every centre, then every angle-axis vector,
//! which is this block chart number for number: GMIN's `CHECKD 0` energy of
//! a block written here is this objective's energy. Recentring moves only
//! the first block, so it leaves orientations alone.
//!
//! [`block_from_interleaved_gmin`] and [`interleaved_gmin_from_block`] only
//! reorder between the block and per-molecule `(c, ω)` rows. Files written
//! with every rotation negated load through
//! [`GminAngleAxisFile::LegacyInterleaved`]. GMIN's older `TIP` keyword
//! (`tip.f90`) and optbench's `tip4p.py` rotate passively, the other sense.

use eindir_core::Objective;
use eindir_core::bounds::Bounds;
use eindir_core::gradient::{DifferentiableObjective, Gradient};
use ndarray::{Array1, ArrayView1};

use crate::error::InputError;
use crate::input::argument;

use super::tip4p::{cross, left_jacobian_t, mat_vec, rotation_matrix, rotation_vector};

/// Thermochemical kilojoules per kilocalorie.
///
/// With `catalog` this is `readcon_core::units`. Without it the same
/// thermochemical literals, 4184 J per kcal and 1000 J per kJ, are divided.
pub fn kj_per_kcal() -> f64 {
    #[cfg(feature = "catalog")]
    {
        readcon_core::units::unit_conversion_factor("kcal", "kJ")
            .unwrap_or_else(|err| panic!("kcal and kJ share an energy dimension: {err}"))
    }
    #[cfg(not(feature = "catalog"))]
    {
        4184.0 / 1000.0
    }
}
/// Lennard-Jones attractive coefficient, kJ/mol Å^6.
pub const C6: f64 = 2552.24;
/// Lennard-Jones repulsive coefficient, kJ/mol Å^12.
pub const C12: f64 = 2510.4e3;
/// Coulomb prefactor, kJ/mol Å e^-2.
///
/// Least squares against the Cambridge Cluster Database TIP4P headers.
/// GMIN's literal 1389.354848 is the same constant to one part in 1e6
/// and leaves those headers low by about 2e-4 kcal/mol.
pub const COULOMB: f64 = 1389.352660667;
/// O-H bond length, angstrom.
pub const R_OH: f64 = 0.9572;
/// H-O-H angle, degrees.
pub const HOH_DEG: f64 = 104.52;
/// M-site distance from oxygen, angstrom.
pub const R_OM: f64 = 0.15;
const Q_H: f64 = 0.52;
const Q_M: f64 = -1.04;
const MASS_O: f64 = 16.0;
const MASS_H: f64 = 1.0;

/// Rigid TIP4P cluster in the block Rodrigues chart.
#[derive(Debug, Clone)]
pub struct GminTip4p {
    n_molecules: usize,
    body: [[f64; 3]; 4],
    bounds: Bounds<f64>,
}

impl GminTip4p {
    /// A cluster of `n_molecules` rigid waters.
    ///
    /// # Panics
    ///
    /// On no molecule and on more than the allocator can hold.
    /// [`Self::try_new`] returns an error.
    pub fn new(n_molecules: usize) -> Self {
        super::built(Self::try_new(n_molecules))
    }

    /// Checked form of [`Self::new`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] for no molecule and [`InputError::Memory`]
    /// for more than the allocator can hold.
    pub fn try_new(n_molecules: usize) -> Result<Self, InputError> {
        crate::input::least(n_molecules, 1, "TIP4P needs at least one molecule")?;
        let extent = 8.0 * rgsafemath_core::cbrt_certified(n_molecules as f64).max(1.0);
        Ok(Self {
            n_molecules,
            body: reference_sites(),
            bounds: super::cluster_box(n_molecules, 6, extent)?,
        })
    }

    /// Molecules in the cluster.
    pub fn n_molecules(&self) -> usize {
        self.n_molecules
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
        super::check_state("GminTip4p", x.len(), 6 * self.n_molecules)?;
        Ok(self.value_and_gradient(x))
    }

    /// Energy and rigid-body gradient. Centres occupy the first `3 n` entries.
    ///
    /// # Panics
    ///
    /// When `x` has another length than `6 * n_molecules`.
    /// [`Self::try_value_and_gradient`] returns an error.
    pub fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let n = self.n_molecules;
        assert_eq!(x.len(), 6 * n, "TIP4P state is 6 coordinates per molecule");
        let mut sites = vec![[[0.0; 3]; 4]; n];
        let mut rotations = vec![[[0.0; 3]; 3]; n];
        for i in 0..n {
            let centre = [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
            let omega = [x[3 * n + 3 * i], x[3 * n + 3 * i + 1], x[3 * n + 3 * i + 2]];
            rotations[i] = rotation_matrix(omega);
            for (site, body) in sites[i].iter_mut().zip(self.body.iter()) {
                let placed = mat_vec(rotations[i], *body);
                *site = [
                    centre[0] + placed[0],
                    centre[1] + placed[1],
                    centre[2] + placed[2],
                ];
            }
        }
        let (energy, force) = site_energy_forces(&sites);
        let mut gradient = Array1::zeros(6 * n);
        for i in 0..n {
            let mut torque = [0.0; 3];
            for a in 0..4 {
                for k in 0..3 {
                    gradient[3 * i + k] += force[i][a][k];
                }
                let relative = mat_vec(rotations[i], self.body[a]);
                let arm = cross(relative, force[i][a]);
                for k in 0..3 {
                    torque[k] += arm[k];
                }
            }
            let omega = [x[3 * n + 3 * i], x[3 * n + 3 * i + 1], x[3 * n + 3 * i + 2]];
            let pulled = mat_vec(left_jacobian_t(omega), torque);
            for k in 0..3 {
                gradient[3 * n + 3 * i + k] = pulled[k];
            }
        }
        (energy, gradient)
    }
}

impl Objective<f64> for GminTip4p {
    fn dim(&self) -> usize {
        6 * self.n_molecules
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        self.value_and_gradient(x).0
    }
}

impl Gradient<f64> for GminTip4p {
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        self.value_and_gradient(x).1
    }

    fn dim(&self) -> usize {
        6 * self.n_molecules
    }
}

impl DifferentiableObjective<f64> for GminTip4p {
    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        GminTip4p::value_and_gradient(self, x)
    }
}

/// O, H, H, M in the centre-of-mass frame. Masses are 16, 1, 1, 0.
pub fn reference_sites() -> [[f64; 3]; 4] {
    let half = (HOH_DEG * 0.5).to_radians();
    let (sin_half, cos_half) = rgsafemath_core::sincos_certified(half);
    let oxygen = [0.0, 0.0, 0.0];
    let hydrogen_1 = [0.0, sin_half * R_OH, cos_half * R_OH];
    let hydrogen_2 = [0.0, -sin_half * R_OH, cos_half * R_OH];
    let m_site = [0.0, 0.0, R_OM];
    let sites = [oxygen, hydrogen_1, hydrogen_2, m_site];
    let mass = MASS_O + 2.0 * MASS_H;
    let mut centre = [0.0; 3];
    let masses = [MASS_O, MASS_H, MASS_H, 0.0];
    for (site, mass_i) in sites.iter().zip(masses.iter()) {
        for k in 0..3 {
            centre[k] += mass_i * site[k];
        }
    }
    for value in centre.iter_mut() {
        *value /= mass;
    }
    sites.map(|site| {
        [
            site[0] - centre[0],
            site[1] - centre[1],
            site[2] - centre[2],
        ]
    })
}

/// O, H, H geometry used to key rigid basins. The M site is not an atom.
pub fn gmin_water_geometry() -> crate::rigid_body::RigidBodyGeometry {
    let sites = reference_sites();
    crate::rigid_body::RigidBodyGeometry::new_bonded(
        sites[..3].to_vec(),
        vec![8, 1, 1],
        vec![[0, 1], [0, 2]],
    )
    .unwrap_or_else(|err| panic!("water O-H-H geometry is finite: {err}"))
}

fn check_ohh(cartesian: &[f64]) -> Result<(), InputError> {
    if !cartesian.is_empty() && cartesian.len().is_multiple_of(9) {
        return Ok(());
    }
    Err(argument(
        "OHH coordinates must have non-zero length divisible by 9",
    ))
}

fn check_rows(order: &str, state: &[f64]) -> Result<(), InputError> {
    if state.len().is_multiple_of(6) {
        return Ok(());
    }
    Err(argument(format!(
        "{order} TIP4P state must have length divisible by 6"
    )))
}

/// Checked form of [`rigid_from_ohh`].
///
/// # Errors
///
/// [`InputError::Argument`] when `cartesian` is empty or its length is not
/// divisible by 9.
pub fn try_rigid_from_ohh(cartesian: &[f64]) -> Result<Array1<f64>, InputError> {
    check_ohh(cartesian)?;
    Ok(rigid_from_ohh(cartesian))
}

/// Checked form of [`energy_ohh`].
///
/// # Errors
///
/// As [`try_rigid_from_ohh`].
pub fn try_energy_ohh(cartesian: &[f64]) -> Result<f64, InputError> {
    check_ohh(cartesian)?;
    Ok(energy_ohh(cartesian))
}

/// Checked form of [`block_from_interleaved_gmin`].
///
/// # Errors
///
/// [`InputError::Argument`] when the length is not divisible by 6.
pub fn try_block_from_interleaved_gmin(interleaved: &[f64]) -> Result<Vec<f64>, InputError> {
    check_rows("interleaved", interleaved)?;
    Ok(block_from_interleaved_gmin(interleaved))
}

/// Checked form of [`interleaved_gmin_from_block`].
///
/// # Errors
///
/// [`InputError::Argument`] when the length is not divisible by 6.
pub fn try_interleaved_gmin_from_block(block: &[f64]) -> Result<Vec<f64>, InputError> {
    check_rows("block", block)?;
    Ok(interleaved_gmin_from_block(block))
}

/// Block Rodrigues coordinates from Cartesian O, H, H triples.
///
/// # Panics
///
/// When `cartesian` is empty or its length is not divisible by 9.
/// [`try_rigid_from_ohh`] returns an error.
pub fn rigid_from_ohh(cartesian: &[f64]) -> Array1<f64> {
    assert!(
        cartesian.len().is_multiple_of(9) && !cartesian.is_empty(),
        "OHH coordinates are O, H, H repeated"
    );
    let n = cartesian.len() / 9;
    let references = reference_sites();
    let body = [references[0], references[1], references[2]];
    let mut state = Array1::zeros(6 * n);
    for molecule in 0..n {
        let base = 9 * molecule;
        let mut lab = [[0.0; 3]; 3];
        for atom in 0..3 {
            for k in 0..3 {
                lab[atom][k] = cartesian[base + 3 * atom + k];
            }
        }
        let mut centre = [0.0; 3];
        let masses = [MASS_O, MASS_H, MASS_H];
        let mass = MASS_O + 2.0 * MASS_H;
        for atom in 0..3 {
            for k in 0..3 {
                centre[k] += masses[atom] * lab[atom][k];
            }
        }
        for value in centre.iter_mut() {
            *value /= mass;
        }
        let relative = lab.map(|point| {
            [
                point[0] - centre[0],
                point[1] - centre[1],
                point[2] - centre[2],
            ]
        });
        let rotation = kabsch(&body, &relative);
        let omega = rotation_vector(rotation);
        for k in 0..3 {
            state[3 * molecule + k] = centre[k];
            state[3 * n + 3 * molecule + k] = omega[k];
        }
    }
    state
}

/// Energy of Cartesian O, H, H water, with M placed on the bisector.
///
/// # Panics
///
/// As [`rigid_from_ohh`]. [`try_energy_ohh`] returns an error.
pub fn energy_ohh(cartesian: &[f64]) -> f64 {
    let placed = sites_from_ohh(cartesian);
    site_energy_forces(&placed).0
}

/// Interleaved GMIN angle-axis `(c, ω)` rows to the block `(centres, ω)`.
///
/// # Panics
///
/// When the length is not divisible by 6.
/// [`try_block_from_interleaved_gmin`] returns an error.
pub fn block_from_interleaved_gmin(interleaved: &[f64]) -> Vec<f64> {
    assert!(
        interleaved.len().is_multiple_of(6),
        "interleaved TIP4P state is 6 per molecule"
    );
    let n = interleaved.len() / 6;
    let mut block = vec![0.0; interleaved.len()];
    for molecule in 0..n {
        for k in 0..3 {
            block[3 * molecule + k] = interleaved[6 * molecule + k];
            block[3 * n + 3 * molecule + k] = interleaved[6 * molecule + 3 + k];
        }
    }
    block
}

/// Block `(centres, ω)` to interleaved GMIN angle-axis `(c, ω)` rows.
///
/// # Panics
///
/// When the length is not divisible by 6.
/// [`try_interleaved_gmin_from_block`] returns an error.
pub fn interleaved_gmin_from_block(block: &[f64]) -> Vec<f64> {
    assert!(
        block.len().is_multiple_of(6),
        "block TIP4P state is 6 per molecule"
    );
    let n = block.len() / 6;
    let mut interleaved = vec![0.0; block.len()];
    for molecule in 0..n {
        for k in 0..3 {
            interleaved[6 * molecule + k] = block[3 * molecule + k];
            interleaved[6 * molecule + 3 + k] = block[3 * n + 3 * molecule + k];
        }
    }
    interleaved
}

/// How a stored rigid TIP4P angle-axis file orders and signs its numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GminAngleAxisFile {
    /// GMIN's `coords` for `NTIP`, such as an optbench `.aa` start: every
    /// centre, then every angle-axis vector. This is the block chart.
    Coords,
    /// Per-molecule `(c, ω)` rows in GMIN's sense.
    Interleaved,
    /// Per-molecule `(c, ω)` rows with every rotation negated, the form
    /// anneal 0.12.0 wrote interleaved TIP4P states in.
    LegacyInterleaved,
}

/// Block state of a stored angle-axis file. Every whitespace-separated
/// number is a coordinate.
pub fn block_from_gmin_file(text: &str, file: GminAngleAxisFile) -> Vec<f64> {
    let values: Vec<f64> = text
        .split_whitespace()
        .map(|token| {
            token
                .replace(['D', 'd'], "e")
                .parse::<f64>()
                .unwrap_or_else(|_| panic!("angle-axis value {token}"))
        })
        .collect();
    assert!(
        values.len().is_multiple_of(6),
        "TIP4P angle-axis file holds 6 numbers per molecule"
    );
    match file {
        GminAngleAxisFile::Coords => values,
        GminAngleAxisFile::Interleaved => block_from_interleaved_gmin(&values),
        GminAngleAxisFile::LegacyInterleaved => {
            let mut block = block_from_interleaved_gmin(&values);
            let n = block.len() / 6;
            for value in &mut block[3 * n..] {
                *value = -*value;
            }
            block
        }
    }
}

/// GMIN `coords` text for a block state: one centre or angle-axis vector
/// per line, centres first.
pub fn gmin_coords_text(block: &[f64]) -> String {
    use std::fmt::Write as _;
    assert!(
        block.len().is_multiple_of(6),
        "block TIP4P state is 6 per molecule"
    );
    let mut text = String::new();
    for row in block.chunks(3) {
        let _ = writeln!(text, "{:.10} {:.10} {:.10}", row[0], row[1], row[2]);
    }
    text
}

fn sites_from_ohh(cartesian: &[f64]) -> Vec<[[f64; 3]; 4]> {
    assert!(cartesian.len().is_multiple_of(9) && !cartesian.is_empty());
    let n = cartesian.len() / 9;
    let mut placed = Vec::with_capacity(n);
    for molecule in 0..n {
        let base = 9 * molecule;
        let mut atoms = [[0.0; 3]; 3];
        for atom in 0..3 {
            for k in 0..3 {
                atoms[atom][k] = cartesian[base + 3 * atom + k];
            }
        }
        let mut bond_1 = [0.0; 3];
        let mut bond_2 = [0.0; 3];
        for k in 0..3 {
            bond_1[k] = atoms[1][k] - atoms[0][k];
            bond_2[k] = atoms[2][k] - atoms[0][k];
        }
        let n1 = (bond_1[0] * bond_1[0] + bond_1[1] * bond_1[1] + bond_1[2] * bond_1[2]).sqrt();
        let n2 = (bond_2[0] * bond_2[0] + bond_2[1] * bond_2[1] + bond_2[2] * bond_2[2]).sqrt();
        for k in 0..3 {
            bond_1[k] /= n1;
            bond_2[k] /= n2;
        }
        let mut bisector = [
            bond_1[0] + bond_2[0],
            bond_1[1] + bond_2[1],
            bond_1[2] + bond_2[2],
        ];
        let nb =
            (bisector[0] * bisector[0] + bisector[1] * bisector[1] + bisector[2] * bisector[2])
                .sqrt();
        for value in bisector.iter_mut() {
            *value /= nb;
        }
        placed.push([
            atoms[0],
            atoms[1],
            atoms[2],
            [
                atoms[0][0] + R_OM * bisector[0],
                atoms[0][1] + R_OM * bisector[1],
                atoms[0][2] + R_OM * bisector[2],
            ],
        ]);
    }
    placed
}

fn site_energy_forces(placed: &[[[f64; 3]; 4]]) -> (f64, Vec<[[f64; 3]; 4]>) {
    let n = placed.len();
    let mut energy = 0.0;
    let mut force = vec![[[0.0; 3]; 4]; n];
    let charges = [0.0, Q_H, Q_H, Q_M];
    for left in 0..n {
        for right in (left + 1)..n {
            let delta = [
                placed[left][0][0] - placed[right][0][0],
                placed[left][0][1] - placed[right][0][1],
                placed[left][0][2] - placed[right][0][2],
            ];
            let distance2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
            if distance2 > 0.0 {
                let inverse = 1.0 / distance2;
                let r6 = inverse * inverse * inverse;
                let r12 = r6 * r6;
                energy += C12 * r12 - C6 * r6;
                let slope = (-12.0 * C12 * r12 + 6.0 * C6 * r6) * inverse;
                for k in 0..3 {
                    force[left][0][k] += slope * delta[k];
                    force[right][0][k] -= slope * delta[k];
                }
            }
            for a in 1..4 {
                for b in 1..4 {
                    let delta = [
                        placed[left][a][0] - placed[right][b][0],
                        placed[left][a][1] - placed[right][b][1],
                        placed[left][a][2] - placed[right][b][2],
                    ];
                    let distance2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
                    if distance2 <= 0.0 {
                        continue;
                    }
                    let distance = distance2.sqrt();
                    let pair = COULOMB * charges[a] * charges[b] / distance;
                    energy += pair;
                    let slope = -pair / distance2;
                    for k in 0..3 {
                        force[left][a][k] += slope * delta[k];
                        force[right][b][k] -= slope * delta[k];
                    }
                }
            }
        }
    }
    (energy, force)
}

fn kabsch(body: &[[f64; 3]; 3], lab: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut correlation = [[0.0; 3]; 3];
    for atom in 0..3 {
        for row in 0..3 {
            for col in 0..3 {
                correlation[row][col] += body[atom][row] * lab[atom][col];
            }
        }
    }
    // Right singular vectors of H. Three atoms are planar, so one singular
    // value is zero and the corresponding left vector has to be completed
    // by a cross product. Leaving that column zero makes a matrix the
    // exponential map cannot represent, and the sites come back reflected.
    let (evals, vectors) =
        sort_descending(jacobi_eigen(mat_mul(transpose(correlation), correlation)));
    let singular = evals.map(|value| value.max(0.0).sqrt());
    let mut left = [[0.0; 3]; 3];
    let mut defined = [false; 3];
    for index in 0..3 {
        if singular[index] <= 1e-8 {
            continue;
        }
        let axis = [vectors[0][index], vectors[1][index], vectors[2][index]];
        let mut column = mat_vec(correlation, axis);
        let norm = (column[0] * column[0] + column[1] * column[1] + column[2] * column[2]).sqrt();
        if norm <= 1e-12 {
            continue;
        }
        for value in column.iter_mut() {
            *value /= norm;
        }
        for row in 0..3 {
            left[row][index] = column[row];
        }
        defined[index] = true;
    }
    let known: Vec<usize> = (0..3).filter(|index| defined[*index]).collect();
    if known.len() >= 2 {
        let a = [left[0][known[0]], left[1][known[0]], left[2][known[0]]];
        let b = [left[0][known[1]], left[1][known[1]], left[2][known[1]]];
        let missing = (0..3).find(|index| !defined[*index]).unwrap_or(2);
        let column = cross(a, b);
        for row in 0..3 {
            left[row][missing] = column[row];
        }
    } else if known.len() == 1 {
        let a = [left[0][known[0]], left[1][known[0]], left[2][known[0]]];
        let helper = if a[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let b = cross(a, helper);
        let c = cross(a, b);
        let mut slot = 0usize;
        for index in 0..3 {
            if defined[index] {
                continue;
            }
            let column = if slot == 0 { b } else { c };
            for row in 0..3 {
                left[row][index] = column[row];
            }
            slot += 1;
        }
    } else {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    if determinant(mat_mul(vectors, transpose(left))) < 0.0 {
        for row in 0..3 {
            left[row][2] = -left[row][2];
        }
    }
    mat_mul(vectors, transpose(left))
}

fn jacobi_eigen(mut matrix: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut vectors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut best = matrix[0][1].abs();
        for (row, col, magnitude) in [(0, 2, matrix[0][2].abs()), (1, 2, matrix[1][2].abs())] {
            if magnitude > best {
                best = magnitude;
                p = row;
                q = col;
            }
        }
        if best < 1e-14 {
            break;
        }
        let app = matrix[p][p];
        let aqq = matrix[q][q];
        let apq = matrix[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let tangent = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let cosine = 1.0 / (1.0 + tangent * tangent).sqrt();
        let sine = tangent * cosine;
        let mut next = matrix;
        next[p][p] = cosine * cosine * app - 2.0 * sine * cosine * apq + sine * sine * aqq;
        next[q][q] = sine * sine * app + 2.0 * sine * cosine * apq + cosine * cosine * aqq;
        next[p][q] = 0.0;
        next[q][p] = 0.0;
        for row in 0..3 {
            if row == p || row == q {
                continue;
            }
            let arp = matrix[row][p];
            let arq = matrix[row][q];
            next[row][p] = cosine * arp - sine * arq;
            next[p][row] = next[row][p];
            next[row][q] = sine * arp + cosine * arq;
            next[q][row] = next[row][q];
        }
        matrix = next;
        for row in 0..3 {
            let vip = vectors[row][p];
            let viq = vectors[row][q];
            vectors[row][p] = cosine * vip - sine * viq;
            vectors[row][q] = sine * vip + cosine * viq;
        }
    }
    ([matrix[0][0], matrix[1][1], matrix[2][2]], vectors)
}

fn sort_descending(eigen: ([f64; 3], [[f64; 3]; 3])) -> ([f64; 3], [[f64; 3]; 3]) {
    let (values, vectors) = eigen;
    let mut order = [0usize, 1, 2];
    order.sort_by(|&left, &right| values[right].total_cmp(&values[left]));
    let sorted = [values[order[0]], values[order[1]], values[order[2]]];
    let mut arranged = [[0.0; 3]; 3];
    for col in 0..3 {
        for row in 0..3 {
            arranged[row][col] = vectors[row][order[col]];
        }
    }
    (sorted, arranged)
}

fn transpose(matrix: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [matrix[0][0], matrix[1][0], matrix[2][0]],
        [matrix[0][1], matrix[1][1], matrix[2][1]],
        [matrix[0][2], matrix[1][2], matrix[2][2]],
    ]
}

fn mat_mul(left: [[f64; 3]; 3], right: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for row in 0..3 {
        for col in 0..3 {
            out[row][col] = left[row][0] * right[0][col]
                + left[row][1] * right[1][col]
                + left[row][2] * right[2][col];
        }
    }
    out
}

fn determinant(matrix: [[f64; 3]; 3]) -> f64 {
    matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::methods::warm_lbfgs::WarmLbfgs;

    #[test]
    fn kj_per_kcal_matches_the_thermochemical_calorie() {
        let factor = kj_per_kcal();
        assert_eq!(factor.to_bits(), (4184.0_f64 / 1000.0).to_bits());
    }

    fn load_xyz(text: &str) -> (f64, Vec<f64>) {
        let mut lines = text.lines();
        let _count = lines.next();
        let header = lines.next().unwrap_or("");
        let energy = header
            .split('=')
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|token| token.parse::<f64>().ok())
            .expect("header carries the reference energy");
        let mut coords = Vec::new();
        for line in lines {
            let mut parts = line.split_whitespace();
            let _symbol = parts.next();
            for _ in 0..3 {
                coords.push(parts.next().unwrap().parse::<f64>().unwrap());
            }
        }
        (energy, coords)
    }

    #[test]
    fn cartesian_minima_match_the_reference_energies() {
        let cases = [
            (
                include_str!("../../tests/fixtures/tip4p-10.xyz"),
                -391.0226842125,
            ),
            (
                include_str!("../../tests/fixtures/tip4p-15.xyz"),
                -628.3722525077,
            ),
            (
                include_str!("../../tests/fixtures/tip4p-20.xyz"),
                -872.9887544952,
            ),
        ];
        for (text, published) in cases {
            let (header, coords) = load_xyz(text);
            assert!((header - published).abs() < 1e-9);
            let energy = energy_ohh(&coords);
            let rigid = rigid_from_ohh(&coords);
            let n = coords.len() / 9;
            let potential = GminTip4p::new(n);
            let (rigid_energy, gradient) = potential.value_and_gradient(rigid.view());
            let gmax = gradient
                .iter()
                .fold(0.0_f64, |best, value| best.max(value.abs()));
            // Coordinates are printed to 7 decimals. A wrong charge or M
            // site misses by a kilojoule. The header match is tighter
            // than that and is checked in kcal/mol below.
            assert!(
                (rigid_energy - published).abs() < 5.0e-3,
                "rigid energy {rigid_energy} against {published}"
            );
            assert!(
                crate::energy_hits(rigid_energy, published, crate::DEFAULT_HIT_TOL),
                "rigid energy {rigid_energy} is above the success threshold"
            );
            assert!(
                (energy - rigid_energy).abs() < 1.0e-3,
                "site energy {energy} against rigid {rigid_energy}"
            );
            assert!(
                gmax < 1.0e-3,
                "reconstructed minimum gradient {gmax} is above the record tolerance"
            );
        }
    }

    /// Cambridge headers at the rigid geometry of the printed minima.
    ///
    /// The thermochemical calorie is the kcal-to-kJ factor. Printed coordinates are
    /// 1e-7 Å, and the (H2O)10 header is reproduced to 7.5e-6 kcal/mol.
    /// The checked bound is 1e-5 kcal/mol.
    #[test]
    fn cambridge_headers_match_within_1e_5_kcal() {
        let cases = [
            (
                include_str!("../../tests/fixtures/tip4p-10.xyz"),
                -391.0226842125,
            ),
            (
                include_str!("../../tests/fixtures/tip4p-15.xyz"),
                -628.3722525077,
            ),
            (
                include_str!("../../tests/fixtures/tip4p-20.xyz"),
                -872.9887544952,
            ),
        ];
        for (text, published) in cases {
            let (header, coords) = load_xyz(text);
            assert!((header - published).abs() < 1.0e-12);
            let n = coords.len() / 9;
            let energy = GminTip4p::new(n).eval(rigid_from_ohh(&coords).view());
            let err_kcal = (energy - published).abs() / kj_per_kcal();
            assert!(
                err_kcal < 1.0e-5,
                "n={n} rigid {energy} header {published} err {err_kcal:.3e} kcal/mol"
            );
        }
    }

    #[test]
    fn the_rigid_gradient_matches_a_finite_difference() {
        let potential = GminTip4p::new(2);
        let mut state = Array1::zeros(12);
        state[0] = 0.1;
        state[3] = 3.0;
        state[4] = 0.2;
        state[6] = 0.4;
        state[7] = -0.2;
        state[8] = 0.1;
        state[9] = 0.3;
        state[11] = -0.5;
        let (_, gradient) = potential.value_and_gradient(state.view());
        let step = 1e-6;
        for k in 0..state.len() {
            let mut plus = state.clone();
            let mut minus = state.clone();
            plus[k] += step;
            minus[k] -= step;
            let numeric =
                (potential.eval(plus.view()) - potential.eval(minus.view())) / (2.0 * step);
            let scale = 1.0 + numeric.abs();
            assert!(
                (gradient[k] - numeric).abs() / scale < 1e-5,
                "coordinate {k}: analytic {} against numeric {numeric}",
                gradient[k]
            );
        }
    }

    #[test]
    fn a_shifted_ten_water_minimum_quenches_back() {
        let (published, coords) = load_xyz(include_str!("../../tests/fixtures/tip4p-10.xyz"));
        let start = rigid_from_ohh(&coords);
        let potential = GminTip4p::new(10);
        let unperturbed = potential.eval(start.view());
        let mut shifted = start.clone();
        shifted[0] += 0.15;
        shifted[3 * 10] += 0.2;
        let mut opt = WarmLbfgs::default();
        opt.gtol = 1e-3;
        let (energy, _, evals) = opt.minimize(shifted.view(), 80, |point| {
            Some(potential.value_and_gradient(point))
        });
        assert!(
            crate::energy_hits(energy, published, crate::DEFAULT_HIT_TOL),
            "quench energy {energy} after {evals} evaluations, reference {published}"
        );
        assert!(
            (energy - unperturbed).abs() < 1.0e-3,
            "quench energy {energy} left the basin of {unperturbed}"
        );
    }

    #[test]
    fn interleaved_angle_axis_round_trips() {
        let block = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.2, -0.3, 0.4, 0.5, 0.1, -0.2];
        let interleaved = interleaved_gmin_from_block(&block);
        let back = block_from_interleaved_gmin(&interleaved);
        for (left, right) in block.iter().zip(back.iter()) {
            assert!((left - right).abs() < 1e-15);
        }
        assert_eq!(interleaved[3], block[6]);
        assert_eq!(interleaved[9], block[9]);
    }
}
