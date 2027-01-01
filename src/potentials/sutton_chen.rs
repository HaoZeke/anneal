// Copyright (c) anneal developers

//! Sutton-Chen metal potential in the reduced units of the Cambridge tables.
//!
//! Doye and Wales set `eps = 1` and `a = 1` and use Sutton and Chen's
//! dimensionless `c` (*New J. Chem.* **22**, 733 (1998)). Silver and rhodium
//! form the 12-6 row (`c = 144.41`), nickel and copper the 9-6 row
//! (`c = 39.432`), and gold and platinum the 10-8 row (`c = 34.408`).
//!
//! ```text
//! E = 1/2 sum_i sum_{j != i} (a/r_ij)^n - c sum_i sqrt(rho_i)
//! rho_i = sum_{j != i} (a/r_ij)^m
//! ```

use eindir_core::Objective;
use eindir_core::bounds::Bounds;
use eindir_core::gradient::{DifferentiableObjective, Gradient};
use ndarray::{Array1, ArrayView1};

use crate::error::InputError;

/// Which Sutton-Chen parameter row a cluster is bound by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SuttonChenFamily {
    /// `n = 12`, `m = 6`, `c = 144.41`. Silver and rhodium.
    Sc12_6,
    /// `n = 9`, `m = 6`, `c = 39.432`. Nickel and copper.
    Sc9_6,
    /// `n = 10`, `m = 8`, `c = 34.408`. Gold and platinum.
    Sc10_8,
}

impl SuttonChenFamily {
    /// Parse `12-6`, `9-6` or `10-8`.
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "12-6" | "12_6" | "sc12-6" => Some(Self::Sc12_6),
            "9-6" | "9_6" | "sc9-6" => Some(Self::Sc9_6),
            "10-8" | "10_8" | "sc10-8" => Some(Self::Sc10_8),
            _ => None,
        }
    }

    /// Repulsive exponent `n`.
    pub fn n_exp(self) -> i32 {
        match self {
            Self::Sc12_6 => 12,
            Self::Sc9_6 => 9,
            Self::Sc10_8 => 10,
        }
    }

    /// Density exponent `m`.
    pub fn m_exp(self) -> i32 {
        match self {
            Self::Sc12_6 | Self::Sc9_6 => 6,
            Self::Sc10_8 => 8,
        }
    }

    /// Sutton-Chen `c`, exactly the value printed on the Cambridge point files.
    pub fn c(self) -> f64 {
        match self {
            Self::Sc12_6 => 144.41,
            Self::Sc9_6 => 39.432,
            Self::Sc10_8 => 34.408,
        }
    }

    /// Reduced temperature `kT/eps` used by Doye and Wales for basin-hopping.
    pub fn basin_hopping_temperature(self) -> f64 {
        match self {
            Self::Sc12_6 => 30.0,
            Self::Sc9_6 => 10.0,
            Self::Sc10_8 => 5.0,
        }
    }

    /// Name used in logs.
    pub fn label(self) -> &'static str {
        match self {
            Self::Sc12_6 => "12-6",
            Self::Sc9_6 => "9-6",
            Self::Sc10_8 => "10-8",
        }
    }
}

/// Half-width of the box per nearest-neighbour distance and cube root of the point count.
const BOX_EXTENT: f64 = 4.0;
/// Squared separation at or below which a pair is coincident and left out of the sums.
const COINCIDENT_R2: f64 = 1e-24;

/// Sutton-Chen cluster over `n` free points, flat point-major coordinates.
#[derive(Debug, Clone)]
pub struct SuttonChen {
    /// Points in a configuration.
    pub n_points: usize,
    family: SuttonChenFamily,
    bounds: Bounds<f64>,
}

impl SuttonChen {
    /// Potential over `n_points` in a box wide enough for a compact cluster.
    ///
    /// # Panics
    ///
    /// On fewer than two points and on more than the allocator can hold.
    /// [`Self::try_new`] returns an error.
    pub fn new(n_points: usize, family: SuttonChenFamily) -> Self {
        super::built(Self::try_new(n_points, family))
    }

    /// Checked form of [`Self::new`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] for fewer than two points and
    /// [`InputError::Memory`] for more than the allocator can hold.
    pub fn try_new(n_points: usize, family: SuttonChenFamily) -> Result<Self, InputError> {
        crate::input::least(
            n_points,
            2,
            "a Sutton-Chen cluster needs at least two points",
        )?;
        // Bulk nearest-neighbour distance at lattice constant a = 1 is 1/sqrt(2).
        let nn = std::f64::consts::FRAC_1_SQRT_2;
        let extent = BOX_EXTENT * nn * rgsafemath_core::cbrt_certified(n_points as f64);
        Ok(Self {
            n_points,
            family,
            bounds: super::cluster_box(n_points, 3, extent)?,
        })
    }

    /// The parameter row.
    pub fn family(&self) -> SuttonChenFamily {
        self.family
    }

    /// Checked form of [`Self::value_and_gradient`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] when `x` has another length than the state, and
    /// [`InputError::Memory`] when the allocator cannot hold one record for
    /// each pair of points.
    pub fn try_value_and_gradient(
        &self,
        x: ArrayView1<f64>,
    ) -> Result<(f64, Array1<f64>), InputError> {
        super::check_state("SuttonChen", x.len(), 3 * self.n_points)?;
        crate::memory::pair_count(self.n_points)
            .and_then(|pairs| crate::memory::reserve_vectors(pairs, BOND_NUMBERS))
            .map_err(|err| {
                InputError::Memory(format!(
                    "a Sutton-Chen cluster of {} points keeps every pair: {err}",
                    self.n_points
                ))
            })?;
        Ok(self.value_and_gradient(x))
    }

    /// Energy and Cartesian gradient.
    ///
    /// The gradient matches the analytic derivative in `sc.f90` of
    /// Wales's global minimisation program (GMIN): the pair term contributes
    /// `-n V_ij (x_i - x_j) / r^2` and the embedding term
    /// `m c phi_ij (rho_i^{-1/2} + rho_j^{-1/2}) / 2 * (x_i - x_j) / r^2`.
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
            "SuttonChen expects {} coordinates, got {}",
            3 * n,
            x.len()
        );
        let n_exp = self.family.n_exp();
        let m_exp = self.family.m_exp();
        let c = self.family.c();
        let mut rho = vec![0.0; n];
        let mut pair = 0.0;
        // Store (j, i, phi, V, dx, dy, dz, inv_r2) only while differentiating.
        // One pass builds rho and the pair energy; a second applies forces.
        let mut bonds: Vec<Bond> = Vec::with_capacity(n * (n - 1) / 2);
        for i in 0..n {
            for j in (i + 1)..n {
                let dx = x[3 * i] - x[3 * j];
                let dy = x[3 * i + 1] - x[3 * j + 1];
                let dz = x[3 * i + 2] - x[3 * j + 2];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 <= COINCIDENT_R2 {
                    continue;
                }
                let (v, phi) = reduced_powers(r2, n_exp, m_exp);
                pair += v;
                rho[i] += phi;
                rho[j] += phi;
                bonds.push(Bond {
                    i,
                    j,
                    phi,
                    v,
                    dx,
                    dy,
                    dz,
                    inv_r2: 1.0 / r2,
                });
            }
        }
        let mut sqrt_rho = vec![0.0; n];
        let mut inv_sqrt = vec![0.0; n];
        let mut emb = 0.0;
        for i in 0..n {
            if rho[i] > 0.0 {
                let s = rho[i].sqrt();
                sqrt_rho[i] = s;
                inv_sqrt[i] = 1.0 / s;
                emb += s;
            }
        }
        let energy = pair - c * emb;
        let mut g = Array1::zeros(x.len());
        let n_exp_f = n_exp as f64;
        let m_exp_f = m_exp as f64;
        for bond in &bonds {
            let embed = m_exp_f * c * bond.phi * (inv_sqrt[bond.i] + inv_sqrt[bond.j]) * 0.5;
            let coef = (embed - n_exp_f * bond.v) * bond.inv_r2;
            let d = [bond.dx, bond.dy, bond.dz];
            for k in 0..3 {
                let f = coef * d[k];
                g[3 * bond.i + k] += f;
                g[3 * bond.j + k] -= f;
            }
        }
        let _ = sqrt_rho;
        (energy, g)
    }
}

struct Bond {
    i: usize,
    j: usize,
    phi: f64,
    v: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    inv_r2: f64,
}

/// Numbers of eight bytes in one [`Bond`].
const BOND_NUMBERS: usize = size_of::<Bond>() / size_of::<f64>();

/// `(r^{-n}, r^{-m})` at squared separation `r2`, with `a = 1`.
fn reduced_powers(r2: f64, n_exp: i32, m_exp: i32) -> (f64, f64) {
    let inv2 = 1.0 / r2;
    let inv6 = inv2 * inv2 * inv2;
    let phi = match m_exp {
        6 => inv6,
        8 => inv6 * inv2,
        _ => r2.sqrt().powi(-m_exp),
    };
    let v = match n_exp {
        12 => inv6 * inv6,
        10 => inv6 * inv2 * inv2,
        9 => inv6 * inv2 / r2.sqrt(),
        _ => r2.sqrt().powi(-n_exp),
    };
    (v, phi)
}

impl Objective<f64> for SuttonChen {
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

impl Gradient<f64> for SuttonChen {
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        self.value_and_gradient(x).1
    }

    fn dim(&self) -> usize {
        3 * self.n_points
    }
}

impl DifferentiableObjective<f64> for SuttonChen {
    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        SuttonChen::value_and_gradient(self, x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FAMILIES: [SuttonChenFamily; 3] = [
        SuttonChenFamily::Sc12_6,
        SuttonChenFamily::Sc9_6,
        SuttonChenFamily::Sc10_8,
    ];
    /// Separation of the dimer, near the rows' nearest-neighbour distance.
    const DIMER_SEPARATION: f64 = 0.7;
    /// Relative error allowed against the dimer's closed form.
    const DIMER_TOLERANCE: f64 = 1e-8;
    /// Points of the centred icosahedron, the centre and its twelve vertices.
    const ICOSAHEDRON_POINTS: usize = 13;
    /// Radii between which the golden-section search looks for the icosahedron's minimum.
    const RADIUS_BRACKET: (f64, f64) = (0.5, 1.0);
    /// Golden-section steps, far more than double precision needs.
    const GOLDEN_STEPS: usize = 200;
    /// Error allowed against the printed Cambridge energies.
    const CAMBRIDGE_TOLERANCE: f64 = 5e-4;
    /// Flat coordinates of an irregular four-point cluster.
    const TETRAMER: [f64; 12] = [
        0.0, 0.0, 0.0, 0.8, 0.1, 0.0, 0.2, 0.75, 0.15, -0.3, 0.4, 0.7,
    ];
    /// Step of the central difference.
    const DIFFERENCE_STEP: f64 = 1e-6;
    /// Error allowed between the central difference and the analytic gradient.
    const GRADIENT_TOLERANCE: f64 = 1e-4;

    /// Two atoms: `E = r^{-n} - 2 c r^{-m/2}`.
    #[test]
    fn a_dimer_matches_the_closed_form() {
        let r = DIMER_SEPARATION;
        for family in FAMILIES {
            let p = SuttonChen::new(2, family);
            let x = Array1::from(vec![0.0, 0.0, 0.0, r, 0.0, 0.0]);
            let (e, _) = p.value_and_gradient(x.view());
            let closed = r.powi(-family.n_exp()) - 2.0 * family.c() * r.powi(-family.m_exp() / 2);
            assert!(
                (e - closed).abs() < DIMER_TOLERANCE * closed.abs().max(1.0),
                "{}: {e} vs {closed}",
                family.label()
            );
        }
    }

    /// Centre plus the twelve vertices of a regular icosahedron at `radius`.
    fn icosahedron(radius: f64) -> Array1<f64> {
        let phi = (1.0 + 5.0_f64.sqrt()) / 2.0;
        let scale = radius / (1.0 + phi * phi).sqrt();
        let mut x = vec![0.0; 3];
        for (a, b) in [(1.0, phi), (-1.0, phi), (1.0, -phi), (-1.0, -phi)] {
            for v in [[0.0, a, b], [a, b, 0.0], [b, 0.0, a]] {
                x.extend(v.iter().map(|c| c * scale));
            }
        }
        Array1::from(x)
    }

    /// The thirteen-point icosahedron has one free length, so minimising the
    /// energy over that length gives the Cambridge minimum of each row.
    #[test]
    fn the_icosahedron_matches_the_cambridge_energy() {
        let printed = [-10968.5082, -2808.5765, -3280.3843];
        for (family, want) in FAMILIES.into_iter().zip(printed) {
            let p = SuttonChen::new(ICOSAHEDRON_POINTS, family);
            let energy = |r: f64| p.eval(icosahedron(r).view());
            let (mut lo, mut hi) = RADIUS_BRACKET;
            let g = (5.0_f64.sqrt() - 1.0) / 2.0;
            for _ in 0..GOLDEN_STEPS {
                let a = hi - g * (hi - lo);
                let b = lo + g * (hi - lo);
                if energy(a) < energy(b) {
                    hi = b;
                } else {
                    lo = a;
                }
            }
            let e = energy(0.5 * (lo + hi));
            assert!(
                (e - want).abs() < CAMBRIDGE_TOLERANCE,
                "{}: {e} vs printed {want}",
                family.label()
            );
        }
    }

    #[test]
    fn every_family_parses_from_its_label() {
        for family in FAMILIES {
            assert_eq!(SuttonChenFamily::parse(family.label()), Some(family));
        }
        assert_eq!(SuttonChenFamily::parse("8-4"), None);
    }

    #[test]
    fn the_gradient_matches_a_central_difference() {
        for family in FAMILIES {
            gradient_matches(family);
        }
    }

    /// The 10-8 row is the reduced Doye–Wales form of the Todd–Lynden-Bell
    /// gold parameters: `n = 10`, `m = 8`, `c = 34.408`, `ε = 1`, `a = 1`.
    /// The second evaluation is an independent transcription of that formula,
    /// on one shared geometry.
    #[test]
    fn the_gold_row_matches_an_independent_evaluation_to_1e_8() {
        let family = SuttonChenFamily::Sc10_8;
        assert_eq!(
            (family.n_exp(), family.m_exp(), family.c()),
            (10, 8, 34.408)
        );
        let dimer = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let closed = 1.0 - 2.0 * 34.408;
        let pot = SuttonChen::new(2, family);
        let (dimer_energy, _) = pot.value_and_gradient(Array1::from(dimer.to_vec()).view());
        assert!((dimer_energy - closed).abs() < 1e-8);
        assert!((independent_gold(&dimer) - closed).abs() < 1e-8);
        let tetramer = SuttonChen::new(TETRAMER.len() / 3, family);
        let (energy, _) = tetramer.value_and_gradient(Array1::from(TETRAMER.to_vec()).view());
        assert!((energy - independent_gold(&TETRAMER)).abs() < 1e-8);
    }

    /// `E = Σ_{i<j} r^{-n} − c Σ_i sqrt(Σ_{j≠i} r^{-m})` at `a = 1`.
    fn independent_gold(x: &[f64]) -> f64 {
        let n_points = x.len() / 3;
        let mut rho = vec![0.0; n_points];
        let mut pair = 0.0;
        for i in 0..n_points {
            for j in (i + 1)..n_points {
                let dx = x[3 * i] - x[3 * j];
                let dy = x[3 * i + 1] - x[3 * j + 1];
                let dz = x[3 * i + 2] - x[3 * j + 2];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 <= 1e-24 {
                    continue;
                }
                let r = r2.sqrt();
                pair += r.powi(-10);
                let phi = r.powi(-8);
                rho[i] += phi;
                rho[j] += phi;
            }
        }
        pair - 34.408 * rho.iter().map(|value| value.sqrt()).sum::<f64>()
    }

    fn gradient_matches(family: SuttonChenFamily) {
        let p = SuttonChen::new(TETRAMER.len() / 3, family);
        let x = Array1::from(TETRAMER.to_vec());
        let (e0, g) = p.value_and_gradient(x.view());
        let eps = DIFFERENCE_STEP;
        for k in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[k] += eps;
            xm[k] -= eps;
            let num = (p.eval(xp.view()) - p.eval(xm.view())) / (2.0 * eps);
            assert!(
                (num - g[k]).abs() < GRADIENT_TOLERANCE,
                "{} component {k}: numeric {num} analytic {} energy {e0}",
                family.label(),
                g[k]
            );
        }
    }
}
