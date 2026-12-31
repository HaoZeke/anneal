//! Gupta potential in the Cleri–Rosato form.
//!
//! The total energy is
//!
//! ```text
//! E = Σ_{i<j} 2 A_{ij} exp(−p_{ij} (r_{ij}/r0_{ij} − 1))
//!   − Σ_i √(Σ_{j≠i} ξ_{ij}² exp(−2 q_{ij} (r_{ij}/r0_{ij} − 1)))
//! ```
//!
//! which is the pair-plus-embedding form Doye writes for the Cambridge
//! zinc and cadmium clusters. A pure metal is the one-species case.
//! Copper–gold uses one parameter triple for each of Cu–Cu, Au–Au and
//! Cu–Au. There is no cutoff: the Cambridge minima reproduced here are
//! the all-pairs sums.

use eindir_core::Objective;
use eindir_core::bounds::Bounds;
use eindir_core::gradient::{DifferentiableObjective, Gradient};
use ndarray::{Array1, ArrayView1};

use crate::error::InputError;
use crate::input::argument;

/// One ordered pair of species in a [`Gupta`] cluster.
#[derive(Debug, Clone, Copy)]
struct GuptaPair {
    a: f64,
    xi: f64,
    p: f64,
    q: f64,
    r0: f64,
}

/// Cleri–Rosato zinc, from Doye, Phys. Rev. B 68, 195418 (2003), Table 1.
///
/// Lengths are in units of `r0`, which is how the Cambridge point files
/// are written. `A = 0.1477` eV, `ξ = 0.8900` eV, `p = 9.689`, `q = 4.602`.
const ZINC: GuptaPair = GuptaPair {
    a: 0.1477,
    xi: 0.8900,
    p: 9.689,
    q: 4.602,
    r0: 1.0,
};

/// Copper parameters used for the Cambridge Au–Cu archives.
///
/// Darby, Mortimer-Jones, Johnston and Roberts, J. Chem. Phys. 116, 1536
/// (2002), model Cu–Au with this Cleri–Rosato row. `A`, `ξ`, `p`, `q`,
/// `r0` are in eV and Å.
const COPPER: GuptaPair = GuptaPair {
    a: 0.0855,
    xi: 1.224,
    p: 10.960,
    q: 2.278,
    r0: 2.556,
};

/// Gold parameters from the same Darby Cu–Au set.
const GOLD: GuptaPair = GuptaPair {
    a: 0.2061,
    xi: 1.790,
    p: 10.229,
    q: 4.036,
    r0: 2.884,
};

/// Platinum parameters from Cleri and Rosato, Phys. Rev. B 48, 22 (1993).
///
/// The row is the one reproduced by Guedes-Sobrinho, Freire, da Silva and
/// Galvão, Eur. Phys. J. B 91, 170 (2018), Table 1, and by the Pele
/// documentation of the same table. `A`, `ξ`, `p`, `q`, `r0` are in eV
/// and Å.
const PLATINUM: GuptaPair = GuptaPair {
    a: 0.2975,
    xi: 2.695,
    p: 10.612,
    q: 4.004,
    r0: 2.775,
};

/// Platinum–copper cross term, the arithmetic mean of the pure rows.
///
/// Guedes-Sobrinho et al. write the heteronuclear parameters as
/// `w P(Cu) + (1 − w) P(Pt)`. The symmetric choice `w = 0.5` is the
/// midpoint of that scan. `A = 0.1915` eV, `ξ = 1.9595` eV,
/// `p = 10.786`, `q = (2.278 + 4.004) / 2`, `r0 = 2.6655` Å.
/// That `q` is the copper and platinum average, which prints as 3.141
/// and is not π.
const PLATINUM_COPPER: GuptaPair = GuptaPair {
    a: 0.1915,
    xi: 1.9595,
    p: 10.786,
    q: (2.278 + 4.004) / 2.0,
    r0: 2.6655,
};

/// Atomic number used for platinum in the species vector.
pub const PLATINUM_Z: u32 = 78;

/// Copper–gold cross term from the same Darby set.
///
/// `r0` is the copper nearest-neighbour distance. With the two pure rows
/// this reproduces the Cambridge `CuAu_38` and `CuAu_55` archives.
const COPPER_GOLD: GuptaPair = GuptaPair {
    a: 0.1539,
    xi: 1.5605,
    p: 11.05,
    q: 3.0475,
    r0: 2.556,
};

/// Atomic number used for copper in the species vector.
pub const COPPER_Z: u32 = 29;

/// Atomic number used for gold in the species vector.
pub const GOLD_Z: u32 = 79;

/// A Gupta cluster with a fixed composition.
///
/// Atom `i` keeps `species[i]` for the whole search. A homotop exchanges
/// coordinates and leaves this vector where it is.
#[derive(Debug, Clone)]
pub struct Gupta {
    n_points: usize,
    /// Species slot of each atom, in `0..n_species`.
    slot: Vec<u8>,
    n_species: usize,
    /// Row-major `n_species * n_species` pair table.
    pairs: Vec<GuptaPair>,
    bounds: Bounds<f64>,
}

impl Gupta {
    /// Zinc cluster of `n_points` atoms, lengths in units of `r0`.
    ///
    /// # Panics
    ///
    /// On fewer than two atoms and on more than the allocator can hold.
    /// [`Self::try_zinc`] returns an error.
    pub fn zinc(n_points: usize) -> Self {
        super::built(Self::try_zinc(n_points))
    }

    /// Checked form of [`Self::zinc`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] for fewer than two atoms or a number of atoms
    /// that does not fit in a machine word, and [`InputError::Memory`] for
    /// more atoms than the allocator can hold.
    ///
    /// ```
    /// use anneal_core::InputError;
    /// use anneal_core::potentials::Gupta;
    /// assert_eq!(Gupta::try_zinc(13)?.n_points(), 13);
    /// assert!(matches!(Gupta::try_zinc(1), Err(InputError::Argument(_))));
    /// assert!(matches!(Gupta::try_zinc(1 << 50), Err(InputError::Memory(_))));
    /// # Ok::<(), InputError>(())
    /// ```
    pub fn try_zinc(n_points: usize) -> Result<Self, InputError> {
        Self::from_counts(n_points, 0, 1, vec![ZINC])
    }

    /// Copper atoms followed by gold atoms.
    ///
    /// The species labels are [`COPPER_Z`] then [`GOLD_Z`]. A homotop keeps
    /// that labeling and exchanges coordinates.
    ///
    /// # Panics
    ///
    /// As [`Self::zinc`]. [`Self::try_copper_gold`] returns an error.
    pub fn copper_gold(n_copper: usize, n_gold: usize) -> Self {
        super::built(Self::try_copper_gold(n_copper, n_gold))
    }

    /// Checked form of [`Self::copper_gold`].
    ///
    /// # Errors
    ///
    /// As [`Self::try_zinc`].
    pub fn try_copper_gold(n_copper: usize, n_gold: usize) -> Result<Self, InputError> {
        Self::from_counts(n_copper, n_gold, 2, Self::copper_gold_pairs())
    }

    fn copper_gold_pairs() -> Vec<GuptaPair> {
        vec![COPPER, COPPER_GOLD, COPPER_GOLD, GOLD]
    }

    /// Copper–gold cluster whose atomic numbers are `labels`, one per atom.
    ///
    /// Cambridge `CuAu_38` files interleave the two species. Type `0` in
    /// those files is copper and type `1` is gold; this method takes the
    /// atomic numbers.
    ///
    /// # Panics
    ///
    /// On fewer than two labels and on a label that is neither copper nor
    /// gold. [`Self::try_elements`] returns an error.
    pub fn elements(labels: &[u32]) -> Self {
        super::built(Self::try_elements(labels))
    }

    /// Checked form of [`Self::elements`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] for fewer than two labels or a label that is
    /// neither [`COPPER_Z`] nor [`GOLD_Z`], and [`InputError::Memory`] when
    /// the allocator cannot hold the cluster.
    pub fn try_elements(labels: &[u32]) -> Result<Self, InputError> {
        crate::input::least(labels.len(), 2, TOO_FEW)?;
        if !labels
            .iter()
            .all(|label| *label == COPPER_Z || *label == GOLD_Z)
        {
            return Err(argument(
                "Gupta.elements labels must be COPPER_Z (29) or GOLD_Z (79)",
            ));
        }
        reserve_cluster(labels.len())?;
        let slot = labels
            .iter()
            .map(|label| u8::from(*label == GOLD_Z))
            .collect();
        Self::from_slots(slot, 2, Self::copper_gold_pairs())
    }

    /// Platinum atoms followed by copper atoms.
    ///
    /// The species labels are `PLATINUM_Z` then [`COPPER_Z`]. A homotop
    /// keeps that labeling and exchanges coordinates.
    ///
    /// # Panics
    ///
    /// As [`Self::zinc`]. [`Self::try_platinum_copper`] returns an error.
    pub fn platinum_copper(n_platinum: usize, n_copper: usize) -> Self {
        super::built(Self::try_platinum_copper(n_platinum, n_copper))
    }

    /// Checked form of [`Self::platinum_copper`].
    ///
    /// # Errors
    ///
    /// As [`Self::try_zinc`].
    pub fn try_platinum_copper(n_platinum: usize, n_copper: usize) -> Result<Self, InputError> {
        Self::from_counts(
            n_platinum,
            n_copper,
            2,
            vec![PLATINUM, PLATINUM_COPPER, PLATINUM_COPPER, COPPER],
        )
    }

    /// A pure platinum cluster.
    ///
    /// # Panics
    ///
    /// As [`Self::zinc`]. [`Self::try_platinum`] returns an error.
    pub fn platinum(n_points: usize) -> Self {
        Self::platinum_copper(n_points, 0)
    }

    /// Checked form of [`Self::platinum`].
    ///
    /// # Errors
    ///
    /// As [`Self::try_zinc`].
    pub fn try_platinum(n_points: usize) -> Result<Self, InputError> {
        Self::try_platinum_copper(n_points, 0)
    }

    /// Species labels parallel to the atoms, platinum then copper.
    ///
    /// # Panics
    ///
    /// On more atoms than the allocator can hold.
    /// [`Self::try_platinum_copper_species`] returns an error.
    pub fn platinum_copper_species(n_platinum: usize, n_copper: usize) -> Vec<u32> {
        super::built(Self::try_platinum_copper_species(n_platinum, n_copper))
    }

    /// Checked form of [`Self::platinum_copper_species`].
    ///
    /// # Errors
    ///
    /// [`InputError::Argument`] for a number of atoms that does not fit in a
    /// machine word and [`InputError::Memory`] for more than the allocator
    /// can hold.
    pub fn try_platinum_copper_species(
        n_platinum: usize,
        n_copper: usize,
    ) -> Result<Vec<u32>, InputError> {
        labels(PLATINUM_Z, n_platinum, COPPER_Z, n_copper)
    }

    /// Homonuclear nearest-neighbour distance of one element, in ångström.
    ///
    /// The like-pair `r0` of the potential. Unknown labels have none.
    pub fn homonuclear_r0(label: u32) -> Option<f64> {
        match label {
            COPPER_Z => Some(COPPER.r0),
            GOLD_Z => Some(GOLD.r0),
            PLATINUM_Z => Some(PLATINUM.r0),
            _ => None,
        }
    }

    /// Species labels parallel to the atoms, copper then gold.
    ///
    /// # Panics
    ///
    /// On more atoms than the allocator can hold.
    /// [`Self::try_copper_gold_species`] returns an error.
    pub fn copper_gold_species(n_copper: usize, n_gold: usize) -> Vec<u32> {
        super::built(Self::try_copper_gold_species(n_copper, n_gold))
    }

    /// Checked form of [`Self::copper_gold_species`].
    ///
    /// # Errors
    ///
    /// As [`Self::try_platinum_copper_species`].
    pub fn try_copper_gold_species(n_copper: usize, n_gold: usize) -> Result<Vec<u32>, InputError> {
        labels(COPPER_Z, n_copper, GOLD_Z, n_gold)
    }

    /// `n_first` atoms of slot 0 followed by `n_second` of slot 1.
    fn from_counts(
        n_first: usize,
        n_second: usize,
        n_species: usize,
        pairs: Vec<GuptaPair>,
    ) -> Result<Self, InputError> {
        let n_points = super::total(n_first, n_second)?;
        crate::input::least(n_points, 2, TOO_FEW)?;
        reserve_cluster(n_points)?;
        let mut slot = vec![0; n_first];
        slot.resize(n_points, 1);
        Self::from_slots(slot, n_species, pairs)
    }

    fn from_slots(
        slot: Vec<u8>,
        n_species: usize,
        pairs: Vec<GuptaPair>,
    ) -> Result<Self, InputError> {
        let n_points = slot.len();
        assert_eq!(pairs.len(), n_species * n_species, "pair table is square");
        assert!(
            slot.iter().all(|index| (*index as usize) < n_species),
            "species slot out of range"
        );
        let r0 = pairs.iter().fold(0.0_f64, |best, pair| best.max(pair.r0));
        let extent = 4.0 * r0 * rgsafemath_core::cbrt_certified(n_points as f64);
        Ok(Self {
            n_points,
            slot,
            n_species,
            pairs,
            bounds: super::cluster_box(n_points, 3, extent)?,
        })
    }

    /// Atoms in the cluster.
    pub fn n_points(&self) -> usize {
        self.n_points
    }

    /// Checked form of [`Self::value_and_gradient`].
    ///
    /// # Errors
    ///
    /// [`InputError::MissingKernels`] before
    /// [`install_rgpot_kernels!`](crate::install_rgpot_kernels) has run, and
    /// [`InputError::Argument`] when `x` has another length than the state.
    pub fn try_value_and_gradient(
        &self,
        x: ArrayView1<f64>,
    ) -> Result<(f64, Array1<f64>), InputError> {
        if super::cluster_kernels().is_none() {
            return Err(InputError::MissingKernels(
                "Gupta requires rgpot kernels".into(),
            ));
        }
        super::check_state("Gupta", x.len(), 3 * self.n_points)?;
        Ok(self.value_and_gradient(x))
    }

    /// Energy and Cartesian gradient in one pair pass.
    ///
    /// The walk is the rgpot kernel: every pair, density in label order,
    /// force from the stored pair derivative. There is no cutoff.
    ///
    /// # Panics
    ///
    /// When `x` has another length than `3 * n_points`, and when no kernels
    /// are installed. [`Self::try_value_and_gradient`] returns an error.
    pub fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let n = self.n_points;
        assert_eq!(x.len(), 3 * n, "Gupta state is 3 coordinates per atom");
        let owned;
        let coordinates = match x.as_slice() {
            Some(slice) => slice,
            None => {
                owned = x.to_vec();
                &owned
            }
        };
        let ns = self.n_species;
        let mut aa = vec![0.0; ns * ns];
        let mut xi = vec![0.0; ns * ns];
        let mut pp = vec![0.0; ns * ns];
        let mut qq = vec![0.0; ns * ns];
        let mut r0 = vec![0.0; ns * ns];
        for (index, pair) in self.pairs.iter().enumerate() {
            aa[index] = pair.a;
            xi[index] = pair.xi;
            pp[index] = pair.p;
            qq[index] = pair.q;
            r0[index] = pair.r0;
        }
        let mut energy = 0.0;
        let mut gradient = vec![0.0; 3 * n];
        // `slot` is one species index per atom and the parameter rows are
        // the square table. The kernel writes one energy and 3n forces.
        let kernels = super::cluster_kernels().unwrap_or_else(|| {
            panic!("Gupta needs the rgpot kernels: call anneal_core::install_rgpot_kernels!()")
        });
        (kernels.gupta)(
            coordinates,
            &self.slot,
            ns,
            &aa,
            &xi,
            &pp,
            &qq,
            &r0,
            &mut energy,
            &mut gradient,
        );
        (energy, Array1::from_vec(gradient))
    }
}

const TOO_FEW: &str = "a Gupta cluster needs at least two atoms";

/// Ask for the box, the slots and the labels of a cluster before any of them
/// is allocated.
fn reserve_cluster(n_points: usize) -> Result<(), InputError> {
    super::state_memory(n_points, 7)
}

/// `n_first` labels `first`, then `n_second` labels `second`.
fn labels(
    first: u32,
    n_first: usize,
    second: u32,
    n_second: usize,
) -> Result<Vec<u32>, InputError> {
    let n = super::total(n_first, n_second)?;
    super::state_memory(n, 1)?;
    let mut species = vec![first; n_first];
    species.resize(n, second);
    Ok(species)
}

impl Objective<f64> for Gupta {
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

impl Gradient<f64> for Gupta {
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        self.value_and_gradient(x).1
    }

    fn dim(&self) -> usize {
        3 * self.n_points
    }
}

impl DifferentiableObjective<f64> for Gupta {
    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        Gupta::value_and_gradient(self, x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coordinates(text: &str) -> Array1<f64> {
        let mut values = Vec::new();
        for line in text.lines() {
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() == 3
                && let Ok(row) = fields
                    .iter()
                    .map(|word| word.parse::<f64>())
                    .collect::<Result<Vec<_>, _>>()
            {
                values.extend(row);
            }
        }
        Array1::from_vec(values)
    }

    /// Cambridge `CuAu_38` row: species `0` is copper and `1` is gold.
    fn copper_gold_file(text: &str) -> (Gupta, Array1<f64>) {
        let mut labels = Vec::new();
        let mut values = Vec::new();
        for line in text.lines() {
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() != 4 {
                continue;
            }
            let Ok(kind) = fields[0].parse::<u32>() else {
                continue;
            };
            let Ok(row) = fields[1..]
                .iter()
                .map(|word| word.parse::<f64>())
                .collect::<Result<Vec<_>, _>>()
            else {
                continue;
            };
            labels.push(if kind == 0 { COPPER_Z } else { GOLD_Z });
            values.extend(row);
        }
        (Gupta::elements(&labels), Array1::from_vec(values))
    }

    #[test]
    fn a_zinc_dimer_at_r0_is_the_closed_form() {
        let pot = Gupta::zinc(2);
        let x = Array1::from_vec(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let energy = pot.eval(x.view());
        let closed = 2.0 * ZINC.a - 2.0 * ZINC.xi;
        assert!(
            (energy - closed).abs() < 1e-12,
            "dimer {energy} against {closed}"
        );
    }

    #[test]
    fn a_platinum_dimer_at_r0_has_the_cleri_rosato_energy() {
        // At r = r0 the Cleri–Rosato sum for one pair is 2A − 2ξ.
        // Platinum: 2×0.2975 − 2×2.695 = −4.795 eV.
        let pot = Gupta::platinum(2);
        let x = Array1::from_vec(vec![0.0, 0.0, 0.0, PLATINUM.r0, 0.0, 0.0]);
        let energy = pot.eval(x.view());
        let closed = 2.0 * PLATINUM.a - 2.0 * PLATINUM.xi;
        assert!((closed + 4.795).abs() < 1e-12);
        assert!(
            (energy - closed).abs() < 1e-12,
            "platinum dimer {energy} against {closed}"
        );
        let mixed = Gupta::platinum_copper(1, 1);
        let y = Array1::from_vec(vec![0.0, 0.0, 0.0, PLATINUM_COPPER.r0, 0.0, 0.0]);
        let mixed_energy = mixed.eval(y.view());
        let mixed_closed = 2.0 * PLATINUM_COPPER.a - 2.0 * PLATINUM_COPPER.xi;
        assert!(
            (mixed_energy - mixed_closed).abs() < 1e-12,
            "Pt–Cu dimer {mixed_energy} against {mixed_closed}"
        );
    }

    #[test]
    fn the_gradient_matches_a_central_difference() {
        let pot = Gupta::zinc(4);
        let x = Array1::from_vec(vec![
            0.0, 0.0, 0.0, 1.05, 0.02, 0.0, 0.4, 0.9, -0.1, 0.2, 0.3, 1.1,
        ]);
        let (_energy, gradient) = pot.value_and_gradient(x.view());
        let step = 1.0e-5;
        for index in 0..x.len() {
            let mut plus = x.clone();
            let mut minus = x.clone();
            plus[index] += step;
            minus[index] -= step;
            let slope = (pot.eval(plus.view()) - pot.eval(minus.view())) / (2.0 * step);
            assert!(
                (gradient[index] - slope).abs() < 1e-7,
                "component {index}: analytic {} central {slope}",
                gradient[index]
            );
        }
    }

    #[test]
    fn trait_methods_match_the_fused_evaluation() {
        let pot = Gupta::copper_gold(2, 2);
        let x = Array1::from_vec(vec![
            0.0, 0.0, 0.0, 2.6, 0.1, 0.0, 1.2, 2.3, 0.2, 1.3, 0.4, 2.5,
        ]);
        let (energy, gradient) = pot.value_and_gradient(x.view());
        assert_eq!(energy, pot.eval(x.view()));
        assert_eq!(gradient, pot.grad(x.view()));
        assert_eq!(Objective::dim(&pot), 12);
    }

    fn holds(pot: &Gupta, text: &str, listed: f64) {
        let x = coordinates(text);
        assert_eq!(x.len(), 3 * pot.n_points());
        let energy = pot.eval(x.view());
        assert!(
            (energy - listed).abs() < 1e-6,
            "energy {energy:.10} is not the Cambridge {listed:.8}"
        );
    }

    #[test]
    fn zinc_reproduces_the_cambridge_minima() {
        // Doye, Phys. Rev. B 68, 195418 (2003), as listed on the Cambridge
        // Cluster Database Gupta zinc table. The point files are in units of r0.
        let cases = [
            (
                13_usize,
                include_str!("../../tests/fixtures/ccd/gupta_zn/13"),
                -17.032142,
            ),
            (
                38,
                include_str!("../../tests/fixtures/ccd/gupta_zn/38"),
                -50.499983,
            ),
            (
                55,
                include_str!("../../tests/fixtures/ccd/gupta_zn/55"),
                -73.310032,
            ),
            (
                75,
                include_str!("../../tests/fixtures/ccd/gupta_zn/75"),
                -100.203580,
            ),
            (
                76,
                include_str!("../../tests/fixtures/ccd/gupta_zn/76"),
                -101.545341,
            ),
            (
                77,
                include_str!("../../tests/fixtures/ccd/gupta_zn/77"),
                -102.900278,
            ),
            (
                78,
                include_str!("../../tests/fixtures/ccd/gupta_zn/78"),
                -104.238674,
            ),
            (
                79,
                include_str!("../../tests/fixtures/ccd/gupta_zn/79"),
                -105.595357,
            ),
            (
                80,
                include_str!("../../tests/fixtures/ccd/gupta_zn/80"),
                -106.927940,
            ),
        ];
        for (n, text, listed) in cases {
            holds(&Gupta::zinc(n), text, listed);
        }
    }

    #[test]
    fn copper_gold_reproduces_the_cambridge_archive() {
        // Cambridge Cluster Database CuAu_38, energies from the file headers.
        // The same Cleri–Rosato table hits every composition in that archive
        // to better than 1e-8; these five lock the pure limits and a mix.
        let cases = [
            (
                0_usize,
                38_usize,
                include_str!("../../tests/fixtures/ccd/cuau38/Cu0Au38.txt"),
                -130.54001708,
            ),
            (
                38,
                0,
                include_str!("../../tests/fixtures/ccd/cuau38/Cu38Au0.txt"),
                -108.96759055,
            ),
            (
                6,
                32,
                include_str!("../../tests/fixtures/ccd/cuau38/Cu6Au32.txt"),
                -130.79994836,
            ),
            (
                19,
                19,
                include_str!("../../tests/fixtures/ccd/cuau38/Cu19Au19.txt"),
                -122.99148391,
            ),
            (
                34,
                4,
                include_str!("../../tests/fixtures/ccd/cuau38/Cu34Au4.txt"),
                -112.21399705,
            ),
        ];
        for (_n_copper, _n_gold, text, listed) in cases {
            let (pot, x) = copper_gold_file(text);
            let energy = pot.eval(x.view());
            assert!(
                (energy - listed).abs() < 1e-6,
                "energy {energy:.10} is not the Cambridge {listed:.8}"
            );
        }
    }
}
