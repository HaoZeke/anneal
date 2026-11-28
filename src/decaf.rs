//! DECAF classes of the atoms of a set of frames.
//!
//! Every atom of every frame gets one row of [`local_nu3_z`], the SOAP
//! power spectrum and four-body scalars of its neighbour cloud. The rows of
//! all frames are pooled and leader-clustered: a row joins the nearest
//! existing leader within the radius, otherwise it becomes a new leader. Two
//! atoms share a class when their rows join the same leader, whichever frame
//! they come from, so classes compare across frames.
//!
//! The default radius is the one of `examples/decaf_local_classes.rs`: half
//! the median distance between a subsample of at most about 200 pooled rows,
//! leaving out distances at rounding level between copies of one
//! environment.
//! It follows the units of the coordinates, so it needs no rescaling between
//! Lennard-Jones and Angstrom inputs. `ENVIRONMENT_RADIUS` of the packing module
//! is the fixed radius of the Lennard-Jones packing book, not this one.
//!
//! Coordinates are Cartesian and free of a cell: the rows see no periodic
//! image.

use ndarray::ArrayView1;

use crate::soap::{SoapSpec, local_nu3_z};

/// Pooled leader classes of the atoms of several frames.
#[derive(Clone, Debug, PartialEq)]
pub struct AtomClasses {
    /// One class index per atom, per frame.
    pub classes: Vec<Vec<usize>>,
    /// The leader radius used, in the descriptor's own distance.
    pub radius: f64,
    /// Number of classes (leaders).
    pub leaders: usize,
}

/// Why the atoms of a set of frames cannot be classified.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum AtomClassesError {
    #[error("at least one frame is required")]
    /// No frame was given.
    NoFrames,
    #[error("frame {0} holds {1} values, not a whole number of atoms")]
    /// A frame's coordinate count is not a multiple of three.
    Ragged(usize, usize),
    #[error("frame {0} holds {1} atoms where the species list names {2}")]
    /// The species list does not match a frame's atom count.
    SpeciesLength(usize, usize, usize),
    #[error("coordinates must be finite")]
    /// A coordinate is not finite.
    NonFinite,
    #[error("the neighbour cutoff must be positive and finite")]
    /// The neighbour cutoff is not positive and finite.
    Cutoff,
    #[error("the leader radius must be non-negative and finite")]
    /// The leader radius is negative or not finite.
    Radius,
}

/// Rows closer than this fraction of the largest pooled distance are
/// rounding copies of one environment, not a distance between two.
const ROUNDING_FRACTION: f64 = 1e-9;

/// Half the median distance between distinct rows of a subsample.
///
/// Distances at rounding level are left out of the median. A symmetric
/// molecule has more identical pairs than distinct ones (the six hydrogens
/// of ethane), and their median is zero, which would split equivalent atoms
/// on rounding noise. On a cluster or a molecule without such symmetry the
/// distinct distances are all of them and the rule is the half median of
/// `examples/decaf_local_classes.rs`.
fn default_radius(rows: &[Vec<f64>]) -> f64 {
    let step = (rows.len() / 200).max(1);
    let sample: Vec<&Vec<f64>> = rows.iter().step_by(step).collect();
    let mut distances = Vec::new();
    for (i, a) in sample.iter().enumerate() {
        for b in sample.iter().skip(i + 1) {
            distances.push(distance(a, b));
        }
    }
    let largest = distances.iter().copied().fold(0.0, f64::max);
    distances.retain(|&d| d > ROUNDING_FRACTION * largest);
    if distances.is_empty() {
        return 0.0;
    }
    distances.sort_by(f64::total_cmp);
    0.5 * distances[distances.len() / 2]
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(p, q)| (p - q) * (p - q))
        .sum::<f64>()
        .sqrt()
}

/// Classify every atom of `frames` (flat `x y z` coordinates) by pooled
/// leader clustering of its `local_nu3_z` row.
///
/// `species` gives one atomic number per atom, shared by every frame, and
/// splits the neighbour density by element; `None` treats all atoms as one
/// species. `radius` of `None` takes the half-median default.
pub fn atom_classes(
    frames: &[Vec<f64>],
    species: Option<&[u32]>,
    spec: SoapSpec,
    radius: Option<f64>,
) -> Result<AtomClasses, AtomClassesError> {
    if frames.is_empty() {
        return Err(AtomClassesError::NoFrames);
    }
    if !(spec.rcut_nn > 0.0 && spec.rcut_nn.is_finite()) {
        return Err(AtomClassesError::Cutoff);
    }
    if let Some(radius) = radius
        && !(radius >= 0.0 && radius.is_finite())
    {
        return Err(AtomClassesError::Radius);
    }
    let mut pooled = Vec::new();
    let mut sizes = Vec::with_capacity(frames.len());
    for (index, frame) in frames.iter().enumerate() {
        if !frame.len().is_multiple_of(3) {
            return Err(AtomClassesError::Ragged(index, frame.len()));
        }
        if frame.iter().any(|value| !value.is_finite()) {
            return Err(AtomClassesError::NonFinite);
        }
        let atoms = frame.len() / 3;
        if let Some(species) = species
            && species.len() != atoms
        {
            return Err(AtomClassesError::SpeciesLength(index, atoms, species.len()));
        }
        let rows = local_nu3_z(ArrayView1::from(frame.as_slice()), spec, species);
        pooled.extend(rows.rows().into_iter().map(|row| row.to_vec()));
        sizes.push(atoms);
    }
    let radius = radius.unwrap_or_else(|| default_radius(&pooled));
    let mut leaders: Vec<&Vec<f64>> = Vec::new();
    let mut flat = Vec::with_capacity(pooled.len());
    for row in &pooled {
        let nearest = leaders
            .iter()
            .enumerate()
            .map(|(class, leader)| (class, distance(leader, row)))
            .filter(|&(_, d)| d <= radius)
            .min_by(|a, b| a.1.total_cmp(&b.1));
        match nearest {
            Some((class, _)) => flat.push(class),
            None => {
                leaders.push(row);
                flat.push(leaders.len() - 1);
            }
        }
    }
    let mut classes = Vec::with_capacity(frames.len());
    let mut offset = 0;
    for atoms in sizes {
        classes.push(flat[offset..offset + atoms].to_vec());
        offset += atoms;
    }
    Ok(AtomClasses {
        classes,
        radius,
        leaders: leaders.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ethane, staggered and exactly symmetric: two methyl carbons and six
    /// equivalent hydrogens.
    fn ethane() -> (Vec<f64>, Vec<u32>) {
        let mut x = vec![0.0, 0.0, 0.765, 0.0, 0.0, -0.765];
        for (offset, z) in [(0.0, 1.164), (60.0, -1.164)] {
            for k in 0..3 {
                let angle = (offset + 120.0 * k as f64).to_radians();
                x.extend([1.018 * angle.cos(), 1.018 * angle.sin(), z]);
            }
        }
        (x, vec![6, 6, 1, 1, 1, 1, 1, 1])
    }

    fn angstrom() -> SoapSpec {
        SoapSpec {
            rcut_nn: 3.5,
            ..SoapSpec::default()
        }
    }

    #[test]
    fn symmetric_atoms_share_a_class_and_species_split() {
        let (x, z) = ethane();
        let result = atom_classes(&[x], Some(&z), angstrom(), Some(1e-6)).unwrap();
        let c = &result.classes[0];
        assert_eq!(c[0], c[1]);
        assert!(c[2..].iter().all(|&k| k == c[2]));
        assert_ne!(c[0], c[2]);
        assert_eq!(result.leaders, 2);
    }

    #[test]
    fn classes_compare_across_frames_and_rigid_motion() {
        let (x, z) = ethane();
        let moved: Vec<f64> = x
            .chunks(3)
            .flat_map(|p| [p[1] + 4.0, -p[0] - 2.0, p[2] + 1.0])
            .collect();
        let result = atom_classes(&[x, moved], Some(&z), angstrom(), Some(1e-6)).unwrap();
        assert_eq!(result.classes[0], result.classes[1]);
    }

    #[test]
    fn default_radius_ignores_rounding_copies_of_one_environment() {
        // Most pairs of staggered ethane are copies of one environment; a
        // median over all pairs would be zero and split them on rounding.
        let (x, z) = ethane();
        let result = atom_classes(&[x], Some(&z), angstrom(), None).unwrap();
        assert!(result.radius > 1e-6);
        assert_eq!(result.leaders, 2);
    }

    #[test]
    fn malformed_input_is_refused() {
        let (x, z) = ethane();
        let spec = angstrom();
        assert_eq!(
            atom_classes(&[], None, spec, None),
            Err(AtomClassesError::NoFrames)
        );
        assert_eq!(
            atom_classes(&[vec![0.0; 4]], None, spec, None),
            Err(AtomClassesError::Ragged(0, 4))
        );
        assert_eq!(
            atom_classes(&[x.clone()], Some(&z[..3]), spec, None),
            Err(AtomClassesError::SpeciesLength(0, 8, 3))
        );
        assert_eq!(
            atom_classes(&[x], Some(&z), spec, Some(f64::NAN)),
            Err(AtomClassesError::Radius)
        );
    }
}
