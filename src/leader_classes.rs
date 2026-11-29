//! Leader classes of the atoms of a set of frames.
//!
//! Every atom of every frame gets one row of [`crate::soap::local_nu3_z`], the SOAP
//! power spectrum and four-body scalars of its neighbour cloud. The rows of
//! all frames are pooled and leader-clustered: a row joins the nearest
//! existing leader within the radius, otherwise it becomes a new leader. Two
//! atoms share a class when their rows join the same leader, whichever frame
//! they come from, so classes compare across frames.
//!
//! This is not DECAF (Lai et al., J. Chem. Phys. 159, 024129 (2023)), which
//! embeds the environments by classical MDS and clusters them by mean shift.
//! The `landfold` crate implements that one. The two share only the idea of
//! classifying atomic environments.
//!
//! The default radius is the one of `examples/leader_local_classes.rs`: half
//! the median distance between a subsample of at most about 200 pooled rows,
//! leaving out distances at rounding level between copies of one
//! environment.
//! It follows the units of the coordinates, so it needs no rescaling between
//! Lennard-Jones and Angstrom inputs. `ENVIRONMENT_RADIUS` of the packing module
//! is the fixed radius of the Lennard-Jones packing book, not this one.
//!
//! Coordinates are Cartesian and free of a cell: the rows see no periodic
//! image.
//!
//! The rows are always anneal's own [`crate::soap::local_nu3_z`], whatever the
//! features: it is faster than featomic and carries the analytic Jacobians
//! the hop moves pull back through. With the `featomic` feature,
//! [`featomic_rows`] builds the same rows on featomic's spherical expansion
//! (a Dirac density without the centre and these radial functions as a
//! tabulated basis). It is a reference only: the tests check that both give
//! the same rows and the same classes, and `examples/leader_rows_cost.rs` times
//! them. No classification path calls it.

use ndarray::Array2;

use crate::soap::SoapSpec;

/// Pooled leader classes of the atoms of several frames.
#[derive(Clone, Debug, PartialEq)]
pub struct AtomClasses {
    /// One class index per atom, per frame.
    pub classes: Vec<Vec<usize>>,
    /// The leader radius used, in the descriptor's own distance.
    pub radius: f64,
    /// Number of classes (leaders).
    pub leaders: usize,
    /// Where the rows came from: always `"anneal"`.
    pub descriptor: &'static str,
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
/// `examples/leader_local_classes.rs`.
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
    let mut rows = Vec::with_capacity(frames.len());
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
        rows.push(descriptor_rows(frame, species, spec));
    }
    Ok(leader_classes(&rows, radius))
}

/// Pooled leader classes of per-frame descriptor rows.
///
/// [`atom_classes`] on rows already computed; the featomic cross-check
/// classifies both descriptors through this one rule.
pub fn leader_classes(rows: &[Array2<f64>], radius: Option<f64>) -> AtomClasses {
    let pooled: Vec<Vec<f64>> = rows
        .iter()
        .flat_map(|frame| frame.rows().into_iter().map(|row| row.to_vec()))
        .collect();
    let sizes: Vec<usize> = rows.iter().map(Array2::nrows).collect();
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
    let mut classes = Vec::with_capacity(sizes.len());
    let mut offset = 0;
    for atoms in sizes {
        classes.push(flat[offset..offset + atoms].to_vec());
        offset += atoms;
    }
    AtomClasses {
        classes,
        radius,
        leaders: leaders.len(),
        descriptor: DESCRIPTOR,
    }
}

/// The descriptor every classification uses.
const DESCRIPTOR: &str = "anneal";

/// The leader-class rows of one frame: [`crate::soap::local_nu3_z`].
pub fn descriptor_rows(x: &[f64], species: Option<&[u32]>, spec: SoapSpec) -> Array2<f64> {
    crate::soap::local_nu3_z(ndarray::ArrayView1::from(x), spec, species)
}

/// The rows of [`crate::soap::local_nu3_z`] built on featomic's spherical
/// expansion, as the reference the tests compare against.
#[cfg(feature = "featomic")]
pub mod featomic_rows {
    use std::cell::RefCell;
    use std::collections::HashMap;

    use featomic::systems::UnitCell;
    use featomic::types::Vector3D;
    use featomic::{CalculationOptions, Calculator, SimpleSystem, System};
    use ndarray::Array2;

    use crate::soap::{SoapSpec, dweight_n, weight_n};

    /// Spline points of the tabulated radial basis over `[0, rcut]`.
    ///
    /// The spline is cubic Hermite with exact derivatives; at this spacing
    /// (under 0.002 A at a 3.5 A cutoff) the rows agree with [`crate::soap::local_nu3_z`]
    /// to about 1e-11 relative.
    pub const SPLINE_POINTS: usize = 2049;

    thread_local! {
        /// One calculator per spec: the tabulated hypers are built once.
        static CALCULATORS: RefCell<HashMap<(usize, usize, u64), Calculator>> =
            RefCell::new(HashMap::new());
    }

    fn lm_index(l: usize, m: i32) -> usize {
        l * l + (m + l as i32) as usize
    }

    /// Native hypers: Dirac density without the centre, step cutoff, and the
    /// anneal radial functions (cutoff included) tabulated for every `l`.
    pub fn hypers(spec: SoapSpec) -> String {
        let rcut = spec.rcut_nn;
        let points: Vec<serde_json::Value> = (0..SPLINE_POINTS)
            .map(|k| {
                let r = rcut * k as f64 / (SPLINE_POINTS - 1) as f64;
                let values: Vec<f64> = (0..spec.n_max).map(|n| weight_n(n, r, rcut)).collect();
                let derivatives: Vec<f64> =
                    (0..spec.n_max).map(|n| dweight_n(n, r, rcut)).collect();
                serde_json::json!({"position": r, "values": values, "derivatives": derivatives})
            })
            .collect();
        let tabulated = serde_json::json!({"type": "Tabulated", "points": points});
        let by_angular: serde_json::Map<String, serde_json::Value> = (0..=spec.l_max)
            .map(|l| (l.to_string(), tabulated.clone()))
            .collect();
        serde_json::json!({
            "cutoff": {"radius": rcut, "smoothing": {"type": "Step"}},
            "density": {"type": "DiracDelta", "center_atom_weight": 0.0},
            "basis": {"type": "Explicit", "by_angular": by_angular},
        })
        .to_string()
    }

    fn channels(species: Option<&[u32]>) -> Vec<u32> {
        match species {
            None => vec![0],
            Some(z) => {
                let mut u = z.to_vec();
                u.sort_unstable();
                u.dedup();
                if u.is_empty() { vec![0] } else { u }
            }
        }
    }

    /// Spherical expansion `c[((atom * n_chan + ch) * n_max + n) * n_lm + lm]`.
    pub fn expansion(x: &[f64], species: Option<&[u32]>, spec: SoapSpec) -> (Vec<f64>, usize) {
        let n_at = x.len() / 3;
        let chans = channels(species);
        let n_chan = chans.len();
        let n_lm = (spec.l_max + 1) * (spec.l_max + 1);
        let stride = spec.n_max * n_lm;
        let mut c = vec![0.0; n_at * n_chan * stride];
        if n_at < 2 {
            return (c, n_chan);
        }
        let mut system = SimpleSystem::new(UnitCell::infinite());
        for i in 0..n_at {
            let z = species.map_or(0, |s| s[i]) as i32;
            system.add_atom(z, Vector3D::new(x[3 * i], x[3 * i + 1], x[3 * i + 2]));
        }
        let mut systems = vec![Box::new(system) as Box<dyn System>];
        let key = (spec.n_max, spec.l_max, spec.rcut_nn.to_bits());
        let out = CALCULATORS.with(|cache| {
            let mut cache = cache.borrow_mut();
            let calc = cache.entry(key).or_insert_with(|| {
                Calculator::new("spherical_expansion", hypers(spec))
                    .expect("featomic rejected the leader-class hypers")
            });
            calc.compute(&mut systems, CalculationOptions::default())
                .expect("featomic spherical_expansion failed")
        });
        let keys = out.keys();
        let names = keys.names();
        let col = |name: &str| names.iter().position(|&s| s == name).expect("key column");
        let (l_col, nt_col) = (col("o3_lambda"), col("neighbor_type"));
        for idx in 0..keys.count() {
            let l = keys[idx][l_col].i32() as usize;
            if l > spec.l_max {
                continue;
            }
            let neighbor = keys[idx][nt_col].i32() as u32;
            let Some(ch) = chans.iter().position(|&z| z == neighbor) else {
                continue;
            };
            let block = out.block_by_id(idx);
            let values = block.values().to_array();
            let samples = block.samples();
            let atom_col = samples
                .names()
                .iter()
                .position(|&s| s == "atom")
                .expect("atom sample");
            // values: (samples, 2l + 1 components, n_max properties)
            for row in 0..values.shape()[0] {
                let atom = samples[row][atom_col].usize();
                for (k, m) in (-(l as i32)..=(l as i32)).enumerate() {
                    for n in 0..spec.n_max {
                        c[(atom * n_chan + ch) * stride + n * n_lm + lm_index(l, m)] =
                            values[[row, k, n]];
                    }
                }
            }
        }
        (c, n_chan)
    }

    /// [`crate::soap::local_nu3_z`] rows from featomic's expansion.
    pub fn rows(x: &[f64], species: Option<&[u32]>, spec: SoapSpec) -> Array2<f64> {
        let n_at = x.len() / 3;
        let (c, n_chan) = expansion(x, species, spec);
        let n_lm = (spec.l_max + 1) * (spec.l_max + 1);
        let stride = spec.n_max * n_lm;
        let d0 = spec.dim();
        let d1 = spec.nu3_dim();
        let mut out = Array2::<f64>::zeros((n_at, n_chan * (d0 + d1)));
        for i in 0..n_at {
            for ch in 0..n_chan {
                let cc = &c[(i * n_chan + ch) * stride..(i * n_chan + ch + 1) * stride];
                let mut t = 0;
                for n in 0..spec.n_max {
                    for np in n..spec.n_max {
                        for l in 0..=spec.l_max {
                            let mut s = 0.0;
                            for m in -(l as i32)..=(l as i32) {
                                let lm = lm_index(l, m);
                                s += cc[n * n_lm + lm] * cc[np * n_lm + lm];
                            }
                            out[[i, ch * d0 + t]] = s;
                            t += 1;
                        }
                    }
                }
                let b = crate::ace::from_c(cc, spec.n_max, spec.l_max);
                for (t, v) in b.iter().enumerate() {
                    out[[i, n_chan * d0 + ch * d1 + t]] = *v;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "featomic")]
    use crate::soap::local_nu3_z;
    #[cfg(feature = "featomic")]
    use ndarray::ArrayView1;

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

    /// A non-symmetric molecule with three species and a bonded cluster.
    #[cfg(feature = "featomic")]
    fn mixed() -> (Vec<f64>, Vec<u32>) {
        let x = vec![
            0.0, 0.0, 0.0, 1.21, 0.1, -0.05, -0.62, 1.05, 0.2, -0.7, -0.98, 0.31, 2.3, -0.7, 0.4,
            1.4, 1.2, -0.9, 3.1, 0.2, 1.1, -1.5, 1.9, -0.6, 0.2, -1.8, 1.4, 2.9, -1.6, -0.5,
        ];
        (x, vec![6, 6, 8, 1, 7, 1, 1, 1, 1, 1])
    }

    #[cfg(feature = "featomic")]
    #[test]
    fn featomic_rows_reproduce_local_nu3_z() {
        for (x, z) in [ethane(), mixed()] {
            let spec = angstrom();
            let own = local_nu3_z(ArrayView1::from(x.as_slice()), spec, Some(&z));
            let featomic = featomic_rows::rows(&x, Some(&z), spec);
            assert_eq!(own.dim(), featomic.dim());
            let scale = own.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
            let worst = own
                .iter()
                .zip(featomic.iter())
                .fold(0.0_f64, |a, (p, q)| a.max((p - q).abs()));
            assert!(
                worst <= 1e-9 * scale,
                "rows differ by {worst} at scale {scale}"
            );
            let species_free = featomic_rows::rows(&x, None, spec);
            let own_free = local_nu3_z(ArrayView1::from(x.as_slice()), spec, None);
            let worst = own_free
                .iter()
                .zip(species_free.iter())
                .fold(0.0_f64, |a, (p, q)| a.max((p - q).abs()));
            assert!(worst <= 1e-9 * scale);
        }
    }

    #[test]
    fn classes_always_come_from_anneal() {
        let (x, z) = ethane();
        let result = atom_classes(&[x], Some(&z), angstrom(), None).unwrap();
        assert_eq!(result.descriptor, "anneal");
    }

    /// Frames of an xyz file (several frames, Angstrom or reduced units).
    #[cfg(feature = "featomic")]
    fn xyz_frames(text: &str) -> (Vec<Vec<f64>>, Vec<u32>) {
        let z_of = |s: &str| match s {
            "H" => 1,
            "C" => 6,
            "O" => 8,
            "Mg" => 12,
            "Br" => 35,
            _ => 0,
        };
        let lines: Vec<&str> = text.lines().collect();
        let (mut frames, mut species, mut at) = (Vec::new(), Vec::new(), 0);
        while at < lines.len() && !lines[at].trim().is_empty() {
            let n: usize = lines[at].trim().parse().expect("atom count");
            let body = &lines[at + 2..at + 2 + n];
            species = body
                .iter()
                .map(|l| z_of(l.split_whitespace().next().unwrap()))
                .collect();
            frames.push(
                body.iter()
                    .flat_map(|l| l.split_whitespace().skip(1).take(3))
                    .map(|v| v.parse::<f64>().expect("coordinate"))
                    .collect(),
            );
            at += n + 2;
        }
        (frames, species)
    }

    /// The hop-loop descriptor and featomic's expansion give the same rows
    /// (1e-12 relative) and the same leader classes, so they cannot drift
    /// apart: an LJ75 cluster at the packing spec without species, as the
    /// packing book computes it, and the two endpoints of the 37-atom
    /// Grignard reaction of the Birkholz benchmark (C, H, O, Mg, Br) with
    /// species at 3.5 A. `local_nu3_z` takes no cell, so the hop
    /// path has no periodic case to compare.
    #[cfg(feature = "featomic")]
    #[test]
    fn featomic_reference_matches_the_hop_loop_descriptor() {
        let lj = xyz_frames(include_str!("../tests/fixtures/lj75_ico.xyz"));
        let grignard = xyz_frames(include_str!(
            "../tests/fixtures/birkholz-grignard-endpoints.xyz"
        ));
        let cases = [
            (lj.0, None, crate::catalog::PACKING_SPEC),
            (grignard.0, Some(grignard.1), angstrom()),
        ];
        for (frames, species, spec) in cases {
            let species = species.as_deref();
            let own: Vec<_> = frames
                .iter()
                .map(|x| local_nu3_z(ArrayView1::from(x.as_slice()), spec, species))
                .collect();
            let reference: Vec<_> = frames
                .iter()
                .map(|x| featomic_rows::rows(x, species, spec))
                .collect();
            for (a, b) in own.iter().zip(&reference) {
                assert_eq!(a.dim(), b.dim());
                let scale = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                let worst = a
                    .iter()
                    .zip(b.iter())
                    .fold(0.0_f64, |m, (p, q)| m.max((p - q).abs()));
                assert!(
                    worst <= 1e-12 * scale,
                    "rows differ by {worst} at scale {scale}"
                );
            }
            let ours = leader_classes(&own, None);
            let theirs = leader_classes(&reference, None);
            assert_eq!(ours.classes, theirs.classes);
            assert_eq!(ours.leaders, theirs.leaders);
        }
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
            atom_classes(std::slice::from_ref(&x), Some(&z[..3]), spec, None),
            Err(AtomClassesError::SpeciesLength(0, 8, 3))
        );
        assert_eq!(
            atom_classes(&[x], Some(&z), spec, Some(f64::NAN)),
            Err(AtomClassesError::Radius)
        );
    }
}
