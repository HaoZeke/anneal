//! Self-contained cutoff neighbour lists for open, fully periodic, and
//! partly periodic triclinic cells.

use ndarray::ArrayView1;

/// Failure returned when a periodic cell cannot define lattice widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum NeighborError {
    /// Cell vectors are nonfinite or linearly dependent.
    #[error("periodic simulation cell is singular or nonfinite")]
    SingularCell,
}

/// Sorted adjacency lists under a fixed absolute cutoff on open coordinates.
#[derive(Debug, Clone)]
pub struct NeighborTable {
    cutoff2: f64,
    lists: Vec<Vec<usize>>,
}

impl NeighborTable {
    /// Exact all-pairs construction for flat `3N` Cartesian coordinates.
    pub fn build_naive(x: ArrayView1<f64>, n: usize, cutoff: f64) -> Self {
        let cutoff2 = cutoff * cutoff;
        let mut lists = vec![Vec::new(); n];
        for i in 0..n {
            for j in (i + 1)..n {
                if Self::dist2(x, i, j) < cutoff2 {
                    lists[i].push(j);
                    lists[j].push(i);
                }
            }
        }
        Self { cutoff2, lists }
    }

    fn dist2(x: ArrayView1<f64>, i: usize, j: usize) -> f64 {
        let dx = x[3 * i] - x[3 * j];
        let dy = x[3 * i + 1] - x[3 * j + 1];
        let dz = x[3 * i + 2] - x[3 * j + 2];
        dx * dx + dy * dy + dz * dz
    }

    /// Number of centres in the table.
    pub fn len(&self) -> usize {
        self.lists.len()
    }

    /// Whether the table contains no centres.
    pub fn is_empty(&self) -> bool {
        self.lists.is_empty()
    }

    /// Neighbours of `i`, sorted ascending.
    pub fn neighbors(&self, i: usize) -> &[usize] {
        &self.lists[i]
    }

    /// Coordination of `i`.
    pub fn degree(&self, i: usize) -> usize {
        self.lists[i].len()
    }

    /// Squared cutoff stored by the table.
    pub fn cutoff2(&self) -> f64 {
        self.cutoff2
    }
}

/// One neighbour inside a cutoff, with the displacement from the centre.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CutoffNeighbour {
    /// Index of the neighbour atom.
    pub index: usize,
    /// Cartesian displacement from the centre to the chosen image.
    pub displacement: [f64; 3],
    /// Length of `displacement`.
    pub distance: f64,
}

/// Cutoff pairs on a free cluster. No coordinate is wrapped.
///
/// `inclusive` keeps a pair whose distance equals `cutoff`.
pub fn open_cutoff_pairs(
    positions: &[[f64; 3]],
    cutoff: f64,
    inclusive: bool,
) -> Vec<Vec<CutoffNeighbour>> {
    let n = positions.len();
    let mut lists = vec![Vec::new(); n];
    if n == 0 || !(cutoff.is_finite() && cutoff > 0.0) {
        return lists;
    }
    let limit = cutoff * cutoff;
    for i in 0..n {
        for j in (i + 1)..n {
            let displacement = [
                positions[j][0] - positions[i][0],
                positions[j][1] - positions[i][1],
                positions[j][2] - positions[i][2],
            ];
            let length2 = dot3(displacement, displacement);
            let keep = if inclusive {
                length2 <= limit
            } else {
                length2 < limit
            };
            if keep && length2 > 1e-24 {
                let distance = length2.sqrt();
                lists[i].push(CutoffNeighbour {
                    index: j,
                    displacement,
                    distance,
                });
                lists[j].push(CutoffNeighbour {
                    index: i,
                    displacement: [
                        positions[i][0] - positions[j][0],
                        positions[i][1] - positions[j][1],
                        positions[i][2] - positions[j][2],
                    ],
                    distance,
                });
            }
        }
    }
    lists
}

/// Cutoff pairs for a cell that may leave one or more axes open.
///
/// - When all three axes are open, delegates to [`open_cutoff_pairs`].
/// - When all three axes are periodic, emits every lattice image inside
///   `cutoff` (including periodic self-images and both `+L/2` and `-L/2` on
///   exact half-box ties), using exact perpendicular lattice widths so
///   skewed triclinic cells and unwrapped coordinates are handled without
///   truncation.
/// - When axes are mixed periodic/open, searches lattice images along the
///   periodic axes only and keeps the shortest image per ordered pair `(i, j)`.
pub fn cutoff_pairs(
    positions: &[[f64; 3]],
    vectors: [[f64; 3]; 3],
    periodic: [bool; 3],
    cutoff: f64,
) -> Result<Vec<Vec<CutoffNeighbour>>, NeighborError> {
    if periodic.iter().all(|&axis| !axis) {
        return Ok(open_cutoff_pairs(positions, cutoff, false));
    }
    let n = positions.len();
    let mut lists = vec![Vec::new(); n];
    if n == 0 || !(cutoff.is_finite() && cutoff > 0.0) {
        return Ok(lists);
    }

    let a = vectors[0];
    let b = vectors[1];
    let c = vectors[2];
    if a.iter()
        .chain(b.iter())
        .chain(c.iter())
        .any(|v| !v.is_finite())
    {
        return Err(NeighborError::SingularCell);
    }
    let bxc = cross(b, c);
    let cxa = cross(c, a);
    let axb = cross(a, b);
    let det = dot3(a, bxc);
    if !det.is_finite() || det.abs() <= 1e-12 {
        return Err(NeighborError::SingularCell);
    }
    let abs_det = det.abs();
    let widths = [
        abs_det / norm3(bxc).max(1e-30),
        abs_det / norm3(cxa).max(1e-30),
        abs_det / norm3(axb).max(1e-30),
    ];
    let mut bounds = [0_i32; 3];
    for axis in 0..3 {
        if periodic[axis] {
            if !widths[axis].is_finite() || widths[axis] <= 1e-12 {
                return Err(NeighborError::SingularCell);
            }
            bounds[axis] = (cutoff / widths[axis] + 0.5).ceil() as i32;
        }
    }

    let inv_det = 1.0 / det;
    let frac = |delta: [f64; 3]| -> [f64; 3] {
        [
            dot3(delta, bxc) * inv_det,
            dot3(delta, cxa) * inv_det,
            dot3(delta, axb) * inv_det,
        ]
    };
    let lattice_shift = |na: i32, nb: i32, nc: i32| -> [f64; 3] {
        let fa = na as f64;
        let fb = nb as f64;
        let fc = nc as f64;
        [
            fa * a[0] + fb * b[0] + fc * c[0],
            fa * a[1] + fb * b[1] + fc * c[1],
            fa * a[2] + fb * b[2] + fc * c[2],
        ]
    };

    let cutoff2 = cutoff * cutoff;
    let all_periodic = periodic.iter().all(|&axis| axis);

    if all_periodic {
        for i in 0..n {
            let p = positions[i];
            for j in 0..n {
                let q = positions[j];
                let raw = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                let df = frac(raw);
                let base = [
                    -df[0].round() as i32,
                    -df[1].round() as i32,
                    -df[2].round() as i32,
                ];
                for na in -bounds[0]..=bounds[0] {
                    let sa = base[0] + na;
                    for nb in -bounds[1]..=bounds[1] {
                        let sb = base[1] + nb;
                        for nc in -bounds[2]..=bounds[2] {
                            let sc = base[2] + nc;
                            if i == j && sa == 0 && sb == 0 && sc == 0 {
                                continue;
                            }
                            let shift = lattice_shift(sa, sb, sc);
                            let displacement = [
                                raw[0] + shift[0],
                                raw[1] + shift[1],
                                raw[2] + shift[2],
                            ];
                            let length2 = dot3(displacement, displacement);
                            if !(length2 < cutoff2) || length2 <= 1e-24 {
                                continue;
                            }
                            lists[i].push(CutoffNeighbour {
                                index: j,
                                displacement,
                                distance: length2.sqrt(),
                            });
                        }
                    }
                }
            }
            lists[i].sort_by(|left, right| {
                left.index
                    .cmp(&right.index)
                    .then_with(|| left.displacement[0].total_cmp(&right.displacement[0]))
                    .then_with(|| left.displacement[1].total_cmp(&right.displacement[1]))
                    .then_with(|| left.displacement[2].total_cmp(&right.displacement[2]))
            });
        }
    } else {
        for i in 0..n {
            let p = positions[i];
            for j in 0..n {
                let q = positions[j];
                let raw = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
                let df = frac(raw);
                let base = [
                    if periodic[0] {
                        -df[0].round() as i32
                    } else {
                        0
                    },
                    if periodic[1] {
                        -df[1].round() as i32
                    } else {
                        0
                    },
                    if periodic[2] {
                        -df[2].round() as i32
                    } else {
                        0
                    },
                ];
                let mut chosen: Option<(f64, [f64; 3])> = None;
                for na in -bounds[0]..=bounds[0] {
                    let sa = base[0] + na;
                    for nb in -bounds[1]..=bounds[1] {
                        let sb = base[1] + nb;
                        for nc in -bounds[2]..=bounds[2] {
                            let sc = base[2] + nc;
                            if i == j && sa == 0 && sb == 0 && sc == 0 {
                                continue;
                            }
                            let shift = lattice_shift(sa, sb, sc);
                            let displacement = [
                                raw[0] + shift[0],
                                raw[1] + shift[1],
                                raw[2] + shift[2],
                            ];
                            let length2 = dot3(displacement, displacement);
                            if length2 < cutoff2 && length2 > 1e-24 {
                                consider(&mut chosen, length2, displacement);
                            }
                        }
                    }
                }
                if let Some((_, displacement)) = chosen {
                    lists[i].push(CutoffNeighbour {
                        index: j,
                        displacement,
                        distance: dot3(displacement, displacement).sqrt(),
                    });
                }
            }
            lists[i].sort_by_key(|left| left.index);
        }
    }
    Ok(lists)
}

fn consider(slot: &mut Option<(f64, [f64; 3])>, length2: f64, displacement: [f64; 3]) {
    let replace = match slot {
        None => true,
        Some((old2, old)) => {
            if length2 < *old2 - 1e-12 {
                true
            } else if (*old2 - length2).abs() <= 1e-9 * old2.max(1.0) {
                prefers_negative(displacement, *old)
            } else {
                false
            }
        }
    };
    if replace {
        *slot = Some((length2, displacement));
    }
}

fn prefers_negative(candidate: [f64; 3], incumbent: [f64; 3]) -> bool {
    for axis in 0..3 {
        let delta = candidate[axis] - incumbent[axis];
        if delta < -1e-12 {
            return true;
        }
        if delta > 1e-12 {
            return false;
        }
    }
    false
}

fn cross(left: [f64; 3], right: [f64; 3]) -> [f64; 3] {
    [
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    ]
}

fn dot3(left: [f64; 3], right: [f64; 3]) -> f64 {
    left[0] * right[0] + left[1] * right[1] + left[2] * right[2]
}

fn norm3(value: [f64; 3]) -> f64 {
    dot3(value, value).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hexagonal_and_skewed_periodic_cells_include_all_images_within_cutoff() {
        let vectors = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 0.0, 1.0]];
        let points = [[0.0, 0.0, 0.0], [0.95, 0.05, 0.0], [0.1, 0.02, 0.4]];
        let rows = cutoff_pairs(&points, vectors, [true; 3], 0.5).expect("skewed pairs");
        assert!(!rows[0].is_empty());
        // Shortest distance from 0 to 1 is via shift (-1, 0, 0) -> (-0.05, 0.05, 0)
        assert!(rows[0].iter().any(|n| {
            n.index == 1
                && (n.displacement[0] + 0.05).abs() < 1e-12
                && (n.displacement[1] - 0.05).abs() < 1e-12
        }));
    }

    #[test]
    fn mixed_periodic_keeps_shortest_image_and_leaves_open_axis_unwrapped() {
        let vectors = [[10.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 14.0]];
        let points = [[0.2, 0.0, 0.0], [9.6, 0.3, 8.0]];
        let rows = cutoff_pairs(&points, vectors, [true, true, false], 9.0).expect("mixed pairs");
        assert_eq!(rows[0].len(), 1);
        assert!((rows[0][0].displacement[0] + 0.6).abs() < 1e-12);
        assert!((rows[0][0].displacement[2] - 8.0).abs() < 1e-12);
    }
}
