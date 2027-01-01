//! Candidate structures grown from local order, rather than reached by hopping.
//!
//! Everything else in this crate decides where a chain hops next. None of it
//! changes what a hop can reach, because reachability is set by the move, and
//! the move is a displacement followed by a quench. Measured on 98 points, 12
//! million charged evaluations buy 401 177 hops over 11 366 distinct basins,
//! about 35 visits each, on a landscape whose minimum count grows like
//! `e^{alpha N}`. Filling visited basins pushes the chain into neighbouring
//! unvisited basins in the same funnel, of which there are effectively
//! unboundedly many, and never to the funnel boundary. Cameron reads the same
//! thing off the spectrum: the icosahedral escape mode on 38 points sits around
//! the 245th, with no gap to exploit.
//!
//! A structure whose local order differs everywhere is a different funnel, and
//! local order is something a structure can be *built* to have. Points are
//! indistinguishable, so a set of positions is a complete proposal: growing one
//! and quenching into it crosses a funnel boundary in a single step.
//!
//! # Nothing here is specific to one potential
//!
//! The order to grow is read off the structure the chain is standing on, by
//! taking the neighbour offsets of its best-coordinated point. That works
//! wherever a neighbour shell means anything, needs no template library, and
//! carries no assumption about what is being optimised: at a relaxed
//! Lennard-Jones geometry it reads a close-packed shell, at a relaxed Morse
//! geometry it reads whatever that potential prefers, and at a molecular
//! geometry it reads that.
//!
//! [`Source::Named`] offers the alternative orders instead, from the
//! classifier's own template library in [`crate::structure`], so a chain sitting
//! in close packing can be handed icosahedral order and the other way round.
//! Which is worth proposing is left to the allocator; nothing here knows that
//! 38 points want a truncated octahedron.
//!
//! The same construction is what a ring or cage topology would drive for a
//! molecular system, where the repeated unit is a cage rather than a
//! coordination shell. The growth below takes offsets and does not ask where
//! they came from.

use crate::structure::Template;
use ndarray::{Array1, ArrayView1};
use rand::Rng;
#[cfg(test)]
use std::collections::HashSet;
use std::collections::hash_map::Entry;
use std::collections::{BinaryHeap, HashMap};
use std::f64::consts::PI;

/// Where the local order to grow comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// Read off the current structure's best-coordinated point.
    ///
    /// The general case, and the one that assumes nothing.
    Observed,
    /// One of the classifier's ideal local environments.
    Named(Template),
    /// Fivefold bipyramid, the local order of a decahedral packing.
    ///
    /// It does not tile space. Growth accumulates the strain a decahedron
    /// carries, and the quench decides the minimum, the same way an
    /// icosahedral shell does.
    Pentagonal,
}

impl Source {
    /// The sources worth offering as separate arms.
    pub fn library() -> Vec<Source> {
        vec![
            Source::Observed,
            Source::Named(Template::FaceCentredCubic),
            Source::Named(Template::HexagonalClosePacked),
            Source::Named(Template::Icosahedral),
            Source::Named(Template::SimpleCubic),
        ]
    }

    /// Short name for reporting.
    pub fn name(&self) -> &'static str {
        match self {
            Source::Observed => "observed",
            Source::Named(Template::FaceCentredCubic) => "fcc",
            Source::Named(Template::HexagonalClosePacked) => "hcp",
            Source::Named(Template::Icosahedral) => "ico",
            Source::Named(Template::SimpleCubic) => "sc",
            Source::Named(Template::Other) => "other",
            Source::Pentagonal => "pentagonal",
        }
    }
}

/// `n` sites of a pentagonal column, scaled so the nearest neighbour is `scale`.
///
/// Shells grow on a fivefold axis. The sites closest to a small random centre
/// are kept, then each coordinate is shifted by a fraction of `scale`.
pub fn decahedral_cut<R: Rng + ?Sized>(n: usize, scale: f64, rng: &mut R) -> Array1<f64> {
    if n == 0 {
        return Array1::zeros(0);
    }
    let radius_unit = 1.0 / (2.0 * rgsafemath_core::sin_certified(PI / 5.0));
    let mut sites: Vec<[f64; 3]> = vec![[0.0, 0.0, 0.0]];
    for shell in 1i32..10 {
        if sites.len() >= n + 40 {
            break;
        }
        for z in -shell..=shell {
            let m = shell - z.unsigned_abs() as i32;
            if m <= 0 {
                let point = [0.0, 0.0, z as f64];
                if sites.iter().all(|old| sq(old, &point) > 0.04) {
                    sites.push(point);
                }
                continue;
            }
            let rad = m as f64 * radius_unit;
            for k in 0..5 {
                let angle = 2.0 * PI * (k as f64) / 5.0;
                let point = [
                    rad * rgsafemath_core::cos_certified(angle),
                    rad * rgsafemath_core::sin_certified(angle),
                    z as f64,
                ];
                if sites.iter().all(|old| sq(old, &point) > 0.04) {
                    sites.push(point);
                }
            }
        }
    }
    let centre = [
        0.35 * (rng.random::<f64>() - 0.5),
        0.35 * (rng.random::<f64>() - 0.5),
        0.35 * (rng.random::<f64>() - 0.5),
    ];
    sites.sort_by(|left, right| {
        sq(left, &centre)
            .partial_cmp(&sq(right, &centre))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    sites.truncate(n.min(sites.len()));
    let mut raw = Array1::zeros(3 * sites.len());
    for (i, site) in sites.iter().enumerate() {
        for k in 0..3 {
            raw[3 * i + k] = site[k];
        }
    }
    let local = nearest_neighbour_scale(raw.view()).max(1.0e-6);
    let factor = scale / local;
    for value in raw.iter_mut() {
        *value = *value * factor + 0.02 * scale * (rng.random::<f64>() - 0.5);
    }
    raw
}

/// Neighbour offsets of a centred pentagonal bipyramid.
///
/// Ring-ring and apex-ring distances are one. The centre-ring distance is
/// shorter, which is the strain of a fivefold axis rather than a fitted
/// global minimum.
fn pentagonal_shell() -> Vec<[f64; 3]> {
    let radius = 1.0 / (2.0 * rgsafemath_core::sin_certified(PI / 5.0));
    let height = (1.0 - radius * radius).max(0.05).sqrt();
    let mut shell = Vec::with_capacity(7);
    for k in 0..5 {
        let angle = 2.0 * PI * (k as f64) / 5.0;
        shell.push([
            radius * rgsafemath_core::cos_certified(angle),
            radius * rgsafemath_core::sin_certified(angle),
            0.0,
        ]);
    }
    shell.push([0.0, 0.0, height]);
    shell.push([0.0, 0.0, -height]);
    shell
}

/// Mean distance to the nearest other point.
///
/// The length scale a template is built at, taken from the structure so the
/// move carries no knowledge of the potential.
pub fn nearest_neighbour_scale(x: ArrayView1<f64>) -> f64 {
    let n = x.len() / 3;
    if n < 2 {
        return 1.0;
    }
    let mut total = 0.0;
    for i in 0..n {
        let mut best = f64::INFINITY;
        for j in 0..n {
            if i == j {
                continue;
            }
            let d: f64 = (0..3)
                .map(|k| {
                    let v = x[3 * i + k] - x[3 * j + k];
                    v * v
                })
                .sum();
            best = best.min(d);
        }
        total += best.sqrt();
    }
    total / n as f64
}

/// Neighbour offsets of the best-coordinated point, in units of the nearest
/// neighbour distance.
///
/// The best-coordinated point rather than an average one because that is where
/// the structure's order is expressed most completely: a surface point's shell
/// is a fragment, and propagating a fragment grows a fragment.
pub fn observed_order(x: ArrayView1<f64>, cutoff: f64) -> Vec<[f64; 3]> {
    let n = x.len() / 3;
    if n < 2 {
        return Vec::new();
    }
    let scale = nearest_neighbour_scale(x);
    let reach = cutoff * scale;
    let mut best = (0usize, 0usize);
    let mut shells: Vec<Vec<[f64; 3]>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut shell = Vec::new();
        for j in 0..n {
            if i == j {
                continue;
            }
            let d = [
                x[3 * j] - x[3 * i],
                x[3 * j + 1] - x[3 * i + 1],
                x[3 * j + 2] - x[3 * i + 2],
            ];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if r <= reach {
                shell.push([d[0] / scale, d[1] / scale, d[2] / scale]);
            }
        }
        if shell.len() > best.1 {
            best = (i, shell.len());
        }
        shells.push(shell);
    }
    shells.swap_remove(best.0)
}

/// Grows `n` sites by repeatedly placing `offsets` around already placed ones.
///
/// Breadth first, so the structure grows outward from the seed and stays
/// compact, which is what a cluster minimum is. A candidate site closer than
/// half a spacing to a placed one is the same site and is dropped.
///
/// For an order that tiles space this reproduces its lattice. For one that does
/// not, icosahedral being the case that matters here, the propagation cannot
/// close and the growth accumulates strain, which is the physical situation
/// rather than a defect of the method: that is why icosahedral clusters stop
/// competing above a few hundred points.
pub fn grow(offsets: &[[f64; 3]], want: usize) -> Vec<[f64; 3]> {
    grow_from(&[], offsets, want)
}

/// As [`grow`], starting from `seed` rather than from a single point.
///
/// A seed of existing positions is what lets a proposal keep part of the
/// structure it came from: the new order grows around the kept part in the
/// growth's own orientation, so the two meet at an interface instead of one
/// replacing the other.
pub fn grow_from(seed: &[[f64; 3]], offsets: &[[f64; 3]], want: usize) -> Vec<[f64; 3]> {
    if offsets.is_empty() {
        return Vec::new();
    }
    let mut sites: Vec<[f64; 3]> = if seed.is_empty() {
        vec![[0.0, 0.0, 0.0]]
    } else {
        seed.to_vec()
    };
    let mut head = 0usize;
    while sites.len() < want && head < sites.len() {
        let s = sites[head];
        head += 1;
        for o in offsets {
            let c = [s[0] + o[0], s[1] + o[1], s[2] + o[2]];
            if !sites.iter().any(|t| sq(t, &c) < 0.25) {
                sites.push(c);
                if sites.len() >= want {
                    break;
                }
            }
        }
    }
    sites
}

fn sq(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
}

/// Builds an `n`-point candidate carrying `source`'s local order at the length
/// scale of `x`.
///
/// Grown wide and then cut to the `n` sites nearest a jittered centre, which is
/// what makes the candidate compact. Which polyhedron the cut produces is left
/// to the quench rather than imposed, and the jitter means repeated proposals
/// from one source are different structures: a close-packed lattice cut about a
/// site gives a different cluster from one cut about a hole, and both are
/// minima of that packing at some size.
pub fn candidate<R: Rng + ?Sized>(
    source: Source,
    x: ArrayView1<f64>,
    n: usize,
    rng: &mut R,
) -> Array1<f64> {
    candidate_keeping(source, x, n, 0.0, rng)
}

/// As [`candidate`], retaining a `keep` fraction of the current structure as
/// the seed the new order grows from.
///
/// The knob that makes this one move rather than two. At `keep = 0` the
/// structure is discarded and a body is grown from nothing, which is the
/// largest step the move set has. At `keep = 1` nothing is regrown. In between,
/// the best-coordinated part of the current structure is kept and the new order
/// is grown around it in its own orientation, so the proposal carries an
/// interface between the two: a twin or a stacking fault, which is how a
/// morphology actually changes rather than how it is replaced.
///
/// Which value pays is not fixed here. It is a continuous parameter, so it is
/// something a posterior can be held over, which is what [`crate::construct`]
/// does.
pub fn candidate_keeping<R: Rng + ?Sized>(
    source: Source,
    x: ArrayView1<f64>,
    n: usize,
    keep: f64,
    rng: &mut R,
) -> Array1<f64> {
    let scale = nearest_neighbour_scale(x);
    let offsets = match source {
        Source::Observed => observed_order(x, 1.35),
        Source::Named(t) => t.points(),
        Source::Pentagonal => pentagonal_shell(),
    };
    if offsets.is_empty() || n == 0 {
        return x.to_owned();
    }

    // The kept core, in units of the spacing and centred, which is the frame
    // the growth works in.
    let n_parent = x.len() / 3;
    let n_keep = ((keep.clamp(0.0, 1.0) * n as f64).round() as usize).min(n_parent.min(n));
    let mut seed: Vec<[f64; 3]> = Vec::new();
    if n_keep > 0 {
        let mut centre = [0.0; 3];
        for i in 0..n_parent {
            for k in 0..3 {
                centre[k] += x[3 * i + k];
            }
        }
        for c in centre.iter_mut() {
            *c /= n_parent as f64;
        }
        let pts: Vec<[f64; 3]> = (0..n_parent)
            .map(|i| {
                [
                    (x[3 * i] - centre[0]) / scale,
                    (x[3 * i + 1] - centre[1]) / scale,
                    (x[3 * i + 2] - centre[2]) / scale,
                ]
            })
            .collect();
        let counts: Vec<usize> = pts
            .iter()
            .map(|a| {
                pts.iter()
                    .filter(|b| sq(a, b) < 1.44 && sq(a, b) > 1e-9)
                    .count()
            })
            .collect();
        let mut order: Vec<usize> = (0..n_parent).collect();
        order.sort_by(|&i, &j| counts[j].cmp(&counts[i]));
        order.truncate(n_keep);
        seed = order.into_iter().map(|i| pts[i]).collect();
    }

    let sites = grow_from(&seed, &offsets, (n * 6).max(n + 32));
    if sites.len() < n {
        return x.to_owned();
    }
    let _centre = [
        rng.random::<f64>() - 0.5,
        rng.random::<f64>() - 0.5,
        rng.random::<f64>() - 0.5,
    ];
    // Peel to the compact body, rather than cutting a sphere.
    //
    // Taking the n sites nearest a centre cuts a sphere out of the packing, and
    // cluster minima are not spheres: they are polyhedra whose faces are the
    // packing's close-packed planes, which is what a truncated octahedron or a
    // Marks decahedron is. Measured on 98 points, the spherical cut proposed
    // structures quenching to -535.4 where the displacement moves already stood
    // at -538.7, so the move fired, was accepted at one draw in three, and led
    // nowhere.
    //
    // Ranking the grown sites by coordination once does not fix it and was
    // measured not to: mean coordination 7.82 either way. A breadth-first
    // growth is already roughly a ball, so its best-coordinated sites are its
    // interior, which is the same ball.
    //
    // Peeling is the construction that works. Delete the least-coordinated site,
    // recount its neighbours, repeat until n remain. Facets appear because
    // removing an atom from a partly filled plane lowers its neighbours'
    // coordination and makes them the next to go, so the plane empties before
    // any full plane is touched. That is the Wulff construction with every
    // facet weighted equally, and it needs nothing but neighbour counting, so
    // it stays as general as the growth it cuts.
    let m = sites.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); m];
    for i in 0..m {
        for j in (i + 1)..m {
            let d = sq(&sites[i], &sites[j]);
            if d < 1.44 && d > 1e-9 {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }
    let mut count: Vec<usize> = adj.iter().map(|a| a.len()).collect();
    let mut alive = vec![true; m];
    let centre = [
        rng.random::<f64>() - 0.5,
        rng.random::<f64>() - 0.5,
        rng.random::<f64>() - 0.5,
    ];
    // The centre is fixed for the peel, so each site's squared distance is
    // one number. Recomputing it on every comparison picked the same site.
    let centre_distance: Vec<f64> = sites.iter().map(|site| sq(site, &centre)).collect();
    let mut live = m;
    while live > n {
        // The least-coordinated survivor, ties going to the one furthest from a
        // jittered centre. The jitter is what makes repeated draws from one
        // source different structures: a body peeled about a site and one
        // peeled about a hole are different clusters, and both are minima of
        // the packing at some size.
        let mut worst = usize::MAX;
        for i in 0..m {
            if !alive[i] {
                continue;
            }
            if worst == usize::MAX
                || count[i] < count[worst]
                || (count[i] == count[worst] && centre_distance[i] > centre_distance[worst])
            {
                worst = i;
            }
        }
        alive[worst] = false;
        live -= 1;
        for &j in &adj[worst] {
            if alive[j] {
                count[j] -= 1;
            }
        }
    }
    let sites: Vec<[f64; 3]> = (0..m).filter(|&i| alive[i]).map(|i| sites[i]).collect();

    let rot = random_rotation(rng);
    let mut out = Array1::zeros(3 * n);
    for (i, s) in sites.iter().enumerate() {
        // Jitter well below the spacing: an exact template sits on a symmetric
        // saddle often enough that a quench from it goes nowhere.
        for k in 0..3 {
            let v: f64 = (0..3).map(|m| rot[k][m] * s[m]).sum();
            out[3 * i + k] = scale * v + 0.02 * (rng.random::<f64>() - 0.5);
        }
    }
    out
}

fn random_rotation<R: Rng + ?Sized>(rng: &mut R) -> [[f64; 3]; 3] {
    let (u1, u2, u3) = (
        rng.random::<f64>(),
        rng.random::<f64>(),
        rng.random::<f64>(),
    );
    let (x, y, z, w) = (
        (1.0 - u1).sqrt() * rgsafemath_core::sin_certified(2.0 * PI * u2),
        (1.0 - u1).sqrt() * rgsafemath_core::cos_certified(2.0 * PI * u2),
        u1.sqrt() * rgsafemath_core::sin_certified(2.0 * PI * u3),
        u1.sqrt() * rgsafemath_core::cos_certified(2.0 * PI * u3),
    );
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
        ],
        [
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
        ],
        [
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

fn distance2(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum()
}

/// Parameter-free contact graph: two points are neighbours when their
/// diameter sphere contains no third point. This Gabriel rule obtains its
/// complete scale from the incumbent's pair distances. `distances` stores
/// squared distances: `d2(i, k) + d2(j, k) < d2(i, j)` is exactly the test
/// that `k` lies inside the sphere with `ij` as its diameter.
fn observed_contact_graph(x: ArrayView1<f64>) -> Vec<Vec<usize>> {
    let n = x.len() / 3;
    let mut distances = vec![0.0; n * n];
    for i in 0..n {
        let a = [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
        for j in (i + 1)..n {
            let b = [x[3 * j], x[3 * j + 1], x[3 * j + 2]];
            let d2 = distance2(&a, &b);
            distances[i * n + j] = d2;
            distances[j * n + i] = d2;
        }
    }
    let mut graph = vec![Vec::new(); n];
    for i in 0..n {
        let row_i = &distances[i * n..(i + 1) * n];
        for j in (i + 1)..n {
            let edge = row_i[j];
            if edge > 0.0 {
                let row_j = &distances[j * n..(j + 1) * n];
                let blocked = (0..n).any(|k| k != i && k != j && row_i[k] + row_j[k] < edge);
                if !blocked {
                    graph[i].push(j);
                    graph[j].push(i);
                }
            }
        }
    }
    graph
}

fn basis_is_well_conditioned(basis: &[[f64; 3]; 3]) -> bool {
    let norms = basis.map(|vector| {
        rgsafemath_core::hypot_certified(
            rgsafemath_core::hypot_certified(vector[0], vector[1]),
            vector[2],
        )
    });
    if norms.iter().any(|norm| !norm.is_finite() || *norm == 0.0) {
        return false;
    }
    let unit: [[f64; 3]; 3] = std::array::from_fn(|vector| {
        std::array::from_fn(|axis| basis[vector][axis] / norms[vector])
    });
    let cross = [
        unit[1][1] * unit[2][2] - unit[1][2] * unit[2][1],
        unit[1][2] * unit[2][0] - unit[1][0] * unit[2][2],
        unit[1][0] * unit[2][1] - unit[1][1] * unit[2][0],
    ];
    let normalized_determinant = unit[0]
        .iter()
        .zip(cross)
        .map(|(component, cofactor)| component * cofactor)
        .sum::<f64>()
        .abs();
    // Inverting a basis amplifies roundoff by the reciprocal normalized
    // determinant. Requiring it above sqrt(epsilon) keeps that amplification
    // below 1/sqrt(epsilon), leaving at least half the significand reliable.
    normalized_determinant > f64::EPSILON.sqrt()
}

fn lattice_point(site: [i32; 3], basis: &[[f64; 3]; 3]) -> [f64; 3] {
    [0, 1, 2].map(|axis| {
        (0..3)
            .map(|vector| f64::from(site[vector]) * basis[vector][axis])
            .sum()
    })
}

#[cfg(test)]
fn lattice_neighbours(site: [i32; 3]) -> impl Iterator<Item = [i32; 3]> {
    (0..3).flat_map(move |axis| {
        [-1, 1].map(move |step| {
            let mut neighbour = site;
            neighbour[axis] += step;
            neighbour
        })
    })
}

const NEIGHBOUR_OFFSETS: [[i32; 3]; 6] = [
    [-1, 0, 0],
    [1, 0, 0],
    [0, -1, 0],
    [0, 1, 0],
    [0, 0, -1],
    [0, 0, 1],
];

const IN_FRONTIER: u32 = u32::MAX;

#[derive(Default)]
struct SiteHasher(u64);

impl std::hash::Hasher for SiteHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(byte)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.write_u64(i as u32 as u64);
    }
}

type SiteMap = HashMap<[i32; 3], u32, std::hash::BuildHasherDefault<SiteHasher>>;

#[derive(Clone, Copy)]
struct FrontierSite {
    radius: f64,
    site: [i32; 3],
}

impl PartialEq for FrontierSite {
    fn eq(&self, other: &Self) -> bool {
        self.radius.to_bits() == other.radius.to_bits() && self.site == other.site
    }
}

impl Eq for FrontierSite {}

impl PartialOrd for FrontierSite {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FrontierSite {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .radius
            .total_cmp(&self.radius)
            .then_with(|| other.site.cmp(&self.site))
    }
}

#[derive(Clone, Copy)]
struct PeelSite {
    coordination: u8,
    radius: f64,
    site: [i32; 3],
    id: u32,
}

impl PartialEq for PeelSite {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.coordination == other.coordination
            && self.radius.to_bits() == other.radius.to_bits()
            && self.site == other.site
    }
}

impl Eq for PeelSite {}

impl PartialOrd for PeelSite {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PeelSite {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .coordination
            .cmp(&self.coordination)
            .then_with(|| self.radius.total_cmp(&other.radius))
            .then_with(|| other.site.cmp(&self.site))
    }
}

/// Distinct 4-point frames on `n` points, `C(n, 4)`.
///
/// The product of four consecutive integers is divisible by 24, so each
/// division below is exact while the product fits. A product that does not
/// fit saturates, and the cloud is then bounded by the largest count this
/// process can store.
fn four_point_frames(n: usize) -> usize {
    if n < 4 {
        return 0;
    }
    let mut frames = n as u128;
    frames = frames.saturating_mul((n - 1) as u128) / 2;
    frames = frames.saturating_mul((n - 2) as u128) / 3;
    frames = frames.saturating_mul((n - 3) as u128) / 4;
    usize::try_from(frames).unwrap_or(usize::MAX)
}

fn candidate_from_basis(basis: &[[f64; 3]; 3], centre: [f64; 3], n: usize) -> Option<Array1<f64>> {
    if n == 0 {
        return Some(Array1::zeros(0));
    }
    // The finished body holds `C(n, 4)` distinct 4-point frames. One frame
    // cannot hold a second site, and a flat basis would otherwise keep the
    // frontier moving without ever enclosing one.
    let frames = four_point_frames(n);
    if frames <= 1 {
        return (n <= 1).then(|| Array1::zeros(3 * n));
    }
    if !basis_is_well_conditioned(basis) || centre.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a.into_iter().zip(b).map(|(u, v)| u * v).sum::<f64>();
    let reciprocal = [
        cross(basis[1], basis[2]),
        cross(basis[2], basis[0]),
        cross(basis[0], basis[1]),
    ];
    let determinant = dot(basis[0], reciprocal[0]);
    if !determinant.is_finite() || determinant == 0.0 {
        return None;
    }
    let fractional = [0, 1, 2].map(|component| dot(centre, reciprocal[component]) / determinant);
    if fractional.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let seed = fractional.map(f64::round);
    if seed.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let shift: [f64; 3] = [0, 1, 2].map(|component| {
        (0..3)
            .map(|vector| seed[vector] * basis[vector][component])
            .sum()
    });
    if shift.iter().any(|value| !value.is_finite()) {
        return None;
    }
    for vector in basis {
        let step2 = distance2(vector, &[0.0; 3]);
        let roundtrip =
            [0, 1, 2].map(|component| (shift[component] + vector[component]) - shift[component]);
        if !step2.is_finite()
            || step2 == 0.0
            || distance2(&roundtrip, vector) > f64::EPSILON * step2
        {
            return None;
        }
    }
    // A zero seed keeps the caller's centre bits, so a near-origin centre
    // still matches the unshifted reference cloud.
    let local_centre = if seed == [0.0; 3] {
        centre
    } else {
        [0, 1, 2].map(|component| {
            (0..3)
                .map(|vector| (fractional[vector] - seed[vector]) * basis[vector][component])
                .sum()
        })
    };
    if local_centre.iter().any(|value| !value.is_finite()) {
        return None;
    }
    // C(n, 4) names every 4-point frame. The proportional site cap stops
    // growth when that count is large. Either bound, once hit before n
    // interior sites exist, returns no body.
    let max_sites = 64usize.saturating_mul(n.saturating_add(4));
    let cap = frames.min(max_sites);

    let mut sites = vec![[0; 3]];
    let mut radii = vec![distance2(&lattice_point([0; 3], basis), &local_centre)];
    let mut coordination = vec![0u8];
    let mut neighbors = vec![[IN_FRONTIER; 6]];
    let mut site_state = SiteMap::default();
    site_state.insert([0; 3], 0);
    let mut frontier = BinaryHeap::new();
    for offset in NEIGHBOUR_OFFSETS {
        site_state.insert(offset, IN_FRONTIER);
        frontier.push(FrontierSite {
            radius: distance2(&lattice_point(offset, basis), &local_centre),
            site: offset,
        });
    }
    let mut interior = 0usize;

    while sites.len() < cap && interior < n {
        let Some(FrontierSite { radius, site: next }) = frontier.pop() else {
            break;
        };
        let Ok(next_id) = u32::try_from(sites.len()) else {
            return None;
        };
        if next_id == IN_FRONTIER {
            return None;
        }
        let next_idx = next_id as usize;
        sites.push(next);
        radii.push(radius);
        coordination.push(0);
        neighbors.push([IN_FRONTIER; 6]);
        site_state.insert(next, next_id);

        for (dir, offset) in NEIGHBOUR_OFFSETS.iter().enumerate() {
            let neighbour = [
                next[0] + offset[0],
                next[1] + offset[1],
                next[2] + offset[2],
            ];
            match site_state.entry(neighbour) {
                Entry::Occupied(entry) => {
                    let state = *entry.get();
                    if state != IN_FRONTIER {
                        let nb_idx = state as usize;
                        neighbors[next_idx][dir] = state;
                        neighbors[nb_idx][dir ^ 1] = next_id;
                        coordination[next_idx] += 1;
                        if coordination[next_idx] == 6 {
                            interior += 1;
                        }
                        coordination[nb_idx] += 1;
                        if coordination[nb_idx] == 6 {
                            interior += 1;
                        }
                    }
                }
                Entry::Vacant(entry) => {
                    entry.insert(IN_FRONTIER);
                    frontier.push(FrontierSite {
                        radius: distance2(&lattice_point(neighbour, basis), &local_centre),
                        site: neighbour,
                    });
                }
            }
        }
    }
    // The cap was reached before n interior sites existed, so there is no
    // body to peel.
    if interior < n {
        return None;
    }

    let mut alive = vec![true; sites.len()];
    let mut alive_count = sites.len();
    if alive_count > n {
        let mut peel = BinaryHeap::from(
            (0..sites.len())
                .map(|id| PeelSite {
                    coordination: coordination[id],
                    radius: radii[id],
                    site: sites[id],
                    id: id as u32,
                })
                .collect::<Vec<_>>(),
        );
        while alive_count > n {
            let Some(entry) = peel.pop() else {
                break;
            };
            let idx = entry.id as usize;
            if !alive[idx] || coordination[idx] != entry.coordination {
                continue;
            }
            alive[idx] = false;
            alive_count -= 1;
            for nb in neighbors[idx] {
                if nb != IN_FRONTIER {
                    let nb_idx = nb as usize;
                    if alive[nb_idx] {
                        coordination[nb_idx] -= 1;
                        peel.push(PeelSite {
                            coordination: coordination[nb_idx],
                            radius: radii[nb_idx],
                            site: sites[nb_idx],
                            id: nb,
                        });
                    }
                }
            }
        }
    }

    let mut out = Array1::zeros(3 * n);
    for (i, &site) in sites
        .iter()
        .enumerate()
        .filter(|(id, _)| alive[*id])
        .map(|(_, site)| site)
        .enumerate()
    {
        let point = lattice_point(site, basis);
        for component in 0..3 {
            let placed = if seed == [0.0; 3] {
                point[component]
            } else {
                shift[component] + point[component]
            };
            if !placed.is_finite() {
                return None;
            }
            out[3 * i + component] = placed;
        }
    }
    Some(out)
}

/// One compact lattice body generated by a primitive basis observed in `x`.
///
/// A triple of mutually neighbouring offsets is a local tetrahedron. Its
/// three edges are a primitive basis for the periodic packing already
/// evidenced by that tetrahedron, without naming the packing or consulting a
/// reference structure. The tightest observed tetrahedron supplies the basis;
/// the incumbent's centre of geometry breaks equal-radius peel ties.
pub fn observed_basis_candidate(
    x: ArrayView1<f64>,
    require_quantized_residuals: bool,
) -> Option<Array1<f64>> {
    let n = x.len() / 3;
    if n < 4 || x.len() != 3 * n || x.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let graph = observed_contact_graph(x);
    let centre = (0..n).max_by_key(|&i| (graph[i].len(), std::cmp::Reverse(i)))?;
    let shell = &graph[centre];
    let origin = [x[3 * centre], x[3 * centre + 1], x[3 * centre + 2]];
    let body_centre = [0, 1, 2].map(|axis| {
        let sum: f64 = x.iter().skip(axis).step_by(3).sum();
        let mean = if sum.is_finite() {
            sum / n as f64
        } else {
            x.iter()
                .skip(axis)
                .step_by(3)
                .map(|value| *value / n as f64)
                .sum()
        };
        mean - origin[axis]
    });
    if body_centre.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let mut best = None;
    for i in 0..shell.len() {
        for j in (i + 1)..shell.len() {
            for k in (j + 1)..shell.len() {
                let [a, b, c] = [shell[i], shell[j], shell[k]];
                if !graph[a].contains(&b) || !graph[a].contains(&c) || !graph[b].contains(&c) {
                    continue;
                }
                let basis =
                    [a, b, c].map(|point| [0, 1, 2].map(|axis| x[3 * point + axis] - origin[axis]));
                if !basis_is_well_conditioned(&basis) {
                    continue;
                }
                let cross = [
                    basis[1][1] * basis[2][2] - basis[1][2] * basis[2][1],
                    basis[1][2] * basis[2][0] - basis[1][0] * basis[2][2],
                    basis[1][0] * basis[2][1] - basis[1][1] * basis[2][0],
                ];
                let volume = basis[0]
                    .iter()
                    .zip(cross)
                    .map(|(component, cofactor)| component * cofactor)
                    .sum::<f64>()
                    .abs();
                let points =
                    [a, b, c].map(|point| [x[3 * point], x[3 * point + 1], x[3 * point + 2]]);
                let edges = [
                    distance2(&origin, &points[0]),
                    distance2(&origin, &points[1]),
                    distance2(&origin, &points[2]),
                    distance2(&points[0], &points[1]),
                    distance2(&points[0], &points[2]),
                    distance2(&points[1], &points[2]),
                ];
                let total = edges.iter().sum::<f64>();
                if !volume.is_finite()
                    || !(volume > 0.0)
                    || !total.is_finite()
                    || edges.iter().any(|edge| !edge.is_finite())
                {
                    continue;
                }
                let longest = edges.iter().copied().max_by(f64::total_cmp)?;
                if best
                    .as_ref()
                    .is_none_or(|(best_longest, best_total, best_volume, _)| {
                        longest < *best_longest
                            || (longest == *best_longest && total < *best_total)
                            || (longest == *best_longest
                                && total == *best_total
                                && volume > *best_volume)
                    })
                {
                    best = Some((longest, total, volume, basis));
                }
            }
        }
    }
    let (_, _, _, basis) = best?;
    let contact_lengths = graph.iter().enumerate().flat_map(|(i, neighbours)| {
        neighbours
            .iter()
            .copied()
            .filter(move |&j| i < j)
            .map(move |j| {
                let a = [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
                let b = [x[3 * j], x[3 * j + 1], x[3 * j + 2]];
                distance2(&a, &b).sqrt()
            })
    });
    let (shortest, longest) = contact_lengths.fold(
        (f64::INFINITY, f64::NEG_INFINITY),
        |(shortest, longest), length| (shortest.min(length), longest.max(length)),
    );
    if !shortest.is_finite() || !longest.is_finite() || !(longest > 0.0) {
        return None;
    }
    let contact_spread = longest - shortest;
    if !contact_spread.is_finite() {
        return None;
    }
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a.into_iter().zip(b).map(|(u, v)| u * v).sum::<f64>();
    let reciprocal = [
        cross(basis[1], basis[2]),
        cross(basis[2], basis[0]),
        cross(basis[0], basis[1]),
    ];
    let determinant = dot(basis[0], reciprocal[0]);
    if !determinant.is_finite() || determinant == 0.0 {
        return None;
    }
    let mut residuals = Vec::with_capacity(n);
    for point in 0..n {
        let offset = [0, 1, 2].map(|axis| x[3 * point + axis] - origin[axis]);
        if offset.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let nearest = [0, 1, 2].map(|axis| (dot(offset, reciprocal[axis]) / determinant).round());
        if nearest.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let fitted: [f64; 3] = [0, 1, 2].map(|axis| {
            (0..3)
                .map(|vector| nearest[vector] * basis[vector][axis])
                .sum()
        });
        if fitted.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let residual = distance2(&offset, &fitted).sqrt();
        if !residual.is_finite() {
            return None;
        }
        residuals.push(residual);
    }
    let max_degree = graph.iter().map(Vec::len).max()?;
    let residual_floor = f64::EPSILON.sqrt() * longest;
    let core_tolerance = contact_spread.max(residual_floor);
    let registered_core = residuals
        .iter()
        .enumerate()
        .filter(|(point, _)| graph[*point].len() == max_degree)
        .all(|(_, residual)| *residual <= core_tolerance);
    let mut ordered = residuals;
    ordered.sort_by(f64::total_cmp);
    let span = ordered.last()? - ordered.first()?;
    if !span.is_finite() {
        return None;
    }
    let mut gaps: Vec<f64> = ordered.windows(2).map(|pair| pair[1] - pair[0]).collect();
    gaps.sort_by(f64::total_cmp);
    let median_gap = gaps[gaps.len() / 2];
    let largest_gap = *gaps.last()?;
    // A lattice gap must exceed the spread expected if every adjacent residual
    // had the observed median gap; the point count supplies that expectation.
    // An exact crystal whose residuals differ only by floating-point roundoff
    // has no defect gap to separate; the half-significand floor bounds that
    // roundoff on the observed contact scale.
    let quantized = span <= residual_floor || largest_gap > gaps.len() as f64 * median_gap;
    let coherent = registered_core && (!require_quantized_residuals || quantized);
    if !coherent {
        return None;
    }
    candidate_from_basis(&basis, body_centre, n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn rng() -> StdRng {
        StdRng::seed_from_u64(11)
    }

    /// A relaxed close-packed fragment, built by growing the ideal shell, which
    /// is the input a reseed would see mid-run.
    fn packed(n: usize) -> Array1<f64> {
        let sites = grow(&Template::FaceCentredCubic.points(), n);
        let mut x = Array1::zeros(3 * n);
        for (i, s) in sites.iter().take(n).enumerate() {
            for k in 0..3 {
                x[3 * i + k] = 1.12 * s[k];
            }
        }
        x
    }

    fn reference_candidate_from_basis(
        basis: &[[f64; 3]; 3],
        centre: [f64; 3],
        n: usize,
    ) -> Option<Array1<f64>> {
        let mut sites = vec![[0; 3]];
        let mut occupied = HashSet::from([[0; 3]]);
        let mut frontier: HashSet<[i32; 3]> = lattice_neighbours([0; 3]).collect();
        let frames = four_point_frames(n);
        while sites.len() < frames
            && sites
                .iter()
                .filter(|&&site| lattice_neighbours(site).all(|other| occupied.contains(&other)))
                .count()
                < n
        {
            let next = frontier.iter().copied().min_by(|a, b| {
                distance2(&lattice_point(*a, basis), &centre)
                    .total_cmp(&distance2(&lattice_point(*b, basis), &centre))
                    .then_with(|| a.cmp(b))
            })?;
            frontier.remove(&next);
            occupied.insert(next);
            for neighbour in lattice_neighbours(next) {
                if !occupied.contains(&neighbour) {
                    frontier.insert(neighbour);
                }
            }
            sites.push(next);
        }
        if sites.len() < n {
            return None;
        }
        let radii: Vec<f64> = sites
            .iter()
            .map(|&site| distance2(&lattice_point(site, basis), &centre))
            .collect();
        let mut alive = occupied;
        while alive.len() > n {
            let worst = sites
                .iter()
                .enumerate()
                .filter(|(_, site)| alive.contains(*site))
                .min_by(|(i, a), (j, b)| {
                    let coordination = |site| {
                        lattice_neighbours(site)
                            .filter(|neighbour| alive.contains(neighbour))
                            .count()
                    };
                    coordination(**a)
                        .cmp(&coordination(**b))
                        .then_with(|| radii[*j].total_cmp(&radii[*i]))
                        .then_with(|| a.cmp(b))
                })
                .map(|(_, site)| *site)?;
            alive.remove(&worst);
        }
        let mut out = Array1::zeros(3 * n);
        for (i, site) in sites
            .into_iter()
            .filter(|site| alive.contains(site))
            .enumerate()
        {
            let point = lattice_point(site, basis);
            for axis in 0..3 {
                out[3 * i + axis] = point[axis];
            }
        }
        Some(out)
    }

    #[test]
    fn cached_lattice_cloud_matches_the_direct_construction() {
        let basis = [
            [1.0, 0.0, 0.0],
            [0.5, 3.0_f64.sqrt() / 2.0, 0.0],
            [0.5, 3.0_f64.sqrt() / 6.0, (2.0_f64 / 3.0).sqrt()],
        ];
        for (centre, n) in [([0.0, 0.0, 0.0], 8), ([0.37, -0.21, 0.14], 13)] {
            assert_eq!(
                candidate_from_basis(&basis, centre, n),
                reference_candidate_from_basis(&basis, centre, n)
            );
        }
    }

    #[test]
    fn candidate_from_basis_matches_reference_at_cluster_sizes_and_ties() {
        let fcc = [
            [1.0, 0.0, 0.0],
            [0.5, 3.0_f64.sqrt() / 2.0, 0.0],
            [0.5, 3.0_f64.sqrt() / 6.0, (2.0_f64 / 3.0).sqrt()],
        ];
        let cubic = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for basis in [fcc, cubic] {
            for (centre, n) in [
                ([0.0, 0.0, 0.0], 4),
                ([0.0, 0.0, 0.0], 13),
                ([0.0, 0.0, 0.0], 38),
                ([0.19, -0.27, 0.11], 26),
                ([0.19, -0.27, 0.11], 38),
            ] {
                let actual = candidate_from_basis(&basis, centre, n);
                let expected = reference_candidate_from_basis(&basis, centre, n);
                let actual_bits = actual
                    .as_ref()
                    .map(|arr| arr.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                let expected_bits = expected
                    .as_ref()
                    .map(|arr| arr.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                assert_eq!(actual_bits, expected_bits, "centre={centre:?} n={n}");
            }
        }
    }

    /// Every source has to produce exactly the requested count, or the move
    /// hands the objective a different problem.
    #[test]
    fn every_source_produces_the_requested_count() {
        let mut r = rng();
        for s in Source::library() {
            for n in [13, 38, 55, 75, 98] {
                let x = packed(n);
                let c = candidate(s, x.view(), n, &mut r);
                assert_eq!(c.len(), 3 * n, "{} at n={n}", s.name());
            }
        }
    }

    /// The candidate has to come out at the length scale of the structure it
    /// was asked about, since that is the only thing tying it to the potential.
    #[test]
    fn the_scale_follows_the_structure_not_a_constant() {
        let mut r = rng();
        let mut x = packed(55);
        let c1 = candidate(Source::Observed, x.view(), 55, &mut r);
        x *= 2.0;
        let c2 = candidate(Source::Observed, x.view(), 55, &mut r);
        let s1 = nearest_neighbour_scale(c1.view());
        let s2 = nearest_neighbour_scale(c2.view());
        assert!(
            (s2 / s1 - 2.0).abs() < 0.2,
            "scales {s1} and {s2} are not a factor of two apart"
        );
    }

    /// No two points may coincide, or the potential overflows and the
    /// relaxation counts a failure instead of work.
    #[test]
    fn no_source_produces_coincident_points() {
        let mut r = rng();
        for s in Source::library() {
            for n in [38, 98] {
                let x = packed(n);
                let c = candidate(s, x.view(), n, &mut r);
                for i in 0..n {
                    for j in (i + 1)..n {
                        let d: f64 = (0..3)
                            .map(|k| {
                                let v = c[3 * i + k] - c[3 * j + k];
                                v * v
                            })
                            .sum::<f64>()
                            .sqrt();
                        assert!(d > 0.4, "{} n={n}: points {i},{j} at {d}", s.name());
                    }
                }
            }
        }
    }

    /// The peel has to produce a more compact body than a spherical cut of the
    /// same grown set, which is the claim it is there for. Compared directly
    /// rather than against a number, since the number depends on the packing.
    #[test]
    fn peeling_beats_a_spherical_cut() {
        let mut r = rng();
        let x = packed(120);
        let peeled = candidate(
            Source::Named(Template::FaceCentredCubic),
            x.view(),
            55,
            &mut r,
        );
        // The same grown set, cut by radius, which is what this replaced.
        let grown = grow(&Template::FaceCentredCubic.points(), 55 * 6);
        let mut by_radius = grown.clone();
        by_radius.sort_by(|a, b| {
            sq(a, &[0.0, 0.0, 0.0])
                .partial_cmp(&sq(b, &[0.0, 0.0, 0.0]))
                .unwrap()
        });
        by_radius.truncate(55);
        let sphere: Array1<f64> = {
            let mut v = Array1::zeros(3 * 55);
            for (i, s) in by_radius.iter().enumerate() {
                for k in 0..3 {
                    v[3 * i + k] = 1.12 * s[k];
                }
            }
            v
        };
        let a = mean_coordination(peeled.view(), 55);
        let b = mean_coordination(sphere.view(), 55);
        assert!(
            a > b,
            "peeled body averages {a} neighbours, spherical cut {b}"
        );
    }

    fn mean_coordination(c: ArrayView1<f64>, n: usize) -> f64 {
        let scale = nearest_neighbour_scale(c);
        let mut total = 0usize;
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let d: f64 = (0..3)
                    .map(|k| {
                        let v = c[3 * i + k] - c[3 * j + k];
                        v * v
                    })
                    .sum::<f64>()
                    .sqrt();
                if d < 1.2 * scale {
                    total += 1;
                }
            }
        }
        total as f64 / n as f64
    }

    #[allow(dead_code)]
    fn unused_old_compactness_check() {
        let mut r = rng();
        let x = packed(120);
        let c = candidate(
            Source::Named(Template::FaceCentredCubic),
            x.view(),
            55,
            &mut r,
        );
        let scale = nearest_neighbour_scale(c.view());
        let mut total = 0usize;
        for i in 0..55 {
            for j in 0..55 {
                if i == j {
                    continue;
                }
                let d: f64 = (0..3)
                    .map(|k| {
                        let v = c[3 * i + k] - c[3 * j + k];
                        v * v
                    })
                    .sum::<f64>()
                    .sqrt();
                if d < 1.2 * scale {
                    total += 1;
                }
            }
        }
        let mean = total as f64 / 55.0;
        // A 55-point spherical cut of close packing averages near 7.6
        // neighbours; a compact polyhedral one is above 8.
        assert!(mean > 8.0, "mean coordination {mean} is not compact");
    }

    /// The whole point of the move: the named orders have to be different
    /// structures from each other, or it offers several names for one proposal.
    /// Compared by the sorted distance spectrum, the crate's own basin
    /// descriptor.
    #[test]
    fn the_named_orders_are_different_structures() {
        let mut r = rng();
        let x = packed(55);
        let spectra: Vec<Vec<f64>> = [
            Template::FaceCentredCubic,
            Template::Icosahedral,
            Template::SimpleCubic,
        ]
        .iter()
        .map(|t| {
            spectrum(
                candidate(Source::Named(*t), x.view(), 55, &mut r).view(),
                55,
            )
        })
        .collect();
        for i in 0..spectra.len() {
            for j in (i + 1)..spectra.len() {
                let diff: f64 = spectra[i]
                    .iter()
                    .zip(spectra[j].iter())
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
                    .sqrt();
                assert!(diff > 1.0, "orders {i} and {j} differ by only {diff}");
            }
        }
    }

    fn spectrum(c: ArrayView1<f64>, n: usize) -> Vec<f64> {
        let mut d = Vec::new();
        for i in 0..n {
            for j in (i + 1)..n {
                d.push(
                    (0..3)
                        .map(|k| {
                            let v = c[3 * i + k] - c[3 * j + k];
                            v * v
                        })
                        .sum::<f64>()
                        .sqrt(),
                );
            }
        }
        d.sort_by(|a, b| a.partial_cmp(b).unwrap());
        d
    }

    /// Reading the order off the structure has to recover the order the
    /// structure has, or the general path is not general, it is arbitrary.
    #[test]
    fn observed_order_recovers_the_shell_it_was_built_from() {
        let x = packed(80);
        let o = observed_order(x.view(), 1.35);
        assert_eq!(o.len(), 12, "close packing has twelve nearest neighbours");
        for p in &o {
            let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
            assert!((r - 1.0).abs() < 0.1, "offset at radius {r}, wanted 1");
        }
    }

    /// And growing what was read has to give back the same packing, which is
    /// the property that lets the move work without a template library.
    #[test]
    fn growing_the_observed_order_reproduces_the_packing() {
        let mut r = rng();
        let x = packed(80);
        let c = candidate(Source::Observed, x.view(), 55, &mut r);
        let named = candidate(
            Source::Named(Template::FaceCentredCubic),
            x.view(),
            55,
            &mut r,
        );
        let a = spectrum(c.view(), 55);
        let b = spectrum(named.view(), 55);
        let diff: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(p, q)| (p - q) * (p - q))
            .sum::<f64>()
            .sqrt();
        assert!(
            diff < 2.0,
            "observed order gave a structure {diff} from the packing it was read from"
        );
    }

    /// An empty or degenerate input must return the input rather than a
    /// malformed proposal.
    #[test]
    fn a_degenerate_input_returns_itself() {
        let mut r = rng();
        let x = Array1::from(vec![0.0, 0.0, 0.0]);
        let c = candidate(Source::Observed, x.view(), 1, &mut r);
        assert_eq!(c.len(), 3);
    }

    #[test]
    fn observed_growth_uses_only_the_structure_it_is_given() {
        let basis = [
            [1.0, 0.0, 0.0],
            [0.5, 3.0_f64.sqrt() / 2.0, 0.0],
            [0.5, 3.0_f64.sqrt() / 6.0, (2.0_f64 / 3.0).sqrt()],
        ];
        // One frame, C(4, 4) = 1, cannot hold a second site.
        let tetra = Array1::from_iter(basis.into_iter().flatten().chain([0.0, 0.0, 0.0]));
        assert!(observed_basis_candidate(tetra.view(), true).is_none());

        let mut coords = Vec::new();
        for i in 0..2i32 {
            for j in 0..2i32 {
                for k in 0..2i32 {
                    let index = [i, j, k];
                    for axis in 0..3 {
                        coords.push(
                            (0..3)
                                .map(|vector| f64::from(index[vector]) * basis[vector][axis])
                                .sum(),
                        );
                    }
                }
            }
        }
        let x = Array1::from_vec(coords);
        let narrow = observed_basis_candidate(x.view(), true).expect("observed basis");
        let wide = observed_basis_candidate(x.mapv(|value| 2.0 * value).view(), true)
            .expect("scaled basis");
        assert_eq!(narrow.len(), x.len());
        assert!(narrow.iter().any(|value| *value != 0.0));
        assert!(narrow.iter().all(|value| value.is_finite()));
        for (narrow, wide) in narrow.iter().zip(wide) {
            assert_eq!(wide, 2.0 * narrow);
        }
    }

    #[test]
    fn four_point_frames_count_distinct_subsets() {
        assert_eq!(four_point_frames(3), 0);
        assert_eq!(four_point_frames(4), 1);
        assert_eq!(four_point_frames(5), 5);
        assert_eq!(four_point_frames(6), 15);
        assert_eq!(four_point_frames(8), 70);
        assert_eq!(four_point_frames(26), 14_950);
    }

    #[test]
    fn a_shallow_four_point_cluster_stops_at_the_frame_bound() {
        let square = Array1::from_vec(vec![
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        ]);
        for offset in [1.0e-3, 1.0e-4] {
            let mut lifted = square.clone();
            lifted[11] = offset;
            let started = std::time::Instant::now();
            let candidate = observed_basis_candidate(lifted.view(), false);
            let elapsed = started.elapsed();
            assert!(
                elapsed < std::time::Duration::from_secs(1),
                "offset {offset} took {elapsed:?}"
            );
            assert!(candidate.is_none(), "offset {offset} still grew a body");
        }
    }

    #[test]
    fn observed_growth_rejects_degenerate_order() {
        let line = Array1::from_vec(vec![
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0,
        ]);
        assert!(observed_basis_candidate(line.view(), true).is_none());
    }

    #[test]
    fn observed_growth_rejects_coplanar_and_ill_conditioned_cliques() {
        let square = Array1::from_vec(vec![
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0,
        ]);
        assert!(observed_basis_candidate(square.view(), false).is_none());

        let mut nearly_coplanar = square;
        nearly_coplanar[11] = f64::EPSILON;
        assert!(observed_basis_candidate(nearly_coplanar.view(), false).is_none());
    }

    #[test]
    fn observed_contacts_match_a_brute_force_gabriel_graph() {
        let points = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.2, 0.9, 0.1],
            [0.8, 0.7, 0.6],
            [-0.4, 0.3, 0.8],
        ];
        let x = Array1::from_iter(points.into_iter().flatten());
        let actual = observed_contact_graph(x.view());
        let mut expected = vec![Vec::new(); points.len()];
        for i in 0..points.len() {
            for j in (i + 1)..points.len() {
                let midpoint = [0, 1, 2].map(|axis| (points[i][axis] + points[j][axis]) / 2.0);
                let radius2 = distance2(&points[i], &points[j]) / 4.0;
                let blocked = points
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| *k != i && *k != j)
                    .any(|(_, point)| distance2(point, &midpoint) < radius2);
                if !blocked {
                    expected[i].push(j);
                    expected[j].push(i);
                }
            }
        }
        assert_eq!(actual, expected);
    }

    #[test]
    fn frame_count_is_monotone_from_four_through_eight() {
        // Literal C(n, 4) for n = 4, 5, 6, 7, 8. Each is below 64(n+4),
        // so the bound is that count, and the counts rise with n.
        let expected = [1usize, 5, 15, 35, 70];
        let mut previous = 0usize;
        for (slot, n) in (4usize..=8).enumerate() {
            let frames = four_point_frames(n);
            let proportional = 64usize.saturating_mul(n.saturating_add(4));
            let bound = frames.min(proportional);
            assert_eq!(frames, expected[slot], "n={n}");
            assert_eq!(bound, expected[slot], "n={n}");
            assert!(proportional > expected[slot], "n={n}");
            assert!(bound >= previous, "n={n}");
            previous = bound;
        }
    }

    #[test]
    fn frame_cap_stops_indexed_growth_before_a_body() {
        let cubic = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        // C(5, 4) = 5 is above the one-frame early return, so the indexed
        // cloud is what stops. Five sites cannot enclose five interior sites.
        let small_cap = four_point_frames(5).min(64usize.saturating_mul(5 + 4));
        assert_eq!(small_cap, 5);
        assert!(candidate_from_basis(&cubic, [0.0; 3], 5).is_none());
        assert!(candidate_from_basis(&cubic, [0.0; 3], 8).is_some());

        // The long third vector is still well conditioned. C(13, 4) = 715
        // is tighter than 64(13+4) and is hit while the short plane is full
        // and the interior count is still zero.
        let anisotropic = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0e4]];
        assert!(basis_is_well_conditioned(&anisotropic));
        let flat_cap = four_point_frames(13).min(64usize.saturating_mul(13 + 4));
        assert_eq!(flat_cap, 715);
        assert!(candidate_from_basis(&anisotropic, [0.0; 3], 13).is_none());
    }

    #[test]
    fn observed_growth_accepts_an_exact_multishell_crystal() {
        // Integer face-centred cubic sites have identical contact lengths
        // (`sqrt(2)`), so `contact_spread` is zero while multi-shell
        // fractional projections carry floating-point roundoff.
        let mut sites = Vec::new();
        for x in -2i32..=2 {
            for y in -2i32..=2 {
                for z in -2i32..=2 {
                    if (x + y + z).rem_euclid(2) == 0 && x * x + y * y + z * z <= 6 {
                        sites.push([f64::from(x), f64::from(y), f64::from(z)]);
                    }
                }
            }
        }
        let n = sites.len();
        assert!(n >= 40);
        let exact = Array1::from_iter(sites.iter().copied().flatten());
        let rebuilt = observed_basis_candidate(exact.view(), true)
            .expect("an exact crystal with zero contact spread must reconstruct");
        assert_eq!(rebuilt.len(), 3 * n);
        assert!(rebuilt.iter().all(|value| value.is_finite()));

        let mut r = rng();
        let rot = random_rotation(&mut r);
        let rotated = Array1::from_iter(sites.iter().flat_map(|site| {
            [0, 1, 2].map(|axis| (0..3).map(|k| rot[axis][k] * site[k]).sum::<f64>() + 3.7)
        }));
        let rotated_rebuilt = observed_basis_candidate(rotated.view(), true)
            .expect("rigid motion roundoff must not disqualify an exact crystal");
        assert_eq!(rotated_rebuilt.len(), 3 * n);
        assert!((nearest_neighbour_scale(rotated_rebuilt.view()) - 2.0_f64.sqrt()).abs() < 1.0e-6);
    }

    #[test]
    fn observed_growth_seeds_near_an_outlier_shifted_centroid() {
        let basis = [
            [1.0, 0.0, 0.0],
            [0.5, 3.0_f64.sqrt() / 2.0, 0.0],
            [0.5, 3.0_f64.sqrt() / 6.0, (2.0_f64 / 3.0).sqrt()],
        ];
        let local = candidate_from_basis(&basis, [0.1, -0.2, 0.15], 19).expect("local seed");
        let far_centre = [
            10_000.0 * basis[0][0] + 0.1,
            10_000.0 * basis[0][1] - 0.2,
            10_000.0 * basis[0][2] + 0.15,
        ];
        let shifted = candidate_from_basis(&basis, far_centre, 19).expect("shifted seed");
        assert_eq!(shifted.len(), local.len());
        let shifted_mean =
            [0, 1, 2].map(|axis| shifted.iter().skip(axis).step_by(3).sum::<f64>() / 19.0);
        assert!((shifted_mean[0] - far_centre[0]).abs() < 2.0);
        for (a, b) in spectrum(local.view(), 19)
            .into_iter()
            .zip(spectrum(shifted.view(), 19))
        {
            assert!((a - b).abs() < 1.0e-9);
        }
        assert!(
            candidate_from_basis(&basis, [1.0e20, 0.0, 0.0], 19).is_none(),
            "a shift that erases the basis spacing must be refused"
        );

        let mut with_outlier = packed(38);
        let tail = with_outlier.len() - 3;
        with_outlier[tail] = 50_000.0;
        let candidate = observed_basis_candidate(with_outlier.view(), false)
            .expect("registered core with an outlier shifts its seed without runaway growth");
        assert_eq!(candidate.len(), with_outlier.len());
        assert!(candidate.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn observed_growth_rejects_overflowing_scales_and_skewed_growth() {
        let base = packed(19);
        for scale in [1.0e200, 1.0e307] {
            let huge = base.mapv(|value| value * scale);
            assert!(
                huge.iter().all(|value| value.is_finite()),
                "fixture coordinates at {scale:e} must stay finite"
            );
            assert!(observed_basis_candidate(huge.view(), false).is_none());
            assert!(observed_basis_candidate(huge.view(), true).is_none());
        }

        // Orthogonal vectors with extreme aspect ratio have unit normalized
        // determinant, while Euclidean sphere growth floods the short plane
        // before reaching +/-basis[2]; the site cap stops that runaway growth.
        let anisotropic = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0e4]];
        assert!(basis_is_well_conditioned(&anisotropic));
        assert!(candidate_from_basis(&anisotropic, [0.0; 3], 13).is_none());
    }
}
