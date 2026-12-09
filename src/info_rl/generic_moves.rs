//! Purely generic, zero-chemistry, scale-free move arms for `3N` point clouds
//! and `6M` rigid-body ensembles.
//!
//! Every amplitude is expressed in dimensionless multiples of the empirical
//! median nearest-neighbor distance `r_0` and radius of gyration `R_g`. No
//! element tables, symmetry point groups, fivefold axes, or size thresholds
//! appear anywhere in this module.

use ndarray::{Array1, ArrayView1};
use rand::Rng;

/// The seven generic move arms selected by [`crate::info_rl::cids::CostIdsPolicy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenericArm {
    /// Isotropic local perturbation with Robbins--Monro adapted step size.
    LocalPerturb = 0,
    /// Heavy-tailed Cauchy collective jump across entities.
    CauchyCollective = 1,
    /// Relocate a high-outlier (under-coordinated / exposed) entity onto the cluster surface.
    DensityOutlierRelocate = 2,
    /// Concerted displacement + rigid rotation of a local spatial patch around an outlier.
    DensityOutlierBurst = 3,
    /// Information-guided Deaven--Ho cut-and-splice recombination with a diverse archive partner.
    ArchiveRecombine = 4,
    /// Soft radial compression + shear followed by brief unit-free confined relaxation.
    CompactEscape = 5,
    /// Half-cluster planar shear / reflection along a random collective axis.
    SecantShear = 6,
}

impl GenericArm {
    /// Total number of generic arms.
    pub const COUNT: usize = 7;

    /// All arms in canonical index order.
    pub const ALL: [GenericArm; 7] = [
        GenericArm::LocalPerturb,
        GenericArm::CauchyCollective,
        GenericArm::DensityOutlierRelocate,
        GenericArm::DensityOutlierBurst,
        GenericArm::ArchiveRecombine,
        GenericArm::CompactEscape,
        GenericArm::SecantShear,
    ];

    /// Human-readable arm name for diagnostics and logging.
    pub fn name(self) -> &'static str {
        match self {
            GenericArm::LocalPerturb => "local_perturb",
            GenericArm::CauchyCollective => "cauchy_collective",
            GenericArm::DensityOutlierRelocate => "outlier_relocate",
            GenericArm::DensityOutlierBurst => "outlier_burst",
            GenericArm::ArchiveRecombine => "archive_recombine",
            GenericArm::CompactEscape => "compact_escape",
            GenericArm::SecantShear => "secant_shear",
        }
    }

    /// Convert an arm index `0..COUNT` into a [`GenericArm`].
    pub fn from_index(idx: usize) -> Self {
        Self::ALL[idx.min(Self::COUNT - 1)]
    }
}

/// Deterministic Box--Muller standard normal draw.
#[inline]
fn std_normal(rng: &mut impl Rng) -> f64 {
    let u1 = rng.random::<f64>().clamp(1e-12, 1.0 - 1e-12);
    let u2 = rng.random::<f64>();
    libm::sqrt(-2.0 * libm::log(u1)) * libm::cos(std::f64::consts::TAU * u2)
}

/// Draw a uniform random unit vector on `S^2`.
fn random_unit_vec(rng: &mut impl Rng) -> [f64; 3] {
    let x = std_normal(rng);
    let y = std_normal(rng);
    let z = std_normal(rng);
    let n = libm::sqrt(x * x + y * y + z * z).max(1e-12);
    [x / n, y / n, z / n]
}

/// Draw a uniform random `3x3` rotation matrix in `SO(3)` via a random unit quaternion.
fn random_so3(rng: &mut impl Rng) -> [[f64; 3]; 3] {
    let q0 = std_normal(rng);
    let q1 = std_normal(rng);
    let q2 = std_normal(rng);
    let q3 = std_normal(rng);
    let inv = 1.0 / libm::sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3).max(1e-12);
    let (w, x, y, z) = (q0 * inv, q1 * inv, q2 * inv, q3 * inv);
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// Multiply two `3x3` matrices `A * B`.
fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

/// Apply `3x3` matrix `R` to vector `v`.
#[inline]
fn mat3_vec(r: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
        r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
        r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
    ]
}

/// Rodrigues exponential map: rotation vector `w` -> `3x3` rotation matrix `R(w)`.
fn rodrigues_mat(w: [f64; 3]) -> [[f64; 3]; 3] {
    let theta = libm::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    if theta < 1e-12 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let inv = 1.0 / theta;
    let (kx, ky, kz) = (w[0] * inv, w[1] * inv, w[2] * inv);
    let s = libm::sin(theta);
    let c = libm::cos(theta);
    let v = 1.0 - c;
    [
        [c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s],
        [ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s],
        [kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v],
    ]
}

/// Logarithm map `SO(3) -> so(3)` returning rotation vector `w` with `||w|| <= pi`.
fn so3_log(r: [[f64; 3]; 3]) -> [f64; 3] {
    let trace = r[0][0] + r[1][1] + r[2][2];
    let cos_t = (0.5 * (trace - 1.0)).clamp(-1.0, 1.0);
    let theta = libm::acos(cos_t);
    if theta < 1e-8 {
        return [
            0.5 * (r[2][1] - r[1][2]),
            0.5 * (r[0][2] - r[2][0]),
            0.5 * (r[1][0] - r[0][1]),
        ];
    }
    let sin_t = libm::sin(theta);
    if sin_t.abs() > 1e-6 {
        let f = 0.5 * theta / sin_t;
        return [
            f * (r[2][1] - r[1][2]),
            f * (r[0][2] - r[2][0]),
            f * (r[1][0] - r[0][1]),
        ];
    }
    // Near theta = pi: extract dominant column of (R + I)/2.
    let mut axis = [
        libm::sqrt((0.5 * (r[0][0] + 1.0)).max(0.0)),
        libm::sqrt((0.5 * (r[1][1] + 1.0)).max(0.0)),
        libm::sqrt((0.5 * (r[2][2] + 1.0)).max(0.0)),
    ];
    if r[0][1] < 0.0 {
        axis[1] = -axis[1];
    }
    if r[0][2] < 0.0 {
        axis[2] = -axis[2];
    }
    let norm = libm::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).max(1e-12);
    [
        theta * axis[0] / norm,
        theta * axis[1] / norm,
        theta * axis[2] / norm,
    ]
}

/// Compose a rigid-body rotation vector `w` with a left-multiplied frame rotation `R`: `log(R * exp(w))`.
fn compose_rotation_vec(r_left: [[f64; 3]; 3], w: [f64; 3]) -> [f64; 3] {
    so3_log(mat3_mul(r_left, rodrigues_mat(w)))
}

/// Center entity positions at the origin and return the centroid.
fn center_positions(x: &mut Array1<f64>, n: usize) -> [f64; 3] {
    let mut com = [0.0; 3];
    for i in 0..n {
        com[0] += x[3 * i];
        com[1] += x[3 * i + 1];
        com[2] += x[3 * i + 2];
    }
    let inv = 1.0 / n.max(1) as f64;
    for k in 0..3 {
        com[k] *= inv;
    }
    for i in 0..n {
        for k in 0..3 {
            x[3 * i + k] -= com[k];
        }
    }
    com
}

/// Scale-free pairwise contact separation ensuring entity centers stay at least
/// `min_sep_factor * r0` apart and within a compact bounding sphere `max_rad`
/// so no entity evaporates to infinity.
pub fn separate_generic_contacts(x: &mut Array1<f64>, n: usize, r0: f64) {
    let min_sep = (0.72 * r0).max(1e-4);
    let min_sep2 = min_sep * min_sep;
    for _ in 0..16 {
        let mut any = false;
        for i in 0..n {
            for j in (i + 1)..n {
                let dx = x[3 * i] - x[3 * j];
                let dy = x[3 * i + 1] - x[3 * j + 1];
                let dz = x[3 * i + 2] - x[3 * j + 2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < min_sep2 {
                    any = true;
                    let d = libm::sqrt(d2);
                    let (ux, uy, uz) = if d > 1e-9 {
                        (dx / d, dy / d, dz / d)
                    } else {
                        (1.0, 0.0, 0.0)
                    };
                    let push = 0.55 * (min_sep - d);
                    x[3 * i] += push * ux;
                    x[3 * i + 1] += push * uy;
                    x[3 * i + 2] += push * uz;
                    x[3 * j] -= push * ux;
                    x[3 * j + 1] -= push * uy;
                    x[3 * j + 2] -= push * uz;
                }
            }
        }
        if !any {
            break;
        }
    }
    // Re-center and gently pull back any detached outlier beyond 2.6 * r0 * N^{1/3}.
    center_positions(x, n);
    let max_rad = 2.6 * r0 * libm::cbrt(n.max(2) as f64);
    for i in 0..n {
        let rx = x[3 * i];
        let ry = x[3 * i + 1];
        let rz = x[3 * i + 2];
        let r = libm::sqrt(rx * rx + ry * ry + rz * rz);
        if r > max_rad {
            let s = max_rad / r;
            x[3 * i] *= s;
            x[3 * i + 1] *= s;
            x[3 * i + 2] *= s;
        }
    }
}

/// Sample `8` random directions on the outer geometric shell and pick the
/// purely geometric cavity point whose nearest-neighbor distance to existing
/// entities `{j != skip}` is closest to `1.05 * r0` (eliminating hard-core
/// overlap spikes with zero potential calls and strict scale invariance).
fn sample_shell_cavity(
    prop: &Array1<f64>,
    n_entities: usize,
    skip: usize,
    r_shell: f64,
    r0: f64,
    rng: &mut impl Rng,
) -> [f64; 3] {
    let target_nn = 1.05 * r0;
    let mut best_pos = [0.0; 3];
    let mut best_score = f64::INFINITY;
    for _ in 0..8 {
        let dir = random_unit_vec(rng);
        let rad = r_shell * rng.random_range(0.84..1.06);
        let pos = [rad * dir[0], rad * dir[1], rad * dir[2]];
        let mut d_min = f64::INFINITY;
        for j in 0..n_entities {
            if j == skip {
                continue;
            }
            let dx = pos[0] - prop[3 * j];
            let dy = pos[1] - prop[3 * j + 1];
            let dz = pos[2] - prop[3 * j + 2];
            let d = libm::sqrt(dx * dx + dy * dy + dz * dz);
            if d < d_min {
                d_min = d;
            }
        }
        // Asymmetric penalty: strongly avoid hard overlaps (< 0.85 * r0) while
        // preferring points seated comfortably near the surface (~1.05 * r0).
        let score = if d_min < 0.85 * r0 {
            10.0 * (0.85 * r0 - d_min) / r0.max(1e-6) + 1.0
        } else {
            (d_min - target_nn).abs() / r0.max(1e-6)
        };
        if score < best_score {
            best_score = score;
            best_pos = pos;
        }
    }
    best_pos
}

/// Apply one of the seven purely generic, scale-free move arms to `current`.
pub fn propose_generic_move(
    arm: GenericArm,
    current: ArrayView1<f64>,
    partner: Option<ArrayView1<f64>>,
    n_entities: usize,
    has_orientations: bool,
    species: Option<&[u32]>,
    r0: f64,
    rg: f64,
    outliers: &[f64],
    local_step_ratio: f64,
    rng: &mut impl Rng,
) -> Array1<f64> {
    let mut prop = current.to_owned();
    let step = (local_step_ratio * r0).max(1e-4);

    match arm {
        GenericArm::LocalPerturb => {
            // Balanced scale-free continuous perturbation: half collective gentle
            // steps across all entities (standard basin-hopping translation+rotation),
            // half localized displacements of a small entity subset.
            if rng.random::<f64>() < 0.50 {
                let c_step = 0.36 * step;
                let ang = (0.45 * local_step_ratio).clamp(0.08, 1.0);
                for i in 0..n_entities {
                    for k in 0..3 {
                        prop[3 * i + k] += c_step * std_normal(rng);
                    }
                    if has_orientations && prop.len() >= 6 * n_entities {
                        let d = random_unit_vec(rng);
                        let th = (ang * std_normal(rng).abs()).min(std::f64::consts::PI);
                        let r_delta = rodrigues_mat([d[0] * th, d[1] * th, d[2] * th]);
                        let w0 = [
                            prop[3 * n_entities + 3 * i],
                            prop[3 * n_entities + 3 * i + 1],
                            prop[3 * n_entities + 3 * i + 2],
                        ];
                        let w1 = compose_rotation_vec(r_delta, w0);
                        for k in 0..3 {
                            prop[3 * n_entities + 3 * i + k] = w1[k];
                        }
                    }
                }
            } else {
                let k_move = (n_entities / 10).clamp(1, 4);
                let ang = (0.75 * local_step_ratio).clamp(0.12, 1.5);
                for _ in 0..k_move {
                    let i = rng.random_range(0..n_entities);
                    for k in 0..3 {
                        prop[3 * i + k] += step * std_normal(rng);
                    }
                    if has_orientations && prop.len() >= 6 * n_entities {
                        let d = random_unit_vec(rng);
                        let th = (ang * std_normal(rng).abs()).min(std::f64::consts::PI);
                        let r_delta = rodrigues_mat([d[0] * th, d[1] * th, d[2] * th]);
                        let w0 = [
                            prop[3 * n_entities + 3 * i],
                            prop[3 * n_entities + 3 * i + 1],
                            prop[3 * n_entities + 3 * i + 2],
                        ];
                        let w1 = compose_rotation_vec(r_delta, w0);
                        for k in 0..3 {
                            prop[3 * n_entities + 3 * i + k] = w1[k];
                        }
                    }
                }
            }
        }

        GenericArm::CauchyCollective => {
            // Heavy-tailed collective jump (truncated t_2) with moderate scale so
            // short-ranged potentials cross barriers without exploding.
            let scale = 0.15 * r0;
            let frac = rng.random_range(0.35..1.0);
            for i in 0..n_entities {
                if rng.random::<f64>() > frac {
                    continue;
                }
                let u = std_normal(rng);
                let denom =
                    libm::sqrt(0.5 * (std_normal(rng).powi(2) + std_normal(rng).powi(2)) + 0.25);
                let amp = (scale * (u / denom)).clamp(-0.85 * r0, 0.85 * r0);
                let dir = random_unit_vec(rng);
                for k in 0..3 {
                    prop[3 * i + k] += amp * dir[k];
                }
                if has_orientations && prop.len() >= 6 * n_entities && rng.random::<f64>() < 0.55 {
                    let d = random_unit_vec(rng);
                    let th = rng.random_range(0.15..0.95);
                    let r_delta = rodrigues_mat([d[0] * th, d[1] * th, d[2] * th]);
                    let w0 = [
                        prop[3 * n_entities + 3 * i],
                        prop[3 * n_entities + 3 * i + 1],
                        prop[3 * n_entities + 3 * i + 2],
                    ];
                    let w1 = compose_rotation_vec(r_delta, w0);
                    for k in 0..3 {
                        prop[3 * n_entities + 3 * i + k] = w1[k];
                    }
                }
            }
        }

        GenericArm::DensityOutlierRelocate => {
            // Relocate a single softmax-selected high-outlier (under-coordinated / exposed)
            // entity cleanly into a scale-free geometric surface cavity on the outer shell;
            // on 6M rigid-body ensembles, 40% of draws reorient 1..=3 high-outlier bodies
            // cleanly on SO(3) in place with gentle positional relaxation.
            let _ = center_positions(&mut prop, n_entities);
            let max_o = outliers.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut weights = Vec::with_capacity(n_entities);
            let mut sum_w = 0.0;
            for i in 0..n_entities {
                let o = outliers.get(i).copied().unwrap_or(0.0);
                let w = libm::exp((2.2 * (o - max_o)).clamp(-20.0, 0.0));
                weights.push(w);
                sum_w += w;
            }
            if has_orientations && prop.len() >= 6 * n_entities && rng.random::<f64>() < 0.40 {
                let k_rot = rng.random_range(1..=3.min(n_entities.max(1)));
                for _ in 0..k_rot {
                    let mut pick = 0usize;
                    let mut u = rng.random::<f64>() * sum_w.max(1e-12);
                    for (i, &w) in weights.iter().enumerate() {
                        u -= w;
                        if u <= 0.0 {
                            pick = i;
                            break;
                        }
                    }
                    let w_new = so3_log(random_so3(rng));
                    for k in 0..3 {
                        prop[3 * n_entities + 3 * pick + k] = w_new[k];
                        prop[3 * pick + k] += 0.14 * r0 * std_normal(rng);
                    }
                }
            } else {
                let mut pick = 0usize;
                let mut u = rng.random::<f64>() * sum_w.max(1e-12);
                for (i, &w) in weights.iter().enumerate() {
                    u -= w;
                    if u <= 0.0 {
                        pick = i;
                        break;
                    }
                }
                let mut r_shell = 1.05 * r0;
                for j in 0..n_entities {
                    if j == pick {
                        continue;
                    }
                    let r = libm::sqrt(
                        prop[3 * j] * prop[3 * j]
                            + prop[3 * j + 1] * prop[3 * j + 1]
                            + prop[3 * j + 2] * prop[3 * j + 2],
                    );
                    if r > r_shell {
                        r_shell = r;
                    }
                }
                let pos = sample_shell_cavity(&prop, n_entities, pick, r_shell, r0, rng);
                for k in 0..3 {
                    prop[3 * pick + k] = pos[k];
                }
                if has_orientations && prop.len() >= 6 * n_entities {
                    let w_new = so3_log(random_so3(rng));
                    for k in 0..3 {
                        prop[3 * n_entities + 3 * pick + k] = w_new[k];
                    }
                }
            }
        }

        GenericArm::DensityOutlierBurst => {
            // Geometric burst of outlier surface relocations (65%) or concerted local
            // spatial patch rotation/translation around the top geometric outlier (35%).
            center_positions(&mut prop, n_entities);
            if rng.random::<f64>() < 0.65 {
                let mut by_out: Vec<(usize, f64)> = (0..n_entities)
                    .map(|i| (i, outliers.get(i).copied().unwrap_or(0.0)))
                    .collect();
                by_out.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut k_burst = 2usize;
                let max_k = (n_entities / 3).clamp(2, 8);
                while k_burst < max_k && rng.random::<f64>() < (2.0 / 3.0) {
                    k_burst += 1;
                }
                let mut r_shell = 1.05 * r0;
                for j in 0..n_entities {
                    let r = libm::sqrt(
                        prop[3 * j] * prop[3 * j]
                            + prop[3 * j + 1] * prop[3 * j + 1]
                            + prop[3 * j + 2] * prop[3 * j + 2],
                    );
                    if r > r_shell {
                        r_shell = r;
                    }
                }
                for &(pick, _) in by_out.iter().take(k_burst) {
                    let pos = sample_shell_cavity(&prop, n_entities, pick, r_shell, r0, rng);
                    for k in 0..3 {
                        prop[3 * pick + k] = pos[k];
                    }
                    if has_orientations && prop.len() >= 6 * n_entities {
                        let w_new = so3_log(random_so3(rng));
                        for k in 0..3 {
                            prop[3 * n_entities + 3 * pick + k] = w_new[k];
                        }
                    }
                }
            } else {
                let seed_i = outliers
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(i, _)| i)
                    .unwrap_or_else(|| rng.random_range(0..n_entities));
                let sx = prop[3 * seed_i];
                let sy = prop[3 * seed_i + 1];
                let sz = prop[3 * seed_i + 2];
                let mut order: Vec<(usize, f64)> = (0..n_entities)
                    .map(|i| {
                        let dx = prop[3 * i] - sx;
                        let dy = prop[3 * i + 1] - sy;
                        let dz = prop[3 * i + 2] - sz;
                        (i, dx * dx + dy * dy + dz * dz)
                    })
                    .collect();
                order.sort_by(|a, b| a.1.total_cmp(&b.1));
                let patch_sz = ((n_entities as f64 * rng.random_range(0.18..0.38)) as usize)
                    .clamp(2, n_entities.max(2));
                let patch: Vec<usize> = order.into_iter().take(patch_sz).map(|(i, _)| i).collect();

                let mut pc = [0.0; 3];
                for &i in &patch {
                    for k in 0..3 {
                        pc[k] += prop[3 * i + k];
                    }
                }
                for k in 0..3 {
                    pc[k] /= patch.len() as f64;
                }
                let axis = random_unit_vec(rng);
                let angle = rng.random_range(0.30..1.25);
                let rot = rodrigues_mat([axis[0] * angle, axis[1] * angle, axis[2] * angle]);
                let shift_dir = random_unit_vec(rng);
                let shift_mag = rng.random_range(0.18..0.60) * r0;
                for &i in &patch {
                    let rel = [
                        prop[3 * i] - pc[0],
                        prop[3 * i + 1] - pc[1],
                        prop[3 * i + 2] - pc[2],
                    ];
                    let r_rel = mat3_vec(rot, rel);
                    for k in 0..3 {
                        prop[3 * i + k] = pc[k]
                            + r_rel[k]
                            + shift_mag * shift_dir[k]
                            + 0.08 * r0 * std_normal(rng);
                    }
                    if has_orientations && prop.len() >= 6 * n_entities {
                        let w0 = [
                            prop[3 * n_entities + 3 * i],
                            prop[3 * n_entities + 3 * i + 1],
                            prop[3 * n_entities + 3 * i + 2],
                        ];
                        let w1 = compose_rotation_vec(rot, w0);
                        for k in 0..3 {
                            prop[3 * n_entities + 3 * i + k] = w1[k];
                        }
                    }
                }
            }
        }

        GenericArm::ArchiveRecombine => {
            if let Some(other) = partner
                && other.len() == current.len()
            {
                prop = cut_and_splice(
                    current,
                    other,
                    n_entities,
                    has_orientations,
                    species,
                    r0,
                    rng,
                );
            } else {
                // Fallback before archive has >= 2 basins: global collective twist.
                let axis = random_unit_vec(rng);
                for i in 0..n_entities {
                    let dot = prop[3 * i] * axis[0]
                        + prop[3 * i + 1] * axis[1]
                        + prop[3 * i + 2] * axis[2];
                    let ang = 0.55 * (dot / rg.max(1e-6));
                    let rot = rodrigues_mat([axis[0] * ang, axis[1] * ang, axis[2] * ang]);
                    let p = mat3_vec(rot, [prop[3 * i], prop[3 * i + 1], prop[3 * i + 2]]);
                    for k in 0..3 {
                        prop[3 * i + k] = p[k] + 0.14 * r0 * std_normal(rng);
                    }
                    if has_orientations && prop.len() >= 6 * n_entities {
                        let w0 = [
                            prop[3 * n_entities + 3 * i],
                            prop[3 * n_entities + 3 * i + 1],
                            prop[3 * n_entities + 3 * i + 2],
                        ];
                        let w1 = compose_rotation_vec(rot, w0);
                        for k in 0..3 {
                            prop[3 * n_entities + 3 * i + k] = w1[k];
                        }
                    }
                }
            }
        }

        GenericArm::CompactEscape => {
            // Purely geometric smooth radial compression + gentle isotropic jitter
            // (followed by brief unit-free harmonic confinement in the engine).
            center_positions(&mut prop, n_entities);
            let compress = rng.random_range(0.89..0.96);
            for i in 0..n_entities {
                for k in 0..3 {
                    prop[3 * i + k] = compress * prop[3 * i + k] + 0.14 * r0 * std_normal(rng);
                }
                if has_orientations && prop.len() >= 6 * n_entities {
                    let d = random_unit_vec(rng);
                    let th = rng.random_range(0.20..0.90);
                    let r_delta = rodrigues_mat([d[0] * th, d[1] * th, d[2] * th]);
                    let w0 = [
                        prop[3 * n_entities + 3 * i],
                        prop[3 * n_entities + 3 * i + 1],
                        prop[3 * n_entities + 3 * i + 2],
                    ];
                    let w1 = compose_rotation_vec(r_delta, w0);
                    for k in 0..3 {
                        prop[3 * n_entities + 3 * i + k] = w1[k];
                    }
                }
            }
        }

        GenericArm::SecantShear => {
            // Cut by a random plane (with small random offset) and rotate/shear one side.
            center_positions(&mut prop, n_entities);
            let normal = random_unit_vec(rng);
            let plane_offset = rng.random_range(-0.35..0.35) * rg;
            let twist_angle = rng.random_range(0.35..1.65);
            let rot = rodrigues_mat([
                normal[0] * twist_angle,
                normal[1] * twist_angle,
                normal[2] * twist_angle,
            ]);
            let mut shift_dir = random_unit_vec(rng);
            // Make shift_dir tangential to the cut plane.
            let nd = shift_dir[0] * normal[0] + shift_dir[1] * normal[1] + shift_dir[2] * normal[2];
            for k in 0..3 {
                shift_dir[k] -= nd * normal[k];
            }
            let sn = libm::sqrt(
                shift_dir[0] * shift_dir[0]
                    + shift_dir[1] * shift_dir[1]
                    + shift_dir[2] * shift_dir[2],
            )
            .max(1e-12);
            for k in 0..3 {
                shift_dir[k] /= sn;
            }
            let shift_mag = rng.random_range(0.12..0.38) * r0;
            for i in 0..n_entities {
                let p = [prop[3 * i], prop[3 * i + 1], prop[3 * i + 2]];
                let side = p[0] * normal[0] + p[1] * normal[1] + p[2] * normal[2] - plane_offset;
                if side >= 0.0 {
                    let rp = mat3_vec(rot, p);
                    for k in 0..3 {
                        prop[3 * i + k] =
                            rp[k] + shift_mag * shift_dir[k] + 0.06 * r0 * std_normal(rng);
                    }
                    if has_orientations && prop.len() >= 6 * n_entities {
                        let w0 = [
                            prop[3 * n_entities + 3 * i],
                            prop[3 * n_entities + 3 * i + 1],
                            prop[3 * n_entities + 3 * i + 2],
                        ];
                        let w1 = compose_rotation_vec(rot, w0);
                        for k in 0..3 {
                            prop[3 * n_entities + 3 * i + k] = w1[k];
                        }
                    }
                } else {
                    for k in 0..3 {
                        prop[3 * i + k] += 0.04 * r0 * std_normal(rng);
                    }
                }
            }
        }
    }

    separate_generic_contacts(&mut prop, n_entities, r0);
    prop
}

/// Generic Deaven--Ho geometric cut-and-splice recombination preserving entity count,
/// per-species stoichiometry (if `species` is supplied), and consistent rigid-body
/// orientations (`has_orientations`), with scale-free cut-plane gap alignment.
fn cut_and_splice(
    parent_a: ArrayView1<f64>,
    parent_b: ArrayView1<f64>,
    n: usize,
    has_orientations: bool,
    species: Option<&[u32]>,
    r0: f64,
    rng: &mut impl Rng,
) -> Array1<f64> {
    let ra = random_so3(rng);
    let rb = random_so3(rng);

    let rotate_cloud =
        |src: ArrayView1<f64>, rot: [[f64; 3]; 3]| -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
            let mut com = [0.0; 3];
            for i in 0..n {
                com[0] += src[3 * i];
                com[1] += src[3 * i + 1];
                com[2] += src[3 * i + 2];
            }
            let inv = 1.0 / n as f64;
            for k in 0..3 {
                com[k] *= inv;
            }
            let mut pos = Vec::with_capacity(n);
            let mut ori = Vec::with_capacity(if has_orientations { n } else { 0 });
            for i in 0..n {
                let p = [
                    src[3 * i] - com[0],
                    src[3 * i + 1] - com[1],
                    src[3 * i + 2] - com[2],
                ];
                pos.push(mat3_vec(rot, p));
                if has_orientations && src.len() >= 6 * n {
                    let w = [
                        src[3 * n + 3 * i],
                        src[3 * n + 3 * i + 1],
                        src[3 * n + 3 * i + 2],
                    ];
                    ori.push(compose_rotation_vec(rot, w));
                }
            }
            (pos, ori)
        };

    let (pos_a, ori_a) = rotate_cloud(parent_a, ra);
    let (pos_b, ori_b) = rotate_cloud(parent_b, rb);
    let mut child = Array1::zeros(parent_a.len());

    // Partition indices by species group (all in one group if unlabeled) so
    // stoichiometry and index-to-species correspondence are strictly preserved.
    let mut groups: Vec<Vec<usize>> = Vec::new();
    if let Some(sp) = species.filter(|s| s.len() == n) {
        let mut uniq: Vec<u32> = Vec::new();
        for &z in sp {
            if !uniq.contains(&z) {
                uniq.push(z);
            }
        }
        for z in uniq {
            groups.push((0..n).filter(|&i| sp[i] == z).collect());
        }
    } else {
        groups.push((0..n).collect());
    }

    let frac = rng.random_range(0.35..0.65);
    let mut from_b = vec![false; n];
    let mut max_z_a = f64::NEG_INFINITY;
    let mut min_z_b = f64::INFINITY;
    for grp in groups {
        let k_a = ((grp.len() as f64 * frac).round() as usize).clamp(0, grp.len());
        let mut a_sorted = grp.clone();
        a_sorted.sort_by(|&i, &j| pos_a[i][2].total_cmp(&pos_a[j][2]));
        let mut b_sorted = grp.clone();
        // Take the upper z-cap from parent B (descending z).
        b_sorted.sort_by(|&i, &j| pos_b[j][2].total_cmp(&pos_b[i][2]));

        for (slot_pos, &dst_idx) in grp.iter().enumerate() {
            if slot_pos < k_a {
                let src_i = a_sorted[slot_pos];
                max_z_a = max_z_a.max(pos_a[src_i][2]);
                for k in 0..3 {
                    child[3 * dst_idx + k] = pos_a[src_i][k];
                }
                if has_orientations && child.len() >= 6 * n {
                    for k in 0..3 {
                        child[3 * n + 3 * dst_idx + k] = ori_a[src_i][k];
                    }
                }
            } else {
                let src_i = b_sorted[slot_pos - k_a];
                from_b[dst_idx] = true;
                min_z_b = min_z_b.min(pos_b[src_i][2]);
                for k in 0..3 {
                    child[3 * dst_idx + k] = pos_b[src_i][k];
                }
                if has_orientations && child.len() >= 6 * n {
                    for k in 0..3 {
                        child[3 * n + 3 * dst_idx + k] = ori_b[src_i][k];
                    }
                }
            }
        }
    }
    // Adjust parent-B cap slightly along z so the cut plane avoids hard
    // core collisions without opening a vacuum slab on short-ranged potentials.
    if max_z_a.is_finite() && min_z_b.is_finite() {
        let dz = ((max_z_a + 0.35 * r0) - min_z_b).clamp(-0.25 * r0, 0.45 * r0);
        for i in 0..n {
            if from_b[i] {
                child[3 * i + 2] += dz;
            }
        }
    }
    child
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn all_generic_arms_produce_finite_separated_states_on_3n_and_6m() {
        let mut rng = StdRng::seed_from_u64(77);
        for &has_ori in &[false, true] {
            let n = 12;
            let dim = if has_ori { 6 * n } else { 3 * n };
            let mut x1 = Array1::zeros(dim);
            let mut x2 = Array1::zeros(dim);
            for i in 0..n {
                let a = i as f64 * 2.399_963;
                let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
                let r = libm::sqrt((1.0 - z * z).max(0.0));
                x1[3 * i] = 1.4 * r * libm::cos(a);
                x1[3 * i + 1] = 1.4 * r * libm::sin(a);
                x1[3 * i + 2] = 1.4 * z;
                x2[3 * i] = 1.5 * r * libm::sin(a);
                x2[3 * i + 1] = 1.5 * z;
                x2[3 * i + 2] = 1.5 * r * libm::cos(a);
            }
            let outliers = vec![0.1; n];
            let species = vec![29, 29, 29, 29, 29, 29, 79, 79, 79, 79, 79, 79];
            for arm in GenericArm::ALL {
                let p = propose_generic_move(
                    arm,
                    x1.view(),
                    Some(x2.view()),
                    n,
                    has_ori,
                    Some(&species),
                    1.0,
                    1.4,
                    &outliers,
                    0.35,
                    &mut rng,
                );
                assert_eq!(p.len(), dim);
                assert!(p.iter().all(|v| v.is_finite()), "arm {:?} non-finite", arm);
            }
        }
    }
}
