//! Generic, scale-free invariant geometric descriptors and provider bridge.
//!
//! Provides a fast built-in descriptor for arbitrary 3D point clouds (`3N`) and
//! rigid-body ensembles (`6M`) normalized by the empirical median nearest-neighbor
//! center distance `r_0`, plus an optional bridge to any `descriptor_space::DescriptorSpace`
//! (such as the built-in universal descriptor or external neural-network latent
//! representations like PET-MAD's `mtt::aux::energy_last_layer_features`).

#[cfg(feature = "descriptor-space")]
use descriptor_space::DescriptorSpace;
use ndarray::ArrayView1;

/// Output of evaluating a descriptor map at one configuration.
#[derive(Debug, Clone)]
pub struct DescriptorEval {
    /// Fixed-dimensional invariant descriptor vector `phi(x)`.
    pub phi: Vec<f64>,
    /// Empirical median nearest-neighbor center separation `r_0(x)`.
    pub r0: f64,
    /// Radius of gyration `R_g(x)` of entity centers.
    pub rg: f64,
    /// Per-entity dimensionless geometric outlier score (higher = more exposed /
    /// lower local density). Strictly invariant to rigid motions and scaling.
    pub entity_outliers: Vec<f64>,
}

/// Pluggable invariant descriptor interface for the information-theoretic RL engine.
pub trait DescriptorMap: Send + Sync {
    /// Output descriptor dimension.
    fn dim(&self) -> usize;

    /// Compute the invariant descriptor vector and scale-free entity geometry stats.
    fn evaluate(&self, x: ArrayView1<f64>) -> DescriptorEval;
}

/// Rodrigues rotation of unit vector `[1, 0, 0]` by rotation vector `w`.
#[inline]
pub fn rotate_unit_x(w: [f64; 3]) -> [f64; 3] {
    let theta = libm::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    if theta < 1e-12 {
        return [1.0, 0.0, 0.0];
    }
    let inv = 1.0 / theta;
    let kx = w[0] * inv;
    let ky = w[1] * inv;
    let kz = w[2] * inv;
    let s = libm::sin(theta);
    let c = libm::cos(theta);
    let omc = 1.0 - c;
    [
        c + kx * kx * omc,
        ky * kx * omc + kz * s,
        kz * kx * omc - ky * s,
    ]
}

/// Rodrigues rotation of unit vector `[0, 0, 1]` by rotation vector `w`.
#[inline]
pub fn rotate_unit_z(w: [f64; 3]) -> [f64; 3] {
    let theta = libm::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    if theta < 1e-12 {
        return [0.0, 0.0, 1.0];
    }
    let inv = 1.0 / theta;
    let kx = w[0] * inv;
    let ky = w[1] * inv;
    let kz = w[2] * inv;
    let s = libm::sin(theta);
    let c = libm::cos(theta);
    let omc = 1.0 - c;
    // R(w) * e_z = [kx*kz*(1-c) + ky*s, ky*kz*(1-c) - kx*s, c + kz*kz*(1-c)]
    [
        kx * kz * omc + ky * s,
        ky * kz * omc - kx * s,
        c + kz * kz * omc,
    ]
}

/// Exact deterministic sorted eigenvalues `l0 <= l1 <= l2` of a symmetric `3x3`
/// matrix via Jacobi rotations.
fn symmetric_3x3_eigenvalues(mut a: [[f64; 3]; 3]) -> [f64; 3] {
    for _ in 0..24 {
        let mut p = 0;
        let mut q = 1;
        let mut best = a[0][1].abs();
        if a[0][2].abs() > best {
            best = a[0][2].abs();
            p = 0;
            q = 2;
        }
        if a[1][2].abs() > best {
            best = a[1][2].abs();
            p = 1;
            q = 2;
        }
        if best < 1e-15 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + libm::sqrt(1.0 + tau * tau))
        } else {
            -1.0 / (-tau + libm::sqrt(1.0 + tau * tau))
        };
        let c = 1.0 / libm::sqrt(1.0 + t * t);
        let s = t * c;
        let r = 3 - p - q;
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        let arp = a[r][p];
        let arq = a[r][q];
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];
    }
    let mut vals = [a[0][0], a[1][1], a[2][2]];
    if vals[0] > vals[1] {
        vals.swap(0, 1);
    }
    if vals[1] > vals[2] {
        vals.swap(1, 2);
    }
    if vals[0] > vals[1] {
        vals.swap(0, 1);
    }
    vals
}

/// Compute empirical median nearest-neighbor distance `r_0`, radius of gyration `R_g`,
/// and per-entity geometric outlier scores for `n` entity centers in `x[0..3n]`.
pub fn scale_free_descriptor(
    x: ArrayView1<f64>,
    n_entities: usize,
    has_orientations: bool,
) -> (Vec<f64>, f64, f64, Vec<f64>) {
    let dim = if has_orientations { 26 } else { 20 };
    if n_entities < 2 || x.len() < 3 * n_entities {
        return (vec![0.0; dim], 1.0, 1.0, vec![0.0; n_entities]);
    }

    // Center of mass and radius of gyration.
    let mut com = [0.0; 3];
    for i in 0..n_entities {
        com[0] += x[3 * i];
        com[1] += x[3 * i + 1];
        com[2] += x[3 * i + 2];
    }
    let inv_n = 1.0 / n_entities as f64;
    for k in 0..3 {
        com[k] *= inv_n;
    }

    let mut rad = vec![0.0; n_entities];
    let mut rg2 = 0.0;
    let mut cov = [[0.0_f64; 3]; 3];
    for i in 0..n_entities {
        let d = [
            x[3 * i] - com[0],
            x[3 * i + 1] - com[1],
            x[3 * i + 2] - com[2],
        ];
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        rad[i] = libm::sqrt(r2);
        rg2 += r2;
        for a in 0..3 {
            for b in 0..3 {
                cov[a][b] += d[a] * d[b];
            }
        }
    }
    let rg = libm::sqrt((rg2 * inv_n).max(1e-16));

    // Pairwise center distances and nearest-neighbor distances.
    let mut nn = vec![f64::INFINITY; n_entities];
    let mut pair_dists = Vec::with_capacity(n_entities * (n_entities - 1) / 2);
    for i in 0..n_entities {
        let xi = x[3 * i];
        let yi = x[3 * i + 1];
        let zi = x[3 * i + 2];
        for j in (i + 1)..n_entities {
            let dx = xi - x[3 * j];
            let dy = yi - x[3 * j + 1];
            let dz = zi - x[3 * j + 2];
            let r = libm::sqrt(dx * dx + dy * dy + dz * dz);
            if r < nn[i] {
                nn[i] = r;
            }
            if r < nn[j] {
                nn[j] = r;
            }
            pair_dists.push((i, j, r));
        }
    }
    let mut nn_sorted = nn.clone();
    nn_sorted.sort_by(|a, b| a.total_cmp(b));
    let r0 = nn_sorted[n_entities / 2].max(1e-6);
    let inv_r0 = 1.0 / r0;

    // 8 dimensionless Gaussian radial-distribution bins and per-entity smooth coordination.
    const BIN_CENTERS: [f64; 8] = [0.85, 1.00, 1.18, 1.41, 1.73, 2.00, 2.40, 2.80];
    const BIN_WIDTH: f64 = 0.22;
    let inv_2w2 = 0.5 / (BIN_WIDTH * BIN_WIDTH);
    let inv_2cw2 = 0.5 / (0.35 * 0.35);

    let mut rdf = [0.0_f64; 8];
    let mut coord = vec![0.0_f64; n_entities];
    for &(i, j, r) in &pair_dists {
        let u = r * inv_r0;
        if u < 3.6 {
            for b in 0..8 {
                let du = u - BIN_CENTERS[b];
                rdf[b] += libm::exp(-du * du * inv_2w2);
            }
        }
        if u < 2.2 {
            let dc = u - 1.0;
            let w = libm::exp(-dc * dc * inv_2cw2);
            coord[i] += w;
            coord[j] += w;
        }
    }
    // Normalize RDF per entity so descriptor scale stays O(1) across cluster sizes N.
    for b in 0..8 {
        rdf[b] *= 2.0 * inv_n;
    }

    // Coordination moments.
    let c_mean = coord.iter().sum::<f64>() * inv_n;
    let c_var = coord
        .iter()
        .map(|&c| {
            let d = c - c_mean;
            d * d
        })
        .sum::<f64>()
        * inv_n;
    let c_std = libm::sqrt(c_var.max(0.0));
    let mut c_sorted = coord.clone();
    c_sorted.sort_by(|a, b| a.total_cmp(b));
    let c_min = c_sorted[0];
    let c_max = c_sorted[n_entities - 1];
    let c_q10 = c_sorted[(n_entities / 10).min(n_entities - 1)];
    let c_q90 = c_sorted[((9 * n_entities) / 10).min(n_entities - 1)];

    // Gyration tensor eigenvalue ratios (dimensionless shape descriptors).
    let eig = symmetric_3x3_eigenvalues(cov);
    let eig_sum = (eig[0].max(0.0) + eig[1].max(0.0) + eig[2].max(0.0)).max(1e-16);
    let shape = [
        eig[0].max(0.0) / eig_sum,
        eig[1].max(0.0) / eig_sum,
        eig[2].max(0.0) / eig_sum,
    ];

    // Dimensionless compactness and radial moments.
    let compactness = rg / (r0 * libm::cbrt(n_entities as f64));
    let r_mean = rad.iter().sum::<f64>() * inv_n;
    let r_var = rad
        .iter()
        .map(|&v| {
            let d = v - r_mean;
            d * d
        })
        .sum::<f64>()
        * inv_n;
    let r_std = libm::sqrt(r_var.max(0.0));

    // Per-entity geometric outlier scores (low coordination + outer radial position).
    let mut outliers = Vec::with_capacity(n_entities);
    for i in 0..n_entities {
        let z_coord = (c_mean - coord[i]) / (c_std + 0.25);
        let z_rad = (rad[i] - r_mean) / (r_std + 0.25 * r0);
        outliers.push(z_coord + 0.6 * z_rad);
    }

    let mut phi = Vec::with_capacity(dim);
    phi.extend_from_slice(&rdf);
    // Scale coordination moments by 1/12 (nominal 3D close packing) for balanced Euclidean norm.
    phi.push(c_mean / 12.0);
    phi.push(c_std / 4.0);
    phi.push(c_min / 12.0);
    phi.push(c_max / 12.0);
    phi.push(c_q10 / 12.0);
    phi.push(c_q90 / 12.0);
    phi.push(shape[0]);
    phi.push(shape[1]);
    phi.push(shape[2]);
    phi.push(compactness);
    phi.push(r_mean / rg);
    phi.push(r_std / rg);

    // Optional rotation-invariant orientational order moments for rigid-body ensembles (`6M`)
    // covering both orthogonal body axes (e_z and e_x) for full SO(3) frame discrimination.
    if has_orientations && x.len() >= 6 * n_entities {
        let axes_z: Vec<[f64; 3]> = (0..n_entities)
            .map(|i| {
                rotate_unit_z([
                    x[3 * n_entities + 3 * i],
                    x[3 * n_entities + 3 * i + 1],
                    x[3 * n_entities + 3 * i + 2],
                ])
            })
            .collect();
        let axes_x: Vec<[f64; 3]> = (0..n_entities)
            .map(|i| {
                rotate_unit_x([
                    x[3 * n_entities + 3 * i],
                    x[3 * n_entities + 3 * i + 1],
                    x[3 * n_entities + 3 * i + 2],
                ])
            })
            .collect();
        let mut sum_uu = 0.0;
        let mut sum_uu2 = 0.0;
        let mut sum_ur = 0.0;
        let mut sum_ur2 = 0.0;
        let mut sum_xx = 0.0;
        let mut sum_xr = 0.0;
        let mut count = 0.0;
        for &(i, j, r) in &pair_dists {
            let u = r * inv_r0;
            if u < 1.6 && r > 1e-8 {
                let uu = (axes_z[i][0] * axes_z[j][0]
                    + axes_z[i][1] * axes_z[j][1]
                    + axes_z[i][2] * axes_z[j][2])
                    .abs();
                let xx = (axes_x[i][0] * axes_x[j][0]
                    + axes_x[i][1] * axes_x[j][1]
                    + axes_x[i][2] * axes_x[j][2])
                    .abs();
                let inv_r = 1.0 / r;
                let rx = (x[3 * j] - x[3 * i]) * inv_r;
                let ry = (x[3 * j + 1] - x[3 * i + 1]) * inv_r;
                let rz = (x[3 * j + 2] - x[3 * i + 2]) * inv_r;
                let ur = 0.5
                    * ((axes_z[i][0] * rx + axes_z[i][1] * ry + axes_z[i][2] * rz).abs()
                        + (axes_z[j][0] * rx + axes_z[j][1] * ry + axes_z[j][2] * rz).abs());
                let xr = 0.5
                    * ((axes_x[i][0] * rx + axes_x[i][1] * ry + axes_x[i][2] * rz).abs()
                        + (axes_x[j][0] * rx + axes_x[j][1] * ry + axes_x[j][2] * rz).abs());
                sum_uu += uu;
                sum_uu2 += uu * uu;
                sum_ur += ur;
                sum_ur2 += ur * ur;
                sum_xx += xx;
                sum_xr += xr;
                count += 1.0;
            }
        }
        if count > 0.0 {
            let m_uu = sum_uu / count;
            let s_uu = libm::sqrt((sum_uu2 / count - m_uu * m_uu).max(0.0));
            let m_ur = sum_ur / count;
            let s_ur = libm::sqrt((sum_ur2 / count - m_ur * m_ur).max(0.0));
            phi.push(m_uu);
            phi.push(s_uu);
            phi.push(m_ur);
            phi.push(s_ur);
            phi.push(sum_xx / count);
            phi.push(sum_xr / count);
        } else {
            phi.extend_from_slice(&[0.0; 6]);
        }
    } else if has_orientations {
        phi.extend_from_slice(&[0.0; 6]);
    }

    (phi, r0, rg, outliers)
}

/// Built-in fast scale-free geometric descriptor for `3N` or `6M` point clouds.
#[derive(Debug, Clone)]
pub struct ScaleFreeMomentDescriptor {
    n_entities: usize,
    has_orientations: bool,
}

impl ScaleFreeMomentDescriptor {
    /// Construct a descriptor for `n_entities` centers with optional rigid orientations.
    pub fn new(n_entities: usize, has_orientations: bool) -> Self {
        Self {
            n_entities,
            has_orientations,
        }
    }
}

impl DescriptorMap for ScaleFreeMomentDescriptor {
    fn dim(&self) -> usize {
        if self.has_orientations { 26 } else { 20 }
    }

    fn evaluate(&self, x: ArrayView1<f64>) -> DescriptorEval {
        let (phi, r0, rg, entity_outliers) =
            scale_free_descriptor(x, self.n_entities, self.has_orientations);
        DescriptorEval {
            phi,
            r0,
            rg,
            entity_outliers,
        }
    }
}

/// Adapter wrapping any [`DescriptorSpace`] (including built-in universal
/// descriptors and external [`descriptor_space::InvariantDescriptorProvider`]
/// implementations such as PET-MAD latent features).
#[cfg(feature = "descriptor-space")]
pub struct ProviderDescriptorMap {
    space: DescriptorSpace,
    n_entities: usize,
    has_orientations: bool,
    species: Option<Vec<u32>>,
    dim: usize,
}

#[cfg(feature = "descriptor-space")]
impl ProviderDescriptorMap {
    /// Wrap a validated `DescriptorSpace` with optional atomic numbers.
    pub fn new(
        space: DescriptorSpace,
        n_entities: usize,
        has_orientations: bool,
        species: Option<Vec<u32>>,
        probe_state: ArrayView1<f64>,
    ) -> Result<Self, descriptor_space::DescriptorError> {
        let coords = probe_state.slice(ndarray::s![..3 * n_entities]);
        let vec = space.describe(coords, species.as_deref())?;
        let dim = vec.values().len();
        Ok(Self {
            space,
            n_entities,
            has_orientations,
            species,
            dim,
        })
    }
}

#[cfg(feature = "descriptor-space")]
impl DescriptorMap for ProviderDescriptorMap {
    fn dim(&self) -> usize {
        self.dim
    }

    fn evaluate(&self, x: ArrayView1<f64>) -> DescriptorEval {
        let (fallback, r0, rg, entity_outliers) =
            scale_free_descriptor(x, self.n_entities, self.has_orientations);
        let coords = x.slice(ndarray::s![..3 * self.n_entities]);
        let phi = self
            .space
            .describe(coords, self.species.as_deref())
            .map(|v| v.values().to_vec())
            .unwrap_or(fallback);
        DescriptorEval {
            phi,
            r0,
            rg,
            entity_outliers,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    #[test]
    fn descriptor_is_invariant_to_translation_rotation_permutation_and_scaling() {
        let n = 13;
        let mut base = Vec::with_capacity(3 * n);
        for i in 0..n {
            let t = i as f64 * 2.399_963;
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let r = libm::sqrt((1.0 - z * z).max(0.0));
            base.push(1.25 * r * libm::cos(t));
            base.push(1.25 * r * libm::sin(t));
            base.push(1.25 * z + 0.1 * (i as f64 % 3.0));
        }
        let x = Array1::from(base.clone());
        let (phi0, r0_0, _, _) = scale_free_descriptor(x.view(), n, false);

        // Apply simultaneous: scale by 3.7, 3D rotation, translation, and permutation.
        let alpha = 3.7;
        let shift = [12.4, -7.8, 3.1];
        let angle = 1.23;
        let (s, c) = (libm::sin(angle), libm::cos(angle));
        let mut transformed = vec![0.0; 3 * n];
        for i in 0..n {
            let dst = (i * 5 + 2) % n;
            let px = alpha * base[3 * i];
            let py = alpha * base[3 * i + 1];
            let pz = alpha * base[3 * i + 2];
            // Rotate around y-axis then translate.
            transformed[3 * dst] = c * px + s * pz + shift[0];
            transformed[3 * dst + 1] = py + shift[1];
            transformed[3 * dst + 2] = -s * px + c * pz + shift[2];
        }
        let xt = Array1::from(transformed);
        let (phi1, r0_1, _, _) = scale_free_descriptor(xt.view(), n, false);

        assert!((r0_1 / r0_0 - alpha).abs() < 1e-11);
        for (a, b) in phi0.iter().zip(phi1.iter()) {
            assert!(
                (a - b).abs() < 1e-11,
                "descriptor component moved: {a} vs {b}"
            );
        }
    }
}
