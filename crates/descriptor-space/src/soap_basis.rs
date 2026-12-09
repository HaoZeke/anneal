//! Pure SOAP power-spectrum basis, ACE ν=3 coupling, and analytic Jacobians.

use crate::ace;
use crate::neighbors::NeighborTable;
use ndarray::{Array1, Array2, ArrayView1};
use std::f64::consts::PI;

/// Radial and angular resolution, and the cutoff in nearest-neighbour units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoapSpec {
    /// Radial functions `n = 0..n_max`.
    pub n_max: usize,
    /// Angular momentum `l = 0..l_max`.
    pub l_max: usize,
    /// Cutoff in coordinate units. Fixed: a moving median-NN cutoff is
    /// not a map `R^{3N} → p` and has no Jacobian.
    pub rcut_nn: f64,
}

impl Default for SoapSpec {
    fn default() -> Self {
        Self {
            n_max: 3,
            l_max: 3,
            rcut_nn: 3.5,
        }
    }
}

impl SoapSpec {
    /// The default resolution, with the cutoff written at `length`.
    ///
    /// The default is written at length one, the Lennard-Jones diameter.
    /// A preset at another length passes its own, so the cutoff covers the
    /// same shells.
    pub fn at_length(length: f64) -> Self {
        let unit = Self::default();
        Self {
            rcut_nn: unit.rcut_nn * length,
            ..unit
        }
    }

    /// Length of the packed power spectrum `n ≤ n', l ≤ l_max`.
    pub fn dim(self) -> usize {
        let n = self.n_max;
        n * (n + 1) / 2 * (self.l_max + 1)
    }

    /// `dim` times the number of observed neighbour-species channels.
    pub fn feat_dim(self, species: Option<&[u32]>) -> usize {
        self.dim() * neighbor_channels(species).len()
    }

    /// ACE ν=3 / λ-SOAP scalars per atom per species channel.
    pub fn nu3_dim(self) -> usize {
        ace::dim(self.n_max, self.l_max)
    }

    /// `nu3_dim` times the number of observed neighbour-species channels.
    pub fn nu3_feat_dim(self, species: Option<&[u32]>) -> usize {
        self.nu3_dim() * neighbor_channels(species).len()
    }
}

/// Common-neighbour contact cutoff of [`SoapSpec::default`].
///
/// It lies between the first and second neighbour shells of a
/// Lennard-Jones cluster.
pub const CONTACT_CUTOFF: f64 = 1.35;

/// Common-neighbour contact cutoff at the length `spec` is written in.
pub fn contact_cutoff(spec: SoapSpec) -> f64 {
    CONTACT_CUTOFF * (spec.rcut_nn / SoapSpec::default().rcut_nn)
}

/// Sorted unique atomic numbers present in `species` (or `[0]` if absent).
pub fn neighbor_channels(species: Option<&[u32]>) -> Vec<u32> {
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

/// Channel index for neighbour atom `j` within `channels`.
pub fn neighbor_channel(species: Option<&[u32]>, j: usize, channels: &[u32]) -> usize {
    match species {
        None => 0,
        Some(z) => {
            let zj = z.get(j).copied().unwrap_or(0);
            channels.iter().position(|&c| c == zj).unwrap_or(0)
        }
    }
}

/// Packed average SOAP of `x` (flattened `3N`).
pub fn power_spectrum(x: ArrayView1<f64>, spec: SoapSpec) -> Array1<f64> {
    let loc = local_spectra(x, spec);
    let n = loc.nrows();
    let mut acc = Array1::<f64>::zeros(spec.dim());
    if n == 0 {
        return acc;
    }
    for i in 0..n {
        for t in 0..spec.dim() {
            acc[t] += loc[[i, t]];
        }
    }
    acc / n as f64
}

/// Per-atom power spectra, shape `(N, dim)`. One neighbour-species channel.
pub fn local_spectra(x: ArrayView1<f64>, spec: SoapSpec) -> Array2<f64> {
    local_spectra_z(x, spec, None)
}

/// Per-atom power spectra. With `species`, one channel per observed
/// neighbour atomic number, concatenated. Shape `(N, feat_dim)`.
pub fn local_spectra_z(x: ArrayView1<f64>, spec: SoapSpec, species: Option<&[u32]>) -> Array2<f64> {
    let n_at = x.len() / 3;
    let dim = spec.feat_dim(species);
    let mut out = Array2::<f64>::zeros((n_at, dim));
    if n_at < 2 {
        return out;
    }
    let rcut = spec.rcut_nn;
    if !(rcut > 0.0) {
        return out;
    }
    let table = NeighborTable::build_naive(x, n_at, rcut);
    for i in 0..n_at {
        let (p, _) = atom_expand(x, i, n_at, rcut, spec, species, &table);
        for t in 0..dim {
            out[[i, t]] = p[t];
        }
    }
    out
}

/// SOAP power spectrum concatenated with the ACE ν=3 scalars.
pub fn local_nu3(x: ArrayView1<f64>, spec: SoapSpec) -> Array2<f64> {
    local_nu3_z(x, spec, None)
}

/// Species-aware SOAP plus the ACE ν=3 scalars (all neighbours).
///
/// The power spectrum and the ν=3 contraction share one spherical
/// expansion per atom.
pub fn local_nu3_z(x: ArrayView1<f64>, spec: SoapSpec, species: Option<&[u32]>) -> Array2<f64> {
    let n_at = x.len() / 3;
    let d0 = spec.feat_dim(species);
    let d1 = spec.nu3_feat_dim(species);
    let mut out = Array2::<f64>::zeros((n_at, d0 + d1));
    let rcut = spec.rcut_nn;
    if n_at < 2 || !(rcut > 0.0) {
        return out;
    }
    let table = NeighborTable::build_naive(x, n_at, rcut);
    let n_lm = (spec.l_max + 1) * (spec.l_max + 1);
    let channels = neighbor_channels(species);
    let n_chan = channels.len();
    let ace1 = spec.nu3_dim();
    for i in 0..n_at {
        let (p, c) = atom_expand(x, i, n_at, rcut, spec, species, &table);
        for t in 0..d0 {
            out[[i, t]] = p[t];
        }
        for ch in 0..n_chan {
            let c0 = ch * spec.n_max * n_lm;
            let sl = &c[c0..c0 + spec.n_max * n_lm];
            let b = ace::from_c(sl, spec.n_max, spec.l_max);
            for t in 0..ace1 {
                out[[i, d0 + ch * ace1 + t]] = b[t];
            }
        }
    }
    out
}

/// Analytic Jacobian of the ACE ν=3 block, shape `(N · nu3_feat, 3N)`.
pub fn jacobian_ace(x: ArrayView1<f64>, spec: SoapSpec, species: Option<&[u32]>) -> Array2<f64> {
    let n_at = x.len() / 3;
    let channels = neighbor_channels(species);
    let n_chan = channels.len();
    let ace1 = spec.nu3_dim();
    let d1 = ace1 * n_chan;
    let mut j = Array2::<f64>::zeros((n_at * d1, n_at * 3));
    if n_at < 2 || ace1 == 0 {
        return j;
    }
    let rcut = spec.rcut_nn;
    if !(rcut > 0.0) {
        return j;
    }
    let n_lm = (spec.l_max + 1) * (spec.l_max + 1);
    let triples = ace1 / spec.n_max;
    let c_atom = n_chan * spec.n_max * n_lm;
    let table = NeighborTable::build_naive(x, n_at, rcut);
    let mut c = vec![vec![0.0; c_atom]; n_at];
    let mut dbdc = Vec::with_capacity(n_at * n_chan);
    for i in 0..n_at {
        let (_, ci) = atom_expand(x, i, n_at, rcut, spec, species, &table);
        c[i] = ci;
        for ch in 0..n_chan {
            let c0 = ch * spec.n_max * n_lm;
            dbdc.push(ace::d_from_c(
                &c[i][c0..c0 + spec.n_max * n_lm],
                spec.n_max,
                spec.l_max,
            ));
        }
    }
    for i in 0..n_at {
        let xi = [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
        for jj in 0..n_at {
            if jj == i {
                continue;
            }
            let d = [
                x[3 * jj] - xi[0],
                x[3 * jj + 1] - xi[1],
                x[3 * jj + 2] - xi[2],
            ];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if r >= rcut || r < 1e-12 {
                continue;
            }
            let ch = neighbor_channel(species, jj, &channels);
            let u = [d[0] / r, d[1] / r, d[2] / r];
            let (ylm, dylm) = tesseral(u, spec.l_max);
            let fc = fcut(r, rcut);
            let dfc = dfcut(r, rcut);
            let db = &dbdc[i * n_chan + ch];
            for n in 0..spec.n_max {
                let g = radial(n, r, rcut);
                let dg = dradial(n, r, rcut);
                let w = g * fc;
                let dw = dg * fc + g * dfc;
                for lm in 0..n_lm {
                    let yv = ylm[lm];
                    for a in 0..3 {
                        let dyv = {
                            let mut s = 0.0;
                            for b in 0..3 {
                                let proj = if a == b { 1.0 } else { 0.0 } - u[b] * u[a];
                                s += dylm[lm][b] * proj;
                            }
                            s / r
                        };
                        let dc = dw * u[a] * yv + w * dyv;
                        let col_c = n * n_lm + lm;
                        for t in n * triples..(n + 1) * triples {
                            let gij = db[[t, col_c]] * dc;
                            j[[i * d1 + ch * ace1 + t, 3 * jj + a]] += gij;
                            j[[i * d1 + ch * ace1 + t, 3 * i + a]] -= gij;
                        }
                    }
                }
            }
        }
    }
    j
}

/// Stacked Jacobian of SOAP power spectrum and ACE ν=3 scalars.
pub fn jacobian_nu3(x: ArrayView1<f64>, spec: SoapSpec, species: Option<&[u32]>) -> Array2<f64> {
    let js = jacobian_z(x, spec, species);
    let ja = jacobian_ace(x, spec, species);
    let n_at = x.len() / 3;
    let d0 = spec.feat_dim(species);
    let d1 = spec.nu3_feat_dim(species);
    let dim = d0 + d1;
    let mut j = Array2::<f64>::zeros((n_at * dim, n_at * 3));
    for i in 0..n_at {
        for t in 0..d0 {
            for k in 0..n_at * 3 {
                j[[i * dim + t, k]] = js[[i * d0 + t, k]];
            }
        }
        for t in 0..d1 {
            for k in 0..n_at * 3 {
                j[[i * dim + d0 + t, k]] = ja[[i * d1 + t, k]];
            }
        }
    }
    j
}

/// Analytic Jacobian of the *stacked* local spectra, shape `(N dim, 3N)`.
pub fn jacobian(x: ArrayView1<f64>, spec: SoapSpec) -> Array2<f64> {
    jacobian_z(x, spec, None)
}

/// Analytic Jacobian of stacked local spectra, species channels included.
pub fn jacobian_z(x: ArrayView1<f64>, spec: SoapSpec, species: Option<&[u32]>) -> Array2<f64> {
    let n_at = x.len() / 3;
    let channels = neighbor_channels(species);
    let n_chan = channels.len();
    let dim1 = spec.dim();
    let dim = dim1 * n_chan;
    let mut j = Array2::<f64>::zeros((n_at * dim, n_at * 3));
    if n_at < 2 {
        return j;
    }
    let rcut = spec.rcut_nn;
    if !(rcut > 0.0) {
        return j;
    }
    let n_lm = (spec.l_max + 1) * (spec.l_max + 1);
    let c_atom = n_chan * spec.n_max * n_lm;
    let table = NeighborTable::build_naive(x, n_at, rcut);
    let mut c = vec![vec![0.0; c_atom]; n_at];
    for i in 0..n_at {
        let (_, ci) = atom_expand(x, i, n_at, rcut, spec, species, &table);
        c[i] = ci;
    }
    for i in 0..n_at {
        let xi = [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
        for jj in 0..n_at {
            if jj == i {
                continue;
            }
            let d = [
                x[3 * jj] - xi[0],
                x[3 * jj + 1] - xi[1],
                x[3 * jj + 2] - xi[2],
            ];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            if r >= rcut || r < 1e-12 {
                continue;
            }
            let ch = neighbor_channel(species, jj, &channels);
            let c_off = ch * spec.n_max * n_lm;
            let row0 = i * dim + ch * dim1;
            let c_ch = &c[i][c_off..c_off + spec.n_max * n_lm];
            let u = [d[0] / r, d[1] / r, d[2] / r];
            let (ylm, dylm) = tesseral(u, spec.l_max);
            let fc = fcut(r, rcut);
            let dfc = dfcut(r, rcut);
            for n in 0..spec.n_max {
                let g = radial(n, r, rcut);
                let dg = dradial(n, r, rcut);
                let w = g * fc;
                let dw = dg * fc + g * dfc;
                for lm in 0..n_lm {
                    let y = ylm[lm];
                    for a in 0..3 {
                        let dy = {
                            let mut s = 0.0;
                            for b in 0..3 {
                                let proj = if a == b { 1.0 } else { 0.0 } - u[b] * u[a];
                                s += dylm[lm][b] * proj;
                            }
                            s / r
                        };
                        let dc_j = dw * u[a] * y + w * dy;
                        accumulate_dp(&mut j, row0, spec, n_lm, c_ch, n, lm, dc_j, 3 * jj + a);
                        accumulate_dp(&mut j, row0, spec, n_lm, c_ch, n, lm, -dc_j, 3 * i + a);
                    }
                }
            }
        }
    }
    j
}

/// Accumulate `∂p/∂c_{n lm} · dc` into Jacobian column `col`.
pub fn accumulate_dp(
    j: &mut Array2<f64>,
    row0: usize,
    spec: SoapSpec,
    n_lm: usize,
    c: &[f64],
    n: usize,
    lm: usize,
    dc: f64,
    col: usize,
) {
    let l = lm_to_l(lm);
    let mut pair = 0usize;
    for na in 0..spec.n_max {
        for np in na..spec.n_max {
            if na == n || np == n {
                let c_n = c[na * n_lm + lm];
                let c_np = c[np * n_lm + lm];
                let d = if na == n && np == n {
                    2.0 * c_n * dc
                } else if na == n {
                    dc * c_np
                } else {
                    c_n * dc
                };
                let t = pair * (spec.l_max + 1) + l;
                j[[row0 + t, col]] += d;
            }
            pair += 1;
        }
    }
}

/// Recover angular momentum `l` from packed `(l, m)` index `l^2 + (m + l)`.
pub fn lm_to_l(lm: usize) -> usize {
    let mut l = 0usize;
    while (l + 1) * (l + 1) <= lm {
        l += 1;
    }
    l
}

/// Radial function `n` times the cosine cutoff, as the expansion weights it.
pub fn weight_n(n: usize, r: f64, rcut: f64) -> f64 {
    radial(n, r, rcut) * fcut(r, rcut)
}

/// Radial derivative of [`weight_n`].
pub fn dweight_n(n: usize, r: f64, rcut: f64) -> f64 {
    dradial(n, r, rcut) * fcut(r, rcut) + radial(n, r, rcut) * dfcut(r, rcut)
}

/// One fixed-channel SOAP spectrum and spherical expansion from centre-relative vectors.
///
/// The displacement list admits minimum-image vectors and deterministic neighbour
/// weights without changing the public Cartesian SOAP map.
pub fn central_spectrum_from_displacements(
    displacements: &[([f64; 3], f64)],
    spec: SoapSpec,
) -> (Vec<f64>, Vec<f64>) {
    let n_lm = (spec.l_max + 1) * (spec.l_max + 1);
    let mut coefficients = vec![0.0; spec.n_max * n_lm];
    for &(displacement, neighbor_weight) in displacements {
        let distance = (displacement[0] * displacement[0]
            + displacement[1] * displacement[1]
            + displacement[2] * displacement[2])
            .sqrt();
        if distance >= spec.rcut_nn || distance < 1e-12 {
            continue;
        }
        let direction = [
            displacement[0] / distance,
            displacement[1] / distance,
            displacement[2] / distance,
        ];
        let harmonics = if spec.l_max <= 3 {
            tesseral(direction, spec.l_max).0
        } else {
            ylm_real(direction, spec.l_max)
        };
        let cutoff = fcut(distance, spec.rcut_nn);
        for radial_index in 0..spec.n_max {
            let weight = neighbor_weight * radial(radial_index, distance, spec.rcut_nn) * cutoff;
            let base = radial_index * n_lm;
            for (harmonic, value) in harmonics.iter().copied().enumerate() {
                coefficients[base + harmonic] += weight * value;
            }
        }
    }

    let mut spectrum = vec![0.0; spec.dim()];
    let mut feature = 0usize;
    for radial in 0..spec.n_max {
        for radial_prime in radial..spec.n_max {
            for angular in 0..=spec.l_max {
                for magnetic in -(angular as i32)..=(angular as i32) {
                    let harmonic = lm_index(angular, magnetic);
                    spectrum[feature] += coefficients[radial * n_lm + harmonic]
                        * coefficients[radial_prime * n_lm + harmonic];
                }
                feature += 1;
            }
        }
    }
    (spectrum, coefficients)
}

fn atom_expand(
    x: ArrayView1<f64>,
    i: usize,
    _n_at: usize,
    rcut: f64,
    spec: SoapSpec,
    species: Option<&[u32]>,
    table: &NeighborTable,
) -> (Array1<f64>, Vec<f64>) {
    let n_max = spec.n_max;
    let l_max = spec.l_max;
    let n_lm = (l_max + 1) * (l_max + 1);
    let channels = neighbor_channels(species);
    let n_chan = channels.len();
    let c_atom = n_chan * n_max * n_lm;
    let mut c = vec![0.0; c_atom];
    let xi = [x[3 * i], x[3 * i + 1], x[3 * i + 2]];
    for &j in table.neighbors(i) {
        let d = [x[3 * j] - xi[0], x[3 * j + 1] - xi[1], x[3 * j + 2] - xi[2]];
        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if r >= rcut || r < 1e-12 {
            continue;
        }
        let ch = neighbor_channel(species, j, &channels);
        let u = [d[0] / r, d[1] / r, d[2] / r];
        let ylm = if l_max <= 3 {
            tesseral(u, l_max).0
        } else {
            ylm_real(u, l_max)
        };
        let fc = fcut(r, rcut);
        for n in 0..n_max {
            let w = radial(n, r, rcut) * fc;
            let base = ch * n_max * n_lm + n * n_lm;
            for (lm, &y) in ylm.iter().enumerate() {
                c[base + lm] += w * y;
            }
        }
    }
    let dim1 = spec.dim();
    let mut p = Array1::<f64>::zeros(dim1 * n_chan);
    for ch in 0..n_chan {
        let c0 = ch * n_max * n_lm;
        let mut t = 0usize;
        for n in 0..n_max {
            for np in n..n_max {
                for l in 0..=l_max {
                    let mut s = 0.0;
                    for m in -(l as i32)..=(l as i32) {
                        let lm = lm_index(l, m);
                        s += c[c0 + n * n_lm + lm] * c[c0 + np * n_lm + lm];
                    }
                    p[ch * dim1 + t] = s;
                    t += 1;
                }
            }
        }
    }
    (p, c)
}

fn radial(n: usize, r: f64, rcut: f64) -> f64 {
    if r <= 0.0 {
        return if n == 0 { 1.0 } else { 0.0 };
    }
    let u = (r / rcut).clamp(0.0, 1.0);
    u.powi(n as i32) * libm::exp(-0.5 * (r / (rcut / 3.0)).powi(2))
}

fn dradial(n: usize, r: f64, rcut: f64) -> f64 {
    if r <= 1e-15 {
        return 0.0;
    }
    let g = radial(n, r, rcut);
    let sigma = rcut / 3.0;
    g * (n as f64 / r - r / (sigma * sigma))
}

fn fcut(r: f64, rcut: f64) -> f64 {
    if r >= rcut {
        0.0
    } else {
        0.5 * (1.0 + libm::cos(PI * r / rcut))
    }
}

fn dfcut(r: f64, rcut: f64) -> f64 {
    if r >= rcut || r <= 0.0 {
        0.0
    } else {
        -0.5 * (PI / rcut) * libm::sin(PI * r / rcut)
    }
}

fn lm_index(l: usize, m: i32) -> usize {
    l * l + (m + l as i32) as usize
}

/// Real tesseral Y_lm(u) and ∂Y/∂u of the harmonic polynomial, |u|=1.
fn tesseral(u: [f64; 3], l_max: usize) -> (Vec<f64>, Vec<[f64; 3]>) {
    let n_lm = (l_max + 1) * (l_max + 1);
    let mut y = vec![0.0; n_lm];
    let mut dy = vec![[0.0; 3]; n_lm];
    let (x, yy, z) = (u[0], u[1], u[2]);
    let s = (4.0 * PI).sqrt();
    y[0] = 1.0 / s;
    if l_max == 0 {
        return (y, dy);
    }
    let n1 = (3.0 / (4.0 * PI)).sqrt();
    y[lm_index(1, -1)] = n1 * yy;
    dy[lm_index(1, -1)] = [0.0, n1, 0.0];
    y[lm_index(1, 0)] = n1 * z;
    dy[lm_index(1, 0)] = [0.0, 0.0, n1];
    y[lm_index(1, 1)] = n1 * x;
    dy[lm_index(1, 1)] = [n1, 0.0, 0.0];
    if l_max == 1 {
        return (y, dy);
    }
    let n2m = (15.0 / (4.0 * PI)).sqrt();
    let n20 = (5.0 / (16.0 * PI)).sqrt();
    let n22 = (15.0 / (16.0 * PI)).sqrt();
    y[lm_index(2, -2)] = n2m * x * yy;
    dy[lm_index(2, -2)] = [n2m * yy, n2m * x, 0.0];
    y[lm_index(2, -1)] = n2m * yy * z;
    dy[lm_index(2, -1)] = [0.0, n2m * z, n2m * yy];
    y[lm_index(2, 0)] = n20 * (2.0 * z * z - x * x - yy * yy);
    dy[lm_index(2, 0)] = [n20 * (-2.0 * x), n20 * (-2.0 * yy), n20 * 4.0 * z];
    y[lm_index(2, 1)] = n2m * x * z;
    dy[lm_index(2, 1)] = [n2m * z, 0.0, n2m * x];
    y[lm_index(2, 2)] = n22 * (x * x - yy * yy);
    dy[lm_index(2, 2)] = [n22 * 2.0 * x, n22 * (-2.0 * yy), 0.0];
    if l_max == 2 {
        return (y, dy);
    }
    let n33 = (35.0 / (32.0 * PI)).sqrt();
    let n32 = (105.0 / (4.0 * PI)).sqrt();
    let n31 = (21.0 / (32.0 * PI)).sqrt();
    let n30 = (7.0 / (16.0 * PI)).sqrt();
    let n32z = (105.0 / (16.0 * PI)).sqrt();
    y[lm_index(3, -3)] = n33 * yy * (3.0 * x * x - yy * yy);
    dy[lm_index(3, -3)] = [n33 * yy * 6.0 * x, n33 * (3.0 * x * x - 3.0 * yy * yy), 0.0];
    y[lm_index(3, -2)] = n32 * x * yy * z;
    dy[lm_index(3, -2)] = [n32 * yy * z, n32 * x * z, n32 * x * yy];
    y[lm_index(3, -1)] = n31 * yy * (4.0 * z * z - x * x - yy * yy);
    dy[lm_index(3, -1)] = [
        n31 * yy * (-2.0 * x),
        n31 * (4.0 * z * z - x * x - 3.0 * yy * yy),
        n31 * yy * 8.0 * z,
    ];
    y[lm_index(3, 0)] = n30 * z * (2.0 * z * z - 3.0 * x * x - 3.0 * yy * yy);
    dy[lm_index(3, 0)] = [
        n30 * (-6.0 * x * z),
        n30 * (-6.0 * yy * z),
        n30 * (6.0 * z * z - 3.0 * x * x - 3.0 * yy * yy),
    ];
    y[lm_index(3, 1)] = n31 * x * (4.0 * z * z - x * x - yy * yy);
    dy[lm_index(3, 1)] = [
        n31 * (4.0 * z * z - 3.0 * x * x - yy * yy),
        n31 * x * (-2.0 * yy),
        n31 * x * 8.0 * z,
    ];
    y[lm_index(3, 2)] = n32z * z * (x * x - yy * yy);
    dy[lm_index(3, 2)] = [
        n32z * z * 2.0 * x,
        n32z * z * (-2.0 * yy),
        n32z * (x * x - yy * yy),
    ];
    y[lm_index(3, 3)] = n33 * x * (x * x - 3.0 * yy * yy);
    dy[lm_index(3, 3)] = [
        n33 * (3.0 * x * x - 3.0 * yy * yy),
        n33 * x * (-6.0 * yy),
        0.0,
    ];
    if l_max <= 3 {
        return (y, dy);
    }
    tesseral_al(u, l_max)
}

fn tesseral_al(u: [f64; 3], l_max: usize) -> (Vec<f64>, Vec<[f64; 3]>) {
    let y = ylm_real(u, l_max);
    let n_lm = y.len();
    let mut dy = vec![[0.0; 3]; n_lm];
    let eps = 1e-7;
    for a in 0..3 {
        let mut up = u;
        up[a] += eps;
        let np = (up[0] * up[0] + up[1] * up[1] + up[2] * up[2]).sqrt();
        if np > 1e-15 {
            up[0] /= np;
            up[1] /= np;
            up[2] /= np;
        }
        let yp = ylm_real(up, l_max);
        let mut um = u;
        um[a] -= eps;
        let nm = (um[0] * um[0] + um[1] * um[1] + um[2] * um[2]).sqrt();
        if nm > 1e-15 {
            um[0] /= nm;
            um[1] /= nm;
            um[2] /= nm;
        }
        let ym = ylm_real(um, l_max);
        for i in 0..n_lm {
            dy[i][a] = (yp[i] - ym[i]) / (2.0 * eps);
        }
    }
    (y, dy)
}

fn ylm_real(u: [f64; 3], l_max: usize) -> Vec<f64> {
    let n_lm = (l_max + 1) * (l_max + 1);
    let mut y = vec![0.0; n_lm];
    let (x, yy, z) = (u[0], u[1], u[2]);
    let rho2 = x * x + yy * yy;
    let rho = rho2.sqrt();
    let mut p = vec![vec![0.0; l_max + 1]; l_max + 1];
    p[0][0] = 1.0;
    for m in 1..=l_max {
        p[m][m] = -(2.0 * m as f64 - 1.0) * rho * p[m - 1][m - 1];
    }
    for m in 0..l_max {
        if m < l_max {
            p[m + 1][m] = z * (2.0 * m as f64 + 1.0) * p[m][m];
        }
    }
    for l in 2..=l_max {
        for m in 0..=l.saturating_sub(2) {
            let a = 2.0 * l as f64 - 1.0;
            let b = (l + m - 1) as f64;
            let d = (l - m) as f64;
            p[l][m] = (a * z * p[l - 1][m] - b * p[l - 2][m]) / d;
        }
    }
    let mut cosph = vec![1.0; l_max + 1];
    let mut sinph = vec![0.0; l_max + 1];
    if rho > 1e-14 {
        cosph[1] = x / rho;
        sinph[1] = yy / rho;
        for m in 2..=l_max {
            cosph[m] = cosph[1] * cosph[m - 1] - sinph[1] * sinph[m - 1];
            sinph[m] = sinph[1] * cosph[m - 1] + cosph[1] * sinph[m - 1];
        }
    }
    for l in 0..=l_max {
        let n0 = ((2.0 * l as f64 + 1.0) / (4.0 * PI)).sqrt();
        y[lm_index(l, 0)] = n0 * p[l][0];
        for m in 1..=l {
            let nf = fact_ratio(l - m, l + m);
            let nlm = n0 * (nf * 2.0).sqrt();
            y[lm_index(l, m as i32)] = nlm * p[l][m] * cosph[m];
            y[lm_index(l, -(m as i32))] = nlm * p[l][m] * sinph[m];
        }
    }
    y
}

fn fact_ratio(n_minus: usize, n_plus: usize) -> f64 {
    if n_plus < n_minus {
        return 0.0;
    }
    let mut v = 1.0;
    let mut k = n_minus + 1;
    while k <= n_plus {
        v /= k as f64;
        k += 1;
    }
    v
}
