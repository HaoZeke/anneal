#!/usr/bin/env python3
# Copyright (c) anneal developers
"""Paired PET-MAD 1.0.2 + GPridge (libgpr_optim.so gpr_bq_t) InfoRL-BH Benchmark.

Compares three paired global-optimization arms under identical starting geometries,
identical random seeds, and an identical strict MLIP energy+force evaluation budget:

  1. ``plain_bh``          -- Standard fixed-temperature basin hopping (isotropic move,
                              fixed T = 0.25 eV, full L-BFGS quenches).
  2. ``info_rl_geom``      -- Unified Information-Theoretic Descriptor-RL (Gibbs--KL T*,
                              exact C-IDS over scale-free generic moves, Renyi-2 repulsion,
                              exact Student-t VoI screening) with 20-D geometric moments.
  3. ``info_rl_petmad_gpr``-- Unified InfoRL-BH driven by PET-MAD internal representations
                              (``mtt::aux::energy_last_layer_features``), native LLPR
                              epistemic uncertainty (``energy_uncertainty``), and a real
                              ``libgpr_optim.so`` ``gpr_bq_t`` Matérn-5/2 scalar GP over
                              the invariant latent representation.

Every single energy/force call is charged identically to the same evaluation budget.
Extracting PET-MAD internal representations and LLPR uncertainties incurs zero extra
potential calls because they are returned in the same TorchScript forward pass.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import scipy.optimize
import scipy.special
import torch
import metatomic.torch as mta
import metatensor.torch as mts


# ---------------------------------------------------------------------------
# 1. Real GPridge (libgpr_optim.so) gpr_bq_t C API bindings (ABI 1.17+)
# ---------------------------------------------------------------------------

class BqConfig(ctypes.Structure):
    _fields_ = [
        ("dimension", ctypes.c_int),
        ("kernel", ctypes.c_int),
        ("ard", ctypes.c_int),
        ("hyper_mode", ctypes.c_int),
        ("magn_sigma2", ctypes.c_double),
        ("lengthscale", ctypes.c_double),
        ("extra_sigma2", ctypes.c_double),
        ("optimize_extra_sigma2", ctypes.c_int),
        ("jitter_sigma2", ctypes.c_double),
        ("kappa_max", ctypes.c_double),
        ("use_prior_mean", ctypes.c_int),
        ("ls_prior_mu", ctypes.c_double),
        ("ls_prior_s2", ctypes.c_double),
        ("ls_prior_nu", ctypes.c_double),
        ("tp_hyperprior_a", ctypes.c_double),
        ("tp_hyperprior_b", ctypes.c_double),
        ("quad_nodes", ctypes.c_int),
        ("gl_max_panels", ctypes.c_int),
        ("max_iter", ctypes.c_int),
        ("tol_func", ctypes.c_double),
        ("tol_sol", ctypes.c_double),
        ("report_level", ctypes.c_int),
        ("interpolate_candidate_noise", ctypes.c_int),
    ]


class GpridgeScalarGP:
    """Thin ctypes wrapper over libgpr_optim.so gpr_bq_t (ABI 1.17)."""

    def __init__(self, dim: int, capacity: int = 96, lib_dir: str | None = None):
        lib_dir = lib_dir or os.environ.get("GPR_OPTIM_LIB_DIR")
        if not lib_dir:
            raise EnvironmentError(
                "Set GPR_OPTIM_LIB_DIR or pass lib_dir pointing to the directory containing libgpr_optim.so"
            )
        lib_path = Path(lib_dir) / "libgpr_optim.so"
        if not lib_path.is_file():
            raise FileNotFoundError(f"libgpr_optim.so not found at {lib_path}")
        # Preload OpenBLAS from the active Python env if needed without polluting LD_LIBRARY_PATH before torch import.
        env_openblas = Path(sys.prefix) / "lib" / "libopenblas.so.0"
        if env_openblas.is_file():
            ctypes.CDLL(str(env_openblas), mode=ctypes.RTLD_GLOBAL)
        self.lib = ctypes.CDLL(str(lib_path))
        self._bind()

        cfg = self.lib.gpr_bq_config_defaults()
        cfg.dimension = int(dim)
        cfg.kernel = 1  # GPR_BQ_KERNEL_MATERN52_ISO
        cfg.ard = 0
        cfg.hyper_mode = 1  # MaxLikelihood
        cfg.extra_sigma2 = 1e-3
        cfg.jitter_sigma2 = 1e-7
        cfg.max_iter = 35
        cfg.report_level = 0

        self.dim = int(dim)
        self.capacity = int(capacity)
        self.handle = self.lib.gpr_bq_create(ctypes.byref(cfg))
        if not self.handle:
            raise RuntimeError("gpr_bq_create returned NULL")

        self.X: list[np.ndarray] = []
        self.y: list[float] = []
        self.v: list[float] = []
        self.trained = False

    def _bind(self) -> None:
        c_void_p = ctypes.c_void_p
        c_int = ctypes.c_int
        c_size_t = ctypes.c_size_t
        c_dbl_p = ctypes.POINTER(ctypes.c_double)

        self.lib.gpr_bq_config_defaults.restype = BqConfig
        self.lib.gpr_bq_create.argtypes = [ctypes.POINTER(BqConfig)]
        self.lib.gpr_bq_create.restype = c_void_p
        self.lib.gpr_bq_destroy.argtypes = [c_void_p]
        self.lib.gpr_bq_destroy.restype = None
        self.lib.gpr_bq_train_checked.argtypes = [
            c_void_p,
            c_dbl_p, c_size_t,
            c_dbl_p, c_size_t,
            c_dbl_p, c_size_t,
            c_int, c_int,
        ]
        self.lib.gpr_bq_train_checked.restype = c_int
        self.lib.gpr_bq_predict_batch_checked.argtypes = [
            c_void_p,
            c_dbl_p, c_size_t,
            c_dbl_p, c_size_t,
            c_dbl_p, c_size_t,
            c_int, c_int,
        ]
        self.lib.gpr_bq_predict_batch_checked.restype = c_int
        self.lib.gpr_bq_get_extra_sigma2.argtypes = [c_void_p, c_dbl_p]
        self.lib.gpr_bq_get_extra_sigma2.restype = c_int

    def record(self, phi: np.ndarray, energy: float, noise_var: float) -> None:
        phi = np.asarray(phi, dtype=np.float64).ravel()
        if phi.size != self.dim or not np.all(np.isfinite(phi)):
            return
        if not math.isfinite(energy) or not math.isfinite(noise_var):
            return
        self.X.append(phi.copy())
        self.y.append(float(energy))
        self.v.append(max(float(noise_var), 1e-6))
        if len(self.y) > self.capacity:
            self.X.pop(0)
            self.y.pop(0)
            self.v.pop(0)

    def train(self) -> bool:
        n = len(self.y)
        if n < 3:
            return False
        x_arr = np.ascontiguousarray(np.vstack(self.X), dtype=np.float64)
        y_arr = np.ascontiguousarray(self.y, dtype=np.float64)
        # Standardize both X (per channel) and y for numerical conditioning of isotropic Matérn-5/2
        self._x_mean = np.mean(x_arr, axis=0)
        self._x_std = np.maximum(np.std(x_arr, axis=0), 1e-3)
        x_norm = np.ascontiguousarray((x_arr - self._x_mean) / self._x_std, dtype=np.float64)
        self._y_mean = float(np.mean(y_arr))
        self._y_std = max(float(np.std(y_arr)), 1e-3)
        y_norm = np.ascontiguousarray((y_arr - self._y_mean) / self._y_std, dtype=np.float64)
        v_norm = np.ascontiguousarray(
            np.asarray(self.v, dtype=np.float64) / (self._y_std ** 2),
            dtype=np.float64,
        )
        v_norm = np.clip(v_norm, 1e-6, 1.0)
        rc = self.lib.gpr_bq_train_checked(
            self.handle,
            x_norm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), x_norm.size,
            y_norm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), y_norm.size,
            v_norm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), v_norm.size,
            ctypes.c_int(n), ctypes.c_int(self.dim),
        )
        self.trained = (rc == 0)
        return self.trained

    def predict(self, phi: np.ndarray) -> tuple[float, float, float] | None:
        """Return (mean_energy, std_energy, mutual_info_gain)."""
        if not self.trained:
            return None
        q_raw = np.asarray(phi, dtype=np.float64).ravel()
        if q_raw.size != self.dim or not np.all(np.isfinite(q_raw)):
            return None
        q = np.ascontiguousarray((q_raw - self._x_mean) / self._x_std, dtype=np.float64)
        m_out = np.zeros(1, dtype=np.float64)
        v_out = np.zeros(1, dtype=np.float64)
        rc = self.lib.gpr_bq_predict_batch_checked(
            self.handle,
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), q.size,
            m_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1,
            v_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), 1,
            ctypes.c_int(1), ctypes.c_int(self.dim),
        )
        if rc != 0:
            return None
        var_norm = max(float(v_out[0]), 0.0)
        extra = ctypes.c_double(1e-3)
        self.lib.gpr_bq_get_extra_sigma2(self.handle, ctypes.byref(extra))
        noise = max(float(extra.value), 1e-6)
        mi = 0.5 * math.log1p(var_norm / noise)
        mean_e = self._y_mean + self._y_std * float(m_out[0])
        std_e = self._y_std * math.sqrt(var_norm)
        return mean_e, std_e, mi

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.gpr_bq_destroy(self.handle)
            self.handle = None

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# 2. PET-MAD 1.0.2 single-pass evaluator (E, F, LLPR uncertainty, 512-D feats)
# ---------------------------------------------------------------------------

class PetMadEvaluator:
    """Single-pass PET-MAD 1.0.2 TorchScript evaluator with strict call ledger."""

    def __init__(self, atomic_numbers: list[int], model_path: str, budget: int):
        self.z = list(atomic_numbers)
        self.n = len(self.z)
        self.budget = int(budget)
        self.model = torch.jit.load(model_path, map_location="cpu")
        self.model.eval()
        self.reqs = list(self.model.requested_neighbor_lists())
        self.types = torch.tensor(self.z, dtype=torch.int32)
        self.cell = torch.zeros((3, 3), dtype=torch.float32)
        self.pbc = torch.tensor([False, False, False], dtype=torch.bool)
        self.eye = torch.eye(self.n, dtype=torch.bool)
        self.opts = mta.ModelEvaluationOptions(
            length_unit="angstrom",
            outputs={
                "energy": mta.ModelOutput(quantity="energy", unit="eV", per_atom=False),
                "energy_uncertainty": mta.ModelOutput(quantity="energy", unit="eV", per_atom=False),
                "mtt::aux::energy_last_layer_features": mta.ModelOutput(
                    quantity="", unit="", per_atom=True
                ),
            },
            selected_atoms=None,
        )
        # Fixed orthonormal DCT-II basis for deterministic, parameter-free compression
        # of the 512-D PET-MAD last-layer representation to d=16 invariant channels.
        k = np.arange(16)[:, None]
        n_idx = np.arange(512)[None, :]
        basis = np.cos(math.pi * (n_idx + 0.5) * k / 512.0)
        basis /= np.linalg.norm(basis, axis=1, keepdims=True)
        self._dct_basis = basis  # (16, 512)

        self.calls = 0
        self.best_e = float("inf")
        self.best_x: np.ndarray | None = None
        self.pot_s = 0.0
        self.last_feats: np.ndarray | None = None
        self.last_unc: np.ndarray | None = None
        self.trace: list[tuple[int, float]] = []

    def remaining(self) -> int:
        return max(0, self.budget - self.calls)

    def eval_full(self, coords_flat: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Return (energy_eV, grad_flat, last_layer_feats_Nx512, per_atom_unc_N)."""
        if self.calls >= self.budget:
            return float("inf"), np.zeros(3 * self.n), np.zeros((self.n, 512)), np.ones(self.n)
        t0 = time.perf_counter()
        self.calls += 1
        pos_np = np.asarray(coords_flat, dtype=np.float32).reshape(self.n, 3)
        pos = torch.tensor(pos_np, dtype=torch.float32, requires_grad=True)
        sys_obj = mta.System(types=self.types, positions=pos, cell=self.cell, pbc=self.pbc)
        for req in self.reqs:
            diff = pos.unsqueeze(0) - pos.unsqueeze(1)  # diff[j, i] = pos[j] - pos[i]
            dist = torch.linalg.norm(diff, dim=-1)
            mask = (dist < req.cutoff) & (~self.eye)
            if not req.full_list:
                mask = mask & torch.triu(torch.ones((self.n, self.n), dtype=torch.bool), diagonal=1)
            idx_i, idx_j = torch.where(mask)
            if idx_i.numel() == 0:
                # Guarantee non-empty neighbor list if atoms blew far apart
                idx_i = torch.tensor([0], dtype=torch.int64)
                idx_j = torch.tensor([1 % self.n], dtype=torch.int64)
            z = torch.zeros_like(idx_i)
            samples = mts.Labels(
                names=["first_atom", "second_atom", "cell_shift_a", "cell_shift_b", "cell_shift_c"],
                values=torch.stack([idx_i, idx_j, z, z, z], dim=1).to(torch.int32),
            )
            vecs = (pos[idx_j] - pos[idx_i]).unsqueeze(-1)
            block = mts.TensorBlock(
                values=vecs,
                samples=samples,
                components=[mts.Labels(["xyz"], torch.tensor([[0], [1], [2]], dtype=torch.int32))],
                properties=mts.Labels(["distance"], torch.tensor([[0]], dtype=torch.int32)),
            )
            sys_obj.add_neighbor_list(req, block)

        out = self.model([sys_obj], self.opts, check_consistency=False)
        e_tensor = out["energy"].block().values.sum()
        grad_pos = torch.autograd.grad(e_tensor, pos)[0]
        feats = out["mtt::aux::energy_last_layer_features"].block().values.detach().numpy().astype(np.float64)
        unc = out["energy_uncertainty"].block().values.detach().numpy().ravel().astype(np.float64)
        e_val = float(e_tensor.detach().item())
        grad_flat = grad_pos.detach().numpy().astype(np.float64).ravel()
        self.pot_s += time.perf_counter() - t0
        self.last_feats = feats
        self.last_unc = unc

        # Guard against unphysical collapsed contacts where MLIP extrapolates wildly
        dmat = np.linalg.norm(pos_np[:, None, :] - pos_np[None, :, :], axis=-1)
        np.fill_diagonal(dmat, np.inf)
        min_d = float(np.min(dmat))
        if not math.isfinite(e_val) or not np.all(np.isfinite(grad_flat)) or min_d < 0.65:
            return float("inf"), np.zeros(3 * self.n), feats, unc

        if e_val < self.best_e:
            if e_val < self.best_e - 1e-5:
                self.trace.append((self.calls, e_val))
            self.best_e = e_val
            self.best_x = np.asarray(coords_flat, dtype=np.float64).copy()
        return e_val, grad_flat, feats, unc

    def latent_descriptor(self, feats: np.ndarray, unc: np.ndarray, geo_phi: np.ndarray) -> np.ndarray:
        """20-D permutation-invariant fused PET-MAD latent + compact geometric descriptor
        (species-balanced 10 DCT modes + 2 LLPR/norm stats + 8 compact geometric invariants)."""
        sp_means = []
        sp_stds = []
        for sp in sorted(set(self.z)):
            idx = [i for i, z_i in enumerate(self.z) if z_i == sp]
            sub = feats[idx]
            sp_means.append(np.mean(sub, axis=0))
            sp_stds.append(np.std(sub, axis=0) if len(idx) >= 2 else np.zeros(feats.shape[1]))
        mean_h = np.mean(sp_means, axis=0)
        std_h = np.mean(sp_stds, axis=0)
        mean_n = mean_h / max(float(np.linalg.norm(mean_h)), 1e-12)
        std_n = std_h / max(float(np.linalg.norm(std_h)), 1e-12)
        c_mean = self._dct_basis[:6] @ mean_n
        c_std = self._dct_basis[:4] @ std_n
        h_norms = np.linalg.norm(feats, axis=1)
        h_cv = float(np.std(h_norms) / max(float(np.mean(h_norms)), 1e-12))
        u_mean = float(np.mean(unc))
        lat = np.concatenate([c_mean, c_std, [h_cv, u_mean]])
        lat = lat / max(float(np.linalg.norm(lat)), 1e-12)
        g8 = compact_geo(geo_phi)
        g8 = g8 / max(float(np.linalg.norm(g8)), 1e-12)
        return np.concatenate([lat, g8])

    def latent_outliers(
        self, feats: np.ndarray, unc: np.ndarray, geo_outliers: np.ndarray
    ) -> np.ndarray:
        """Per-atom chemical-environment outlier score from PET-MAD internal
        representations (512-D last-layer dispersion computed per atomic species so
        heteronuclear clusters never misclassify minority species as outliers) and
        LLPR epistemic uncertainty. Zero hardcoded chemistry."""
        z_disp = np.zeros(self.n, dtype=np.float64)
        for sp in set(self.z):
            idx = [i for i, z_i in enumerate(self.z) if z_i == sp]
            if len(idx) >= 2:
                sub = feats[idx]
                mean_h = np.mean(sub, axis=0, keepdims=True)
                disp = np.linalg.norm(sub - mean_h, axis=1)
                sd = float(np.std(disp))
                if sd > 1e-6:
                    z_disp[idx] = (disp - float(np.mean(disp))) / sd
        if unc.size == self.n and float(np.std(unc)) > 1e-9:
            z_unc = (unc - float(np.mean(unc))) / max(float(np.std(unc)), 1e-6)
        else:
            z_unc = np.zeros(self.n, dtype=np.float64)
        return z_disp + 0.7 * z_unc + 0.6 * geo_outliers


# ---------------------------------------------------------------------------
# 3. Purely generic geometric descriptor & scale-free moves (matches Rust crate)
# ---------------------------------------------------------------------------

def geometric_descriptor(coords_flat: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray]:
    """20-D scale-free geometric descriptor + (r0, rg, entity_outliers)."""
    pos = coords_flat.reshape(-1, 3)
    n = pos.shape[0]
    com = np.mean(pos, axis=0)
    rel = pos - com
    rg = max(float(np.sqrt(np.mean(np.sum(rel ** 2, axis=1)))), 1e-6)
    diff = pos[:, None, :] - pos[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dmat, np.inf)
    nn = np.min(dmat, axis=1)
    r0 = max(float(np.median(nn)), 1e-6)

    iu = np.triu_indices(n, k=1)
    d_norm = np.sort(dmat[iu] / r0)
    qs = np.quantile(d_norm, [0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95])
    # Smooth soft coordination number at scale 1.35 * r0
    soft_c = np.sum(1.0 / (1.0 + np.exp(6.0 * (dmat / r0 - 1.35))), axis=1)
    c_mean = float(np.mean(soft_c))
    c_std = float(np.std(soft_c))
    c_min = float(np.min(soft_c))
    c_max = float(np.max(soft_c))
    # Normalized inertia eigenvalues
    cov = (rel.T @ rel) / max(n, 1)
    evals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0)) / (rg ** 2)
    r_rad = np.linalg.norm(rel, axis=1) / rg
    rad_q = np.quantile(r_rad, [0.25, 0.5, 0.75, 0.95])
    phi = np.concatenate([qs, [c_mean / max(n, 1), c_std / max(n, 1), c_min / max(n, 1), c_max / max(n, 1)], evals, rad_q])
    # Purely geometric outlier score (low coordination + outer radial shell)
    outliers = (c_mean - soft_c) / max(c_std, 0.25) + 0.5 * (r_rad - 1.0)
    return phi, r0, rg, outliers


def compact_geo(geo_phi: np.ndarray) -> np.ndarray:
    """8-D compact, well-conditioned scale-free geometric descriptor for small-N GP regression."""
    return np.asarray(geo_phi[[1, 3, 4, 6, 9, 10, 13, 15]], dtype=np.float64)


def separate_contacts(coords_flat: np.ndarray, r0: float, min_abs: float = 0.90) -> np.ndarray:
    pos = coords_flat.reshape(-1, 3).copy()
    n = pos.shape[0]
    min_sep = max(0.72 * r0, min_abs)
    for _ in range(16):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                d = pos[i] - pos[j]
                r = float(np.linalg.norm(d))
                if r < min_sep:
                    moved = True
                    u = d / r if r > 1e-8 else np.array([1.0, 0.0, 0.0])
                    push = 0.55 * (min_sep - r)
                    pos[i] += push * u
                    pos[j] -= push * u
        if not moved:
            break
    pos -= np.mean(pos, axis=0)
    max_r = 2.6 * r0 * (n ** (1.0 / 3.0))
    norms = np.linalg.norm(pos, axis=1)
    over = norms > max_r
    if np.any(over):
        pos[over] *= (max_r / norms[over])[:, None]
    return pos.ravel()


def random_so3(rng: np.random.Generator) -> np.ndarray:
    q = rng.standard_normal(4)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def propose_generic_move(
    arm: int,
    cur_x: np.ndarray,
    partner_x: np.ndarray | None,
    species: list[int],
    r0: float,
    rg: float,
    outliers: np.ndarray,
    step_ratio: float,
    rng: np.random.Generator,
    min_abs: float = 0.90,
) -> np.ndarray:
    pos = cur_x.reshape(-1, 3).copy()
    n = pos.shape[0]
    pos -= np.mean(pos, axis=0)
    if arm == 0:  # LocalPerturb
        pos += (step_ratio * r0) * rng.standard_normal((n, 3))
    elif arm == 1:  # CauchyCollective
        u = rng.standard_normal(n)
        den = np.sqrt(0.5 * (rng.standard_normal(n) ** 2 + rng.standard_normal(n) ** 2) + 0.2)
        amp = np.clip(0.20 * r0 * (u / den), -1.2 * r0, 1.2 * r0)
        dirs = rng.standard_normal((n, 3))
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
        pos += amp[:, None] * dirs
    elif arm == 2:  # DensityOutlierRelocate (cavity-sampled outer shell placement)
        w = np.exp(np.clip(2.0 * (outliers - np.max(outliers)), -20.0, 0.0))
        w /= np.sum(w)
        pick = int(rng.choice(n, p=w))
        other = np.delete(pos, pick, axis=0)
        r_shell = max(float(np.max(np.linalg.norm(other, axis=1))), 1.05 * r0) if other.size else 1.05 * r0
        best_pos = pos[pick].copy()
        best_sc = float("inf")
        for _ in range(8):
            d = rng.standard_normal(3)
            d /= max(float(np.linalg.norm(d)), 1e-12)
            cand = (r_shell * rng.uniform(0.84, 1.06)) * d
            dmin = float(np.min(np.linalg.norm(other - cand[None, :], axis=1))) if other.size else r0
            sc = (10.0 * (0.85 * r0 - dmin) / max(r0, 1e-6) + 1.0) if dmin < 0.85 * r0 else abs(dmin - 1.05 * r0) / max(r0, 1e-6)
            if sc < best_sc:
                best_sc = sc
                best_pos = cand
        pos[pick] = best_pos
    elif arm == 3:  # DensityOutlierBurst
        seed_i = int(np.argmax(outliers))
        order = np.argsort(np.linalg.norm(pos - pos[seed_i], axis=1))
        k = max(2, min(n, int(round(n * rng.uniform(0.20, 0.40)))))
        patch = order[:k]
        pc = np.mean(pos[patch], axis=0)
        rot = random_so3(rng)
        sh = rng.standard_normal(3)
        sh /= max(float(np.linalg.norm(sh)), 1e-12)
        pos[patch] = pc + (pos[patch] - pc) @ rot.T + rng.uniform(0.2, 0.7) * r0 * sh
    elif arm == 4 and partner_x is not None:  # ArchiveRecombine (species-preserving cut & splice)
        pa = (cur_x.reshape(n, 3) - np.mean(cur_x.reshape(n, 3), axis=0)) @ random_so3(rng).T
        pb = (partner_x.reshape(n, 3) - np.mean(partner_x.reshape(n, 3), axis=0)) @ random_so3(rng).T
        child = np.zeros_like(pa)
        from_b = np.zeros(n, dtype=bool)
        frac = rng.uniform(0.35, 0.65)
        for sp in sorted(set(species)):
            grp = [i for i, z in enumerate(species) if z == sp]
            ka = max(0, min(len(grp), int(round(len(grp) * frac))))
            a_ord = sorted(grp, key=lambda i: pa[i, 2])
            b_ord = sorted(grp, key=lambda i: -pb[i, 2])
            for slot, dst in enumerate(grp):
                if slot < ka:
                    child[dst] = pa[a_ord[slot]]
                else:
                    child[dst] = pb[b_ord[slot - ka]]
                    from_b[dst] = True
        if np.any(~from_b) and np.any(from_b):
            dz = (float(np.max(child[~from_b, 2])) + 0.90 * r0) - float(np.min(child[from_b, 2]))
            child[from_b, 2] += dz
        pos = child
    elif arm == 5:  # CompactEscape
        axis = rng.standard_normal(3); axis /= max(float(np.linalg.norm(axis)), 1e-12)
        shear = rng.standard_normal(3); shear /= max(float(np.linalg.norm(shear)), 1e-12)
        proj = pos @ axis
        pos = rng.uniform(0.86, 0.96) * pos + 0.22 * proj[:, None] * shear[None, :] + 0.20 * r0 * rng.standard_normal((n, 3))
    else:  # SecantShear
        normal = rng.standard_normal(3); normal /= max(float(np.linalg.norm(normal)), 1e-12)
        rot = random_so3(rng)
        side = (pos @ normal) >= 0.0
        pos[side] = pos[side] @ rot.T + 0.12 * r0 * rng.standard_normal((int(np.sum(side)), 3))
    return separate_contacts(pos.ravel(), r0, min_abs=min_abs)


# ---------------------------------------------------------------------------
# 4. Exact Gibbs-KL solver, 2-arm closed-form C-IDS, Student-t VoI
# ---------------------------------------------------------------------------

def solve_gibbs_kl(energies: list[float], kl_target: float) -> float:
    """Exact log-sum-exp safeguarded Newton-bisection solver matching Rust & Lean 4."""
    arr = np.asarray([e for e in energies if math.isfinite(e)], dtype=np.float64)
    if arr.size < 2:
        return 0.25
    # Calibrate on the lower-75% quantile of distinct archived basins (order
    # statistics commute with positive affine maps) so extreme amorphous outliers
    # never overheat T* while preserving inter-funnel barrier spread.
    if arr.size >= 6:
        keep = min(arr.size, max(4, int(math.ceil(0.75 * arr.size))))
        arr = np.sort(arr)[:keep]
    e_min = float(np.min(arr))
    deltas = arr - e_min
    spread = float(np.max(deltas))
    if spread < 1e-9:
        return 0.25
    m = arr.size
    kl_cap = math.log(m) - 1e-4
    target = min(max(kl_target, 1e-3), kl_cap)

    def kl_val(beta: float) -> float:
        a = -beta * deltas
        a_max = float(np.max(a))
        w = np.exp(a - a_max)
        z = float(np.sum(w))
        p = w / z
        e_bar = float(np.sum(p * deltas))
        return max(0.0, math.log(m) - (a_max + math.log(z)) - beta * e_bar)

    lo, hi = 0.0, 1.0 / spread
    while kl_val(hi) < target and hi < 1e9 / spread:
        hi *= 2.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if kl_val(mid) < target:
            lo = mid
        else:
            hi = mid
    beta = 0.5 * (lo + hi)
    return 1.0 / max(beta, 1e-12)


def evqc_student_t(mu: float, sigma: float, df: float, tau: float) -> float:
    """Exact closed-form Student-t Expected Value of Quench Continuation (Lean-verified)."""
    if df <= 1.0 or sigma <= 1e-12:
        return max(0.0, tau - mu)
    z = (tau - mu) / sigma
    cdf = float(scipy.special.stdtr(df, z))
    # Student-t PDF
    log_c = (
        math.lgamma(0.5 * (df + 1.0))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
    )
    pdf = math.exp(log_c - 0.5 * (df + 1.0) * math.log1p((z * z) / df))
    return max(0.0, (tau - mu) * cdf + sigma * ((df + z * z) / (df - 1.0)) * pdf)


class CostIdsBandit:
    """Exact 2-arm closed-form C-IDS contextual bandit (Theorem 1 in Lean 4)."""

    def __init__(self, k: int = 7, d: int = 6):
        self.k = k
        self.d = d
        self.prior_prec = 1.0
        self.prior_mean0 = 0.10
        self.obs_var = 0.15
        self.discount = 0.988
        self.A = [np.eye(d) * self.prior_prec for _ in range(k)]
        self.b = [np.array([self.prior_prec * self.prior_mean0] + [0.0] * (d - 1)) for _ in range(k)]
        self.cost = np.full(k, 22.0)
        self.pulls = np.zeros(k, dtype=int)

    def select(self, ctx: np.ndarray, allowed: list[bool], rng: np.random.Generator) -> int:
        # Warm-start each allowed arm once
        for a in range(self.k):
            if allowed[a] and self.pulls[a] == 0:
                return a
        n_mc = 64
        means = np.zeros(self.k)
        vars_a = np.zeros(self.k)
        c_norm = np.clip(self.cost / max(float(np.median(self.cost)), 1.0), 0.25, 4.0)
        for a in range(self.k):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            means[a] = float(ctx @ theta)
            vars_a[a] = max(float(ctx @ A_inv @ ctx), 1e-6)
        raw_samples = np.zeros((n_mc, self.k))
        rates = np.full((n_mc, self.k), -1e18)
        for a in range(self.k):
            raw_samples[:, a] = means[a] + math.sqrt(vars_a[a]) * rng.standard_normal(n_mc)
            if allowed[a]:
                rates[:, a] = raw_samples[:, a] / c_norm[a]
        best_r = np.max(rates, axis=1)
        delta = np.zeros(self.k)
        info = np.zeros(self.k)
        for a in range(self.k):
            if not allowed[a]:
                delta[a] = 1e9
                continue
            # Exact Bayesian budget-rate regret Delta_t(a) = E[(c_a * rho* - Y_a)_+]
            delta[a] = max(float(np.mean(np.maximum(c_norm[a] * best_r - raw_samples[:, a], 0.0))), 0.0)
            # Exact closed-form linear-Gaussian VIDS mutual information gain (zero MC variance)
            info[a] = max(0.5 * math.log1p(vars_a[a] / self.obs_var), 1e-6)

        # Exact O(K^2) closed-form 2-arm C-IDS solver (Theorem 1: quadratic term A === 0!)
        best_val = float("inf")
        best_pair = (0, 0, 1.0)
        valid = [a for a in range(self.k) if allowed[a]]
        for idx_i, i in enumerate(valid):
            r_i = (delta[i] ** 2) / max(c_norm[i] * info[i], 1e-15)
            if r_i < best_val:
                best_val = r_i
                best_pair = (i, i, 1.0)
            for j in valid[idx_i + 1 :]:
                d1, d2 = delta[i], delta[j]
                c1, c2 = c_norm[i], c_norm[j]
                g1, g2 = info[i], info[j]
                dd = d1 - d2
                gc = c1 - c2
                gg = g1 - g2
                denom = dd * (gc * g2 + gg * c2) - 2.0 * d2 * gc * gg
                cands = [0.0, 1.0]
                if abs(denom) > 1e-15:
                    numer = d2 * (gc * g2 + gg * c2) - 2.0 * dd * c2 * g2
                    p_star = numer / denom
                    if 0.0 < p_star < 1.0:
                        cands.append(p_star)
                for p in cands:
                    num = (p * d1 + (1.0 - p) * d2) ** 2
                    den = (p * c1 + (1.0 - p) * c2) * (p * g1 + (1.0 - p) * g2)
                    val = num / max(den, 1e-15)
                    if val < best_val:
                        best_val = val
                        best_pair = (i, j, p)
        i, j, p = best_pair
        return i if rng.random() < p else j

    def update(self, arm: int, ctx: np.ndarray, reward: float, evals: int) -> None:
        inv_obs = 1.0 / self.obs_var
        pull = (1.0 - self.discount) * self.prior_prec
        prior_b = np.zeros(self.d)
        prior_b[0] = pull * self.prior_mean0
        for a in range(self.k):
            self.A[a] = self.discount * self.A[a] + pull * np.eye(self.d)
            self.b[a] = self.discount * self.b[a] + prior_b
        self.A[arm] += inv_obs * np.outer(ctx, ctx)
        self.b[arm] += inv_obs * reward * ctx
        self.cost[arm] = 0.85 * self.cost[arm] + 0.15 * max(float(evals), 1.0)
        self.pulls[arm] += 1


# ---------------------------------------------------------------------------
# 5. L-BFGS quench wrapper with partial-quench telemetry
# ---------------------------------------------------------------------------

def lbfgs_quench(
    ev: PetMadEvaluator,
    x0: np.ndarray,
    max_evals: int,
    gtol: float = 3e-2,
) -> tuple[float, np.ndarray, int, float, float, float, float, np.ndarray, np.ndarray, bool]:
    """Run L-BFGS-B strictly bounded by max_evals and ev.remaining()."""
    start_calls = ev.calls
    cap = min(max_evals, ev.remaining())
    if cap <= 0:
        return float("inf"), x0.copy(), 0, float("inf"), float("inf"), 0.0, 0.0, np.zeros((ev.n, 512)), np.ones(ev.n), False

    state = {
        "e0": float("inf"),
        "e_mid": float("inf"),
        "g0": 0.0,
        "gk": float("inf"),
        "ginf": float("inf"),
        "best_e": float("inf"),
        "best_x": x0.copy(),
        "best_f": None,
        "best_u": None,
        "step": 0,
    }
    mid = max(1, cap // 2)

    def fun(x: np.ndarray) -> tuple[float, np.ndarray]:
        if ev.calls - start_calls >= cap or ev.remaining() <= 0:
            raise StopIteration
        e, g, f, u = ev.eval_full(x)
        state["step"] += 1
        gnorm = float(np.linalg.norm(g))
        ginf = float(np.max(np.abs(g))) if g.size else float("inf")
        if not math.isfinite(state["e0"]) and math.isfinite(e):
            state["e0"] = e
            state["g0"] = gnorm
        if state["step"] == mid and math.isfinite(e):
            state["e_mid"] = e
        if math.isfinite(e):
            state["gk"] = gnorm
            state["ginf"] = ginf
            if e < state["best_e"]:
                state["best_e"] = e
                state["best_x"] = x.copy()
                state["best_f"] = f
                state["best_u"] = u
        if not math.isfinite(e):
            return 1e6, np.zeros_like(x)
        return e, g

    try:
        scipy.optimize.minimize(
            fun,
            x0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": cap, "maxfun": cap, "gtol": gtol, "ftol": 1e-9},
        )
    except StopIteration:
        pass

    used = ev.calls - start_calls
    if not math.isfinite(state["e_mid"]):
        state["e_mid"] = state["best_e"]
    conv = math.isfinite(state["best_e"]) and state["ginf"] <= gtol
    feats = state["best_f"] if state["best_f"] is not None else np.zeros((ev.n, 512))
    unc = state["best_u"] if state["best_u"] is not None else np.ones(ev.n)
    return (
        state["best_e"],
        state["best_x"],
        used,
        state["e0"],
        state["e_mid"],
        state["g0"],
        state["gk"],
        feats,
        unc,
        conv,
    )


# ---------------------------------------------------------------------------
# 6. Paired runners: plain_bh, info_rl_geom, info_rl_petmad_gpr
# ---------------------------------------------------------------------------

def run_plain_bh(
    ev: PetMadEvaluator,
    x_start: np.ndarray,
    seed: int,
    min_abs: float,
) -> dict:
    rng = np.random.default_rng(seed)
    cur_e, cur_x, _, _, _, _, _, _, _, _ = lbfgs_quench(ev, x_start, max_evals=30)
    hops = 0
    accepts = 0
    _, r0, _, _ = geometric_descriptor(cur_x)
    fixed_t = 0.25  # fixed eV temperature
    while ev.remaining() > 0:
        hops += 1
        prop = cur_x + (0.35 * r0) * rng.standard_normal(cur_x.shape)
        prop = separate_contacts(prop, r0, min_abs=min_abs)
        ef, xf, _, _, _, _, _, _, _, _ = lbfgs_quench(ev, prop, max_evals=30)
        if math.isfinite(ef):
            de = ef - cur_e
            if de <= 0.0 or rng.random() < math.exp(max(-60.0, -de / fixed_t)):
                cur_e, cur_x = ef, xf
                accepts += 1
                _, r0, _, _ = geometric_descriptor(cur_x)
    return {
        "best_e": ev.best_e,
        "calls": ev.calls,
        "hops": hops,
        "accepts": accepts,
        "basins": accepts + 1,
        "screened_out": 0,
        "pot_s": ev.pot_s,
    }


def run_info_rl_petmad(
    ev: PetMadEvaluator,
    x_start: np.ndarray,
    species: list[int],
    seed: int,
    use_petmad_gpr: bool,
    min_abs: float,
    quench_log_writer: csv.writer | None,
    system_label: str,
) -> dict:
    rng = np.random.default_rng(seed)
    cur_e, cur_x, _, _, _, _, _, cur_f, cur_u, _ = lbfgs_quench(ev, x_start, max_evals=30)
    geo_phi, r0, rg, geo_out = geometric_descriptor(cur_x)
    cur_phi = ev.latent_descriptor(cur_f, cur_u, geo_phi) if use_petmad_gpr else geo_phi
    outliers = ev.latent_outliers(cur_f, cur_u, geo_out) if use_petmad_gpr else geo_out

    # Clean GPridge (libgpr_optim.so gpr_bq_t) surrogates with ZERO domain shift:
    # - gp_lat: trained strictly on quenched 20-D fused PET-MAD+geo descriptors -> E_final
    #   (drives exact GPridge MI, escape/partner selection, and conservative VoI rescue).
    # - gp_trial_geo: trained strictly on unquenched trial 8-D compact geometric descriptors -> E_final
    #   (well-conditioned from n>=4 hops; enables zero-MLIP-call LCB pre-selection across 75%+ of budget).
    # Both incorporate PET-MAD's native LLPR energy_uncertainty^2 as heteroscedastic noise.
    gp_lat = GpridgeScalarGP(dim=cur_phi.size, capacity=128) if use_petmad_gpr else None
    gp_trial_geo = GpridgeScalarGP(dim=8, capacity=128) if use_petmad_gpr else None
    if use_petmad_gpr and math.isfinite(cur_e):
        llpr_var = max(float(np.mean(cur_u ** 2)), 1e-4)
        gp_lat.record(cur_phi, cur_e, llpr_var)

    # Archive entries: list of dicts {phi, geo, e, x, count}
    archive = [{"phi": cur_phi.copy(), "geo": geo_phi.copy(), "e": cur_e, "x": cur_x.copy(), "count": 1}]
    cids = CostIdsBandit(k=7, d=6)

    # Online VoI linear NIG regression on 5 unit-free partial-quench features
    voi_A = np.eye(5) * 1.0
    voi_b = np.zeros(5)
    voi_alpha = 2.0
    voi_beta = 0.5
    voi_n = 0
    voi_cost_ema = 18.0
    voi_val_ema = 0.06
    screened_out = 0

    step_ratio = 0.34
    stag_hops = 0
    revisit_ema = 0.0
    hops = 0
    accepts = 0

    def bandwidth(key: str = "phi") -> float:
        if len(archive) < 2:
            return 0.05 if (use_petmad_gpr and key == "phi") else 0.5
        pts = np.vstack([a[key] for a in archive])
        dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        vals = dists[np.triu_indices(len(archive), k=1)]
        med = float(np.median(vals)) if vals.size else 0.05
        return max(med, 1e-4)

    def renyi_repulsion(phi: np.ndarray, t_star: float, stag_norm: float, key: str = "phi") -> float:
        ell_loc = max(0.42 * bandwidth(key), 1e-5)
        pts = np.vstack([a[key] for a in archive])
        cnts = np.asarray([a["count"] for a in archive], dtype=np.float64)
        d2 = np.sum((pts - phi[None, :]) ** 2, axis=1)
        rho = float(np.sum(cnts * np.exp(-0.5 * d2 / (ell_loc * ell_loc))))
        eta = 0.50 * (0.45 + 0.90 * stag_norm)
        return eta * t_star * math.log1p(rho)

    def good_turing_unseen() -> float:
        tot = sum(a["count"] for a in archive)
        n1 = sum(1 for a in archive if a["count"] == 1)
        return min(1.0, max(0.0, n1 / max(tot, 1)))

    while ev.remaining() > 0:
        hops += 1
        unseen = good_turing_unseen()
        stag_norm = min(1.0, stag_hops / 10.0)
        kl_tgt = 0.65 * (1.0 - 0.75 * stag_norm) + 0.16 * (0.75 * stag_norm)
        distinct_e = [a["e"] for a in archive if math.isfinite(a["e"])]
        t_star = solve_gibbs_kl(distinct_e, kl_tgt)

        # Escape jump if stagnant
        if stag_hops >= 6 and len(archive) >= 3:
            ell = bandwidth("phi")
            scores = []
            for a in archive:
                d_cur = float(np.linalg.norm(a["phi"] - cur_phi)) / ell
                boltz = math.exp(max(-12.0, -(a["e"] - ev.best_e) / max(2.0 * t_star, 1e-6)))
                mi_b = 0.0
                if gp_lat is not None and gp_lat.trained:
                    pr = gp_lat.predict(a["phi"])
                    if pr is not None:
                        mi_b = pr[2]
                scores.append((boltz * (0.5 + d_cur + mi_b)) / (1.0 + a["count"]))
            probs = np.asarray(scores, dtype=np.float64)
            probs /= max(float(np.sum(probs)), 1e-12)
            idx = int(rng.choice(len(archive), p=probs))
            cur_x = archive[idx]["x"].copy()
            cur_e = archive[idx]["e"]
            cur_phi = archive[idx]["phi"].copy()
            geo_phi, r0, rg, outliers = geometric_descriptor(cur_x)
            stag_hops = 0

        ctx = np.array([
            1.0,
            math.tanh(stag_hops / 6.0),
            revisit_ema,
            1.0 - unseen,
            math.tanh(max(0.0, cur_e - ev.best_e) / max(2.0 * t_star, 1e-6)),
            math.tanh(float(np.max(outliers)) / 3.0),
        ])
        allowed = [True] * 7
        if len(archive) < 2:
            allowed[4] = False
        arm = cids.select(ctx, allowed, rng)

        def draw_partner() -> np.ndarray | None:
            if arm != 4 or len(archive) < 2:
                return None
            dists = [float(np.linalg.norm(a["phi"] - cur_phi)) for a in archive]
            e_gap = [math.exp(max(-10.0, -(a["e"] - ev.best_e) / max(2.0 * t_star, 1e-6))) for a in archive]
            mi_w = []
            for a in archive:
                m_val = 0.0
                if gp_lat is not None and gp_lat.trained:
                    pr = gp_lat.predict(a["phi"])
                    if pr is not None:
                        m_val = pr[2]
                mi_w.append(1.0 + 0.5 * m_val)
            w = np.asarray([d * g * m + 1e-6 for d, g, m in zip(dists, e_gap, mi_w)])
            w /= np.sum(w)
            return archive[int(rng.choice(len(archive), p=w))]["x"]

        # Zero-MLIP-call trial-to-minimum GPridge LCB + Renyi multi-candidate
        # pre-selection over compact 8-D geometric descriptors (active from hop 5,
        # zero domain shift, with 15% uniform pass-through).
        if (
            gp_trial_geo is not None
            and gp_trial_geo.trained
            and len(gp_trial_geo.y) >= 4
            and rng.random() >= 0.15
        ):
            best_prop = None
            best_trial_geo = None
            best_acq = float("inf")
            for _ in range(8):
                cand = propose_generic_move(
                    arm, cur_x, draw_partner(), species, r0, rg, outliers, step_ratio, rng, min_abs=min_abs
                )
                c_geo, _, _, _ = geometric_descriptor(cand)
                c_geo8 = compact_geo(c_geo)
                pr = gp_trial_geo.predict(c_geo8)
                if pr is None:
                    best_prop = cand
                    best_trial_geo = c_geo8
                    break
                c_mu, c_sd, _ = pr
                c_rep = renyi_repulsion(c_geo, t_star, stag_norm, key="geo")
                acq = c_mu - 1.25 * c_sd + 0.35 * c_rep
                if acq < best_acq:
                    best_acq = acq
                    best_prop = cand
                    best_trial_geo = c_geo8
            prop = best_prop
            trial_geo = best_trial_geo
        else:
            prop = propose_generic_move(
                arm, cur_x, draw_partner(), species, r0, rg, outliers, step_ratio, rng, min_abs=min_abs
            )
            trial_geo = compact_geo(geometric_descriptor(prop)[0]) if use_petmad_gpr else None

        # Phase 1: Partial screening quench (8 evals)
        c_before = ev.calls
        e_part, x_part, k_scr, e0, e_mid, g0, gk, f_part, u_part, part_conv = lbfgs_quench(
            ev, prop, max_evals=8
        )
        if not math.isfinite(e_part):
            cids.update(arm, ctx, 0.0, max(1, ev.calls - c_before))
            stag_hops += 1
            continue

        part_geo, part_r0, part_rg, part_geo_out = geometric_descriptor(x_part)
        part_phi = ev.latent_descriptor(f_part, u_part, part_geo) if use_petmad_gpr else part_geo

        # Phase 2: Exact Student-t VoI screen with stepping-stone headroom and
        # zero-domain-shift trial GP fusion (rescue-biased so cross-funnel paths are never lost).
        v_cur = renyi_repulsion(cur_phi, t_star, stag_norm, key="phi")
        v_part = renyi_repulsion(part_phi, t_star, stag_norm, key="phi")
        tau = cur_e + (v_cur - v_part) + (2.5 + 2.0 * stag_norm) * t_star

        drop1 = max(0.0, e0 - e_mid) / max(t_star, 1e-9)
        drop2 = max(0.0, e_mid - e_part) / max(t_star, 1e-9)
        g_rat = gk / max(g0, 1e-9)
        vfeat = np.array([
            1.0,
            math.log1p(drop1),
            math.log1p(drop2),
            math.log1p(gk * part_r0 / max(t_star, 1e-9)),
            min(max(g_rat, 0.0), 5.0),
        ])

        continue_quench = True
        if not part_conv and ev.remaining() > 0 and voi_n >= 8 and rng.random() >= 0.14:
            A_inv = np.linalg.inv(voi_A)
            theta = A_inv @ voi_b
            pred_drop = max(0.0, float(vfeat @ theta)) * t_star
            mu_e = e_part - pred_drop
            scale2 = (voi_beta / max(voi_alpha, 1.0)) * (1.0 + float(vfeat @ A_inv @ vfeat))
            sigma_e = math.sqrt(max(scale2, 1e-12)) * t_star
            evqc = evqc_student_t(mu_e, sigma_e, 2.0 * voi_alpha, tau) / max(t_star, 1e-9)
            cost_thresh = min(max(0.14 * voi_cost_ema * voi_val_ema, 0.005), 0.10)
            # Zero-domain-shift trial GP + latent GP rescue fusion with LLPR variance floor
            llpr_part_var = float(np.mean(u_part ** 2))
            for gp_obj, gp_q, min_n in (
                (gp_trial_geo, trial_geo, 6),
                (gp_lat, part_phi, 6),
            ):
                if gp_obj is not None and gp_obj.trained and gp_q is not None and len(gp_obj.y) >= min_n:
                    pr = gp_obj.predict(gp_q)
                    if pr is not None:
                        gp_mu, gp_sd, _ = pr
                        gp_sd_cal = math.sqrt(gp_sd ** 2 + llpr_part_var + (0.65 * max(t_star, 1e-6)) ** 2)
                        w_voi = 1.0 / max(sigma_e ** 2, 1e-6)
                        w_gp = 1.0 / max(gp_sd_cal ** 2, 1e-6)
                        mu_f = (w_voi * mu_e + w_gp * gp_mu) / (w_voi + w_gp)
                        sd_f = math.sqrt(1.0 / (w_voi + w_gp))
                        evqc_f = evqc_student_t(mu_f, sd_f, 2.0 * voi_alpha, tau) / max(t_star, 1e-9)
                        evqc = max(evqc, evqc_f)
            if (
                e_part > tau + 0.5 * t_star
                and e_part > ev.best_e + 1.2 * t_star
                and evqc < cost_thresh
            ):
                continue_quench = False

        if not continue_quench:
            screened_out += 1
            abort_cost = max(int(round(float(np.median(cids.cost)))), max(1, ev.calls - c_before))
            cids.update(arm, ctx, 0.0, abort_cost)
            stag_hops += 1
            continue

        if part_conv or ev.remaining() <= 0:
            ef, xf, k_rem, ff, uf = e_part, x_part, 0, f_part, u_part
        else:
            ef, xf, k_rem, _, _, _, _, ff, uf, _ = lbfgs_quench(ev, x_part, max_evals=22)

        hop_evals = max(1, ev.calls - c_before)
        if not math.isfinite(ef):
            cids.update(arm, ctx, 0.0, hop_evals)
            stag_hops += 1
            continue

        # Emit real quench trajectory row for PySR / symbolic regression
        if quench_log_writer is not None and not part_conv and k_rem > 0:
            quench_log_writer.writerow([
                system_label, seed, hops, f"arm_{arm}",
                f"{e0:.10f}", f"{e_mid:.10f}", f"{e_part:.10f}",
                f"{g0:.10f}", f"{gk:.10f}", f"{part_r0:.10f}", f"{t_star:.10f}",
                k_scr, k_rem, f"{ef:.10f}", f"{max(0.0, e_part - ef):.10f}",
            ])

        # Update VoI posterior
        if not part_conv and k_rem > 0:
            y_drop = max(0.0, e_part - ef) / max(t_star, 1e-9)
            A_inv = np.linalg.inv(voi_A)
            theta_old = A_inv @ voi_b
            pred_err = y_drop - float(vfeat @ theta_old)
            denom = 1.0 + float(vfeat @ A_inv @ vfeat)
            voi_A += np.outer(vfeat, vfeat)
            voi_b += y_drop * vfeat
            voi_alpha += 0.5
            voi_beta += 0.5 * (pred_err ** 2) / max(denom, 1e-9)
            voi_n += 1
            voi_cost_ema = 0.85 * voi_cost_ema + 0.15 * float(k_rem)
            realized_val = max(0.0, (tau - ef) / max(t_star, 1e-9))
            voi_val_ema = 0.90 * voi_val_ema + 0.10 * (realized_val / max(float(k_rem), 1.0))

        fin_geo, fin_r0, fin_rg, fin_geo_out = geometric_descriptor(xf)
        fin_phi = ev.latent_descriptor(ff, uf, fin_geo) if use_petmad_gpr else fin_geo
        fin_out = ev.latent_outliers(ff, uf, fin_geo_out) if use_petmad_gpr else fin_geo_out

        # Compute GPridge mutual information gain & update clean zero-domain-shift GPs
        mi_gain = 0.0
        if use_petmad_gpr:
            if gp_lat.trained:
                pr = gp_lat.predict(fin_phi)
                if pr is not None:
                    mi_gain = pr[2]
            llpr_var = max(float(np.mean(uf ** 2)), 1e-4)
            gp_lat.record(fin_phi, ef, llpr_var)
            if trial_geo is not None:
                gp_trial_geo.record(trial_geo, ef, llpr_var + 0.02)
            if len(gp_lat.y) >= 4 and (len(gp_lat.y) <= 18 or hops % 2 == 0):
                gp_lat.train()
            if len(gp_trial_geo.y) >= 4 and (len(gp_trial_geo.y) <= 18 or hops % 2 == 0):
                gp_trial_geo.train()

        # Archive update (scale-free joint energy + descriptor novelty matching Rust crate)
        ell = bandwidth("phi")
        dists = [float(np.linalg.norm(a["phi"] - fin_phi)) for a in archive]
        min_idx = int(np.argmin(dists))
        e_tol = max(0.015 * abs(t_star), 1e-4)
        d_tol = (0.14 * ell) if len(archive) >= 3 else (0.012 if use_petmad_gpr else 0.06)
        is_match = (dists[min_idx] <= d_tol) and (abs(ef - archive[min_idx]["e"]) <= e_tol)
        is_novel = not is_match
        if is_novel:
            archive.append({"phi": fin_phi.copy(), "geo": fin_geo.copy(), "e": ef, "x": xf.copy(), "count": 1})
            if len(archive) > 96:
                worst = int(np.argmax([a["e"] for a in archive]))
                archive.pop(worst)
            revisit_ema *= 0.88
        else:
            archive[min_idx]["count"] += 1
            if ef < archive[min_idx]["e"]:
                archive[min_idx]["e"] = ef
                archive[min_idx]["x"] = xf.copy()
                archive[min_idx]["phi"] = fin_phi.copy()
                archive[min_idx]["geo"] = fin_geo.copy()
            revisit_ema = 0.88 * revisit_ema + 0.12

        # Dense information-theoretic reward for C-IDS (rewards novel basins & escape moves)
        improved = ef < ev.best_e + 1e-6
        if improved and ef <= ev.best_e + 1e-9:
            rew = 2.0
            stag_hops = 0
        elif is_novel:
            gap = max(0.0, (ef - ev.best_e) / max(2.5 * t_star, 1e-6))
            nov_score = 1.0 - math.exp(-0.5 * (dists[min_idx] / ell) ** 2)
            down = 0.6 * math.tanh(max(0.0, cur_e - ef) / max(t_star, 1e-6))
            rew = math.exp(-min(gap, 12.0)) * (0.55 * (0.5 * nov_score + 0.5 * math.tanh(mi_gain)) + down)
            stag_hops += 1
        else:
            rew = 0.0
            stag_hops += 1
        cids.update(arm, ctx, rew, hop_evals)

        # Renyi-biased Metropolis acceptance
        v_fin = renyi_repulsion(fin_phi, t_star, stag_norm, key="phi")
        delta_eff = (ef + v_fin) - (cur_e + v_cur)
        accept = delta_eff <= 0.0 or rng.random() < math.exp(max(-60.0, -delta_eff / max(t_star, 1e-9)))
        if arm == 0:
            step_ratio = min(0.75, max(0.12, step_ratio * (1.05 if accept else 0.94)))
        if accept:
            accepts += 1
            cur_e, cur_x, cur_phi = ef, xf, fin_phi
            r0, rg, outliers = fin_r0, fin_rg, fin_out

    if gp_lat is not None:
        gp_lat.close()
    if gp_trial_geo is not None:
        gp_trial_geo.close()
    return {
        "best_e": ev.best_e,
        "calls": ev.calls,
        "hops": hops,
        "accepts": accepts,
        "basins": len(archive),
        "screened_out": screened_out,
        "pot_s": ev.pot_s,
    }


# ---------------------------------------------------------------------------
# 7. Cluster initializers & campaign driver
# ---------------------------------------------------------------------------

def make_initial_cluster(system: str, seed: int) -> tuple[list[int], np.ndarray, float]:
    """Return (atomic_numbers, start_coords_flat, min_abs_sep)."""
    rng = np.random.default_rng(seed)
    if system == "Au13":
        z = [79] * 13
        rad = 0.85 * 2.88 * (13 ** (1.0 / 3.0))
        pts = rng.uniform(-rad, rad, (13, 3))
        x0 = separate_contacts(pts.ravel(), 2.88, min_abs=2.1)
        return z, x0, 2.0
    if system == "Si10":
        z = [14] * 10
        rad = 0.85 * 2.35 * (10 ** (1.0 / 3.0))
        pts = rng.uniform(-rad, rad, (10, 3))
        x0 = separate_contacts(pts.ravel(), 2.35, min_abs=1.7)
        return z, x0, 1.6
    if system == "H2O_6":
        # 6 flexible water molecules (18 atoms) initialized at valid O-H bond geometry
        z = [8, 1, 1] * 6
        pts = []
        centers = rng.uniform(-2.6, 2.6, (6, 3))
        centers = separate_contacts(centers.ravel(), 2.85, min_abs=2.3).reshape(6, 3)
        oh = 0.96
        ang = math.radians(104.5)
        h1_loc = np.array([oh, 0.0, 0.0])
        h2_loc = np.array([oh * math.cos(ang), oh * math.sin(ang), 0.0])
        for m in range(6):
            rot = random_so3(rng)
            o_pos = centers[m]
            pts.append(o_pos)
            pts.append(o_pos + rot @ h1_loc)
            pts.append(o_pos + rot @ h2_loc)
        return z, np.vstack(pts).ravel(), 0.78
    raise ValueError(f"unknown system {system}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=os.environ.get(
            "PET_MAD_MODEL",
            str(Path.home() / ".cache" / "pet-mad" / "pet-mad-1.0.2.pt"),
        ),
    )
    parser.add_argument("--systems", nargs="+", default=["Au13", "Si10", "H2O_6"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[2000, 2001, 2002, 2003, 2004, 2005])
    parser.add_argument("--budget", type=int, default=400)
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--quench-log", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    q_file = None
    q_writer = None
    if args.quench_log is not None:
        args.quench_log.parent.mkdir(parents=True, exist_ok=True)
        exists = args.quench_log.exists()
        q_file = args.quench_log.open("a", newline="")
        q_writer = csv.writer(q_file)
        if not exists:
            q_writer.writerow([
                "system", "seed", "hop", "arm", "e0", "e_mid", "e_k",
                "g0_norm", "gk_norm", "r0", "t_star", "k_screen_evals",
                "k_rem_evals", "e_final", "drop_rem",
            ])

    write_header = not args.out_csv.exists()
    with args.out_csv.open("a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow([
                "system", "seed", "arm", "budget", "calls", "best_e_ev",
                "hops", "accepts", "basins", "screened_out", "wall_s", "pot_s",
            ])
        for system in args.systems:
            for seed in args.seeds:
                z, x0, min_abs = make_initial_cluster(system, seed)
                for arm in ("plain_bh", "info_rl_geom", "info_rl_petmad_gpr"):
                    ev = PetMadEvaluator(z, args.model, args.budget)
                    t0 = time.perf_counter()
                    if arm == "plain_bh":
                        res = run_plain_bh(ev, x0.copy(), seed, min_abs)
                    elif arm == "info_rl_geom":
                        res = run_info_rl_petmad(
                            ev, x0.copy(), z, seed, False, min_abs, q_writer, f"petmad_{system}"
                        )
                    else:
                        res = run_info_rl_petmad(
                            ev, x0.copy(), z, seed, True, min_abs, q_writer, f"petmad_{system}"
                        )
                    wall_s = time.perf_counter() - t0
                    row = [
                        system, seed, arm, args.budget, res["calls"],
                        f"{res['best_e']:.8f}", res["hops"], res["accepts"],
                        res["basins"], res["screened_out"], f"{wall_s:.4f}",
                        f"{res['pot_s']:.4f}",
                    ]
                    w.writerow(row)
                    f.flush()
                    print(
                        f"{system:6s} seed={seed} arm={arm:18s} best={res['best_e']:10.5f} eV "
                        f"calls={res['calls']:4d} basins={res['basins']:3d} "
                        f"scr={res['screened_out']:3d} wall={wall_s:.2f}s",
                        flush=True,
                    )
    if q_file is not None:
        q_file.close()


if __name__ == "__main__":
    main()
