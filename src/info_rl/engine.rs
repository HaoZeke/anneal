//! Unified Information-Theoretic Descriptor-RL Global Optimization Engine.
//!
//! Combines all four formally verified components into a single unit-free,
//! chemistry-agnostic basin-hopping architecture working identically on `3N`
//! atomic/molecular point clouds and `6M` rigid-body ensembles:
//!
//! 1. **Gibbs--KL variational temperature controller** ([`GibbsKlController`])
//! 2. **Contextual Cost-Aware Information-Directed Sampling** ([`CostIdsPolicy`])
//! 3. **Rényi-2 descriptor repulsion + GP-MI archive** ([`RenyiDescriptorArchive`])
//! 4. **Exact Student-t Value-of-Information quench screening** ([`VoiQuenchScreen`])

use std::io::Write as _;
use std::sync::Arc;

use eindir_core::gradient::DifferentiableObjective;
use ndarray::{Array1, ArrayView1};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::info_rl::cids::{ArmSelectionMode, CostIdsPolicy};
use crate::info_rl::descriptor::{DescriptorMap, ScaleFreeMomentDescriptor};
use crate::info_rl::generic_moves::{GenericArm, propose_generic_move, separate_generic_contacts};
use crate::info_rl::gibbs_kl::GibbsKlController;
use crate::info_rl::renyi_bias::{RenyiDescriptorArchive, VisitKind};
use crate::info_rl::voi_screen::{PartialQuenchFeatures, VoiQuenchScreen};
use crate::methods::cluster_hopping::{ChargeName, Ledger, Outcome};
use crate::methods::warm_lbfgs::WarmLbfgs;

/// Unified configuration for the Information-Theoretic Descriptor-RL engine.
///
/// Contains **zero** potential-specific energy scales, length scales, cluster
/// size cutoffs, or molecular symmetry heuristics. Every physical scale (`r_0`,
/// `R_g`, `T*`, `ell_t`) is inferred online from the objective itself.
#[derive(Clone)]
pub struct InfoRlConfig {
    /// Number of entities (`N` atoms or `M` rigid bodies).
    pub n_entities: usize,
    /// Whether the state carries `3` angle-axis orientations per entity (`6M` layout).
    pub has_orientations: bool,
    /// Optional species labels (used only to preserve stoichiometry during recombination).
    pub species: Option<Vec<u32>>,
    /// Move-arm selection policy (`CostIds`, `Uniform`, or `CostThompson`).
    pub arm_mode: ArmSelectionMode,
    /// Use the unit-free Gibbs--KL temperature controller (`false` = fixed temperature fallback).
    pub use_gibbs_kl: bool,
    /// Fixed temperature used ONLY when `use_gibbs_kl == false` (ablation mode).
    pub fixed_temperature: f64,
    /// Enable Rényi-2 descriptor repulsion on the acceptance surface.
    pub use_renyi_bias: bool,
    /// Enable exact Student-t VoI partial-quench screening.
    pub use_voi_screen: bool,
    /// Enable descriptor-space `gpr_optim` scalar GP (`gpr_bq_t`) when `gpr` feature is active.
    pub use_gpr_surrogate: bool,
    /// Partial-quench screening steps before VoI decision.
    pub screen_steps: usize,
    /// Maximum L-BFGS steps per full relaxation.
    pub relax_steps: usize,
    /// Gradient infinity-norm stopping criterion for search quenches.
    pub record_gradient: f64,
    /// Target KL divergence in exploitation regime (higher = cooler).
    pub kl_exploit: f64,
    /// Target KL divergence in exploration/escape regime (lower = hotter).
    pub kl_explore: f64,
    /// Base dimensionless Rényi-2 repulsion strength `eta_0`.
    pub renyi_eta: f64,
    /// Maximum archived distinct basins.
    pub archive_capacity: usize,
    /// Stagnation hops before triggering an information-guided archive jump / restart.
    pub stall_jump_hops: usize,
    /// Optional external invariant descriptor map (e.g., universal descriptor or PET-MAD).
    pub descriptor_map: Option<Arc<dyn DescriptorMap>>,
    /// Optional label written to `ANNEAL_QUENCH_LOG` rows when quench logging is active.
    pub system_label: String,
}

impl InfoRlConfig {
    /// Single unified default preset for any `3N` point cloud or `6M` rigid-body system.
    pub fn unified(n_entities: usize, has_orientations: bool) -> Self {
        Self {
            n_entities,
            has_orientations,
            species: None,
            arm_mode: ArmSelectionMode::CostIds,
            use_gibbs_kl: true,
            fixed_temperature: 1.0,
            use_renyi_bias: true,
            use_voi_screen: true,
            use_gpr_surrogate: false,
            screen_steps: 16,
            relax_steps: 150,
            record_gradient: 1e-3,
            kl_exploit: 0.65,
            kl_explore: 0.16,
            renyi_eta: 0.35,
            archive_capacity: 128,
            stall_jump_hops: 26,
            descriptor_map: None,
            system_label: String::from("generic"),
        }
    }
}

/// Complete telemetry produced by [`run_info_rl`].
#[derive(Debug, Clone)]
pub struct InfoRlOutcome {
    /// Lowest physical energy encountered.
    pub best_energy: f64,
    /// Configuration attaining `best_energy`.
    pub best_state: Array1<f64>,
    /// Final live chain configuration.
    pub final_state: Array1<f64>,
    /// Final live chain physical energy.
    pub final_energy: f64,
    /// Total hops attempted.
    pub hops: usize,
    /// Accepted hops.
    pub accepted: usize,
    /// Distinct basins archived.
    pub basins: usize,
    /// Visit classification counts `(return, known, novel)`.
    pub visit_counts: (usize, usize, usize),
    /// Partial quenches aborted by VoI screening.
    pub screened_out: usize,
    /// Quenches aborted early because the partial descent was returning home.
    pub early_returns: usize,
    /// Escape jumps triggered on stagnation.
    pub jumps: usize,
    /// Per-arm `(name, draws, accepts, best_energy, total_evals)` summary.
    pub arm_stats: Vec<(String, usize, usize, f64, usize)>,
    /// Final Gibbs--KL temperature `T*`.
    pub final_temperature: f64,
    /// Final Good--Turing unseen basin probability mass.
    pub final_unseen_mass: f64,
    /// Charged evaluations spent on the ledger.
    pub charged: usize,
}

impl InfoRlOutcome {
    /// Convert into [`Outcome`] for seamless drop-in compatibility with existing harnesses.
    pub fn into_cluster_outcome(self) -> Outcome {
        Outcome {
            best: self.best_energy,
            best_state: Some(self.best_state),
            final_state: Some(self.final_state),
            final_energy: self.final_energy,
            hops: self.hops,
            accepted: self.accepted,
            basins: self.basins,
            visit_counts: self.visit_counts,
            screened_out: self.screened_out,
            returned: self.early_returns,
            jumps: self.jumps,
            charged: self.charged,
            arms: self
                .arm_stats
                .into_iter()
                .map(|(name, draws, accepts, best, _)| (name, draws, accepts, best))
                .collect(),
            ..Default::default()
        }
    }
}

/// Evaluate objective charged honestly to `ledger`, rejecting non-finite answers.
fn charged_eval<O: DifferentiableObjective<f64> + ?Sized>(
    objective: &O,
    ledger: &mut Ledger,
    x: ArrayView1<f64>,
) -> Option<(f64, Array1<f64>)> {
    if !ledger.charge() {
        return None;
    }
    let (e, g) = objective.value_and_gradient(x);
    if !e.is_finite() || g.len() != x.len() || g.iter().any(|v| !v.is_finite()) {
        return Some((f64::INFINITY, Array1::zeros(x.len())));
    }
    if e < ledger.best {
        ledger.record(e, x);
    }
    Some((e, g))
}

/// Run a short L-BFGS quench on `objective` charged to `ledger`, returning
/// `(final_e, final_x, evals_used, e0, e_mid, de_tot_raw, de_late_raw, g0_norm, gk_norm, converged)`.
///
/// Internally normalizes `(E - E_0) / e_scale` and `g / e_scale` so L-BFGS
/// line searches, curvature pairs, and stopping tolerances are strictly
/// invariant under arbitrary positive affine energy transformations
/// `E -> alpha * E + gamma` (`alpha > 0`, `gamma in R`).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn lbfgs_quench<O: DifferentiableObjective<f64> + ?Sized>(
    objective: &O,
    ledger: &mut Ledger,
    x0: ArrayView1<f64>,
    max_iter: usize,
    rel_gtol: f64,
    e_scale: Option<f64>,
    r0_scale: f64,
    charge_name: ChargeName,
    confine_kappa: Option<(usize, f64)>,
) -> (f64, Array1<f64>, usize, f64, f64, f64, f64, f64, f64, bool) {
    let mut opt = WarmLbfgs::default();
    opt.gtol = (rel_gtol / r0_scale.max(1e-6)).max(1e-12);
    opt.max_pairs = 8;
    opt.max_line_evals = 24;

    let before = ledger.spent();
    let mid_iter = (max_iter / 2).max(1);
    let mut e0 = f64::INFINITY;
    let mut e_mid_norm = f64::INFINITY;
    let mut g0_norm = 0.0_f64;
    let mut last_g_norm = f64::INFINITY;
    let mut last_g_inf_norm = f64::INFINITY;
    let mut active_scale = e_scale.filter(|s| s.is_finite() && *s > 0.0).unwrap_or(0.0);
    let stop_flag = std::cell::Cell::new(false);

    let (f_norm_out, x_out, _) = ledger.with_charge_name(charge_name, |led| {
        opt.minimize_watched(
            x0,
            max_iter,
            |x| {
                let (mut e, mut g) = charged_eval(objective, led, x)?;
                if led.target_reached() || led.stopped() {
                    stop_flag.set(true);
                }
                if e.is_finite()
                    && let Some((n_ent, kappa)) = confine_kappa
                    && kappa > 0.0
                {
                    // Unit-free radial confinement: 0.5 * kappa * sum_i ||r_i - com||^2.
                    let mut com = [0.0; 3];
                    for i in 0..n_ent {
                        com[0] += x[3 * i];
                        com[1] += x[3 * i + 1];
                        com[2] += x[3 * i + 2];
                    }
                    let inv = 1.0 / n_ent.max(1) as f64;
                    for k in 0..3 {
                        com[k] *= inv;
                    }
                    let mut pen = 0.0;
                    for i in 0..n_ent {
                        for k in 0..3 {
                            let d = x[3 * i + k] - com[k];
                            pen += 0.5 * kappa * d * d;
                            g[3 * i + k] += kappa * d;
                        }
                    }
                    e += pen;
                }
                if !e.is_finite() {
                    return Some((f64::INFINITY, Array1::zeros(x.len())));
                }
                let g2 = libm::sqrt(g.iter().map(|&v| v * v).sum::<f64>());
                let ginf = g.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                if !e0.is_finite() {
                    e0 = e;
                    g0_norm = g2;
                    if active_scale <= 0.0 {
                        // Shift-invariant, scale-equivariant bootstrap energy scale.
                        active_scale = (0.05 * ginf * r0_scale.max(1e-6)).max(1e-30);
                    }
                }
                let inv_s = 1.0 / active_scale.max(1e-300);
                last_g_norm = g2;
                last_g_inf_norm = ginf * inv_s;
                let f_norm = (e - e0) * inv_s;
                let g_norm = g * inv_s;
                Some((f_norm, g_norm))
            },
            |it, val| {
                if it == mid_iter || !e_mid_norm.is_finite() {
                    e_mid_norm = val;
                }
                !stop_flag.get()
            },
        )
    });

    let scale_used = active_scale.max(1e-300);
    let e_out = if e0.is_finite() && f_norm_out.is_finite() {
        e0 + scale_used * f_norm_out
    } else {
        f64::INFINITY
    };
    // Shift-free drop quantities computed directly in normalized coordinates so
    // extreme constant offsets `gamma` never cancel precision in VoI features.
    let de_tot_raw = if f_norm_out.is_finite() {
        -scale_used * f_norm_out
    } else {
        0.0
    };
    let de_late_raw = if e_mid_norm.is_finite() && f_norm_out.is_finite() {
        scale_used * (e_mid_norm - f_norm_out)
    } else {
        0.0
    };
    let e_mid = if e0.is_finite() && e_mid_norm.is_finite() {
        e0 + scale_used * e_mid_norm
    } else {
        e_out
    };
    let evals = ledger.spent().saturating_sub(before);
    let converged = e_out.is_finite() && last_g_inf_norm <= opt.gtol;
    (
        e_out,
        x_out,
        evals,
        e0,
        e_mid,
        de_tot_raw,
        de_late_raw,
        g0_norm,
        last_g_norm,
        converged,
    )
}

/// Run the unified Information-Theoretic Descriptor-RL search from `start`.
pub fn run_info_rl<O: DifferentiableObjective<f64> + ?Sized>(
    objective: &O,
    cfg: &InfoRlConfig,
    ledger: &mut Ledger,
    start: ArrayView1<f64>,
    seed: u64,
) -> InfoRlOutcome {
    let mut rng = StdRng::seed_from_u64(seed);
    let desc_map: Arc<dyn DescriptorMap> = cfg.descriptor_map.clone().unwrap_or_else(|| {
        Arc::new(ScaleFreeMomentDescriptor::new(
            cfg.n_entities,
            cfg.has_orientations,
        ))
    });

    // Reserve a tiny polish tail (1% of budget, capped at 600 calls) for final tight polish.
    let polish_reserve = (ledger.remaining() / 100).min(600);
    let mut tail_hold = ledger.hold_tail(polish_reserve);

    // Optional quench trajectory CSV logger for PySR symbolic regression discovery.
    let mut quench_log = std::env::var("ANNEAL_QUENCH_LOG")
        .ok()
        .filter(|p| !p.is_empty())
        .and_then(|path| {
            let exists = std::path::Path::new(&path).exists();
            let mut file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .ok()?;
            if !exists {
                let _ = writeln!(
                    file,
                    "system,seed,hop,arm,e0,e_mid,e_k,g0_norm,gk_norm,r0,t_star,k_screen_evals,k_rem_evals,e_final,drop_rem"
                );
            }
            Some(file)
        });

    // Initial full quench from `start` using shift- and scale-invariant gradient normalization.
    let start_desc = desc_map.evaluate(start);
    let init_scale = if cfg.use_gibbs_kl {
        None
    } else {
        Some(cfg.fixed_temperature.max(1e-9))
    };
    let (mut cur_e, mut cur_x, _, _e0_init, _, de_init, _, g0_init, _, _) = lbfgs_quench(
        objective,
        ledger,
        start,
        cfg.relax_steps,
        cfg.record_gradient,
        init_scale,
        start_desc.r0,
        ChargeName::Full,
        None,
    );
    if !cur_e.is_finite() {
        cur_x = start.to_owned();
        if let Some((e, _)) = ledger.with_charge_name(ChargeName::Closure, |led| {
            charged_eval(objective, led, cur_x.view())
        }) {
            cur_e = e;
        }
    }
    let mut best_e = cur_e;
    let mut best_x = cur_x.clone();
    if best_e.is_finite() {
        ledger.record(best_e, best_x.view());
    }

    let mut cur_desc = desc_map.evaluate(cur_x.view());
    let mut gibbs = GibbsKlController::new(40, cfg.kl_exploit, cfg.kl_explore);
    let bootstrap_t = if de_init.is_finite() && de_init.abs() > 1e-30 {
        (0.08 * de_init.abs()).max(1e-30)
    } else {
        (0.05 * g0_init * cur_desc.r0.max(1e-6)).max(1e-30)
    };
    gibbs.set_bootstrap_scale(bootstrap_t);
    gibbs.observe(cur_e);

    let mut archive = RenyiDescriptorArchive::new(
        cfg.use_renyi_bias,
        cfg.renyi_eta,
        cfg.archive_capacity,
        cfg.use_gpr_surrogate,
    );
    let mut cur_basin: Option<usize> = match archive.register(
        cur_desc.phi.clone(),
        cur_e,
        cur_x.clone(),
        bootstrap_t,
        0,
        None,
    ) {
        VisitKind::Novel(i) | VisitKind::Known(i) => Some(i),
        VisitKind::Return => Some(0),
    };

    // 6-D dimensionless context vector for C-IDS.
    let mut cids = CostIdsPolicy::new(GenericArm::COUNT, 6, cfg.arm_mode);
    let mut voi = VoiQuenchScreen::new(cfg.use_voi_screen);

    let mut arm_draws = [0usize; GenericArm::COUNT];
    let mut arm_accepts = [0usize; GenericArm::COUNT];
    let mut arm_best = [f64::INFINITY; GenericArm::COUNT];
    let mut arm_evals = [0usize; GenericArm::COUNT];

    let mut local_step_ratio = 0.32_f64;
    let mut kl_mult = 1.0_f64;
    let mut accept_ema = 0.40_f64;
    let mut stag_hops = 0usize;
    let mut revisit_ema = 0.0_f64;
    let mut hops = 0usize;
    let mut accepted = 0usize;
    let mut early_returns = 0usize;
    let mut jumps = 0usize;
    let mut visits = (0usize, 0usize, 1usize);

    while ledger.remaining() > 0 && !ledger.target_reached() && !ledger.stopped() {
        hops += 1;
        let unseen = archive.good_turing_unseen();
        let stag_norm = (stag_hops as f64 / cfg.stall_jump_hops.max(1) as f64).clamp(0.0, 1.0);

        let t_star = if cfg.use_gibbs_kl {
            let distinct = archive.distinct_energies();
            if distinct.len() >= 2 {
                gibbs
                    .current_from_energies(&distinct, stag_norm, unseen, kl_mult)
                    .temperature
            } else {
                gibbs.current(stag_norm, unseen).temperature
            }
        } else {
            cfg.fixed_temperature.max(1e-9)
        };
        let beta_star = 1.0 / t_star.max(1e-300);

        // Stagnation escape jump: jump to a diverse elite basin in the archive when deeply stalled.
        if stag_hops >= cfg.stall_jump_hops
            && archive.len() >= 3
            && let Some((idx, seed_basin)) =
                archive.select_escape_seed(&cur_desc.phi, t_star, &mut rng)
        {
            cur_x = seed_basin.state.clone();
            cur_e = seed_basin.energy;
            cur_desc = desc_map.evaluate(cur_x.view());
            cur_basin = Some(idx);
            stag_hops = 0;
            jumps += 1;
        }

        // Build dimensionless 6-D C-IDS context vector.
        let max_outlier = cur_desc
            .entity_outliers
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        let ctx = [
            1.0,
            libm::tanh(stag_hops as f64 / 12.0),
            revisit_ema.clamp(0.0, 1.0),
            (1.0 - unseen).clamp(0.0, 1.0),
            libm::tanh(((cur_e - best_e).max(0.0)) / (2.0 * t_star.max(1e-300))),
            libm::tanh(max_outlier / 3.0),
        ];

        let mut allowed = [true; GenericArm::COUNT];
        if archive.len() < 2 {
            allowed[GenericArm::ArchiveRecombine as usize] = false;
        }
        let arm_idx = cids.select(&ctx, &allowed, &mut rng);
        let arm = GenericArm::from_index(arm_idx);
        arm_draws[arm_idx] += 1;

        // When the trial-to-minimum GPridge scalar GP (`gpr_trial`) is active and
        // trained on `(phi_trial, E_final)` pairs (zero quenched-vs-trial domain shift),
        // generate M = 4 cheap geometric proposals from the C-IDS-selected arm (zero
        // objective calls!) and pick the one minimizing the strictly affine-invariant
        // exploration-weighted LCB + Rényi repulsion acquisition:
        //   LCB_eff(phi_trial) = mu_trial(phi_trial) - 1.5 * sd_trial(phi_trial) + 0.5 * V_Renyi(phi_trial),
        // keeping a 20% random pass-through so the trial GP stays calibrated everywhere.
        #[cfg_attr(not(feature = "gpr"), allow(unused_variables))]
        let (mut proposal, trial_phi): (Array1<f64>, Option<Vec<f64>>) = {
            #[cfg(feature = "gpr")]
            let use_multi =
                cfg.use_gpr_surrogate && archive.gpr_trial_trained() && rng.random::<f64>() >= 0.20;
            #[cfg(not(feature = "gpr"))]
            let use_multi = false;

            if use_multi {
                let n_cand = 4usize;
                let mut cands = Vec::with_capacity(n_cand);
                let mut phis = Vec::with_capacity(n_cand);
                for _ in 0..n_cand {
                    let partner_state = if arm == GenericArm::ArchiveRecombine {
                        archive
                            .select_recombine_partner(&cur_desc.phi, t_star, &mut rng)
                            .map(|b| b.state.clone())
                    } else {
                        None
                    };
                    let cand = propose_generic_move(
                        arm,
                        cur_x.view(),
                        partner_state.as_ref().map(|s| s.view()),
                        cfg.n_entities,
                        cfg.has_orientations,
                        cfg.species.as_deref(),
                        cur_desc.r0,
                        cur_desc.rg,
                        &cur_desc.entity_outliers,
                        local_step_ratio,
                        &mut rng,
                    );
                    let cd = desc_map.evaluate(cand.view());
                    phis.push(cd.phi);
                    cands.push(cand);
                }
                #[cfg(feature = "gpr")]
                let best_i = {
                    let refs: Vec<&[f64]> = phis.iter().map(|p| p.as_slice()).collect();
                    let exploit_w = 0.35 + 0.65 * archive.gpr_trial_skill();
                    if let Some(preds) = archive.gpr_trial_predict_batch(&refs) {
                        preds
                            .iter()
                            .enumerate()
                            .min_by(|(i, (mu_i, sd_i)), (j, (mu_j, sd_j))| {
                                let vi = archive.repulsion(&phis[*i], t_star, stag_norm);
                                let vj = archive.repulsion(&phis[*j], t_star, stag_norm);
                                (exploit_w * mu_i - 1.5 * sd_i + 0.5 * vi)
                                    .total_cmp(&(exploit_w * mu_j - 1.5 * sd_j + 0.5 * vj))
                            })
                            .map(|(i, _)| i)
                            .unwrap_or(0)
                    } else {
                        0
                    }
                };
                #[cfg(not(feature = "gpr"))]
                let best_i = 0usize;
                let chosen = cands.swap_remove(best_i);
                let chosen_phi = phis.swap_remove(best_i);
                (chosen, Some(chosen_phi))
            } else {
                let partner_state = if arm == GenericArm::ArchiveRecombine {
                    archive
                        .select_recombine_partner(&cur_desc.phi, t_star, &mut rng)
                        .map(|b| b.state.clone())
                } else {
                    None
                };
                let cand = propose_generic_move(
                    arm,
                    cur_x.view(),
                    partner_state.as_ref().map(|s| s.view()),
                    cfg.n_entities,
                    cfg.has_orientations,
                    cfg.species.as_deref(),
                    cur_desc.r0,
                    cur_desc.rg,
                    &cur_desc.entity_outliers,
                    local_step_ratio,
                    &mut rng,
                );
                #[cfg(feature = "gpr")]
                let t_phi = if cfg.use_gpr_surrogate {
                    Some(desc_map.evaluate(cand.view()).phi)
                } else {
                    None
                };
                #[cfg(not(feature = "gpr"))]
                let t_phi = None;
                (cand, t_phi)
            }
        };

        let hop_before_evals = ledger.spent();

        // CompactEscape: brief unit-free confined relaxation before true PES quench.
        if arm == GenericArm::CompactEscape && ledger.remaining() > cfg.screen_steps {
            let kappa = 0.22 * t_star / (cur_desc.rg * cur_desc.rg).max(1e-6);
            let (_, x_conf, _, _, _, _, _, _, _, _) = lbfgs_quench(
                objective,
                ledger,
                proposal.view(),
                14,
                cfg.record_gradient * 10.0,
                Some(t_star),
                cur_desc.r0,
                ChargeName::Screen,
                Some((cfg.n_entities, kappa)),
            );
            proposal = x_conf;
            separate_generic_contacts(&mut proposal, cfg.n_entities, cur_desc.r0);
        }

        // Phase 1: Partial screening quench (`screen_steps` L-BFGS steps).
        let (
            e_part,
            x_part,
            screen_evals,
            e0,
            e_mid,
            de_tot_raw,
            de_late_raw,
            g0_norm,
            gk_norm,
            part_conv,
        ) = lbfgs_quench(
            objective,
            ledger,
            proposal.view(),
            cfg.screen_steps,
            cfg.record_gradient,
            Some(t_star),
            cur_desc.r0,
            ChargeName::Screen,
            None,
        );

        let abort_cost_floor = (cids.median_cost().round() as usize).max(1);
        if !e_part.is_finite() {
            let spent = ledger.spent().saturating_sub(hop_before_evals).max(1);
            arm_evals[arm_idx] += spent;
            cids.update(arm_idx, &ctx, 0.0, spent.max(abort_cost_floor));
            stag_hops += 1;
            continue;
        }

        // Fast early-return test: abort ONLY when the partial quench has already
        // plateaued right on top of the origin basin in both energy and descriptor
        // space (never abort active cross-funnel descents that merely start nearby).
        let part_desc = desc_map.evaluate(x_part.view());
        let return_dist = libm::sqrt(crate::info_rl::renyi_bias::sq_dist(
            &part_desc.phi,
            &cur_desc.phi,
        ));
        let early_return_tol = (0.06 * archive.bandwidth()).max(1e-3);
        if !part_conv
            && cfg.use_voi_screen
            && archive.len() >= 6
            && return_dist < early_return_tol
            && (e_part - cur_e).abs() <= 0.08 * t_star
            && de_late_raw.abs() <= 0.05 * t_star
            && rng.random::<f64>() >= 0.12
        {
            early_returns += 1;
            visits.0 += 1;
            revisit_ema = 0.9 * revisit_ema + 0.1;
            let spent = ledger.spent().saturating_sub(hop_before_evals).max(1);
            arm_evals[arm_idx] += spent;
            cids.update(arm_idx, &ctx, 0.0, spent.max(abort_cost_floor));
            stag_hops += 1;
            if arm == GenericArm::LocalPerturb {
                local_step_ratio = (local_step_ratio * 1.06).clamp(0.08, 0.85);
            }
            continue;
        }

        // Phase 2: Exact Student-t VoI screening decision.
        let feat = PartialQuenchFeatures::build_from_drops(
            de_tot_raw,
            de_late_raw,
            e_part,
            g0_norm,
            gk_norm,
            part_desc.r0,
            t_star,
        );
        // Acceptance target includes current Rényi potential differential and
        // Boltzmann stepping-stone headroom (widening under stagnation so
        // cross-funnel barrier pathways are never falsely aborted).
        let v_cur = archive.repulsion(&cur_desc.phi, t_star, stag_norm);
        let v_part = archive.repulsion(&part_desc.phi, t_star, stag_norm);
        let tau_energy = cur_e + (v_cur - v_part) + (3.0 + 2.5 * stag_norm) * t_star;

        let (e_final, x_final, rem_evals) = if part_conv || ledger.remaining() == 0 {
            (e_part, x_part, 0usize)
        } else {
            #[cfg_attr(not(feature = "gpr"), allow(unused_mut))]
            let mut decision = voi.decide(&feat, tau_energy, &mut rng);
            // When the zero-domain-shift trial-to-minimum GPridge GP is trained,
            // fuse its posterior at `trial_phi` conservatively with Student-t VoI:
            // rescue promising trajectories that VoI alone would abort, and only
            // abort clear high-energy outliers where the trial GP is confident.
            #[cfg(feature = "gpr")]
            if cfg.use_gpr_surrogate
                && !decision.forced_explore
                && let Some(ref t_phi) = trial_phi
                && let Some((gp_mu, gp_sd_raw)) = archive.gpr_trial_predict(t_phi)
            {
                let gp_sd = gp_sd_raw.max(0.65 * t_star);
                let voi_sd = decision.pred_scale.max(0.15 * t_star);
                let w_voi = 1.0 / (voi_sd * voi_sd);
                let w_gp = 1.0 / (gp_sd * gp_sd);
                let mu_fused = (w_voi * decision.pred_mean + w_gp * gp_mu) / (w_voi + w_gp);
                let sd_fused = libm::sqrt(1.0 / (w_voi + w_gp));
                let evqc_fused = crate::info_rl::voi_screen::evqc_student_t(
                    mu_fused, sd_fused, tau_energy, 12.0,
                ) / t_star.max(1e-300);
                let thresh = voi.cost_threshold();
                if !decision.continue_quench && evqc_fused > 1.25 * thresh {
                    decision.continue_quench = true;
                } else if decision.continue_quench
                    && archive.gpr_trial_skill() > 0.25
                    && e_part > tau_energy + 2.0 * t_star
                    && gp_sd_raw < 0.75 * t_star
                    && evqc_fused < 0.35 * thresh
                {
                    decision.continue_quench = false;
                    voi.aborted += 1;
                }
            }
            if !decision.continue_quench {
                let spent = ledger.spent().saturating_sub(hop_before_evals).max(1);
                arm_evals[arm_idx] += spent;
                // Do not reward screened-out arms with an artificially low cost_ema.
                cids.update(arm_idx, &ctx, 0.0, spent.max(abort_cost_floor));
                stag_hops += 1;
                continue;
            }
            let (ef, xf, ev, _, _, _, _, _, _, _) = lbfgs_quench(
                objective,
                ledger,
                x_part.view(),
                cfg.relax_steps.saturating_sub(cfg.screen_steps).max(20),
                cfg.record_gradient,
                Some(t_star),
                part_desc.r0,
                ChargeName::Full,
                None,
            );
            (ef, xf, ev)
        };

        let hop_evals = ledger.spent().saturating_sub(hop_before_evals).max(1);
        arm_evals[arm_idx] += hop_evals;

        if !e_final.is_finite() {
            cids.update(arm_idx, &ctx, 0.0, hop_evals.max(abort_cost_floor));
            stag_hops += 1;
            continue;
        }

        // Log full quench trajectory for PySR symbolic regression if requested.
        if let Some(file) = quench_log.as_mut()
            && !part_conv
            && rem_evals > 0
        {
            let _ = writeln!(
                file,
                "{},{},{},{},{:.10},{:.10},{:.10},{:.10},{:.10},{:.10},{:.10},{},{},{:.10},{:.10}",
                cfg.system_label,
                seed,
                hops,
                arm.name(),
                e0,
                e_mid,
                e_part,
                g0_norm,
                gk_norm,
                part_desc.r0,
                t_star,
                screen_evals,
                rem_evals,
                e_final,
                (e_part - e_final).max(0.0),
            );
        }

        // Update VoI NIG posterior and trial-to-minimum GPridge surrogate with realized outcome.
        let realized_val_over_t = ((tau_energy - e_final) / t_star.max(1e-300)).max(0.0);
        if !part_conv && rem_evals > 0 {
            voi.observe_full(&feat, e_final, rem_evals, realized_val_over_t);
        }
        #[cfg(feature = "gpr")]
        if cfg.use_gpr_surrogate
            && let Some(t_phi) = trial_phi
        {
            archive.record_trial_outcome(t_phi, e_final);
        }

        // Keep sliding window updated as fallback for early hops.
        if e_final <= cur_e + 4.0 * t_star || gibbs.len() < 8 {
            gibbs.observe(e_final);
        }

        // Evaluate descriptor & novelty before inserting into archive.
        let fin_desc = desc_map.evaluate(x_final.view());
        let nov = archive.novelty(&fin_desc.phi);
        let (_, mi_gain) = archive.gp_conditional_mi(&fin_desc.phi);
        let v_fin = archive.repulsion(&fin_desc.phi, t_star, stag_norm);

        let visit = archive.register(
            fin_desc.phi.clone(),
            e_final,
            x_final.clone(),
            t_star,
            hops,
            cur_basin,
        );
        let new_basin = match visit {
            VisitKind::Return => {
                visits.0 += 1;
                revisit_ema = 0.88 * revisit_ema + 0.12;
                cur_basin
            }
            VisitKind::Known(i) => {
                visits.1 += 1;
                revisit_ema = 0.88 * revisit_ema + 0.08;
                Some(i)
            }
            VisitKind::Novel(i) => {
                visits.2 += 1;
                revisit_ema *= 0.88;
                Some(i)
            }
        };

        if e_final < arm_best[arm_idx] {
            arm_best[arm_idx] = e_final;
        }

        // Rényi-biased Metropolis acceptance on effective energy E_eff = E + V_Renyi.
        let eff_cur = cur_e + v_cur;
        let eff_new = e_final + v_fin;
        let delta_eff = eff_new - eff_cur;
        let accept = delta_eff <= 0.0
            || rng.random::<f64>() < libm::exp((-beta_star * delta_eff).max(-60.0));

        // Compute sharp, unit-free information-theoretic reward for C-IDS.
        // Crucially, reward genuinely novel low-energy basins AND Rényi-accepted
        // stagnation escapes even when `e_final >= cur_e`, so sitting at a deep
        // funnel bottom (`cur_e == best_e`) never starves macroscopic escape arms.
        let improved_best = e_final < best_e - 1e-5 * t_star.max(1e-300);
        let reward = if improved_best {
            let gain = ((best_e - e_final) / t_star.max(1e-300)).clamp(0.0, 4.0);
            2.0 + 0.5 * libm::tanh(gain)
        } else {
            let gap_t = ((e_final - best_e) / t_star.max(1e-300)).max(0.0);
            let quality = libm::exp(-(gap_t / 0.85).min(12.0));
            match visit {
                VisitKind::Return => 0.0,
                VisitKind::Known(_) => {
                    if e_final < cur_e {
                        0.45 * (1.0 - 0.5 * stag_norm)
                            * quality
                            * libm::tanh((cur_e - e_final) / t_star.max(1e-300))
                    } else {
                        0.0
                    }
                }
                VisitKind::Novel(_) => {
                    if gap_t > 2.5 {
                        0.0
                    } else {
                        let drop_cur = ((cur_e - e_final) / t_star.max(1e-300)).max(0.0);
                        let step_nov =
                            (1.0 - archive.kernel(&fin_desc.phi, &cur_desc.phi)).clamp(0.0, 1.0);
                        let info_bonus = (0.55 * nov + 0.45 * libm::tanh(mi_gain)).clamp(0.0, 1.0);
                        let downhill = if drop_cur > 0.0 {
                            0.65 * libm::tanh(drop_cur)
                        } else {
                            0.0
                        };
                        let escape = if accept && stag_norm > 0.25 {
                            0.35 * stag_norm * step_nov
                        } else {
                            0.0
                        };
                        quality * (0.55 * info_bonus + downhill + escape)
                    }
                }
            }
        };
        cids.update(arm_idx, &ctx, reward, hop_evals);

        // Always update the unbiased physical incumbent.
        if e_final < best_e {
            best_e = e_final;
            best_x = x_final.clone();
            ledger.record(best_e, best_x.view());
            stag_hops = 0;
        } else {
            stag_hops += 1;
        }

        // Dimensionless acceptance-rate feedback on the Gibbs--KL budget target,
        // measured strictly on non-return transitions so trivial returns cannot
        // falsely inflate acceptance and freeze T*.
        if visit != VisitKind::Return {
            accept_ema = 0.92 * accept_ema + 0.08 * if accept { 1.0 } else { 0.0 };
            if accept_ema < 0.26 {
                kl_mult = (kl_mult * 0.96).clamp(0.35, 1.80);
            } else if accept_ema > 0.56 {
                kl_mult = (kl_mult * 1.04).clamp(0.35, 1.80);
            }
        }

        // Robbins--Monro adaptation of LocalPerturb step size (target ~0.35 acceptance).
        if arm == GenericArm::LocalPerturb {
            let factor = if accept && visit != VisitKind::Return {
                1.04
            } else if visit == VisitKind::Return {
                1.07
            } else {
                0.94
            };
            local_step_ratio = (local_step_ratio * factor).clamp(0.08, 0.85);
        }

        if accept {
            accepted += 1;
            arm_accepts[arm_idx] += 1;
            cur_e = e_final;
            cur_x = x_final;
            cur_desc = fin_desc;
            cur_basin = new_basin;
        }
    }

    // Release polish tail and tightly polish the top-3 distinct archive elites.
    let _ = ledger.release_tail(&mut tail_hold);
    if ledger.remaining() > 0 && !ledger.target_reached() && !ledger.stopped() {
        for (e_seed, x_seed) in archive.top_elites(3) {
            if ledger.remaining() == 0 || ledger.target_reached() || ledger.stopped() {
                break;
            }
            let polish_t = if cfg.use_gibbs_kl {
                gibbs.last_temperature().max(1e-300)
            } else {
                cfg.fixed_temperature.max(1e-9)
            };
            let (ep, xp, _, _, _, _, _, _, _, _) = lbfgs_quench(
                objective,
                ledger,
                x_seed.view(),
                80,
                1e-6,
                Some(polish_t),
                cur_desc.r0,
                ChargeName::Full,
                None,
            );
            if ep.is_finite() && ep < best_e {
                best_e = ep;
                best_x = xp;
                ledger.record(best_e, best_x.view());
            } else if e_seed < best_e {
                best_e = e_seed;
                best_x = x_seed;
            }
        }
    }

    let arm_stats = GenericArm::ALL
        .iter()
        .enumerate()
        .map(|(i, a)| {
            (
                a.name().to_string(),
                arm_draws[i],
                arm_accepts[i],
                arm_best[i],
                arm_evals[i],
            )
        })
        .collect();

    InfoRlOutcome {
        best_energy: best_e,
        best_state: best_x,
        final_state: cur_x,
        final_energy: cur_e,
        hops,
        accepted,
        basins: archive.len(),
        visit_counts: visits,
        screened_out: voi.aborted,
        early_returns,
        jumps,
        arm_stats,
        final_temperature: gibbs.last_temperature(),
        final_unseen_mass: archive.good_turing_unseen(),
        charged: ledger.spent(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::methods::cluster_hopping::random_cluster_in_radius;
    use crate::potentials::PairPotential;
    use eindir_core::Objective;
    use eindir_core::bounds::Bounds;
    use eindir_core::gradient::Gradient;

    /// Affine-rescaled objective `alpha * E(x) + gamma` for exact invariance tests.
    struct AffineObjective<'a, O: DifferentiableObjective<f64>> {
        inner: &'a O,
        alpha: f64,
        gamma: f64,
    }

    impl<O: DifferentiableObjective<f64>> Objective<f64> for AffineObjective<'_, O> {
        fn dim(&self) -> usize {
            eindir_core::Objective::dim(self.inner)
        }
        fn bounds(&self) -> &Bounds<f64> {
            self.inner.bounds()
        }
        fn eval(&self, x: ArrayView1<f64>) -> f64 {
            self.alpha * self.inner.eval(x) + self.gamma
        }
    }

    impl<O: DifferentiableObjective<f64>> Gradient<f64> for AffineObjective<'_, O> {
        fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
            self.inner.grad(x) * self.alpha
        }
        fn dim(&self) -> usize {
            eindir_core::Gradient::dim(self.inner)
        }
    }

    impl<O: DifferentiableObjective<f64>> DifferentiableObjective<f64> for AffineObjective<'_, O> {
        fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
            let (e, g) = self.inner.value_and_gradient(x);
            (self.alpha * e + self.gamma, g * self.alpha)
        }
    }

    #[test]
    fn info_rl_finds_lj13_global_minimum_and_survives_extreme_energy_rescaling() {
        let lj = PairPotential::lennard_jones(13);
        let mut rng = StdRng::seed_from_u64(17);
        let start = random_cluster_in_radius(13, 1.8, 0.85, &mut rng);

        // Plain LJ13 (GM = -44.326801).
        let cfg = InfoRlConfig::unified(13, false);
        let mut led = Ledger::new(15_000);
        let out = run_info_rl(&lj, &cfg, &mut led, start.view(), 17);
        assert!(
            out.best_energy < -44.32,
            "plain LJ13 missed GM: {:.6}",
            out.best_energy
        );

        // Extreme affine energy rescaling: 1e-4 * E + 1e6 with the EXACT SAME
        // untouched unified config (ZERO manual rescaling of any knob!).
        for &(alpha, gamma) in &[(1.0e-4, 1.0e6), (1.0e4, -1.0e6)] {
            let scaled = AffineObjective {
                inner: &lj,
                alpha,
                gamma,
            };
            let cfg_s = InfoRlConfig::unified(13, false);
            let mut led_s = Ledger::new(15_000);
            let out_s = run_info_rl(&scaled, &cfg_s, &mut led_s, start.view(), 17);
            let unscaled = (out_s.best_energy - gamma) / alpha;
            assert!(
                unscaled < -44.32,
                "rescaled LJ13 (alpha={alpha}, gamma={gamma}) missed GM: unscaled={unscaled:.6}"
            );
        }
    }

    #[test]
    fn info_rl_exact_trajectory_affine_invariance_power_of_two() {
        // Under exact binary exponent scaling E -> 2^k * E (zero float64 mantissa rounding),
        // every L-BFGS step, Gibbs--KL solve, Rényi bias, VoI screen, and C-IDS draw
        // must produce an identical search trajectory across 28 binary orders of magnitude.
        let lj = PairPotential::lennard_jones(13);
        let mut rng = StdRng::seed_from_u64(31);
        let start = random_cluster_in_radius(13, 1.8, 0.85, &mut rng);

        let cfg0 = InfoRlConfig::unified(13, false);
        let mut led0 = Ledger::new(4_000);
        let out0 = run_info_rl(&lj, &cfg0, &mut led0, start.view(), 31);

        for &alpha in &[2.0_f64.powi(-14), 2.0_f64.powi(14)] {
            let scaled = AffineObjective {
                inner: &lj,
                alpha,
                gamma: 0.0,
            };
            let cfg_s = InfoRlConfig::unified(13, false);
            let mut led_s = Ledger::new(4_000);
            let out_s = run_info_rl(&scaled, &cfg_s, &mut led_s, start.view(), 31);
            assert_eq!(out_s.hops, out0.hops, "hops diverged at alpha={alpha}");
            assert_eq!(
                out_s.basins, out0.basins,
                "basins diverged at alpha={alpha}"
            );
            assert_eq!(
                out_s.charged, out0.charged,
                "charged diverged at alpha={alpha}"
            );
            assert_eq!(
                out_s.screened_out, out0.screened_out,
                "screened_out diverged at alpha={alpha}"
            );
            let rel = ((out_s.best_energy / alpha) - out0.best_energy).abs()
                / out0.best_energy.abs().max(1.0);
            assert!(
                rel < 1e-12,
                "best_energy diverged at alpha={alpha}: rel={rel:.3e}"
            );
        }
    }
}
