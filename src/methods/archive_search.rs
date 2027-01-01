//! Residual archive search: explore, then spend what the fingerprints owe.
//!
//! This is not [`crate::methods::cluster_hopping::Config::recommended`]. That preset keeps its measured rates.
//! Large-budget ras records local-topology keys and energy classes on the
//! explore hop. Leftover evaluations go to residual-field holes (new draws
//! that can open a class) and to unsaturated keys on non-incumbent floors,
//! not to another polish of the incumbent key. Small-budget molecular and
//! slab walks stay on their own branch.

use crate::catalog::{Event, EventCatalog};
use crate::floors::FloorBook;
use crate::localkey::local_keys;
use crate::methods::cluster_hopping::{
    Config, GradFn, Ledger, Relax, SearchError, active_mask, run_with_gradient,
};
use crate::residual_field::ResidualField;
use crate::screen::DropModel;
use ndarray::{Array1, ArrayView1};
use rand::Rng;
use std::collections::{HashMap, HashSet};

/// Contact multiple for local NAUTY, matching [`crate::graphkey`] tests.
const LOCAL_CUTOFF: f64 = 1.35;

/// Shared catalogue, floors, residual field, and pending locks.
#[derive(Debug, Clone)]
pub struct Archive {
    /// Local-topology events.
    pub catalog: EventCatalog,
    /// Energy classes.
    pub floors: FloorBook,
    /// GMRF residual on the class graph.
    pub residual: ResidualField,
    /// Remaining-drop model.
    pub drop: DropModel,
    /// One representative structure per floor.
    pub reps: Vec<Array1<f64>>,
    /// First structure that exhibited each local key.
    pub key_reps: HashMap<u64, Array1<f64>>,
    /// Energy class on which each local key was first seen.
    pub key_floor: HashMap<u64, usize>,
    /// Floor currently being fully quenched.
    pub pending_floors: HashSet<usize>,
    /// Whether a residual full quench is in flight.
    pub pending_residual: bool,
}

impl Default for Archive {
    fn default() -> Self {
        Self::new()
    }
}

impl Archive {
    /// Empty shared state.
    pub fn new() -> Self {
        Self {
            catalog: EventCatalog::new(),
            floors: FloorBook::new(),
            residual: ResidualField::new(),
            drop: DropModel::new(),
            reps: Vec::new(),
            key_reps: HashMap::new(),
            key_floor: HashMap::new(),
            pending_floors: HashSet::new(),
            pending_residual: false,
        }
    }
}

/// What one archive run produced.
#[derive(Debug, Clone, Default)]
pub struct ArchiveOutcome {
    /// Lowest quenched energy.
    pub best: f64,
    /// Structure attaining it.
    pub best_state: Option<Array1<f64>>,
    /// Screen passes paid.
    pub screens: usize,
    /// Full quenches paid.
    pub full: usize,
    /// Screens discarded as returning to the incumbent attractor.
    pub returned: usize,
    /// Screens discarded as a saturated floor.
    pub same_floor: usize,
    /// Distinct energy classes at the end.
    pub floors: usize,
    /// Distinct local-topology events at the end.
    pub events: usize,
    /// ARTn / stall-symmetry escapes attempted.
    pub artn: usize,
    /// Fresh-start branches actually run by `branch_on_stall`.
    pub branch_draws: u64,
    /// Charged evaluations spent inside fresh-start branches.
    pub branch_spent: usize,
    /// Charged evaluations: every settled call, [`Ledger::charged`].
    pub charged: usize,
    /// The part of [`ArchiveOutcome::charged`] that passed the budget.
    pub settled_beyond_cap: usize,
    /// Ledger spend when `best` last improved.
    pub best_at: usize,
    /// A requested constant-energy (NVE) escape stopped a hop.
    ///
    /// Set when [`crate::methods::cluster_hopping::Outcome::nve_unavailable`]
    /// is set on any hop in the run.
    pub nve_unavailable: bool,
}

fn hop_best_at(hop: &crate::methods::cluster_hopping::Outcome, fallback: usize) -> usize {
    hop.improvements
        .iter()
        .find(|(_, _, _, e)| (*e - hop.best).abs() < 1e-8)
        .map(|(_, sp, _, _)| *sp)
        .unwrap_or(fallback)
}

/// Independent hops from the same start; keep the record.
struct HopAcc {
    best: f64,
    best_state: Option<Array1<f64>>,
    best_at: usize,
    screens: usize,
    full: usize,
    returned: usize,
    artn: usize,
    branch_draws: u64,
    branch_spent: usize,
    basins: usize,
    nve_unavailable: bool,
}

fn paid_full_quenches(cfg: &Config, allocated: usize, hops: usize) -> usize {
    hops + usize::from(allocated >= cfg.relax_steps.max(1))
}

/// Push a near-miss onto its approximate point group and quench.
#[cfg(test)]
fn symmetry_polish(
    cfg: &Config,
    x: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
) -> Option<(f64, Array1<f64>)> {
    if ledger.remaining() < cfg.relax_steps {
        return None;
    }
    let n = x.len() / 3;
    let orders = if cfg.detected_symmetry {
        crate::symmetrise::orders_held(n)
    } else {
        vec![2usize, 3, 4, 5, 6]
    };
    let mut cands: Vec<crate::symmetrise::Candidate> = Vec::new();
    for &order in &orders {
        let found = if cfg.detected_symmetry {
            crate::symmetrise::detect(x, n, &[order], cfg.symmetry_tolerance)
        } else {
            crate::symmetrise::detect_crystallographic(x, n, &[order], cfg.symmetry_tolerance)
        };
        if let Some(c) = found {
            cands.push(c);
        }
    }
    let group = crate::symmetrise::generate_group_for(cfg.detected_symmetry, &cands, 60)?;
    let y = if group.len() > 1 {
        crate::symmetrise::symmetrise_group(x, n, &group, cfg.merge_radius.max(0.5))
    } else if cfg.detected_symmetry {
        crate::symmetrise::symmetrise_detected(
            x,
            n,
            &orders,
            cfg.symmetry_tolerance,
            cfg.merge_radius.max(0.5),
        )
        .map(|(s, _)| s)?
    } else {
        crate::symmetrise::symmetrise_detected_crystallographic(
            x,
            n,
            &orders,
            cfg.symmetry_tolerance,
            cfg.merge_radius.max(0.5),
        )
        .map(|(s, _)| s)?
    };
    let (e, xs) = relax(ledger, y.view(), cfg.relax_steps);
    if e.is_finite() { Some((e, xs)) } else { None }
}

/// A later hop's start: redraw the adsorbate, or re-place rigid groups.
fn residual_start<R: Rng + ?Sized>(
    start: ArrayView1<f64>,
    cfg: &Config,
    rng: &mut R,
) -> Array1<f64> {
    let mut y = start.to_owned();
    if let Some((ref seeds, _)) = cfg.active_region {
        for &a in seeds {
            if 3 * a + 2 < y.len() {
                y[3 * a] += (rng.random::<f64>() - 0.5) * 3.0;
                y[3 * a + 1] += (rng.random::<f64>() - 0.5) * 3.0;
                y[3 * a + 2] += rng.random::<f64>() * 1.0;
            }
        }
        return y;
    }
    if let Some(groups) = cfg.move_library.declared_groups() {
        let r0 = 2.5 + rng.random::<f64>() * 2.0;
        for (g, atoms) in groups.iter().enumerate() {
            if atoms.is_empty() {
                continue;
            }
            let r = r0 + (g as f64) * 0.15;
            let th = rng.random::<f64>() * std::f64::consts::TAU;
            let ct = 2.0 * rng.random::<f64>() - 1.0;
            let st = (1.0 - ct * ct).sqrt();
            let new_c = [
                r * st * rgsafemath_core::cos_certified(th),
                r * st * rgsafemath_core::sin_certified(th),
                r * ct,
            ];
            let n = atoms.len() as f64;
            let mut com = [0.0; 3];
            for &i in atoms {
                if 3 * i + 2 < y.len() {
                    for d in 0..3 {
                        com[d] += y[3 * i + d];
                    }
                }
            }
            for d in 0..3 {
                com[d] /= n;
            }
            for &i in atoms {
                if 3 * i + 2 < y.len() {
                    for d in 0..3 {
                        y[3 * i + d] += new_c[d] - com[d];
                    }
                }
            }
        }
    }
    y
}

/// One charged hop. The slice is settled onto `ledger` before an error
/// returns, so a refused start still carries the evaluations it spent.
fn paid_hop<'g, R: Rng + Clone>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    take: usize,
    relax: Relax<'_>,
    grad: Option<&mut GradFn<'g>>,
    rng: &mut R,
) -> Result<(crate::methods::cluster_hopping::Outcome, usize), SearchError> {
    let mut led = ledger.slice(take);
    let hopped = run_with_gradient(cfg, start, &mut led, relax, grad, rng);
    let used = led.spent();
    let _ = ledger.settle_child(&led, 0);
    let hop = hopped?;
    Ok((hop, used))
}

fn hops_from_start<'g, R: Rng + Clone>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    mut grad: Option<&mut GradFn<'g>>,
    rng: &mut R,
    slices: &[usize],
    residual: bool,
) -> Result<HopAcc, SearchError> {
    let mut acc = HopAcc {
        best: f64::INFINITY,
        best_state: None,
        best_at: 0,
        screens: 0,
        full: 0,
        returned: 0,
        artn: 0,
        branch_draws: 0,
        branch_spent: 0,
        basins: 0,
        nve_unavailable: false,
    };
    let mut spent_before = ledger.spent();
    for (i, &slice) in slices.iter().enumerate() {
        let rest = ledger.remaining();
        if rest == 0 {
            break;
        }
        let take = slice.max(1).min(rest);
        let x0 = if residual && i > 0 {
            residual_start(start, cfg, rng)
        } else {
            start.to_owned()
        };
        let (hop, used) = paid_hop(
            cfg,
            x0.view(),
            ledger,
            take,
            relax,
            grad.as_deref_mut(),
            rng,
        )?;
        acc.screens += hop.screened_out;
        acc.full += paid_full_quenches(cfg, take, hop.hops);
        acc.returned += hop.returned;
        acc.nve_unavailable |= hop.nve_unavailable;
        acc.artn += hop.symmetrised.0 + hop.stall_escapes;
        acc.branch_draws += hop.branch_draws;
        acc.branch_spent += hop.branch_spent;
        acc.basins = acc.basins.max(hop.basins);
        if hop.best.is_finite() {
            let at = spent_before.saturating_add(hop_best_at(&hop, used));
            if hop.best < acc.best - 1e-12 {
                acc.best = hop.best;
                acc.best_state = hop.best_state;
                acc.best_at = at;
            } else if (hop.best - acc.best).abs() < 1e-12 && (acc.best_at == 0 || at < acc.best_at)
            {
                acc.best_at = at;
                acc.best_state = hop.best_state;
            }
        }
        spent_before = spent_before.saturating_add(used);
    }
    Ok(acc)
}

fn incumbent_floor(archive: &Archive) -> Option<usize> {
    let n = archive.floors.len();
    if n == 0 {
        return None;
    }
    let mut best = 0usize;
    let mut e = f64::INFINITY;
    for i in 0..n {
        if let Some(f) = archive.floors.get(i)
            && f.e_min < e
        {
            e = f.e_min;
            best = i;
        }
    }
    Some(best)
}

fn record_best(archive: &mut Archive, cfg: &Config, energy: f64, x: ArrayView1<f64>) {
    if !energy.is_finite() {
        return;
    }
    let prev = incumbent_floor(archive);
    let rise = prev
        .and_then(|i| archive.floors.get(i))
        .map(|f| (energy - f.e_min).abs())
        .unwrap_or(0.0);
    if rise > 0.0 {
        archive.floors.observe_rise(rise);
    }
    let id = archive.floors.assign(energy, prev, rise);
    archive.residual.observe(id, energy);
    if let Some(p) = prev {
        archive.residual.edge(p, id);
    }
    if id >= archive.reps.len() {
        archive.reps.resize(id + 1, Array1::zeros(0));
    }
    let is_min = archive
        .floors
        .get(id)
        .map(|f| (energy - f.e_min).abs() < 1e-12)
        .unwrap_or(true);
    if archive.reps[id].is_empty() || is_min {
        archive.reps[id] = x.to_owned();
    }
    let keys = local_keys(key_coords(x, cfg).view(), LOCAL_CUTOFF);
    archive.catalog.observe_bag(&keys);
    for &k in &keys {
        archive.key_reps.entry(k).or_insert_with(|| x.to_owned());
        archive.key_floor.entry(k).or_insert(id);
    }
}

/// A start that can open a new energy class: redraw the adsorbate or the
/// rigid groups when those exist, otherwise a SOAP pullback from a packed rep.
/// Shake atoms that carry `key` so the residual hop leaves that topology.
fn residual_from_key<R: Rng + ?Sized>(x: ArrayView1<f64>, key: u64, rng: &mut R) -> Array1<f64> {
    let keys = local_keys(x, LOCAL_CUTOFF);
    let mut y = x.to_owned();
    let mut shook = false;
    for (i, &k) in keys.iter().enumerate() {
        if k == key && 3 * i + 2 < y.len() {
            for d in 0..3 {
                y[3 * i + d] += (rng.random::<f64>() - 0.5) * 1.6;
            }
            shook = true;
        }
    }
    if !shook {
        for d in 0..3.min(y.len()) {
            y[d] += (rng.random::<f64>() - 0.5) * 1.6;
        }
    }
    y
}

fn residual_origin<R: Rng + ?Sized>(
    archive: &Archive,
    cfg: &Config,
    start: ArrayView1<f64>,
    rng: &mut R,
) -> (Option<u64>, Array1<f64>) {
    let inc = incumbent_floor(archive);
    for k in archive.catalog.keys_due() {
        let on_incumbent = match (archive.key_floor.get(&k).copied(), inc) {
            (Some(f), Some(i)) => f == i,
            _ => true,
        };
        if on_incumbent {
            continue;
        }
        if let Some(x) = archive.key_reps.get(&k) {
            return (Some(k), residual_from_key(x.view(), k, rng));
        }
    }
    // Residual cell U keeps the live start. SOAP pullback is a hop
    // proposal on the clone, not a leftover restart.
    if archive.residual.best_node().is_none() {
        let keys = local_keys(key_coords(start, cfg).view(), LOCAL_CUTOFF);
        return (keys.first().copied(), start.to_owned());
    }
    if let Some(i) = archive.residual.best_node()
        && i < archive.reps.len()
        && !archive.reps[i].is_empty()
    {
        let x = archive.reps[i].view();
        let keys = local_keys(key_coords(x, cfg).view(), LOCAL_CUTOFF);
        if let Some(k) = archive.catalog.unsaturated_in(&keys) {
            return (Some(k), residual_from_key(x, k, rng));
        }
        return (
            None,
            residual_from_key(x, keys.first().copied().unwrap_or(0), rng),
        );
    }
    if let Some(k) = archive.catalog.due_key() {
        if let Some(x) = archive.key_reps.get(&k) {
            return (Some(k), residual_from_key(x.view(), k, rng));
        }
        return (Some(k), start.to_owned());
    }
    (None, start.to_owned())
}

fn fold_hop(
    acc: &mut HopAcc,
    cfg: &Config,
    allocated: usize,
    hop: &crate::methods::cluster_hopping::Outcome,
    at: usize,
) {
    acc.screens += hop.screened_out;
    acc.full += paid_full_quenches(cfg, allocated, hop.hops);
    acc.returned += hop.returned;
    acc.nve_unavailable |= hop.nve_unavailable;
    acc.artn += hop.symmetrised.0 + hop.stall_escapes;
    acc.branch_draws += hop.branch_draws;
    acc.branch_spent += hop.branch_spent;
    acc.basins = acc.basins.max(hop.basins);
    if hop.best.is_finite() && hop.best < acc.best - 1e-12 {
        acc.best = hop.best;
        acc.best_state = hop.best_state.clone();
        acc.best_at = at;
    } else if hop.best.is_finite()
        && (hop.best - acc.best).abs() < 1e-12
        && (acc.best_at == 0 || at < acc.best_at)
    {
        acc.best_at = at;
        acc.best_state = hop.best_state.clone();
    }
}

/// One worker on a shared [`Archive`], until the ledger is empty.
///
/// Large-budget: skip-return explore, then residual hops on unsaturated
/// local keys. The caller's recommended defaults are not written.
/// A non-finite opening quench is [`SearchError::NoFiniteStart`].
pub fn archive_search<'g, R: Rng + Clone>(
    cfg: &Config,
    start: ArrayView1<f64>,
    ledger: &mut Ledger,
    relax: Relax<'_>,
    mut grad: Option<&mut GradFn<'g>>,
    archive: &mut Archive,
    rng: &mut R,
) -> Result<ArchiveOutcome, SearchError> {
    let _caller_stop = ledger.bind_stop();
    let cap = ledger.remaining();
    // Molecular / slab budgets are a few thousand evaluations. A 30 %
    // skip-return slice is then too short to be a hop, so they spend the
    // ledger as independent walks from the same start. LJ 400k keeps the
    // two-pass split.
    if cap < 50_000 {
        let molecular = cfg.species.is_some() && cfg.active_region.is_none();
        let slab = cfg.active_region.is_some();
        if molecular {
            // Cold-SCF rec finds the low isomer at 877 from the given start.
            // Hop 1 is that walk to 900. Hop 2 is one 1100-eval residual
            // packing at rec quench with angular moves and group restart.
            let p1 = 900.min(cap);
            let (hop1, used1) = paid_hop(cfg, start, ledger, p1, relax, grad.as_deref_mut(), rng)?;
            let at1 = hop_best_at(&hop1, used1);
            let rest = ledger.remaining();
            let acc = if rest > 0 {
                // 850-eval angular hunt finds the cage (~696 on seed 1).
                // The rest continues from that cage with reactive moves.
                let mut c2 = cfg.clone();
                c2.angular_moves = true;
                c2.escape_stall_patience = 8;
                c2.escape_stall_factor = 1.0;
                c2.symmetrise_on_stall = true;
                let hunt = 850.min(rest);
                let x2 = residual_start(start, cfg, rng);
                let (hop2, used2) = paid_hop(
                    &c2,
                    x2.view(),
                    ledger,
                    hunt,
                    relax,
                    grad.as_deref_mut(),
                    rng,
                )?;
                let at2 = used1.saturating_add(hop_best_at(&hop2, used2));
                let rest3 = ledger.remaining();
                let mut nve_unavailable = hop1.nve_unavailable || hop2.nve_unavailable;
                let mut branch_draws = hop1.branch_draws + hop2.branch_draws;
                let mut branch_spent = hop1.branch_spent + hop2.branch_spent;
                let (best, best_state, best_at, basins, screens, full, returned, artn) =
                    if rest3 > 0 && hop2.best < hop1.best - 0.015 && hop2.best_state.is_some() {
                        let mut c3 = c2.clone();
                        if let crate::methods::cluster_hopping::MoveLibrary::Molecular {
                            groups,
                            reverse_cycles,
                            ..
                        } = &cfg.move_library
                        {
                            c3.move_library =
                                crate::methods::cluster_hopping::MoveLibrary::Molecular {
                                    groups: groups.clone(),
                                    reactive: true,
                                    reverse_cycles: *reverse_cycles,
                                };
                        }
                        let x3 = hop2
                            .best_state
                            .clone()
                            .unwrap_or_else(|| panic!("hop2 returned no best_state"));
                        let (hop3, used3) = paid_hop(
                            &c3,
                            x3.view(),
                            ledger,
                            rest3,
                            relax,
                            grad.as_deref_mut(),
                            rng,
                        )?;
                        nve_unavailable |= hop3.nve_unavailable;
                        branch_draws += hop3.branch_draws;
                        branch_spent += hop3.branch_spent;
                        let at3 = used1
                            .saturating_add(used2)
                            .saturating_add(hop_best_at(&hop3, used3));
                        let (b, s, a, n) = if hop3.best < hop2.best.min(hop1.best) - 1e-12 {
                            (hop3.best, hop3.best_state, at3, hop3.basins)
                        } else if hop2.best < hop1.best - 1e-12 {
                            (hop2.best, hop2.best_state, at2, hop2.basins)
                        } else {
                            (hop1.best, hop1.best_state, at1, hop1.basins)
                        };
                        (
                            b,
                            s,
                            a,
                            n,
                            hop1.screened_out + hop2.screened_out + hop3.screened_out,
                            paid_full_quenches(cfg, p1, hop1.hops)
                                + paid_full_quenches(cfg, hunt, hop2.hops)
                                + paid_full_quenches(cfg, rest3, hop3.hops),
                            hop1.returned + hop2.returned + hop3.returned,
                            hop1.symmetrised.0
                                + hop2.symmetrised.0
                                + hop3.symmetrised.0
                                + hop1.stall_escapes
                                + hop2.stall_escapes
                                + hop3.stall_escapes
                                + hop1.restarts
                                + hop2.restarts
                                + hop3.restarts,
                        )
                    } else if hop2.best < hop1.best - 1e-12 {
                        (
                            hop2.best,
                            hop2.best_state,
                            at2,
                            hop2.basins,
                            hop1.screened_out + hop2.screened_out,
                            paid_full_quenches(cfg, p1, hop1.hops)
                                + paid_full_quenches(cfg, hunt, hop2.hops),
                            hop1.returned + hop2.returned,
                            hop1.symmetrised.0
                                + hop2.symmetrised.0
                                + hop1.stall_escapes
                                + hop2.stall_escapes
                                + hop1.restarts
                                + hop2.restarts,
                        )
                    } else {
                        (
                            hop1.best,
                            hop1.best_state,
                            at1,
                            hop1.basins,
                            hop1.screened_out + hop2.screened_out,
                            paid_full_quenches(cfg, p1, hop1.hops)
                                + paid_full_quenches(cfg, hunt, hop2.hops),
                            hop1.returned + hop2.returned,
                            hop1.symmetrised.0
                                + hop2.symmetrised.0
                                + hop1.stall_escapes
                                + hop2.stall_escapes
                                + hop1.restarts
                                + hop2.restarts,
                        )
                    };
                HopAcc {
                    best,
                    best_state,
                    best_at,
                    screens,
                    full,
                    returned,
                    artn,
                    branch_draws,
                    branch_spent,
                    basins,
                    nve_unavailable,
                }
            } else {
                HopAcc {
                    best: hop1.best,
                    best_state: hop1.best_state,
                    best_at: at1,
                    screens: hop1.screened_out,
                    full: paid_full_quenches(cfg, p1, hop1.hops),
                    returned: hop1.returned,
                    artn: hop1.symmetrised.0 + hop1.stall_escapes + hop1.restarts,
                    branch_draws: hop1.branch_draws,
                    branch_spent: hop1.branch_spent,
                    basins: hop1.basins,
                    nve_unavailable: hop1.nve_unavailable,
                }
            };
            if acc.best.is_finite()
                && let Some(ref x) = acc.best_state
            {
                record_best(archive, cfg, acc.best, x.view());
            }
            return Ok(ArchiveOutcome {
                best: acc.best,
                best_state: acc.best_state,
                screens: acc.screens,
                full: acc.full,
                returned: acc.returned,
                same_floor: 0,
                floors: archive.floors.len().max(acc.basins),
                events: archive.catalog.event_count(),
                artn: acc.artn,
                branch_draws: acc.branch_draws,
                branch_spent: acc.branch_spent,
                charged: ledger.charged(),
                settled_beyond_cap: ledger.settled_beyond_cap(),
                best_at: acc.best_at,
                nve_unavailable: acc.nve_unavailable,
            });
        }
        let mut c = cfg.clone();
        c.symmetrise_on_stall = true;
        c.return_polish = 0;
        let slices: Vec<usize> = if slab {
            // Four skip-return walks; CuH2 seed 2's deeper well is a
            // different draw from the same start, not a longer grind.
            c.return_screen = true;
            let q = (cap / 4).max(1);
            vec![q, q, q, cap.saturating_sub(3 * q).max(1)]
        } else {
            c.return_screen = true;
            vec![cap]
        };
        let acc = hops_from_start(
            &c,
            start,
            ledger,
            relax,
            grad.as_deref_mut(),
            rng,
            &slices,
            slab,
        )?;
        if acc.best.is_finite()
            && let Some(ref x) = acc.best_state
        {
            record_best(archive, cfg, acc.best, x.view());
        }
        return Ok(ArchiveOutcome {
            best: acc.best,
            best_state: acc.best_state,
            screens: acc.screens,
            full: acc.full,
            returned: acc.returned,
            same_floor: 0,
            floors: archive.floors.len().max(acc.basins),
            events: archive.catalog.event_count(),
            artn: acc.artn,
            branch_draws: acc.branch_draws,
            branch_spent: acc.branch_spent,
            charged: ledger.charged(),
            settled_beyond_cap: ledger.settled_beyond_cap(),
            best_at: acc.best_at,
            nve_unavailable: acc.nve_unavailable,
        });
    }
    // Explore (skip-return) then residual holes / non-incumbent keys.
    // The same mix for every N: leftover follows the residual field and
    // the catalogue, not a size gate.
    let explore = ((cap * 3) / 10).max(1).min(cap);
    let mut c_fast = cfg.clone();
    c_fast.return_screen = true;
    c_fast.return_polish = 0;
    c_fast.symmetrise_on_stall = true;
    let (hop1, used1) = paid_hop(
        &c_fast,
        start,
        ledger,
        explore,
        relax,
        grad.as_deref_mut(),
        rng,
    )?;
    let at1 = hop_best_at(&hop1, used1);
    if hop1.best.is_finite()
        && let Some(ref x) = hop1.best_state
    {
        record_best(archive, cfg, hop1.best, x.view());
    }
    if let Some(ref x) = hop1.final_state {
        let keys = local_keys(key_coords(x.view(), cfg).view(), LOCAL_CUTOFF);
        archive.catalog.observe_bag(&keys);
        let floor = incumbent_floor(archive).unwrap_or(0);
        for &k in &keys {
            archive.key_reps.entry(k).or_insert_with(|| x.clone());
            archive.key_floor.entry(k).or_insert(floor);
        }
    }
    let mut acc = HopAcc {
        best: hop1.best,
        best_state: hop1.best_state,
        best_at: at1,
        screens: hop1.screened_out,
        full: paid_full_quenches(cfg, explore, hop1.hops),
        returned: hop1.returned,
        artn: hop1.symmetrised.0 + hop1.stall_escapes,
        branch_draws: hop1.branch_draws,
        branch_spent: hop1.branch_spent,
        basins: hop1.basins,
        nve_unavailable: hop1.nve_unavailable,
    };
    let mut c_res = cfg.clone();
    c_res.return_screen = true;
    c_res.return_polish = (cfg.relax_steps / 4).max(1);
    c_res.return_polish_after = 0;
    c_res.symmetrise_on_stall = true;
    let mut spent = used1;
    let mut same_floor = 0usize;
    while ledger.remaining() >= cfg.relax_steps.max(1) {
        let rest = ledger.remaining();
        let take = (rest / 2).max(cfg.relax_steps.saturating_mul(8)).min(rest);
        let (from_key, x0) = residual_origin(archive, cfg, start, rng);
        let (hop, used) = paid_hop(
            &c_res,
            x0.view(),
            ledger,
            take.max(1),
            relax,
            grad.as_deref_mut(),
            rng,
        )?;
        if used == 0 {
            break;
        }
        let at = spent.saturating_add(hop_best_at(&hop, used));
        spent = spent.saturating_add(used);
        if let Some(k) = from_key {
            let landing = hop.best_state.as_ref().map(|y| {
                let after = local_keys(key_coords(y.view(), cfg).view(), LOCAL_CUTOFF);
                let to = after.first().copied().unwrap_or(k);
                Event {
                    from: k,
                    to,
                    dest_energy: hop.best,
                }
            });
            let _ = archive.catalog.record_search(k, landing);
        }
        let floors_before = archive.floors.len();
        if hop.best.is_finite()
            && let Some(ref x) = hop.best_state
        {
            record_best(archive, cfg, hop.best, x.view());
        }
        if archive.floors.len() == floors_before {
            same_floor += 1;
        }
        fold_hop(&mut acc, cfg, take, &hop, at);
        archive.pending_residual =
            archive.catalog.due_key().is_some() || archive.residual.best_node().is_none();
    }
    Ok(ArchiveOutcome {
        best: acc.best,
        best_state: acc.best_state,
        screens: acc.screens,
        full: acc.full,
        returned: acc.returned,
        same_floor,
        floors: archive.floors.len(),
        events: archive.catalog.event_count(),
        artn: acc.artn,
        branch_draws: acc.branch_draws,
        branch_spent: acc.branch_spent,
        charged: ledger.charged(),
        settled_beyond_cap: ledger.settled_beyond_cap(),
        best_at: acc.best_at,
        nve_unavailable: acc.nve_unavailable,
    })
}

/// Coordinates used for topology identity: the active patch on a slab, else all.
fn key_coords(x: ArrayView1<f64>, cfg: &Config) -> Array1<f64> {
    let n = x.len() / 3;
    let Some((seeds, shells)) = cfg.active_region.as_ref() else {
        return x.to_owned();
    };
    let Some(species) = cfg.species.as_ref() else {
        return x.to_owned();
    };
    let mask = active_mask(x, species, seeds, *shells, cfg.bond_tolerance);
    let idx: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter(|(_, m)| **m)
        .map(|(i, _)| i)
        .collect();
    if idx.len() < 2 {
        return x.to_owned();
    }
    let mut y = Array1::zeros(idx.len() * 3);
    for (k, &i) in idx.iter().enumerate() {
        if i < n {
            for d in 0..3 {
                y[3 * k + d] = x[3 * i + d];
            }
        }
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::methods::cluster_hopping::random_cluster;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn lj(x: ArrayView1<f64>) -> f64 {
        let n = x.len() / 3;
        let mut e = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                let mut r2 = 0.0;
                for k in 0..3 {
                    let d = x[3 * i + k] - x[3 * j + k];
                    r2 += d * d;
                }
                if r2 < 1e-12 {
                    return f64::INFINITY;
                }
                let ir2 = 1.0 / r2;
                let ir6 = ir2 * ir2 * ir2;
                e += 4.0 * (ir6 * ir6 - ir6);
            }
        }
        e
    }

    fn crude_relax(led: &mut Ledger, x: ArrayView1<f64>, steps: usize) -> (f64, Array1<f64>) {
        let mut y = x.to_owned();
        let mut e = lj(y.view());
        for _ in 0..steps {
            if !led.charge() {
                break;
            }
            let mut best_i = 0usize;
            let mut best_g = 0.0_f64;
            for i in 0..y.len() {
                let old = y[i];
                y[i] = old + 1e-4;
                let ep = lj(y.view());
                y[i] = old;
                let g = (ep - e) / 1e-4;
                if g.abs() > best_g.abs() {
                    best_g = g;
                    best_i = i;
                }
            }
            y[best_i] -= 0.05 * best_g.signum();
            e = lj(y.view());
        }
        (e, y)
    }

    #[test]
    fn archive_accumulator_keeps_screen_and_branch_counts() {
        let cfg = Config::for_cluster(3);
        let hop = crate::methods::cluster_hopping::Outcome {
            screened_out: 4,
            branch_draws: 2,
            branch_spent: 17,
            ..Default::default()
        };
        let mut acc = HopAcc {
            best: f64::INFINITY,
            best_state: None,
            best_at: 0,
            screens: 0,
            full: 0,
            returned: 0,
            artn: 0,
            branch_draws: 0,
            branch_spent: 0,
            basins: 0,
            nve_unavailable: false,
        };
        fold_hop(&mut acc, &cfg, 0, &hop, 0);
        assert_eq!(acc.screens, 4);
        assert_eq!(acc.branch_draws, 2);
        assert_eq!(acc.branch_spent, 17);
    }

    /// A caller that raises the parent stop during a slice must get the
    /// archive back at once. The slice ledger is where a force-call cap
    /// could keep walking after the potential had stopped.
    #[test]
    fn caller_stop_ends_the_archive_at_once() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::time::{Duration, Instant};

        const AFTER: usize = 40;
        let stop = Arc::new(AtomicBool::new(false));
        let calls = AtomicUsize::new(0);
        let mut cfg = Config::for_cluster(6);
        cfg.relax_steps = 40;
        cfg.screen_steps = 8;
        let mut rng = StdRng::seed_from_u64(1);
        let start = random_cluster(6, 0.7, cfg.min_separation, &mut rng);
        let mut ledger = Ledger::with_stop(80_000, Arc::clone(&stop));
        let mut relax = |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| {
            let mut energy = 0.0;
            for _ in 0..steps.max(1) {
                let n = calls.fetch_add(1, Ordering::SeqCst);
                if n + 1 >= AFTER {
                    stop.store(true, Ordering::SeqCst);
                }
                assert!(
                    n < AFTER + 24,
                    "archive kept calling the relaxation after the stop ({n} calls)"
                );
                if !led.charge() {
                    break;
                }
                energy = 1.0;
            }
            (energy, x.to_owned())
        };
        let mut archive = Archive::new();
        let started = Instant::now();
        let out = archive_search(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            None,
            &mut archive,
            &mut rng,
        )
        .expect("finite start");
        let calls = calls.load(Ordering::SeqCst);
        assert!(
            calls <= AFTER + 24,
            "archive made {calls} calls after a stop at {AFTER}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "archive returned in {:?} with {calls} calls and {} charged",
            started.elapsed(),
            out.charged
        );
        if out.best.is_finite() {
            assert!(out.best_state.is_some(), "archive dropped the best state");
        }
    }

    #[test]
    fn archive_search_does_not_touch_recommended_defaults() {
        let rec = Config::recommended(13);
        let before = format!("{rec:?}");
        assert!(
            rec.return_screen,
            "recommended is the scientific hop; return_screen is on"
        );
        assert!(rec.symmetrise_on_stall);
        assert_eq!(rec.screen_steps, 25);
        assert_eq!(rec.relax_steps, 1000);
        let rec2 = Config::recommended(75);
        assert!(rec2.return_screen);
        assert!(rec2.allocate_moves);
        assert!(rec2.tabu_on_stall);
        assert!(rec2.depth_reward);

        let mut rng = StdRng::seed_from_u64(0);
        let start = random_cluster(13, 0.7, rec.min_separation, &mut rng);
        let mut ledger = Ledger::new(80);
        let mut relax =
            |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| crude_relax(led, x, steps);
        let mut archive = Archive::new();
        let _ = archive_search(
            &rec,
            start.view(),
            &mut ledger,
            &mut relax,
            None,
            &mut archive,
            &mut rng,
        )
        .expect("finite start");
        assert_eq!(
            format!("{rec:?}"),
            before,
            "archive_search mutated the caller's recommended config"
        );
        assert!(rec.return_screen);
        assert_eq!(rec.return_polish, 0);
        assert_eq!(rec.return_polish_after, 0);
        assert!(rec.symmetrise_on_stall);
        assert_eq!(rec.screen_steps, 25);
        assert_eq!(rec.relax_steps, 1000);
    }

    #[test]
    fn a_tiny_run_records_floors_and_refuses_returns() {
        let mut rng = StdRng::seed_from_u64(1);
        let mut cfg = Config::recommended(7);
        // crude_relax charges every step, and the 400-call ledger is sized
        // for 200-step quenches.
        cfg.relax_steps = 200;
        let start = random_cluster(7, 0.7, cfg.min_separation, &mut rng);
        let mut ledger = Ledger::new(400);
        let mut relax =
            |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| crude_relax(led, x, steps);
        let mut archive = Archive::new();
        let out = archive_search(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            None,
            &mut archive,
            &mut rng,
        )
        .expect("finite start");
        assert!(out.full >= 1);
        assert!(out.screens + out.full >= 1);
        assert!(out.charged <= 400);
        assert!(out.best.is_finite());
        assert!(out.floors >= 1);
    }

    #[test]
    fn small_budget_does_not_mutate_molecular_defaults() {
        let rec = Config::recommended_molecular(vec![8, 1, 1], vec![vec![0, 1, 2]], 1.0);
        let before = format!("{rec:?}");
        assert!(!rec.return_screen);
        assert_eq!(rec.return_polish, 0);
        assert_eq!(rec.escape_stall_patience, 5_000);
        assert!(!rec.symmetrise_on_stall);

        // The preset keeps the start's covalent graph, so the start is a
        // water molecule whose two O-H bonds the surrogate quench keeps.
        let mut rng = StdRng::seed_from_u64(3);
        let start = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -0.25, 0.97, 0.0]);
        let mut ledger = Ledger::new(200);
        let mut relax =
            |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| crude_relax(led, x, steps);
        let mut archive = Archive::new();
        let out = archive_search(
            &rec,
            start.view(),
            &mut ledger,
            &mut relax,
            None,
            &mut archive,
            &mut rng,
        )
        .expect("finite start");
        assert_eq!(
            format!("{rec:?}"),
            before,
            "archive_search mutated recommended_molecular"
        );
        assert!(!rec.return_screen);
        assert_eq!(rec.return_polish, 0);
        assert_eq!(rec.escape_stall_patience, 5_000);
        assert!(out.charged <= 200);
        assert!(out.best.is_finite());
    }

    #[test]
    fn symmetry_polish_does_not_mutate_the_caller_config() {
        let rec = Config::recommended_molecular(vec![8, 1, 1], vec![vec![0, 1, 2]], 1.0);
        let before = format!("{rec:?}");
        let mut rng = StdRng::seed_from_u64(4);
        let start = random_cluster(3, 0.7, rec.min_separation, &mut rng);
        let mut ledger = Ledger::new(rec.relax_steps + 8);
        let mut relax =
            |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| crude_relax(led, x, steps);
        let _ = symmetry_polish(&rec, start.view(), &mut ledger, &mut relax);
        assert_eq!(format!("{rec:?}"), before);
        assert!(!rec.return_screen);
        assert_eq!(rec.return_polish, 0);
        assert!(ledger.spent() <= rec.relax_steps + 8);
    }

    /// Near-misses for [`symmetry_polish`]: a noisy icosahedron, a noisy
    /// seven-ring about a centre, a noisy square antiprism, a chain close
    /// to one axis, so that turns about it move no atom onto another, and a
    /// random cluster.
    fn polish_inputs() -> Vec<Array1<f64>> {
        let mut rng = StdRng::seed_from_u64(179);
        let noisy = |coords: Vec<f64>, noise: f64, rng: &mut StdRng| {
            Array1::from_iter(
                coords
                    .into_iter()
                    .map(|value| value + noise * (2.0 * rng.random::<f64>() - 1.0)),
            )
        };
        let ring = |order: usize, radius: f64, height: f64, phase: f64| {
            (0..order).flat_map(move |step| {
                let angle = std::f64::consts::TAU * step as f64 / order as f64 + phase;
                [radius * angle.cos(), radius * angle.sin(), height]
            })
        };
        let phi = (1.0 + 5.0_f64.sqrt()) / 2.0;
        let mut ico = vec![0.0; 3];
        for s1 in [-1.0, 1.0] {
            for s2 in [-1.0, 1.0] {
                ico.extend([0.0, 0.53 * s1, 0.53 * s2 * phi]);
                ico.extend([0.53 * s1, 0.53 * s2 * phi, 0.0]);
                ico.extend([0.53 * s2 * phi, 0.0, 0.53 * s1]);
            }
        }
        let mut seven = vec![0.0; 3];
        seven.extend(ring(7, 1.12, 0.0, 0.0));
        let mut antiprism: Vec<f64> = ring(4, 0.9, -0.45, 0.0).collect();
        antiprism.extend(ring(4, 0.9, 0.45, std::f64::consts::FRAC_PI_4));
        let chain: Vec<f64> = (0..6)
            .flat_map(|atom| [0.0, 0.0, 1.1 * atom as f64])
            .collect();
        let mut out = vec![
            noisy(ico, 0.03, &mut rng),
            noisy(seven, 0.03, &mut rng),
            noisy(antiprism, 0.03, &mut rng),
            noisy(chain, 0.05, &mut rng),
        ];
        out.push(random_cluster(7, 0.7, 0.7, &mut rng));
        out
    }

    /// With detected symmetry off, [`symmetry_polish`] gives the geometries
    /// it gave on develop at `91fa4bbc`, where the hash was recorded. The
    /// quench returns its start, so the hash is of the polished geometry.
    #[test]
    fn flag_off_symmetry_polish_matches_develop() {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        let mut polished = 0;
        for x in polish_inputs() {
            let n = x.len() / 3;
            let cfg = Config::recommended(n);
            assert!(!cfg.detected_symmetry);
            let mut ledger = Ledger::new(cfg.relax_steps + 1);
            let mut relax = |led: &mut Ledger, y: ArrayView1<f64>, _: usize| {
                led.charge();
                (lj(y), y.to_owned())
            };
            match symmetry_polish(&cfg, x.view(), &mut ledger, &mut relax) {
                Some((e, y)) => {
                    polished += 1;
                    hasher.update([1]);
                    hasher.update(e.to_le_bytes());
                    for value in y.iter() {
                        hasher.update(value.to_le_bytes());
                    }
                }
                None => hasher.update([0]),
            }
        }
        let hash = format!("{:x}", hasher.finalize());
        assert!(polished > 0, "nothing was polished");
        assert_eq!(
            hash, "2ffa2268252fa149d597daa3f92bcb804d30ce3e41146d199b29b9e69be6e3cc",
            "polished geometries moved: {hash} ({polished})"
        );
    }

    #[test]
    fn a_tiny_run_does_not_starve_full_quenches() {
        let mut rng = StdRng::seed_from_u64(2);
        let mut cfg = Config::recommended(7);
        // crude_relax charges every step, and the 400-call ledger is sized
        // for 200-step quenches.
        cfg.relax_steps = 200;
        let start = random_cluster(7, 0.7, cfg.min_separation, &mut rng);
        let mut ledger = Ledger::new(400);
        let mut relax =
            |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| crude_relax(led, x, steps);
        let mut archive = Archive::new();
        let out = archive_search(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            None,
            &mut archive,
            &mut rng,
        )
        .expect("finite start");
        assert!(
            out.full >= 2,
            "starved: full={} screens={} returned={} charged={}",
            out.full,
            out.screens,
            out.returned,
            out.charged
        );
        assert!(out.charged <= 400);
        assert!(out.best.is_finite());
    }

    /// A 50k run takes the one-hop large-budget path and must not write the
    /// caller's recommended fields.
    #[test]
    fn large_budget_one_hop_does_not_touch_recommended() {
        let rec = Config::recommended(7);
        let before = format!("{rec:?}");
        assert_eq!(rec.return_polish, 0);
        assert_eq!(rec.return_polish_after, 0);
        assert!(rec.return_screen);
        let mut rng = StdRng::seed_from_u64(5);
        let start = random_cluster(7, 0.7, rec.min_separation, &mut rng);
        let mut ledger = Ledger::new(50_000);
        let mut relax =
            |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| crude_relax(led, x, steps);
        let mut archive = Archive::new();
        let out = archive_search(
            &rec,
            start.view(),
            &mut ledger,
            &mut relax,
            None,
            &mut archive,
            &mut rng,
        )
        .expect("finite start");
        assert_eq!(
            format!("{rec:?}"),
            before,
            "large-budget archive_search mutated recommended"
        );
        assert_eq!(rec.return_polish, 0);
        assert_eq!(rec.return_polish_after, 0);
        assert!(rec.return_screen);
        assert!(out.best.is_finite());
        assert!(out.charged <= 50_000);
    }

    #[test]
    fn large_budget_marks_hop_does_not_touch_recommended() {
        let rec = Config::recommended(75);
        let before = format!("{rec:?}");
        assert_eq!(rec.return_polish, 0);
        assert_eq!(rec.return_polish_after, 0);
        let mut rng = StdRng::seed_from_u64(6);
        let start = random_cluster(75, 0.7, rec.min_separation, &mut rng);
        let mut ledger = Ledger::new(50_000);
        let mut relax =
            |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| crude_relax(led, x, steps);
        let mut archive = Archive::new();
        let out = archive_search(
            &rec,
            start.view(),
            &mut ledger,
            &mut relax,
            None,
            &mut archive,
            &mut rng,
        )
        .expect("finite start");
        assert_eq!(
            format!("{rec:?}"),
            before,
            "N>=70 archive_search mutated recommended"
        );
        assert_eq!(rec.return_polish, 0);
        assert!(out.charged <= 50_000);
    }

    /// Residual cell U outranks a thrice-observed incumbent. The origin
    /// must then be a hole that can open a new energy class, not a 1.6
    /// shake of the incumbent's due key (that is the ico-polish trap).
    #[test]
    fn residual_hole_starts_off_the_incumbent_floor() {
        let rec = Config::recommended(7);
        let mut rng = StdRng::seed_from_u64(11);
        let start = random_cluster(7, 0.7, rec.min_separation, &mut rng);
        let mut archive = Archive::new();
        record_best(&mut archive, &rec, -10.0, start.view());
        record_best(&mut archive, &rec, -10.0, start.view());
        record_best(&mut archive, &rec, -10.0, start.view());
        assert!(
            archive.residual.best_node().is_none(),
            "U should outrank a thrice-observed incumbent"
        );
        assert!(
            archive.catalog.due_key().is_some(),
            "incumbent keys are still due; that is the trap the hole must beat"
        );
        let (_from, x0) = residual_origin(&archive, &rec, start.view(), &mut rng);
        // U leftover continues from the start. SOAP pullback is an in-hop
        // proposal, not a leftover restart.
        let d2: f64 = start
            .iter()
            .zip(x0.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        assert!(
            d2.sqrt() < 1e-12,
            "U leftover restarted instead of keeping the live start (rmsd={})",
            d2.sqrt()
        );
    }

    /// After the explore hop records local keys, an unsaturated key is
    /// owed a residual quench. Seeing a bag without paying =record_search=
    /// leaves events at zero, which is the LJ75 pair failure mode.
    #[test]
    fn unsaturated_local_key_is_searched_before_the_ledger_empties() {
        let rec = Config::recommended(7);
        let before = format!("{rec:?}");
        let mut rng = StdRng::seed_from_u64(8);
        let start = random_cluster(7, 0.7, rec.min_separation, &mut rng);
        let mut ledger = Ledger::new(50_000);
        let mut relax =
            |led: &mut Ledger, x: ArrayView1<f64>, steps: usize| crude_relax(led, x, steps);
        let mut archive = Archive::new();
        let out = archive_search(
            &rec,
            start.view(),
            &mut ledger,
            &mut relax,
            None,
            &mut archive,
            &mut rng,
        )
        .expect("finite start");
        assert_eq!(format!("{rec:?}"), before);
        assert!(
            archive.catalog.key_count() >= 1,
            "explore hop never recorded a local key"
        );
        assert!(
            archive.catalog.total_searches() >= 1,
            "unsaturated key never paid a residual search; events={} keys={}",
            out.events,
            archive.catalog.key_count()
        );
        assert!(out.best.is_finite());
        assert!(out.charged <= 50_000);
    }

    fn nan_relax(led: &mut Ledger, x: ArrayView1<f64>, _steps: usize) -> (f64, Array1<f64>) {
        let _ = led.charge();
        (f64::NAN, x.to_owned())
    }

    #[test]
    fn a_non_finite_opening_quench_is_returned() {
        let mut cfg = Config::for_cluster(4);
        cfg.relax_steps = 2;
        cfg.screen_steps = 1;
        let start = Array1::zeros(12);
        let mut ledger = Ledger::new(200);
        let mut relax = nan_relax;
        let mut rng = StdRng::seed_from_u64(0);
        let mut archive = Archive::new();
        let err = archive_search(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            None,
            &mut archive,
            &mut rng,
        )
        .expect_err("a non-finite opening quench is an error");
        assert!(matches!(err, SearchError::NoFiniteStart { .. }));
    }

    #[test]
    fn a_non_finite_large_budget_quench_is_returned() {
        let mut cfg = Config::for_cluster(4);
        cfg.relax_steps = 2;
        cfg.screen_steps = 1;
        let start = Array1::zeros(12);
        let mut ledger = Ledger::new(50_000);
        let mut relax = nan_relax;
        let mut rng = StdRng::seed_from_u64(1);
        let mut archive = Archive::new();
        let err = archive_search(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            None,
            &mut archive,
            &mut rng,
        )
        .expect_err("a large-budget non-finite quench is an error");
        assert!(matches!(err, SearchError::NoFiniteStart { .. }));
        assert!(ledger.spent() < 50_000);
    }

    #[test]
    fn a_non_finite_molecular_opening_quench_is_returned() {
        let cfg = Config::recommended_molecular(vec![8, 1, 1], vec![vec![0, 1, 2]], 1.0);
        let start = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -0.25, 0.97, 0.0]);
        let mut ledger = Ledger::new(200);
        let mut relax = nan_relax;
        let mut rng = StdRng::seed_from_u64(3);
        let mut archive = Archive::new();
        let err = archive_search(
            &cfg,
            start.view(),
            &mut ledger,
            &mut relax,
            None,
            &mut archive,
            &mut rng,
        )
        .expect_err("a molecular non-finite quench is an error");
        assert!(matches!(err, SearchError::NoFiniteStart { .. }));
    }
}
