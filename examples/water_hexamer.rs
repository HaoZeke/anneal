//! (H2O)6 under GFN2-xTB, NWChem PBE/6-31G*, and PET-MAD.
//!
//! Usage: `water_hexamer [gfn2|pbe|petmad|all] [recommended|communicating|derived|good_turing|all]`
//!
//! `PAPER_SMOKE=1` runs seed 0 at a short budget and writes a file
//! whose name contains `SMOKE`. That file is not a paper table. A run
//! without it uses seeds 0-31 and 4000 force evaluations on every
//! engine, unless `WATER_FORCE_BUDGET`, `WATER_SEED_FIRST` and
//! `WATER_SEED_COUNT` select a block.
//! `WATER_WITNESS_TRIPLETON=1` retires a witnessed target at the
//! one-third ceiling. The default remains one fifth.
//!
//! Hit columns that need a same-level reference energy stay unscored.
//! Isomer names are assigned only when `WATER_ISOMER_DIR` holds
//! same-level geometries in O, H, H order.
//!
//! `WATER_FORCE_BUDGET`, `WATER_SEED_FIRST` and `WATER_SEED_COUNT` select a
//! block. `WATER_START_XYZ`, when set, is the rigid-monomer template. A file
//! whose centred monomers match the built-in water is repacked from that
//! template. `WATER_POLISH_EXTERNAL=1` polishes with Euclidean LBFGS only
//! when the search geometry is outside the IRA gate, and stops at the first
//! accepted iterate inside the gate. CREST `--opt extreme` runs only if that
//! polish is still outside. The polish after a usable CREST geometry uses
//! that same stop and keeps the lowest-energy geometry that is inside the
//! gate. Unset, the search does not run that polish.
//! The O-H wall stays on.

#[path = "common/pipe_engine.rs"]
mod pipe_engine;
#[path = "common/rgpot_eindir.rs"]
mod rgpot_eindir;

use std::ffi::{CString, c_char, c_void};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use anneal_core::catalog::census::{
    BasinCensus, PRODUCTION_MAX_UNSEEN_MASS, WITNESS_TRIPLETON_CEILING,
};
use anneal_core::catalog::leftover_esty_upper;
use anneal_core::catalog::molecular::{
    EINDIR_REV, EINDIR_VERSION, ENGINE_KIND, GFN2_ACCURACY, GFN2_HEXAMER_BUDGET,
    GFN2_MAX_ITERATIONS, GFN2_METHOD, GOOD_TURING_CHECKPOINT_INTERVAL, MolecularCatalogPresetError,
    OXYGEN_DISTANCE_CENSUS_RADIUS_A, PBE_BASIS, PBE_CHARGE, PBE_DISPERSION, PBE_ENGINE_KIND,
    PBE_HEXAMER_BUDGET, PBE_MULTIPLICITY, PBE_TASK, PBE_THEORY, PBE_XC, PETMAD_DEVICE,
    PETMAD_ENGINE_KIND, PETMAD_HEXAMER_BUDGET, PETMAD_MODEL_NAME, RGPOT_REV, RGPOT_VERSION,
    VACUUM_BOX, WATER_HEXAMER_MOLECULES, WATER_HEXAMER_SEED_COUNT, WATER_HEXAMER_SEED_START,
    WATER_ISOMER_NAMES, WaterSearchArm, assign_isomer, classify_geometry, configure_water_arm,
    good_turing_target_stop_at, isomer_reference_gate, isomer_witness, monomers_intact,
    reference_coordinates, reference_prism_gradient_ev_per_angstrom, sorted_oxygen_distances,
    water_groups, water_species,
};
use anneal_core::methods::cluster_hopping::{
    CheckpointAction, Config, Ledger, MoveLibrary, Outcome, QuenchStatus, SearchError,
    repack_rigid_groups,
};
use anneal_core::methods::cluster_search::{
    RelaxStats, last_search_phase, polish_recorded_answer_until, search_from,
    search_from_with_checkpoint,
};
use eindir_core::gradient::{DifferentiableObjective, Gradient};
use eindir_core::{Bounds, Objective};
use libloading::{Library, Symbol};
use ndarray::{Array1, ArrayView1};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rgpot_eindir::{RgpotObjective, emit_engine_manifest};

const SMOKE_BUDGET: usize = 12;

/// Onset of the template O-H wall. Intact GFN2 minima sit near 0.97 A, so the
/// wall is zero there. A cartesian quench from an overlapped start can otherwise
/// walk a covalent bond past the 1.2 A integrity check.
const OH_WALL_ONSET_A: f64 = 1.15;

/// Stiffness of that wall, in eV per square angstrom.
const OH_WALL_EV_PER_A2: f64 = 200.0;

fn external_polish_on() -> bool {
    std::env::var("WATER_POLISH_EXTERNAL").ok().as_deref() == Some("1")
}

#[repr(C)]
struct MtaConfig {
    model_path: *const c_char,
    device: *const c_char,
    length_unit: *const c_char,
    extensions_directory: *const c_char,
    check_consistency: i32,
    uncertainty_threshold: f64,
    dtype_override: *const c_char,
    random_rotation: i32,
    n_symmetry_rotations: i64,
    so3_probe_scatter: i32,
    torch_determinism_strict: i32,
}

type MtaCreate = unsafe extern "C" fn(*const MtaConfig, *mut u8, usize) -> *mut c_void;
type MtaDestroy = unsafe extern "C" fn(*mut c_void);
type MtaForce = unsafe extern "C" fn(
    *mut c_void,
    i64,
    *const f64,
    *const i32,
    *mut f64,
    *mut f64,
    *mut f64,
    *const f64,
) -> i32;

type ForceEval = Box<dyn FnMut(&[f64]) -> (f64, Vec<f64>) + Send>;

struct ForceObjective {
    bounds: Bounds<f64>,
    dim: usize,
    eval: Mutex<ForceEval>,
}

impl ForceObjective {
    fn new(dim: usize, eval: impl FnMut(&[f64]) -> (f64, Vec<f64>) + Send + 'static) -> Self {
        let extent = 80.0;
        Self {
            bounds: Bounds::new(
                Array1::from_elem(dim, -extent),
                Array1::from_elem(dim, extent),
                0.0,
            ),
            dim,
            eval: Mutex::new(Box::new(eval)),
        }
    }

    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let owned;
        let coordinates: &[f64] = if let Some(slice) = x.as_slice() {
            slice
        } else {
            owned = x.iter().copied().collect::<Vec<f64>>();
            &owned
        };
        let (energy, mut gradient) = (self.eval.lock().expect("engine lock").as_mut())(coordinates);
        if gradient.len() != self.dim || !energy.is_finite() {
            return (f64::NAN, Array1::from_elem(self.dim, f64::NAN));
        }
        let (wall, wall_gradient) = oh_wall(coordinates);
        if wall != 0.0 {
            for (component, extra) in gradient.iter_mut().zip(wall_gradient) {
                *component += extra;
            }
        }
        (energy + wall, Array1::from_vec(gradient))
    }
}

/// Move a standard-layout gradient out of its allocation.
///
/// A nonstandard view still copies. The logical values are the same
/// either way.
fn gradient_vector(gradient: Array1<f64>) -> Vec<f64> {
    let len = gradient.len();
    if gradient.is_standard_layout() {
        match gradient.into_raw_vec_and_offset() {
            (values, None | Some(0)) if values.len() == len => values,
            (values, Some(offset)) if offset.saturating_add(len) <= values.len() => {
                values[offset..offset + len].to_vec()
            }
            (values, _) => values,
        }
    } else {
        gradient.to_vec()
    }
}

impl Objective<f64> for ForceObjective {
    fn dim(&self) -> usize {
        self.dim
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        self.value_and_gradient(x).0
    }
}

impl Gradient<f64> for ForceObjective {
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        self.value_and_gradient(x).1
    }

    fn dim(&self) -> usize {
        self.dim
    }
}

impl DifferentiableObjective<f64> for ForceObjective {
    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        ForceObjective::value_and_gradient(self, x)
    }
}

struct PetKernel {
    _lib: Library,
    pot: *mut c_void,
    force: Symbol<'static, MtaForce>,
    destroy: Symbol<'static, MtaDestroy>,
    _model: CString,
    _device: CString,
    _unit: CString,
    atomic_numbers: Vec<i32>,
    box_: [f64; 9],
}

unsafe impl Send for PetKernel {}

impl Drop for PetKernel {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.pot) };
    }
}

fn main() {
    anneal_core::install_rgpot_kernels!();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let engines = selection(
        args.first().map(String::as_str).unwrap_or("all"),
        &[("gfn2", "gfn2"), ("pbe", "pbe"), ("petmad", "petmad")],
    );
    let arms = selection(
        args.get(1).map(String::as_str).unwrap_or("all"),
        &[
            ("recommended", "recommended"),
            ("communicating", "communicating"),
            ("derived", "derived"),
            ("good_turing", "good_turing"),
        ],
    );
    let smoke = std::env::var("PAPER_SMOKE").ok().as_deref() == Some("1");
    let mut report = String::new();
    report.push_str(&format!(
        "label: {}\ndriver: water_hexamer\nfull_runs: crate {}\nrgpot: {RGPOT_VERSION} {RGPOT_REV}\neindir: {EINDIR_VERSION} {EINDIR_REV}\n",
        if smoke { "smoke" } else { "campaign-shape" },
        env!("CARGO_PKG_VERSION")
    ));
    for engine in &engines {
        for arm in &arms {
            report.push_str(&run_arm(engine, arm, smoke));
        }
    }
    print!("{report}");
    if let Ok(path) = std::env::var("PAPER_OUT") {
        if smoke && !path.contains("SMOKE") {
            panic!("PAPER_SMOKE output path must contain SMOKE");
        }
        std::fs::write(&path, &report).unwrap_or_else(|error| panic!("write {path}: {error}"));
    } else if smoke {
        std::fs::write("water-hexamer-SMOKE.txt", &report).expect("smoke file");
    }
}

fn selection(arg: &str, choices: &[(&str, &str)]) -> Vec<String> {
    if arg == "all" {
        return choices.iter().map(|(_, name)| (*name).to_owned()).collect();
    }
    if choices.iter().any(|(name, _)| *name == arg) {
        return vec![arg.to_owned()];
    }
    panic!(
        "unknown selector {arg}; expected all or {}",
        choices
            .iter()
            .map(|(name, _)| *name)
            .collect::<Vec<_>>()
            .join("|")
    );
}

fn campaign_budget(engine: &str, smoke: bool) -> usize {
    if smoke {
        return SMOKE_BUDGET;
    }
    if let Ok(text) = std::env::var("WATER_FORCE_BUDGET") {
        let budget: usize = text
            .parse()
            .unwrap_or_else(|error| panic!("WATER_FORCE_BUDGET {text:?}: {error}"));
        assert!(budget > 0, "WATER_FORCE_BUDGET must be positive");
        return budget;
    }
    match engine {
        "gfn2" => GFN2_HEXAMER_BUDGET,
        "pbe" => PBE_HEXAMER_BUDGET,
        "petmad" => PETMAD_HEXAMER_BUDGET,
        other => panic!("unknown engine {other}"),
    }
}

fn seed_block(smoke: bool) -> (u64, u64) {
    if smoke {
        return (WATER_HEXAMER_SEED_START, 1);
    }
    let first = match std::env::var("WATER_SEED_FIRST") {
        Ok(text) => text
            .parse()
            .unwrap_or_else(|error| panic!("WATER_SEED_FIRST {text:?}: {error}")),
        Err(_) => WATER_HEXAMER_SEED_START,
    };
    let count = match std::env::var("WATER_SEED_COUNT") {
        Ok(text) => text
            .parse()
            .unwrap_or_else(|error| panic!("WATER_SEED_COUNT {text:?}: {error}")),
        Err(_) => WATER_HEXAMER_SEED_COUNT,
    };
    assert!(count > 0, "WATER_SEED_COUNT must be positive");
    (first, count)
}

fn monomer_centred(coordinates: &[f64], molecule: usize) -> [[f64; 3]; 3] {
    let base = 9 * molecule;
    let mut atoms = [[0.0; 3]; 3];
    let mut com = [0.0; 3];
    for atom in 0..3 {
        for axis in 0..3 {
            let value = coordinates[base + 3 * atom + axis];
            atoms[atom][axis] = value;
            com[axis] += value;
        }
    }
    for value in &mut com {
        *value /= 3.0;
    }
    for atom in &mut atoms {
        for axis in 0..3 {
            atom[axis] -= com[axis];
        }
    }
    atoms
}

fn water_template_matches(parsed: &[f64], builtin: &[f64]) -> bool {
    if parsed.len() != builtin.len() || builtin.len() != 9 * WATER_HEXAMER_MOLECULES {
        return false;
    }
    let reference = monomer_centred(builtin, 0);
    for molecule in 0..WATER_HEXAMER_MOLECULES {
        let found = monomer_centred(parsed, molecule);
        for atom in 0..3 {
            for axis in 0..3 {
                if (found[atom][axis] - reference[atom][axis]).abs() > 1e-6 {
                    return false;
                }
            }
        }
    }
    true
}

fn prepared_water_start(
    parsed: Option<&[f64]>,
    builtin: &[f64],
    groups: &[Vec<usize>],
    length_scale: f64,
    seed: u64,
) -> (Array1<f64>, usize) {
    let template = match parsed {
        Some(coordinates) if water_template_matches(coordinates, builtin) => builtin,
        Some(coordinates) => coordinates,
        None => builtin,
    };
    let mut rng = StdRng::seed_from_u64(seed);
    let packed = repack_rigid_groups(ArrayView1::from(template), groups, length_scale, &mut rng);
    separate_overlapped_start(packed, WATER_HEXAMER_MOLECULES)
}

/// Push overlapped molecules apart without drawing more random numbers.
///
/// `repack_rigid_groups` keeps each water's internal geometry and can still
/// place a hydrogen of one molecule inside 1.2 A of another oxygen. The
/// integrity check then calls the start dissociated, and the cartesian quench
/// can walk a covalent bond apart. Each step is a rigid translation.
fn separate_overlapped_start(mut start: Array1<f64>, n_molecules: usize) -> (Array1<f64>, usize) {
    let Ok(groups) = water_groups(n_molecules) else {
        return (start, 0);
    };
    let mut steps = 0usize;
    for _ in 0..64 {
        let intact = start
            .as_slice()
            .and_then(|coordinates| monomers_intact(coordinates, n_molecules).ok())
            .unwrap_or(false);
        if intact {
            return (start, steps);
        }
        steps += 1;
        let mut coms = vec![[0.0; 3]; groups.len()];
        for (group_index, atoms) in groups.iter().enumerate() {
            if atoms.is_empty() {
                continue;
            }
            for &atom in atoms {
                for axis in 0..3 {
                    coms[group_index][axis] += start[3 * atom + axis];
                }
            }
            let count = atoms.len() as f64;
            for value in &mut coms[group_index] {
                *value /= count;
            }
        }
        let mut global = [0.0; 3];
        for com in &coms {
            for axis in 0..3 {
                global[axis] += com[axis];
            }
        }
        let count = groups.len().max(1) as f64;
        for value in &mut global {
            *value /= count;
        }
        for (group_index, atoms) in groups.iter().enumerate() {
            let mut direction = [0.0; 3];
            for axis in 0..3 {
                direction[axis] = coms[group_index][axis] - global[axis];
            }
            let mut norm = direction.iter().map(|value| value * value).sum::<f64>();
            if norm < 1e-8 {
                direction = [
                    (group_index % 3) as f64 - 1.0,
                    (group_index / 3) as f64 - 1.0,
                    0.4,
                ];
                norm = direction.iter().map(|value| value * value).sum::<f64>();
            }
            let scale = 0.25 / norm.sqrt();
            for &atom in atoms {
                for axis in 0..3 {
                    start[3 * atom + axis] += direction[axis] * scale;
                }
            }
        }
    }
    (start, steps)
}

fn covalent_oh_span(coordinates: &[f64]) -> (f64, f64) {
    if coordinates.len() != 9 * WATER_HEXAMER_MOLECULES {
        return (f64::NAN, f64::NAN);
    }
    let mut min = f64::INFINITY;
    let mut max = 0.0_f64;
    for molecule in 0..WATER_HEXAMER_MOLECULES {
        let oxygen = 9 * molecule;
        for hydrogen in [oxygen + 3, oxygen + 6] {
            let mut square = 0.0;
            for axis in 0..3 {
                let delta = coordinates[hydrogen + axis] - coordinates[oxygen + axis];
                square += delta * delta;
            }
            let distance = square.sqrt();
            min = min.min(distance);
            max = max.max(distance);
        }
    }
    (min, max)
}

/// Harmonic wall outside [`OH_WALL_ONSET_A`]. Zero, with zero gradient, inside it.
fn oh_wall(coordinates: &[f64]) -> (f64, Vec<f64>) {
    let mut energy = 0.0;
    // The gradient stays unallocated while every OH bond is inside the
    // onset. The caller adds it only when the energy is nonzero.
    let mut gradient = Vec::new();
    if coordinates.len() != 9 * WATER_HEXAMER_MOLECULES {
        return (0.0, gradient);
    }
    for molecule in 0..WATER_HEXAMER_MOLECULES {
        let oxygen = 9 * molecule;
        for hydrogen in [oxygen + 3, oxygen + 6] {
            let mut square = 0.0;
            for axis in 0..3 {
                let delta = coordinates[hydrogen + axis] - coordinates[oxygen + axis];
                square += delta * delta;
            }
            let distance = square.sqrt();
            if !distance.is_finite() || distance <= OH_WALL_ONSET_A || distance < 1e-12 {
                continue;
            }
            let excess = distance - OH_WALL_ONSET_A;
            energy += OH_WALL_EV_PER_A2 * excess * excess;
            if gradient.is_empty() {
                gradient.resize(coordinates.len(), 0.0);
            }
            let slope = 2.0 * OH_WALL_EV_PER_A2 * excess / distance;
            for axis in 0..3 {
                let component = (coordinates[hydrogen + axis] - coordinates[oxygen + axis]) * slope;
                gradient[hydrogen + axis] += component;
                gradient[oxygen + axis] -= component;
            }
        }
    }
    (energy, gradient)
}

fn write_geometry(seed: u64, coordinates: &[f64], energy: f64) {
    let Ok(dir) = std::env::var("WATER_GEOM_DIR") else {
        return;
    };
    if coordinates.len() != 9 * WATER_HEXAMER_MOLECULES {
        return;
    }
    if std::fs::create_dir_all(&dir).is_err() {
        return;
    }
    let mut text = format!("18\nseed {seed} energy {energy:.10}\n");
    for molecule in 0..WATER_HEXAMER_MOLECULES {
        for (offset, symbol) in [(0, "O"), (3, "H"), (6, "H")] {
            let base = 9 * molecule + offset;
            text.push_str(&format!(
                "{symbol} {:.10} {:.10} {:.10}\n",
                coordinates[base],
                coordinates[base + 1],
                coordinates[base + 2]
            ));
        }
    }
    let path = PathBuf::from(dir).join(format!("seed-{seed}.xyz"));
    let _ = std::fs::write(path, text);
}

fn incumbent_inside(
    state: Option<&[f64]>,
    references: &[(&str, &[f64])],
    gate: Option<f64>,
) -> bool {
    let Some(state) = state else {
        return false;
    };
    if monomers_intact(state, WATER_HEXAMER_MOLECULES) != Ok(true) {
        return false;
    }
    assign_isomer(state, WATER_HEXAMER_MOLECULES, references, gate)
        .ok()
        .is_some_and(|matched| matched.name.is_some())
}

#[derive(Clone, Copy, Default)]
struct ExternalPhase {
    setup_seconds: f64,
    check_seconds: f64,
    check_calls: usize,
    second_seconds: f64,
    second_calls: usize,
}

thread_local! {
    static LAST_EXTERNAL_PHASE: std::cell::Cell<ExternalPhase> =
        std::cell::Cell::new(ExternalPhase::default());
}

fn remember_external_phase(phase: ExternalPhase) {
    LAST_EXTERNAL_PHASE.with(|cell| cell.set(phase));
}

fn last_external_phase() -> ExternalPhase {
    LAST_EXTERNAL_PHASE.with(|cell| cell.get())
}

fn run_arm(engine: &str, arm_name: &str, smoke: bool) -> String {
    let arm_started = Instant::now();
    let arm = match arm_name {
        "recommended" => WaterSearchArm::Recommended,
        "communicating" => WaterSearchArm::Communicating,
        "derived" => WaterSearchArm::Derived,
        "good_turing" => WaterSearchArm::GoodTuring,
        other => panic!("unknown arm {other}"),
    };
    let budget = campaign_budget(engine, smoke);
    let (seed0, seeds) = seed_block(smoke);
    let external_on = external_polish_on();
    let witness_ceiling = std::env::var("WATER_WITNESS_TRIPLETON").ok().as_deref() == Some("1");
    let mut text = String::new();
    text.push_str(&format!(
        "\nengine: {engine}\narm: {arm_name}\nbudget: {budget}\nseeds: {seed0}..{}\n",
        seed0 + seeds - 1
    ));
    text.push_str(&engine_settings(engine));
    let n_atoms = 3 * WATER_HEXAMER_MOLECULES;
    let species = water_species(WATER_HEXAMER_MOLECULES).expect("hexamer species");
    let groups = water_groups(WATER_HEXAMER_MOLECULES).expect("hexamer groups");
    let mut cfg = Config::recommended_molecular(species, groups.clone(), 1.0);
    configure_water_arm(&mut cfg, arm);
    if witness_ceiling {
        cfg.witness_tripleton_ceiling = true;
    }
    if external_on {
        cfg.answer_gradient = reference_prism_gradient_ev_per_angstrom();
    }
    text.push_str(&format!(
        "witness_tripleton_ceiling: {}\n",
        cfg.witness_tripleton_ceiling
    ));
    cfg.move_library = MoveLibrary::Molecular {
        groups: groups.clone(),
        reactive: false,
        reverse_cycles: true,
    };
    let references = load_references();
    let reference_views: Vec<(&str, &[f64])> = references
        .iter()
        .map(|(name, coordinates)| (name.as_str(), coordinates.as_slice()))
        .collect();
    let gate_result = isomer_reference_gate(&reference_views, WATER_HEXAMER_MOLECULES);
    let (gate, gate_text, gate_reason) = match &gate_result {
        Ok(Some(value)) => (
            Some(*value),
            format!("{value:.6}"),
            "half the minimum inter-reference IRA RMSD",
        ),
        Ok(None) => (
            None,
            "unset".to_owned(),
            "fewer than two deposited references",
        ),
        Err(MolecularCatalogPresetError::AssignmentNeedsIra) => {
            (None, "unset".to_owned(), "ira feature not built")
        }
        Err(MolecularCatalogPresetError::IsolatedTemplate) => {
            (None, "unset".to_owned(), "isolated-water template")
        }
        Err(_) => (None, "unset".to_owned(), "reference gate failed"),
    };
    text.push_str(&format!(
        "isomer_gate_A: {gate_text}\nisomer_gate_when: before seeds\nisomer_gate_reason: {gate_reason}\n"
    ));
    text.push_str(&deposited_calculator(engine));
    text.push_str(&assign_references(&references, &reference_views, gate));
    text.push_str(&classify_gofee(&reference_views, gate));
    let load_started = Instant::now();
    let loaded = load_engine(engine, n_atoms);
    let Ok(objective) = loaded else {
        text.push_str(&format!(
            "engine_loaded: false\nsearch: not started\nload_error: {}\n",
            loaded.err().unwrap_or_default()
        ));
        return text;
    };
    text.push_str("engine_loaded: true\n");
    let engine_load_s = load_started.elapsed().as_secs_f64();
    text.push_str(&format!("phase_engine_load_seconds: {engine_load_s:.6}\n"));
    let references_started = Instant::now();
    let (reference_report, prism_energy) = evaluate_references(&objective, &references);
    let reference_eval_s = references_started.elapsed().as_secs_f64();
    text.push_str(&format!(
        "phase_reference_eval_seconds: {reference_eval_s:.6}\n"
    ));
    text.push_str(&reference_report);
    let template = reference_coordinates(WATER_HEXAMER_MOLECULES).expect("template");
    let forced_start = match std::env::var("WATER_START_XYZ") {
        Ok(path) => match read_start_xyz(&path) {
            Some(coordinates) => {
                text.push_str(&format!("start_xyz: {path}\nstart_xyz_status: read\n"));
                Some(coordinates)
            }
            None => {
                text.push_str(&format!(
                    "start_xyz: {path}\nstart_xyz_status: rejected\nsearch: not started\n"
                ));
                return text;
            }
        },
        Err(_) => {
            text.push_str("start_xyz: unset\nstart_xyz_status: built-in\n");
            None
        }
    };
    for seed in seed0..seed0 + seeds {
        let (start, spread_steps) = prepared_water_start(
            forced_start.as_deref(),
            &template,
            &groups,
            cfg.length_scale,
            seed,
        );
        let start_slice = start.as_slice().unwrap_or(&[]);
        let start_intact = monomers_intact(start_slice, WATER_HEXAMER_MOLECULES).unwrap_or(false);
        let (start_oh_min, start_oh_max) = covalent_oh_span(start_slice);
        if seed == seed0 {
            let started = Instant::now();
            let (energy, gradient) = objective.value_and_gradient(start.view());
            let eval_us = started.elapsed().as_micros();
            let finite = energy.is_finite() && gradient.iter().all(|value| value.is_finite());
            text.push_str(&format!(
                "first_eval_us: {eval_us}\nfirst_energy: {energy}\nfirst_gradient_finite: {finite}\n"
            ));
            if eval_us > 0 {
                let full_calls = budget as u128 * seeds as u128;
                let estimate_s = eval_us * full_calls / 1_000_000;
                text.push_str(&format!(
                    "one_geometry_block_estimate_s: {estimate_s}\nestimate_note: one geometry times this process block, quench overhead not included\n"
                ));
            }
        }
        let mut ledger = Ledger::new(budget);
        remember_external_phase(ExternalPhase::default());
        let before_wall_s = arm_started.elapsed().as_secs_f64();
        let wall = Instant::now();
        let mut first_hit_calls: Option<usize> = None;
        let mut first_hit_wall: Option<f64> = None;
        let mut first_hit_isomer: Option<String> = None;
        let mut first_prism_calls: Option<usize> = None;
        let mut first_prism_wall: Option<f64> = None;
        let (mut outcome, mut stats) = if arm == WaterSearchArm::GoodTuring && external_on {
            let ceiling = if cfg.witness_tripleton_ceiling {
                WITNESS_TRIPLETON_CEILING
            } else {
                PRODUCTION_MAX_UNSEEN_MASS
            };
            match witnessed_good_turing(
                &objective,
                &cfg,
                &mut ledger,
                start.view(),
                seed,
                WitnessRule {
                    template: &template,
                    isomers: IsomerMatch {
                        references: &reference_views,
                        gate,
                    },
                    ceiling,
                    require_incumbent: cfg.witness_tripleton_ceiling,
                    wall: &wall,
                },
            ) {
                Ok((outcome, stats, trace, retired, marks)) => {
                    text.push_str(&trace);
                    text.push_str(&format!("good_turing_saturated: {retired}\n"));
                    first_hit_calls = marks.first_hit_calls;
                    first_hit_wall = marks.first_hit_wall;
                    first_hit_isomer = marks.first_hit_isomer;
                    first_prism_calls = marks.first_prism_calls;
                    first_prism_wall = marks.first_prism_wall;
                    (outcome, stats)
                }
                Err(error) => {
                    text.push_str(&format!("search_error: {error}\n"));
                    return text;
                }
            }
        } else if arm == WaterSearchArm::GoodTuring {
            let mut census = BasinCensus::new(
                sorted_oxygen_distances(&template, WATER_HEXAMER_MOLECULES)
                    .expect("descriptor")
                    .len(),
                OXYGEN_DISTANCE_CENSUS_RADIUS_A,
            )
            .expect("census");
            let ceiling = if cfg.witness_tripleton_ceiling {
                WITNESS_TRIPLETON_CEILING
            } else {
                PRODUCTION_MAX_UNSEEN_MASS
            };
            let require_incumbent = cfg.witness_tripleton_ceiling;
            let mut retired = false;
            let mut trace = String::new();
            let mut checkpoint =
                |snapshot: anneal_core::methods::cluster_hopping::ChainCheckpoint<'_>| {
                    let window_calls: usize = snapshot
                        .quench_boundaries()
                        .iter()
                        .map(|boundary| boundary.charged_calls())
                        .sum();
                    let mut calls = snapshot.charged().saturating_sub(window_calls);
                    for boundary in snapshot.quench_boundaries() {
                        calls = calls.saturating_add(boundary.charged_calls());
                        if boundary.status() != QuenchStatus::Validated {
                            continue;
                        }
                        let state = boundary.state();
                        let Some(state) = state.as_slice() else {
                            continue;
                        };
                        let Ok(descriptor) =
                            sorted_oxygen_distances(state, WATER_HEXAMER_MOLECULES)
                        else {
                            continue;
                        };
                        let matched =
                            assign_isomer(state, WATER_HEXAMER_MOLECULES, &reference_views, gate)
                                .ok();
                        let witness_name = matched.as_ref().and_then(|item| item.name.clone());
                        // Off-target quenches are not visits of the target census.
                        // A radius ball cannot merge them with the isomer, and
                        // counting them as singletons keeps the production
                        // unseen-mass ceiling from ever clearing.
                        let Some(witness) = witness_name.as_deref().and_then(isomer_witness) else {
                            continue;
                        };
                        if census.observe_witness(&descriptor, Some(witness)).is_err() {
                            continue;
                        }
                        if let Some(matched) = matched.as_ref() {
                            if first_hit_calls.is_none()
                                && let Some(name) = matched.name.clone()
                            {
                                first_hit_calls = Some(calls);
                                first_hit_wall = Some(wall.elapsed().as_secs_f64());
                                first_hit_isomer = Some(name);
                            }
                            if first_prism_calls.is_none()
                                && matched.name.as_deref() == Some("prism")
                            {
                                first_prism_calls = Some(calls);
                                first_prism_wall = Some(wall.elapsed().as_secs_f64());
                            }
                        }
                        let visits = census.total_visits();
                        let singletons = census.singleton_count();
                        let doubletons = census.doubleton_count();
                        let mass = census
                            .unseen_mass()
                            .map(|value| value.to_string())
                            .unwrap_or_else(|| "none".to_owned());
                        let hatch = ((singletons + 1) as f64 / (visits + 1) as f64).to_string();
                        let upper = leftover_esty_upper(visits, singletons, doubletons)
                            .map(|value| value.to_string())
                            .unwrap_or_else(|| "none".to_owned());
                        let witness_label = witness_name.unwrap_or_else(|| "none".to_owned());
                        trace.push_str(&format!(
                        "good_turing_trace: force_calls={calls} visits={visits} unseen_mass={mass} singletons={singletons} doubletons={doubletons} hatch={hatch} esty_upper={upper} witness={witness_label} max_unseen_mass={ceiling}\n"
                    ));
                    }
                    let mut stop = good_turing_target_stop_at(&census, ceiling);
                    if stop.is_some() && require_incumbent {
                        let best_state = snapshot.best_state();
                        let best = best_state.as_ref().and_then(|state| state.as_slice());
                        if !incumbent_inside(best, &reference_views, gate) {
                            stop = None;
                        }
                    }
                    if let Some(reason) = stop {
                        retired = true;
                        CheckpointAction::Retire {
                            reason: reason.to_owned(),
                        }
                    } else {
                        CheckpointAction::Continue
                    }
                };
            match search_from_with_checkpoint(
                &objective,
                &cfg,
                &mut ledger,
                start.view(),
                seed,
                GOOD_TURING_CHECKPOINT_INTERVAL,
                &mut checkpoint,
            ) {
                Ok(result) => {
                    text.push_str(&trace);
                    text.push_str(&format!("good_turing_saturated: {retired}\n"));
                    result
                }
                Err(error) => {
                    text.push_str(&format!("search_error: {error}\n"));
                    return text;
                }
            }
        } else {
            match search_from(&objective, &cfg, &mut ledger, start.view(), seed) {
                Ok(result) => result,
                Err(error) => {
                    text.push_str(&format!("search_error: {error}\n"));
                    return text;
                }
            }
        };
        let mut deferred_polish_s = 0.0;
        let mut deferred_polish_calls = 0usize;
        let answer_polish = if !external_on {
            "library"
        } else if incumbent_inside(
            outcome
                .best_state
                .as_ref()
                .and_then(|state| state.as_slice()),
            &reference_views,
            gate,
        ) {
            "inside"
        } else {
            let spent_before_polish = ledger.spent();
            let polish_started = Instant::now();
            polish_recorded_answer_until(
                &objective,
                &cfg,
                &mut ledger,
                &mut outcome,
                &mut stats,
                |coordinates| incumbent_inside(Some(coordinates), &reference_views, gate),
            );
            deferred_polish_s = polish_started.elapsed().as_secs_f64();
            deferred_polish_calls = ledger.spent().saturating_sub(spent_before_polish);
            "outside"
        };
        let polished_inside = answer_polish != "library"
            && incumbent_inside(
                outcome
                    .best_state
                    .as_ref()
                    .and_then(|state| state.as_slice()),
                &reference_views,
                gate,
            );
        let (external_calls, external_wall, external_status) =
            if answer_polish == "outside" && !polished_inside {
                crest_then_library(
                    &objective,
                    &cfg,
                    &mut ledger,
                    &mut outcome,
                    &mut stats,
                    seed,
                    IsomerMatch {
                        references: &reference_views,
                        gate,
                    },
                )
            } else if polished_inside {
                (
                    0,
                    0.0,
                    if answer_polish == "inside" {
                        "inside"
                    } else {
                        "lbfgs"
                    },
                )
            } else {
                (0, 0.0, "none")
            };
        let wall_s = wall.elapsed().as_secs_f64();
        let after_wall = Instant::now();
        let search_phase = last_search_phase();
        let external_phase = last_external_phase();
        let best = outcome.best;
        let best_slice = outcome
            .best_state
            .as_ref()
            .and_then(|state| state.as_slice());
        let intact = best_slice
            .and_then(|state| monomers_intact(state, WATER_HEXAMER_MOLECULES).ok())
            .unwrap_or(false);
        let (best_oh_min, best_oh_max) = covalent_oh_span(best_slice.unwrap_or(&[]));
        write_geometry(seed, best_slice.unwrap_or(&[]), best);
        let (isomer_name, isomer_rmsd, isomer_reason) = if !intact {
            (
                "unassigned".to_owned(),
                "none".to_owned(),
                "dissociated monomer",
            )
        } else if reference_views.is_empty() {
            (
                "unassigned".to_owned(),
                "none".to_owned(),
                "no deposited references",
            )
        } else {
            match assign_isomer(
                outcome
                    .best_state
                    .as_ref()
                    .and_then(|state| state.as_slice())
                    .unwrap_or(&[]),
                WATER_HEXAMER_MOLECULES,
                &reference_views,
                gate,
            ) {
                Ok(matched) => {
                    let reason = if matched.name.is_some() {
                        "inside gate"
                    } else if gate.is_none() {
                        "gate unset"
                    } else {
                        "outside gate"
                    };
                    (
                        matched.name.unwrap_or_else(|| "unassigned".to_owned()),
                        matched
                            .rmsd
                            .map(|value| format!("{value:.6}"))
                            .unwrap_or_else(|| "none".to_owned()),
                        reason,
                    )
                }
                Err(MolecularCatalogPresetError::AssignmentNeedsIra) => (
                    "unassigned".to_owned(),
                    "none".to_owned(),
                    "ira feature not built",
                ),
                Err(_) => (
                    "unassigned".to_owned(),
                    "none".to_owned(),
                    "assignment failed",
                ),
            }
        };
        let per_second = if wall_s > 0.0 {
            ledger.charged() as f64 / wall_s
        } else {
            0.0
        };
        let hit = if isomer_reason == "inside gate" {
            "1"
        } else if gate.is_none() || reference_views.is_empty() {
            "unscored"
        } else {
            "0"
        };
        let first_hit_calls_text = first_hit_calls
            .map(|value| value.to_string())
            .unwrap_or_else(|| "none".to_owned());
        let first_hit_wall_text = first_hit_wall
            .map(|value| format!("{value:.6}"))
            .unwrap_or_else(|| "none".to_owned());
        let first_hit_isomer_text = first_hit_isomer.unwrap_or_else(|| "none".to_owned());
        let first_prism_calls_text = first_prism_calls
            .map(|value| value.to_string())
            .unwrap_or_else(|| "none".to_owned());
        let first_prism_wall_text = first_prism_wall
            .map(|value| format!("{value:.6}"))
            .unwrap_or_else(|| "none".to_owned());
        text.push_str(&format!(
            "seed: {seed}\nstart_monomers_intact: {start_intact}\nstart_spread_steps: {spread_steps}\nstart_oh_min_A: {start_oh_min:.6}\nstart_oh_max_A: {start_oh_max:.6}\nbest_energy: {best}\nbest_monomers_intact: {intact}\nbest_oh_min_A: {best_oh_min:.6}\nbest_oh_max_A: {best_oh_max:.6}\nisomer: {isomer_name}\nisomer_rmsd_A: {isomer_rmsd}\nisomer_gate_A: {gate_text}\nisomer_reason: {isomer_reason}\nfirst_hit_calls: {first_hit_calls_text}\nfirst_hit_wall_seconds: {first_hit_wall_text}\nfirst_hit_isomer: {first_hit_isomer_text}\nfirst_prism_calls: {first_prism_calls_text}\nfirst_prism_wall_seconds: {first_prism_wall_text}\nforce_calls: {}\nwall_seconds: {wall_s:.6}\nforce_calls_per_second: {per_second:.6}\nhops: {}\nhop_stop: {}\nbasins: {}\nconverged: {}\nquenches: {}\nhit: {hit}\n",
            ledger.charged(),
            outcome.hops,
            outcome.stop.as_ref().map_or("none", |stop| stop.code()),
            outcome.basins,
            stats.converged,
            stats.total()
        ));
        let prism_views: Vec<(&str, &[f64])> = reference_views
            .iter()
            .copied()
            .filter(|(name, _)| *name == "prism")
            .collect();
        let prism_rmsd = best_slice.and_then(|state| {
            assign_isomer(state, WATER_HEXAMER_MOLECULES, &prism_views, None)
                .ok()
                .and_then(|matched| matched.rmsd)
        });
        let prism_rmsd_text = prism_rmsd
            .map(|value| format!("{value:.6}"))
            .unwrap_or_else(|| "none".to_owned());
        let prism_delta_text = prism_energy
            .map(|reference| format!("{:.12}", best - reference))
            .unwrap_or_else(|| "none".to_owned());
        let after_wall_s = after_wall.elapsed().as_secs_f64();
        // Cold start and the search that produces the answer. Reference
        // evaluations are deposited-isomer scoring and are not in this wall.
        // The final IRA assignment is phase_after_wall and is not in it.
        // CREST's matched wall is its process wall minus the post-cap
        // ensemble optimization, which this arm does not run.
        let matched_wall_s = before_wall_s - reference_eval_s + wall_s;
        text.push_str(&format!(
            "prism_rmsd_A: {prism_rmsd_text}\nprism_delta_eV: {prism_delta_text}\nanswer_gradient: {}\nexternal_polish: {external_status}\nexternal_polish_calls: {external_calls}\nexternal_polish_wall_seconds: {external_wall:.6}\nphase_before_wall_seconds: {before_wall_s:.6}\nphase_search_seconds: {search_s:.6}\nphase_lbfgs_seconds: {lbfgs_s:.6}\nphase_lbfgs_calls: {lbfgs_calls}\nphase_answer_polish: {answer_polish}\nphase_external_setup_seconds: {setup_s:.6}\nphase_crest_check_seconds: {check_s:.6}\nphase_crest_check_calls: {check_calls}\nphase_lbfgs2_seconds: {lbfgs2_s:.6}\nphase_lbfgs2_calls: {lbfgs2_calls}\nphase_after_wall_seconds: {after_wall_s:.6}\nphase_matched_wall_seconds: {matched_wall_s:.6}\n",
            cfg.answer_gradient,
            search_s = search_phase.search_seconds,
            lbfgs_s = search_phase.polish_seconds + deferred_polish_s,
            lbfgs_calls = search_phase.polish_calls + deferred_polish_calls,
            setup_s = external_phase.setup_seconds,
            check_s = external_phase.check_seconds,
            check_calls = external_phase.check_calls,
            lbfgs2_s = external_phase.second_seconds,
            lbfgs2_calls = external_phase.second_calls,
        ));
        eprintln!(
            "seed_done: {seed} force_calls={} wall_seconds={wall_s:.6} best_energy={best}",
            ledger.charged()
        );
    }
    text
}

fn engine_settings(engine: &str) -> String {
    match engine {
        "gfn2" => format!(
            "engine_kind: {ENGINE_KIND}\nmethod: {GFN2_METHOD}\naccuracy: {GFN2_ACCURACY}\netemp_K: 300\nmaxiter: {GFN2_MAX_ITERATIONS}\ncharge: 0\nuhf: 0\nvacuum_box_A: {VACUUM_BOX}\nfull_budget: {GFN2_HEXAMER_BUDGET}\noh_wall_onset_A: {OH_WALL_ONSET_A}\noh_wall_eV_per_A2: {OH_WALL_EV_PER_A2}\n"
        ),
        "pbe" => format!(
            "engine_kind: {PBE_ENGINE_KIND}\ncode: NWChem\nbasis: {PBE_BASIS}\ntheory: {PBE_THEORY}\nxc: {PBE_XC}\ndispersion: {PBE_DISPERSION}\ncharge: {PBE_CHARGE}\nmultiplicity: {PBE_MULTIPLICITY}\ntask: {PBE_TASK}\ncell: none\nfull_budget: {PBE_HEXAMER_BUDGET}\n"
        ),
        "petmad" => format!(
            "engine_kind: {PETMAD_ENGINE_KIND}\nmodel_name: {PETMAD_MODEL_NAME}\ndevice: {PETMAD_DEVICE}\nlength_unit: angstrom\nenergy_unit: eV\nvacuum_box_A: {VACUUM_BOX}\nmodel_cutoff: unnamed, inside the model file\ncheck_consistency: 0\nuncertainty_threshold: 0\nrandom_rotation: 0\nfull_budget: {PETMAD_HEXAMER_BUDGET}\n"
        ),
        other => format!("engine_kind: {other}\n"),
    }
}

fn deposited_calculator(engine: &str) -> String {
    if std::env::var_os("ASE_PYTHON").is_none() {
        let build = std::env::var("TBLITE_BUILD").unwrap_or_else(|_| "unspecified".to_owned());
        return format!("calculator: rgpot\ntblite_build: {build}\n");
    }
    match engine {
        "gfn2" => "calculator: tblite 0.7.0 TBLite method GFN2-xTB ase 3.29.0 cell 40 A pbc false\n",
        "pbe" => "calculator: pyscf 2.14.0 RKS xc PBE basis 6-31g* grid level 3 ase 3.29.0 cell 40 A pbc false\n",
        "petmad" => "calculator: pet-mad 1.4.4 checkpoint 1.0.2 device cpu ase 3.29.0 cell 40 A pbc false\n",
        _other => "calculator: unknown\n",
    }
    .to_owned()
}

fn assign_references(
    references: &[(String, Vec<f64>)],
    views: &[(&str, &[f64])],
    gate: Option<f64>,
) -> String {
    let mut text = String::new();
    for (name, coordinates) in references {
        match assign_isomer(coordinates, WATER_HEXAMER_MOLECULES, views, gate) {
            Ok(matched) => {
                let assigned = matched.name.unwrap_or_else(|| "unassigned".to_owned());
                let rmsd = matched
                    .rmsd
                    .map(|value| format!("{value:.6}"))
                    .unwrap_or_else(|| "none".to_owned());
                text.push_str(&format!(
                    "reference_assign: {name} isomer: {assigned} isomer_rmsd_A: {rmsd}\n"
                ));
            }
            Err(error) => text.push_str(&format!(
                "reference_assign: {name} isomer: unassigned isomer_reason: {error}\n"
            )),
        }
    }
    text
}

fn evaluate_references(
    objective: &ForceObjective,
    references: &[(String, Vec<f64>)],
) -> (String, Option<f64>) {
    let mut text = String::new();
    let mut prism_energy = None;
    for (name, coordinates) in references {
        let (energy, gradient) = objective.value_and_gradient(ArrayView1::from(coordinates));
        let mut max_force: f64 = 0.0;
        let values = gradient.as_slice().unwrap_or(&[]);
        for atom in values.as_chunks::<3>().0 {
            let norm = (atom[0] * atom[0] + atom[1] * atom[1] + atom[2] * atom[2]).sqrt();
            max_force = max_force.max(norm);
        }
        if name == "prism" {
            prism_energy = Some(energy);
        }
        text.push_str(&format!(
            "reference_energy: {name} {energy:.12} max_force {max_force:.6}\n"
        ));
    }
    (text, prism_energy)
}

fn load_deposited(engine: &str, n_atoms: usize) -> Result<ForceObjective, String> {
    let ase_engine = match engine {
        "gfn2" => "tblite-gfn2",
        "pbe" => "pyscf-pbe",
        "petmad" => "pet-mad",
        other => return Err(format!("no deposited calculator for {other}")),
    };
    let symbols = (0..WATER_HEXAMER_MOLECULES)
        .flat_map(|_| ["O", "H", "H"])
        .map(str::to_owned)
        .collect();
    let mut pipe = pipe_engine::PipeEngine::start(ase_engine, symbols, None);
    let dim = 3 * n_atoms;
    Ok(ForceObjective::new(
        dim,
        move |coordinates: &[f64]| match pipe.eval(ArrayView1::from(coordinates)) {
            Some((energy, gradient)) => (energy, gradient_vector(gradient)),
            None => (f64::NAN, vec![f64::NAN; coordinates.len()]),
        },
    ))
}

fn load_engine(engine: &str, n_atoms: usize) -> Result<ForceObjective, String> {
    if std::env::var_os("ASE_PYTHON").is_some() {
        return load_deposited(engine, n_atoms);
    }
    let atomic_numbers: Vec<i32> = (0..WATER_HEXAMER_MOLECULES)
        .flat_map(|_| [8, 1, 1])
        .collect();
    match engine {
        "gfn2" => load_gfn2(&atomic_numbers, n_atoms),
        "pbe" => load_pbe(atomic_numbers, n_atoms),
        "petmad" => load_petmad(atomic_numbers, n_atoms),
        other => Err(format!("unknown engine {other}")),
    }
}

fn load_gfn2(atomic_numbers: &[i32], n_atoms: usize) -> Result<ForceObjective, String> {
    let Some(path) = engine_file("RGPOT_XTB_ENGINE", "libxtb_engine.so") else {
        return Err("libxtb_engine.so not found (RGPOT_XTB_ENGINE or ./libxtb_engine.so)".into());
    };
    let box_ = vacuum_box();
    let numbers = atomic_numbers.to_vec();
    let loaded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        RgpotObjective::xtb(&numbers, box_)
    }));
    let Ok(pot) = loaded else {
        return Err(format!("gfn2 dlopen failed for {}", path.display()));
    };
    emit_engine_manifest("xtb");
    let dim = 3 * n_atoms;
    Ok(ForceObjective::new(dim, move |coordinates: &[f64]| {
        let objective = pot.wrapper();
        let (energy, gradient) = objective.value_and_gradient(ArrayView1::from(coordinates));
        (energy, gradient_vector(gradient))
    }))
}

fn load_pbe(_atomic_numbers: Vec<i32>, _n_atoms: usize) -> Result<ForceObjective, String> {
    let library = engine_file("POTENTIAL_LIBRARY", "libnwchemc.so")
        .or_else(|| engine_file("RGPOT_NWCHEMC_ENGINE", "libnwchemc.so"));
    let config = env_file("NWCHEMC_CONFIG").or_else(|| env_file("POTENTIAL_CONFIG"));
    let library_state = match &library {
        Some(path) => format!("library present at {}", path.display()),
        None => "libnwchemc.so not found".to_owned(),
    };
    let config_state = match &config {
        Some(path) => format!("config present at {}", path.display()),
        None => "PotentialConfig bytes not found".to_owned(),
    };
    Err(format!(
        "NWChem PBE/6-31G* was not evaluated. {library_state}. {config_state}. This build of rgpot-core does not enable the profile client, and the NWChem driver binary is not the embed SDK. Settings remain basis {PBE_BASIS}, theory {PBE_THEORY}, xc {PBE_XC}, charge {PBE_CHARGE}, multiplicity {PBE_MULTIPLICITY}, task {PBE_TASK}, dispersion {PBE_DISPERSION}."
    ))
}

fn load_petmad(atomic_numbers: Vec<i32>, n_atoms: usize) -> Result<ForceObjective, String> {
    // The hexamer manifest records the potlib file name. A different
    // checkpoint is reported and still loaded.
    load_petmad_file(atomic_numbers, n_atoms, PETMAD_MODEL_NAME, false)
}

/// Checkpoint file the finite-difference check loads.
///
/// pet-mad 1.4.4 publishes this file. [`PETMAD_MODEL_NAME`] is the
/// different file named by the potlib dlopen test.
pub(crate) const PETMAD_CHECKPOINT: &str = "pet-mad-1.0.2.pt";

fn load_petmad_file(
    atomic_numbers: Vec<i32>,
    n_atoms: usize,
    cited: &str,
    require_cited_name: bool,
) -> Result<ForceObjective, String> {
    let Some(library) = engine_file("RGPOT_METATOMIC_ENGINE", "libmetatomic_engine.so") else {
        return Err(
            "libmetatomic_engine.so not found (RGPOT_METATOMIC_ENGINE or ./libmetatomic_engine.so)"
                .into(),
        );
    };
    let Some(model) = env_file("RGPOT_METATOMIC_MODEL") else {
        return Err(format!(
            "PET-MAD model not found (RGPOT_METATOMIC_MODEL). Cited file name is {cited}."
        ));
    };
    let model_name = model
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("unnamed");
    if model_name != cited {
        if require_cited_name {
            return Err(format!(
                "pet-mad model file is {model_name}; the cited name is {cited}"
            ));
        }
        eprintln!("petmad model file is {model_name}; the cited name is {cited}");
    }
    let lib = unsafe { Library::new(&library) }.map_err(|error| error.to_string())?;
    let create: Symbol<MtaCreate> =
        unsafe { lib.get(b"rgpot_mta_create\0") }.map_err(|error| error.to_string())?;
    let destroy: Symbol<MtaDestroy> =
        unsafe { lib.get(b"rgpot_mta_destroy\0") }.map_err(|error| error.to_string())?;
    let force: Symbol<MtaForce> =
        unsafe { lib.get(b"rgpot_mta_force\0") }.map_err(|error| error.to_string())?;
    let model_c =
        CString::new(model.to_string_lossy().as_bytes()).map_err(|error| error.to_string())?;
    let device = CString::new(PETMAD_DEVICE).map_err(|error| error.to_string())?;
    let unit = CString::new("angstrom").map_err(|error| error.to_string())?;
    let cfg = MtaConfig {
        model_path: model_c.as_ptr(),
        device: device.as_ptr(),
        length_unit: unit.as_ptr(),
        extensions_directory: std::ptr::null(),
        check_consistency: 0,
        uncertainty_threshold: 0.0,
        dtype_override: std::ptr::null(),
        random_rotation: 0,
        n_symmetry_rotations: 0,
        so3_probe_scatter: 0,
        torch_determinism_strict: 0,
    };
    let mut err = [0u8; 512];
    let pot = unsafe { create(&cfg, err.as_mut_ptr(), err.len()) };
    if pot.is_null() {
        return Err(format!(
            "rgpot_mta_create failed: {}",
            String::from_utf8_lossy(&err)
        ));
    }
    let force =
        unsafe { std::mem::transmute::<Symbol<MtaForce>, Symbol<'static, MtaForce>>(force) };
    let destroy =
        unsafe { std::mem::transmute::<Symbol<MtaDestroy>, Symbol<'static, MtaDestroy>>(destroy) };
    let kernel = PetKernel {
        _lib: lib,
        pot,
        force,
        destroy,
        _model: model_c,
        _device: device,
        _unit: unit,
        atomic_numbers,
        box_: vacuum_box(),
    };
    let dim = 3 * n_atoms;
    Ok(ForceObjective::new(dim, move |coordinates: &[f64]| {
        let mut forces = vec![0.0; coordinates.len()];
        let mut energy = 0.0;
        let mut variance = 0.0;
        let rc = unsafe {
            (kernel.force)(
                kernel.pot,
                (coordinates.len() / 3) as i64,
                coordinates.as_ptr(),
                kernel.atomic_numbers.as_ptr(),
                forces.as_mut_ptr(),
                &mut energy,
                &mut variance,
                kernel.box_.as_ptr(),
            )
        };
        if rc != 0 || !energy.is_finite() {
            return (f64::NAN, vec![f64::NAN; coordinates.len()]);
        }
        // The metatomic ABI returns forces. The search gradient is the
        // negative of the force, matching the NWChem profile adapter.
        let gradient = forces.iter().map(|force| -force).collect();
        let _ = variance;
        (energy, gradient)
    }))
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn petmad_published(
    atomic_numbers: &[i32],
    coordinates: &[f64],
) -> Result<(f64, Vec<f64>), String> {
    let objective = load_petmad_file(
        atomic_numbers.to_vec(),
        coordinates.len() / 3,
        PETMAD_CHECKPOINT,
        true,
    )?;
    let (energy, gradient) = objective.value_and_gradient(ArrayView1::from(coordinates));
    if !energy.is_finite() || gradient.iter().any(|component| !component.is_finite()) {
        return Err("pet-mad returned a non-finite energy or gradient".into());
    }
    Ok((energy, gradient.to_vec()))
}

fn vacuum_box() -> [f64; 9] {
    [
        VACUUM_BOX, 0.0, 0.0, 0.0, VACUUM_BOX, 0.0, 0.0, 0.0, VACUUM_BOX,
    ]
}

fn engine_file(var: &str, filename: &str) -> Option<PathBuf> {
    env_file(var).or_else(|| {
        let local = PathBuf::from(filename);
        local.is_file().then_some(local)
    })
}

fn env_file(var: &str) -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os(var)?);
    path.is_file().then_some(path)
}

fn classify_gofee(references: &[(&str, &[f64])], gate: Option<f64>) -> String {
    let Ok(dir) = std::env::var("WATER_GOFEE_DIR") else {
        return "gofee: unscored\ngofee_reason: no deposited geometries\n".to_owned();
    };
    let entries = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(error) => return format!("gofee: unscored\ngofee_reason: {error}\n"),
    };
    let mut rows = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("xyz") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Some(coordinates) = parse_xyz(&text) else {
            continue;
        };
        rows.push((path, coordinates));
    }
    if rows.is_empty() {
        return "gofee: unscored\ngofee_reason: no deposited geometries\n".to_owned();
    }
    let mut assigned = 0usize;
    let mut unassigned = 0usize;
    let mut lines = String::from("gofee: classified\n");
    for (path, coordinates) in &rows {
        match classify_geometry(coordinates, WATER_HEXAMER_MOLECULES, references, gate) {
            Ok(found) => {
                if found.name.is_some() {
                    assigned += 1;
                } else {
                    unassigned += 1;
                }
                let name = found
                    .name
                    .clone()
                    .unwrap_or_else(|| "unassigned".to_owned());
                let rmsd = found
                    .rmsd
                    .map(|value| format!("{value:.6}"))
                    .unwrap_or_else(|| "none".to_owned());
                lines.push_str(&format!(
                    "gofee_geometry: {} intact: {} isomer: {name} isomer_rmsd_A: {rmsd}\n",
                    path.display(),
                    found.intact
                ));
            }
            Err(error) => {
                unassigned += 1;
                lines.push_str(&format!(
                    "gofee_geometry: {} intact: unknown isomer: unassigned isomer_reason: {error}\n",
                    path.display()
                ));
            }
        }
    }
    lines.push_str(&format!(
        "gofee_assigned: {assigned}\ngofee_unassigned: {unassigned}\n"
    ));
    lines
}

fn load_references() -> Vec<(String, Vec<f64>)> {
    let Ok(dir) = std::env::var("WATER_ISOMER_DIR") else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for name in WATER_ISOMER_NAMES {
        let path = PathBuf::from(&dir).join(format!("{name}.xyz"));
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        if let Some(coordinates) = parse_xyz(&text) {
            if monomers_intact(&coordinates, WATER_HEXAMER_MOLECULES).unwrap_or(false) {
                found.push((name.to_owned(), coordinates));
            } else {
                eprintln!("isomer reference {name} failed the monomer check");
            }
        }
    }
    found
}

fn parse_xyz(text: &str) -> Option<Vec<f64>> {
    let mut lines = text.lines();
    let count: usize = lines.next()?.trim().parse().ok()?;
    if count != 3 * WATER_HEXAMER_MOLECULES {
        return None;
    }
    let _comment = lines.next()?;
    let mut coordinates = Vec::with_capacity(3 * count);
    for line in lines.take(count) {
        let mut fields = line.split_whitespace();
        let element = fields.next()?;
        if element != "O" && element != "H" {
            return None;
        }
        for _ in 0..3 {
            coordinates.push(fields.next()?.parse().ok()?);
        }
    }
    (coordinates.len() == 9 * WATER_HEXAMER_MOLECULES).then_some(coordinates)
}

/// Deposited isomers and the IRA gate a geometry is matched against.
#[derive(Clone, Copy)]
struct IsomerMatch<'a> {
    references: &'a [(&'a str, &'a [f64])],
    gate: Option<f64>,
}

/// What the good-Turing checkpoint reads besides the search itself.
struct WitnessRule<'a> {
    template: &'a [f64],
    isomers: IsomerMatch<'a>,
    ceiling: f64,
    require_incumbent: bool,
    wall: &'a Instant,
}

struct HitMarks {
    first_hit_calls: Option<usize>,
    first_hit_wall: Option<f64>,
    first_hit_isomer: Option<String>,
    first_prism_calls: Option<usize>,
    first_prism_wall: Option<f64>,
}

fn witnessed_good_turing<O>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    start: ArrayView1<f64>,
    seed: u64,
    rule: WitnessRule<'_>,
) -> Result<(Outcome, RelaxStats, String, bool, HitMarks), SearchError>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let WitnessRule {
        template,
        isomers: IsomerMatch {
            references: reference_views,
            gate,
        },
        ceiling,
        require_incumbent,
        wall,
    } = rule;
    let mut census = BasinCensus::new(
        sorted_oxygen_distances(template, WATER_HEXAMER_MOLECULES)
            .expect("descriptor")
            .len(),
        OXYGEN_DISTANCE_CENSUS_RADIUS_A,
    )
    .expect("census");
    let mut retired = false;
    let mut trace = String::new();
    let mut marks = HitMarks {
        first_hit_calls: None,
        first_hit_wall: None,
        first_hit_isomer: None,
        first_prism_calls: None,
        first_prism_wall: None,
    };
    let mut checkpoint = |snapshot: anneal_core::methods::cluster_hopping::ChainCheckpoint<'_>| {
        let window_calls: usize = snapshot
            .quench_boundaries()
            .iter()
            .map(|boundary| boundary.charged_calls())
            .sum();
        let mut calls = snapshot.charged().saturating_sub(window_calls);
        for boundary in snapshot.quench_boundaries() {
            calls = calls.saturating_add(boundary.charged_calls());
            if boundary.status() != QuenchStatus::Validated {
                continue;
            }
            let state = boundary.state();
            let Some(state) = state.as_slice() else {
                continue;
            };
            let Ok(descriptor) = sorted_oxygen_distances(state, WATER_HEXAMER_MOLECULES) else {
                continue;
            };
            let matched = assign_isomer(state, WATER_HEXAMER_MOLECULES, reference_views, gate).ok();
            let witness_name = matched.as_ref().and_then(|item| item.name.clone());
            let Some(witness) = witness_name.as_deref().and_then(isomer_witness) else {
                continue;
            };
            if census.observe_witness(&descriptor, Some(witness)).is_err() {
                continue;
            }
            if let Some(matched) = matched.as_ref() {
                if marks.first_hit_calls.is_none()
                    && let Some(name) = matched.name.clone()
                {
                    marks.first_hit_calls = Some(calls);
                    marks.first_hit_wall = Some(wall.elapsed().as_secs_f64());
                    marks.first_hit_isomer = Some(name);
                }
                if marks.first_prism_calls.is_none() && matched.name.as_deref() == Some("prism") {
                    marks.first_prism_calls = Some(calls);
                    marks.first_prism_wall = Some(wall.elapsed().as_secs_f64());
                }
            }
            let visits = census.total_visits();
            let singletons = census.singleton_count();
            let doubletons = census.doubleton_count();
            let mass = census
                .unseen_mass()
                .map(|value| value.to_string())
                .unwrap_or_else(|| "none".to_owned());
            let hatch = ((singletons + 1) as f64 / (visits + 1) as f64).to_string();
            let upper = leftover_esty_upper(visits, singletons, doubletons)
                .map(|value| value.to_string())
                .unwrap_or_else(|| "none".to_owned());
            let witness_label = witness_name.unwrap_or_else(|| "none".to_owned());
            trace.push_str(&format!(
                "good_turing_trace: force_calls={calls} visits={visits} unseen_mass={mass} singletons={singletons} doubletons={doubletons} hatch={hatch} esty_upper={upper} witness={witness_label} max_unseen_mass={ceiling}\n"
            ));
        }
        let mut stop = good_turing_target_stop_at(&census, ceiling);
        if stop.is_some() && require_incumbent {
            let best_state = snapshot.best_state();
            let best = best_state.as_ref().and_then(|state| state.as_slice());
            if !incumbent_inside(best, reference_views, gate) {
                stop = None;
            }
        }
        if let Some(reason) = stop {
            retired = true;
            CheckpointAction::Retire {
                reason: reason.to_owned(),
            }
        } else {
            CheckpointAction::Continue
        }
    };
    let (outcome, stats) = search_from_with_checkpoint(
        objective,
        cfg,
        ledger,
        start,
        seed,
        GOOD_TURING_CHECKPOINT_INTERVAL,
        &mut checkpoint,
    )?;
    Ok((outcome, stats, trace, retired, marks))
}

fn crest_then_library<O>(
    objective: &O,
    cfg: &Config,
    ledger: &mut Ledger,
    outcome: &mut Outcome,
    stats: &mut RelaxStats,
    seed: u64,
    isomers: IsomerMatch<'_>,
) -> (usize, f64, &'static str)
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let IsomerMatch { references, gate } = isomers;
    let kept_energy = outcome.best;
    let kept_state = outcome.best_state.clone();
    let kept_inside = incumbent_inside(
        kept_state.as_ref().and_then(|state| state.as_slice()),
        references,
        gate,
    );
    // Lowest-energy geometry already inside the gate. The call that reaches
    // CREST is outside, so this starts empty unless a caller handed in an
    // inside geometry. A usable CREST geometry that is inside is recorded
    // before the second polish, and that snapshot is what a later outside
    // point is not allowed to replace.
    let mut best_inside: Option<(f64, Array1<f64>)> = if kept_inside {
        kept_state.clone().map(|state| (kept_energy, state))
    } else {
        None
    };
    let consider_inside = |best_inside: &mut Option<(f64, Array1<f64>)>,
                           energy: f64,
                           state: &Array1<f64>,
                           inside: bool| {
        if !inside || !energy.is_finite() {
            return;
        }
        let replace = best_inside.as_ref().is_none_or(|(kept, _)| energy < *kept);
        if replace {
            *best_inside = Some((energy, state.clone()));
        }
    };
    let Some(crest) = std::env::var("CREST_BIN")
        .ok()
        .filter(|path| PathBuf::from(path).is_file())
    else {
        return (0, 0.0, "unavailable");
    };
    let Some(coordinates) = kept_state
        .as_ref()
        .and_then(|state| state.as_slice().map(|slice| slice.to_vec()))
    else {
        return (0, 0.0, "lbfgs");
    };
    let setup_started = Instant::now();
    let dir = std::env::temp_dir().join(format!("water-polish-{seed}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    if std::fs::create_dir_all(&dir).is_err() {
        return (0, 0.0, "lbfgs");
    }
    let mut phase = ExternalPhase {
        setup_seconds: setup_started.elapsed().as_secs_f64(),
        ..ExternalPhase::default()
    };
    let started = Instant::now();
    let produced = crest_extreme(&crest, &dir, &coordinates);
    let external_wall = started.elapsed().as_secs_f64();
    let _ = std::fs::remove_dir_all(&dir);
    let Some((polished, calls)) = produced else {
        remember_external_phase(phase);
        return (0, external_wall, "lbfgs");
    };
    let check_started = Instant::now();
    let spent_before_check = ledger.spent();
    ledger.grant(1);
    if !ledger.charge() {
        phase.check_seconds = check_started.elapsed().as_secs_f64();
        phase.check_calls = ledger.spent().saturating_sub(spent_before_check);
        remember_external_phase(phase);
        return (calls, external_wall, "lbfgs");
    }
    stats.check_charged += 1;
    let point = Array1::from_vec(polished);
    let (energy, gradient) = objective.value_and_gradient(point.view());
    phase.check_seconds = check_started.elapsed().as_secs_f64();
    phase.check_calls = ledger.spent().saturating_sub(spent_before_check);
    let gnorm = if gradient.iter().any(|value| !value.is_finite()) {
        f64::INFINITY
    } else {
        gradient.dot(&gradient).sqrt()
    };
    let usable = energy.is_finite()
        && point.iter().all(|value| value.is_finite())
        && monomers_intact(point.as_slice().unwrap_or(&[]), WATER_HEXAMER_MOLECULES) == Ok(true);
    if !usable {
        remember_external_phase(phase);
        return (calls, external_wall, "lbfgs");
    }
    outcome.best = energy;
    outcome.best_state = Some(point.clone());
    ledger.replace_best(energy, point.view());
    consider_inside(
        &mut best_inside,
        energy,
        &point,
        incumbent_inside(point.as_slice(), references, gate),
    );
    let status = if gnorm < cfg.answer_gradient {
        "crest"
    } else {
        let second_started = Instant::now();
        let spent_before_second = ledger.spent();
        polish_recorded_answer_until(objective, cfg, ledger, outcome, stats, |coordinates| {
            incumbent_inside(Some(coordinates), references, gate)
        });
        phase.second_seconds = second_started.elapsed().as_secs_f64();
        phase.second_calls = ledger.spent().saturating_sub(spent_before_second);
        if let Some(state) = outcome.best_state.clone() {
            consider_inside(
                &mut best_inside,
                outcome.best,
                &state,
                incumbent_inside(state.as_slice(), references, gate),
            );
        }
        "crest+lbfgs"
    };
    remember_external_phase(phase);
    if let Some((inside_energy, inside_state)) = best_inside {
        let now_inside = incumbent_inside(
            outcome
                .best_state
                .as_ref()
                .and_then(|state| state.as_slice()),
            references,
            gate,
        );
        if !now_inside || outcome.best > inside_energy {
            outcome.best = inside_energy;
            outcome.best_state = Some(inside_state.clone());
            ledger.replace_best(inside_energy, inside_state.view());
        }
    }
    (calls, external_wall, status)
}

fn crest_extreme(
    crest: &str,
    dir: &std::path::Path,
    coordinates: &[f64],
) -> Option<(Vec<f64>, usize)> {
    let mut text = String::from("18\nwater hexamer polish\n");
    for molecule in 0..WATER_HEXAMER_MOLECULES {
        for (offset, symbol) in [(0, "O"), (3, "H"), (6, "H")] {
            let base = 9 * molecule + offset;
            text.push_str(&format!(
                "{symbol} {:.10} {:.10} {:.10}\n",
                coordinates[base],
                coordinates[base + 1],
                coordinates[base + 2]
            ));
        }
    }
    std::fs::write(dir.join("start.xyz"), text).ok()?;
    let mut library = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
    if let Some(parent) = PathBuf::from(crest).parent() {
        if !library.is_empty() {
            library.push(':');
        }
        library.push_str(&parent.display().to_string());
    }
    let output = std::process::Command::new(crest)
        .args(["start.xyz", "--opt", "extreme", "-T", "1"])
        .current_dir(dir)
        .env("LD_LIBRARY_PATH", library)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let log = String::from_utf8_lossy(&output.stdout);
    let calls = log
        .lines()
        .rev()
        .find_map(|line| {
            line.trim()
                .strip_prefix("* Total number of energy+grad calls:")
                .and_then(|rest| rest.trim().parse().ok())
        })
        .unwrap_or(0);
    let polished = std::fs::read_to_string(dir.join("crestopt.xyz")).ok()?;
    parse_xyz(&polished).map(|coordinates| (coordinates, calls))
}

fn read_start_xyz(path: &str) -> Option<Vec<f64>> {
    let text = std::fs::read_to_string(path).ok()?;
    let coordinates = parse_xyz(&text)?;
    monomers_intact(&coordinates, WATER_HEXAMER_MOLECULES)
        .ok()
        .filter(|intact| *intact)?;
    Some(coordinates)
}

#[cfg(test)]
mod tests {
    use super::{
        WATER_HEXAMER_MOLECULES, parse_xyz, prepared_water_start, reference_coordinates,
        water_groups, water_species,
    };
    use anneal_core::methods::cluster_hopping::Config;

    fn xyz_roundtrip(coordinates: &[f64]) -> Vec<f64> {
        let mut text = format!("{}\nround trip\n", coordinates.len() / 3);
        for molecule in 0..WATER_HEXAMER_MOLECULES {
            for (offset, symbol) in [(0, "O"), (3, "H"), (6, "H")] {
                let base = 9 * molecule + offset;
                text.push_str(&format!(
                    "{symbol} {:.6} {:.6} {:.6}\n",
                    coordinates[base],
                    coordinates[base + 1],
                    coordinates[base + 2]
                ));
            }
        }
        parse_xyz(&text).expect("parsed xyz")
    }

    fn rough_grid() -> Vec<f64> {
        let water = [
            [0.0, 0.0, 0.0],
            [0.7572, 0.5865, 0.0],
            [-0.7572, 0.5865, 0.0],
        ];
        let mut coordinates = Vec::with_capacity(9 * WATER_HEXAMER_MOLECULES);
        for molecule in 0..WATER_HEXAMER_MOLECULES {
            let column = (molecule % 3) as f64;
            let row = (molecule / 3) as f64;
            for atom in &water {
                coordinates.extend_from_slice(&[
                    atom[0] + 2.8 * column,
                    atom[1] + 2.8 * row,
                    atom[2],
                ]);
            }
        }
        coordinates
    }

    #[test]
    fn parsed_template_prepares_like_the_builtin() {
        let builtin = reference_coordinates(WATER_HEXAMER_MOLECULES).expect("template");
        let parsed_line = xyz_roundtrip(&builtin);
        let parsed_grid = xyz_roundtrip(&rough_grid());
        let groups = water_groups(WATER_HEXAMER_MOLECULES).expect("groups");
        let species = water_species(WATER_HEXAMER_MOLECULES).expect("species");
        let cfg = Config::recommended_molecular(species, groups.clone(), 1.0);
        let mut distorted = parsed_grid.clone();
        distorted[0] += 0.1;
        for seed in [0_u64, 15] {
            let (from_builtin, steps_builtin) =
                prepared_water_start(None, &builtin, &groups, cfg.length_scale, seed);
            let (from_line, steps_line) = prepared_water_start(
                Some(&parsed_line),
                &builtin,
                &groups,
                cfg.length_scale,
                seed,
            );
            let (from_grid, steps_grid) = prepared_water_start(
                Some(&parsed_grid),
                &builtin,
                &groups,
                cfg.length_scale,
                seed,
            );
            let (from_other, _) =
                prepared_water_start(Some(&distorted), &builtin, &groups, cfg.length_scale, seed);
            assert_eq!(steps_builtin, steps_line);
            assert_eq!(steps_builtin, steps_grid);
            assert_eq!(from_builtin, from_line);
            assert_eq!(from_builtin, from_grid);
            assert_ne!(from_builtin, from_other);
        }
    }
}
