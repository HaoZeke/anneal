//! Finite-difference checks for force and gradient conversions other than
//! the rgpot eindir callbacks. Those callbacks are already compared in
//! `rgpot_force_fd`. Each check below calls the function that publishes
//! the slope, at the same scalene geometries, with the same bound.
//!
//! A missing engine library is named and skipped. A variable that names a
//! missing file is a failure. A present library that resolves nothing fails.

#![allow(clippy::duplicate_mod)]

#[allow(unused_imports)]
#[path = "../../examples/common/force_sign.rs"]
mod force_sign;

#[allow(unused_imports)]
#[path = "../../examples/common/pipe_engine.rs"]
mod pipe_engine;

#[allow(unused_imports)]
#[path = "../../examples/common/rgpot_eindir.rs"]
mod rgpot_eindir;

#[allow(dead_code, unused_imports)]
#[path = "../../examples/h2h_sc.rs"]
mod h2h_sc;

#[allow(dead_code, unused_imports)]
#[path = "../../examples/h2h_covalent.rs"]
mod h2h_covalent;

#[allow(dead_code, unused_imports)]
#[path = "../../examples/globalopt_profile.rs"]
mod globalopt_profile;

#[allow(dead_code, unused_imports)]
#[path = "../../examples/water_hexamer.rs"]
mod water_hexamer;

#[cfg(all(feature = "bank-rpc", feature = "ira"))]
#[allow(dead_code, unused_imports)]
#[path = "../../examples/water_ride_search.rs"]
mod water_ride;

#[cfg(feature = "capi")]
#[allow(dead_code, unused_imports)]
#[path = "../../examples/rgpot_minimize.rs"]
mod rgpot_minimize;

#[allow(unused_imports)]
#[path = "../../examples/common/profile_engine.rs"]
mod profile_engine;

use anneal_core::catalog::lj;
use anneal_core::catalog::molecular::{GFN2_ACCURACY, VACUUM_BOX, hartree_ev};
use force_sign::{XTB_CLI_ACCURACY, library_file, uniform_lengths};
use rgpot_eindir::OVERLAP_CALL_LIMIT_A;
use std::path::PathBuf;
use std::process::ExitCode;

const WATER_SPECIES: [i32; 3] = [8, 1, 1];
const WATER: [&[f64]; 3] = [
    &[0.20, 0.15, 0.05, 1.12, 0.28, -0.10, -0.18, 1.02, 0.22],
    &[1.40, -0.30, 0.80, 1.55, 0.62, 0.55, 0.70, -0.55, 1.45],
    &[-1.10, 2.40, -0.50, -0.20, 2.15, -0.30, -1.55, 1.70, 0.10],
];

// The CLI accuracy is 1, a hundred times the engine's 0.01, so its model
// step is wider. The first water's short bond is opened until that step
// fits inside the xtb overlap wall. The other two already do.
const PIPE_WATER: [&[f64]; 3] = [
    &[0.20, 0.15, 0.05, 1.18, 0.28, -0.10, -0.18, 1.02, 0.22],
    &[1.40, -0.30, 0.80, 1.55, 0.62, 0.55, 0.70, -0.55, 1.45],
    &[-1.10, 2.40, -0.50, -0.20, 2.15, -0.30, -1.55, 1.70, 0.10],
];

const CUH2_SPECIES: [i32; 3] = [29, 29, 1];
const CUH2: [&[f64]; 3] = [
    &[0.40, 0.20, 0.10, 2.85, 0.55, 0.30, 1.55, 1.85, 0.95],
    &[5.10, 4.20, 3.40, 7.70, 4.05, 3.90, 6.05, 5.85, 4.55],
    &[8.20, 1.10, 6.40, 10.15, 2.40, 6.10, 9.55, 1.35, 7.90],
];

const LJ: [&[f64]; 3] = [
    &[0.00, 0.00, 0.00, 1.55, 0.20, 0.05, 0.25, 1.70, 0.30],
    &[0.40, -0.20, 0.30, 2.10, 0.15, 0.10, 0.90, 1.85, 0.55],
    &[-0.30, 0.40, 1.20, 1.40, 0.10, 1.00, 0.20, 1.90, 1.70],
];

const TIP4P: [f64; 12] = [
    0.00, 0.00, 0.00, 4.20, 0.60, -0.30, 0.40, -0.25, 0.20, -0.15, 0.35, 0.50,
];

fn main() -> ExitCode {
    let mut failures = Vec::new();
    if let Err(error) = force_sign::the_step_minimizes_the_model_bound() {
        failures.push(error);
    }
    if let Err(error) = force_sign::cuh2_bound_is_valid_and_old_horner_is_invalid() {
        failures.push(error);
    }
    failures.extend(check_lj_catalog());
    failures.extend(check_tip4p_profile());
    failures.extend(check_rgpot_fresh());
    failures.extend(check_gfn2_surface());
    failures.extend(check_petmad());
    failures.extend(check_sutton_chen());
    failures.extend(check_covalent());
    failures.extend(check_quadratic());
    failures.extend(check_pipe());
    failures.extend(check_petmad_pipe());
    failures.extend(check_profile_engine());

    if failures.is_empty() {
        ExitCode::SUCCESS
    } else {
        for failure in &failures {
            eprintln!("FAIL {failure}");
        }
        ExitCode::from(1)
    }
}

fn check_points(
    backend: &str,
    geometries: &[&[f64]],
    precision_of: impl Fn(&[f64], f64) -> f64,
    overlap: Option<f64>,
    mut publish: impl FnMut(&[f64]) -> Result<(f64, Vec<f64>), String>,
) -> Vec<String> {
    let mut failures = Vec::new();
    for (index, geometry) in geometries.iter().enumerate() {
        let published = match publish(geometry) {
            Ok(published) => published,
            Err(error) => {
                failures.push(format!("{backend} geometry {index} {error}"));
                continue;
            }
        };
        let (energy, slope) = published;
        let precision = precision_of(geometry, energy);
        println!(
            "{backend} geometry {index} energy precision {precision:.6e} (reference {energy:.12})"
        );
        let (lengths, step_limits) = match uniform_lengths(geometry, overlap) {
            Ok(limits) => limits,
            Err(error) => {
                failures.push(format!("{backend} geometry {index} {error}"));
                continue;
            }
        };
        match force_sign::compare_slope(
            backend,
            index,
            geometry,
            &slope,
            energy,
            precision,
            &lengths,
            &step_limits,
            |point| publish(point).map(|(energy, _)| energy),
        ) {
            Ok(row) => println!("{row}"),
            Err(error) => failures.push(error),
        }
    }
    if failures.is_empty() && geometries.is_empty() {
        failures.push(format!("{backend}: no geometry was compared"));
    }
    failures
}

fn check_lj_catalog() -> Vec<String> {
    check_points("lj-catalog", &LJ, lj_precision, None, |coordinates| {
        let fresh = lj::fresh_evaluation(coordinates.len() / 3, coordinates)?;
        let slope: Vec<f64> = fresh.forces.into_iter().map(|force| -force).collect();
        Ok((fresh.energy, slope))
    })
}

/// Forward error of `dim` additions whose absolute total is `|E|`.
///
/// The bound is `dim * ε * |E|`, and it is never finer than one ulp of
/// the returned energy. It is the rounding of a kernel that folds one
/// contribution from each coordinate into an energy of this size.
fn coordinate_sum_precision(coordinates: &[f64], energy: f64) -> f64 {
    force_sign::summed_precision(coordinates.len(), energy.abs(), energy)
}

fn lj_precision(coordinates: &[f64], energy: f64) -> f64 {
    let n = coordinates.len() / 3;
    let mut terms = 0usize;
    let mut absolute = 0.0;
    for i in 0..n {
        for j in (i + 1)..n {
            let mut r2 = 0.0;
            for axis in 0..3 {
                let delta = coordinates[3 * i + axis] - coordinates[3 * j + axis];
                r2 += delta * delta;
            }
            if r2 > 0.0 {
                let inv2 = 1.0 / r2;
                let inv6 = inv2 * inv2 * inv2;
                let inv12 = inv6 * inv6;
                // The two addends inside `PairKind::LennardJones`.
                terms += 2;
                absolute += (4.0 * inv12).abs() + (4.0 * inv6).abs();
            }
        }
    }
    force_sign::summed_precision(terms, absolute, energy)
}

fn check_tip4p_profile() -> Vec<String> {
    let geometry = TIP4P.as_slice();
    let globalopt_profile::Tip4pPublished {
        energy,
        gradient: slope,
        lengths,
        step_limits,
        terms,
        absolute,
    } = match globalopt_profile::tip4p_published(geometry) {
        Ok(published) => published,
        Err(error) => return vec![error],
    };
    let precision = force_sign::summed_precision(terms, absolute, energy);
    println!(
        "tip4p-profile geometry 0 energy precision {precision:.6e} (forward error of {terms} terms, absolute sum {absolute:.6e}, energy {energy:.12})"
    );
    match force_sign::compare_slope(
        "tip4p-profile",
        0,
        geometry,
        &slope,
        energy,
        precision,
        &lengths,
        &step_limits,
        |point| Ok(globalopt_profile::tip4p_energy_at(point)),
    ) {
        Ok(row) => {
            println!("{row}");
            Vec::new()
        }
        Err(error) => vec![error],
    }
}

fn vacuum_box() -> [f64; 9] {
    [
        VACUUM_BOX, 0.0, 0.0, 0.0, VACUUM_BOX, 0.0, 0.0, 0.0, VACUUM_BOX,
    ]
}

fn check_rgpot_fresh() -> Vec<String> {
    let mut failures = Vec::new();
    let box_ = vacuum_box();
    let precision = force_sign::scc_precision(GFN2_ACCURACY, hartree_ev());
    println!(
        "xtb fresh energy precision {precision:.6e} eV from scfconv {:.1e} * accuracy {GFN2_ACCURACY} * hartree {}",
        force_sign::XTB_SCF_ENERGY_CHANGE_PER_ACCURACY,
        hartree_ev()
    );
    match library_file("RGPOT_XTB_ENGINE", "libxtb_engine.so") {
        Ok(None) => println!(
            "xtb-fresh: skipped, libxtb_engine.so is absent (RGPOT_XTB_ENGINE or ./libxtb_engine.so)"
        ),
        Ok(Some(path)) => {
            println!("xtb-fresh library {}", path.display());
            let mut pot = rgpot_eindir::RgpotObjective::xtb(&WATER_SPECIES, box_);
            failures.extend(check_points(
                "xtb-fresh",
                &WATER,
                |_, _| precision,
                Some(OVERLAP_CALL_LIMIT_A),
                |coordinates| {
                    pot.restart();
                    let fresh = pot.fresh_evaluation(coordinates)?;
                    let slope: Vec<f64> = fresh.forces.into_iter().map(|force| -force).collect();
                    Ok((fresh.energy, slope))
                },
            ));
        }
        Err(error) => failures.push(error),
    }
    match library_file("RGPOT_CUH2_LIBRARY", "librgpot_cuh2.so") {
        Ok(None) => println!(
            "cuh2-fresh: skipped, librgpot_cuh2.so is absent (RGPOT_CUH2_LIBRARY or ./librgpot_cuh2.so)"
        ),
        Ok(Some(path)) => {
            println!("cuh2-fresh library {}", path.display());
            let mut pot = rgpot_eindir::RgpotObjective::cuh2(&CUH2_SPECIES, box_);
            failures.extend(check_points(
                "cuh2-fresh",
                &CUH2,
                |coordinates, energy| {
                    let precision = force_sign::cuh2_precision(&CUH2_SPECIES, coordinates, energy);
                    if let Err(error) = force_sign::cuh2_verify_energy(
                        &CUH2_SPECIES,
                        coordinates,
                        energy,
                        precision,
                    ) {
                        panic!("cuh2-fresh: {error}");
                    }
                    precision
                },
                None,
                |coordinates| {
                    pot.restart();
                    let fresh = pot.fresh_evaluation(coordinates)?;
                    let slope: Vec<f64> = fresh.forces.into_iter().map(|force| -force).collect();
                    Ok((fresh.energy, slope))
                },
            ));
        }
        Err(error) => failures.push(error),
    }
    failures
}

fn check_gfn2_surface() -> Vec<String> {
    #[cfg(all(feature = "bank-rpc", feature = "ira"))]
    {
        let precision = force_sign::scc_precision(GFN2_ACCURACY, hartree_ev());
        match library_file("RGPOT_XTB_ENGINE", "libxtb_engine.so") {
            Ok(None) => {
                println!(
                    "gfn2-surface: skipped, libxtb_engine.so is absent (RGPOT_XTB_ENGINE or ./libxtb_engine.so)"
                );
                Vec::new()
            }
            Ok(Some(path)) => {
                println!("gfn2-surface library {}", path.display());
                check_points(
                    "gfn2-surface",
                    &WATER,
                    |_, _| precision,
                    Some(OVERLAP_CALL_LIMIT_A),
                    |coordinates| {
                        let (energy, slope) =
                            water_ride::gfn2_surface_published(&WATER_SPECIES, coordinates)?;
                        Ok((energy, slope))
                    },
                )
            }
            Err(error) => vec![error],
        }
    }
    #[cfg(not(all(feature = "bank-rpc", feature = "ira")))]
    {
        match library_file("RGPOT_XTB_ENGINE", "libxtb_engine.so") {
            Ok(None) => {
                println!(
                    "gfn2-surface: skipped, WaterSurface needs bank-rpc and ira, and libxtb_engine.so is absent"
                );
                Vec::new()
            }
            Ok(Some(path)) => {
                println!(
                    "gfn2-surface: skipped, {} is present but this build has no bank-rpc and ira",
                    path.display()
                );
                Vec::new()
            }
            Err(error) => vec![error],
        }
    }
}

fn check_petmad() -> Vec<String> {
    match library_file("RGPOT_METATOMIC_ENGINE", "libmetatomic_engine.so") {
        Ok(None) => {
            println!(
                "petmad: skipped, libmetatomic_engine.so is absent (RGPOT_METATOMIC_ENGINE or ./libmetatomic_engine.so)"
            );
            Vec::new()
        }
        Ok(Some(path)) => {
            println!("petmad library {}", path.display());
            check_points(
                "petmad",
                &WATER,
                |_, energy| metatomic_precision(energy),
                None,
                |coordinates| water_hexamer::petmad_published(&WATER_SPECIES, coordinates),
            )
        }
        Err(error) => vec![error],
    }
}

fn named_library_missing(variables: &[&str]) -> Result<bool, Vec<String>> {
    let mut missing = Vec::new();
    let mut present = false;
    for variable in variables {
        if let Some(raw) = std::env::var_os(variable)
            && !raw.is_empty()
        {
            let path = PathBuf::from(&raw);
            if path.is_file() {
                present = true;
            } else {
                missing.push(format!("{variable}={}", path.display()));
            }
        }
    }
    if present {
        return Ok(false);
    }
    if missing.is_empty() {
        Ok(true)
    } else {
        Err(missing.into_iter().collect())
    }
}

fn check_sutton_chen() -> Vec<String> {
    let local = [
        "librgpot.so",
        "./librgpot.so",
        "librgpot.dylib",
        "./librgpot.dylib",
    ]
    .iter()
    .any(|name| PathBuf::from(name).is_file());
    match h2h_sc::sutton_chen_published(WATER[0]) {
        Ok(_) => check_points(
            "sutton-chen",
            &WATER,
            coordinate_sum_precision,
            None,
            h2h_sc::sutton_chen_published,
        ),
        Err(error) => {
            match named_library_missing(&["RGPOT_SC_LIB", "RGPOT_LIBRARY", "RGPOT_RGPOT_ENGINE"]) {
                Ok(true) if !local => {
                    println!(
                        "sutton-chen: skipped, librgpot.so is absent (RGPOT_SC_LIB, RGPOT_LIBRARY, RGPOT_RGPOT_ENGINE, or ./librgpot.so). {error}"
                    );
                    Vec::new()
                }
                Ok(_) => vec![format!("sutton-chen library is present but {error}")],
                Err(missing) => vec![format!(
                    "sutton-chen: {} and no loadable librgpot.so ({error})",
                    missing.join(", ")
                )],
            }
        }
    }
}

fn check_covalent() -> Vec<String> {
    let path = match library_file("RGPOT_COVALENT_LIB", "librgpot_covalent.so") {
        Ok(Some(path)) => path,
        Ok(None) => {
            let fallback = PathBuf::from("/work/covalent-h2h/lib/librgpot_covalent.so");
            if fallback.is_file() {
                fallback
            } else {
                println!(
                    "covalent: skipped, librgpot_covalent.so is absent (RGPOT_COVALENT_LIB, ./librgpot_covalent.so, or /work/covalent-h2h/lib/librgpot_covalent.so)"
                );
                return Vec::new();
            }
        }
        Err(error) => return vec![error],
    };
    println!("covalent library {}", path.display());
    let path = path.to_string_lossy().into_owned();
    check_points(
        "covalent",
        &WATER,
        coordinate_sum_precision,
        None,
        |coordinates| h2h_covalent::covalent_published(&path, coordinates),
    )
}

fn check_quadratic() -> Vec<String> {
    #[cfg(feature = "capi")]
    {
        check_points(
            "quadratic-rgpot",
            &WATER,
            |_, energy| force_sign::unit_in_the_last_place(energy),
            None,
            |coordinates| Ok(rgpot_minimize::quadratic_published(coordinates)),
        )
    }
    #[cfg(not(feature = "capi"))]
    {
        println!("quadratic-rgpot: skipped, this build has no capi feature");
        Vec::new()
    }
}

fn xtb_executable() -> Result<Option<PathBuf>, String> {
    if let Some(raw) = std::env::var_os("XTB_EXE")
        && !raw.is_empty()
    {
        let path = PathBuf::from(&raw);
        if path.is_file() {
            return Ok(Some(path));
        }
        return Err(format!(
            "XTB_EXE names {} which is not a file",
            path.display()
        ));
    }
    if let Some(path) = std::env::var_os("PATH") {
        for directory in std::env::split_paths(&path) {
            let candidate = directory.join("xtb");
            if candidate.is_file() {
                return Ok(Some(candidate));
            }
        }
    }
    Ok(None)
}

fn check_pipe() -> Vec<String> {
    let engine = std::env::var("ASE_ENGINE").ok();
    if let Some(engine) = engine.as_deref()
        && engine != "xtb-cli"
    {
        return vec![format!(
            "pipe: ASE_ENGINE={engine} is set, and this check has no cited energy precision for that engine"
        )];
    }
    let executable = match xtb_executable() {
        Ok(Some(path)) => path,
        Ok(None) => {
            if engine.as_deref() == Some("xtb-cli") {
                return vec!["pipe: ASE_ENGINE=xtb-cli but the xtb executable is absent".into()];
            }
            println!(
                "pipe: skipped, the xtb executable is absent (XTB_EXE or PATH) and ASE_ENGINE is unset"
            );
            return Vec::new();
        }
        Err(error) => return vec![error],
    };
    println!("pipe xtb {}", executable.display());
    let precision = force_sign::scc_precision(XTB_CLI_ACCURACY, hartree_ev());
    println!(
        "pipe energy precision {precision:.6e} eV from scfconv {:.1e} * xtb --acc default {XTB_CLI_ACCURACY} * hartree {}",
        force_sign::XTB_SCF_ENERGY_CHANGE_PER_ACCURACY,
        hartree_ev()
    );
    let symbols = vec!["O".to_string(), "H".to_string(), "H".to_string()];
    let mut pipe = pipe_engine::PipeEngine::start("xtb-cli", symbols, None);
    check_points(
        "pipe-xtb",
        &PIPE_WATER,
        |_, _| precision,
        Some(OVERLAP_CALL_LIMIT_A),
        |coordinates| {
            let point = ndarray::ArrayView1::from(coordinates);
            let (energy, gradient) = pipe
                .eval(point)
                .ok_or_else(|| "the ASE helper returned no energy".to_string())?;
            Ok((energy, gradient.to_vec()))
        },
    )
}

fn petmad_python() -> Result<Option<String>, String> {
    let python = std::env::var("ASE_PYTHON").unwrap_or_else(|_| "python3".into());
    let mut command = std::process::Command::new(&python);
    command.args(["-c", "import pet_mad, ase"]);
    match command.status() {
        Ok(status) if status.success() => Ok(Some(python)),
        Ok(_) if std::env::var_os("ASE_PYTHON").is_some() => {
            Err(format!("ASE_PYTHON={python} cannot import pet_mad and ase"))
        }
        Ok(_) => Ok(None),
        Err(error) => Err(format!("could not run {python} to import pet_mad: {error}")),
    }
}

/// One float32 rounding of the returned energy.
///
/// The check loads `pet-mad-1.0.2.pt`, the cited checkpoint. pet-mad
/// 1.4.4 evaluates that file in float32. `f32::EPSILON` is the unit
/// roundoff of that value, so the absolute precision is `ε * |E|`.
fn petmad_precision(energy: f64) -> f64 {
    f64::from(f32::EPSILON) * energy.abs()
}

/// Float32 unit roundoff when the returned energy is an f32 value.
///
/// PET-MAD v1.0.2 exports `dtype = float32`. An energy that survives a
/// round trip through f32 was produced at that precision, so the bound
/// uses `f32::EPSILON * |E|`. A value that is not an f32 keeps one ulp.
fn metatomic_precision(energy: f64) -> f64 {
    if f64::from(energy as f32) == energy {
        petmad_precision(energy)
    } else {
        force_sign::unit_in_the_last_place(energy)
    }
}

fn check_petmad_pipe() -> Vec<String> {
    match petmad_python() {
        Ok(None) => {
            println!(
                "pipe-petmad: skipped, python3 cannot import pet_mad (pip pet-mad==1.4.4). Set ASE_PYTHON to an interpreter that can"
            );
            Vec::new()
        }
        Err(error) => vec![error],
        Ok(Some(python)) => {
            println!("pipe-petmad python {python}");
            let symbols = vec!["O".to_string(), "H".to_string(), "H".to_string()];
            let mut pipe = pipe_engine::PipeEngine::start("pet-mad", symbols, None);
            check_points(
                "pipe-petmad",
                &WATER,
                |_, energy| petmad_precision(energy),
                None,
                |coordinates| {
                    let point = ndarray::ArrayView1::from(coordinates);
                    let (energy, gradient) = pipe
                        .eval(point)
                        .ok_or_else(|| "the PET-MAD helper returned no energy".to_string())?;
                    Ok((energy, gradient.to_vec()))
                },
            )
        }
    }
}

fn profile_libraries() -> (Vec<(String, PathBuf)>, Vec<String>) {
    let mut found = Vec::new();
    let mut missing = Vec::new();
    let mut seen = Vec::new();
    for (variable, prefix) in [
        ("POTENTIAL_LIBRARY", ""),
        ("RGPOT_NWCHEMC_ENGINE", "nwchemc"),
        ("NWCHEMC_LIBRARY", "nwchemc"),
        ("RGPOT_CPMDC_ENGINE", "cpmdc"),
        ("CPMDC_LIBRARY", "cpmdc"),
    ] {
        if let Some(raw) = std::env::var_os(variable)
            && !raw.is_empty()
        {
            let path = PathBuf::from(&raw);
            if path.is_file() {
                let prefix = if prefix.is_empty() {
                    profile_prefix(&path)
                } else {
                    prefix.to_string()
                };
                if !seen.contains(&prefix) {
                    seen.push(prefix.clone());
                    found.push((prefix, path));
                }
            } else {
                missing.push(format!("{variable}={}", path.display()));
            }
        }
    }
    for (file_name, prefix) in [("libnwchemc.so", "nwchemc"), ("libcpmdc.so", "cpmdc")] {
        let path = PathBuf::from(file_name);
        if path.is_file() && !seen.iter().any(|name| name == prefix) {
            seen.push(prefix.to_string());
            found.push((prefix.to_string(), path));
        }
    }
    (found, missing)
}

fn profile_prefix(path: &std::path::Path) -> String {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("");
    if name.contains("cpmd") {
        "cpmdc".to_string()
    } else {
        "nwchemc".to_string()
    }
}

fn check_profile_config_precedence() -> Vec<String> {
    let mut failures = Vec::new();
    let check_case = |label: &str,
                      prefix: &str,
                      vars: &[(&str, &str)],
                      expected: Option<&str>,
                      failures: &mut Vec<String>| {
        let result = profile_engine::resolve_config_path(prefix, |name| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_string())
        });
        match (expected, result) {
            (Some(want), Ok(got)) if got == want => {}
            (Some(want), Ok(got)) => {
                failures.push(format!(
                    "profile-config {label}: expected {want}, got {got}"
                ));
            }
            (Some(want), Err(error)) => {
                failures.push(format!(
                    "profile-config {label}: expected {want}, got error: {error}"
                ));
            }
            (None, Ok(got)) => {
                failures.push(format!("profile-config {label}: expected error, got {got}"));
            }
            (None, Err(error)) => {
                let engine_var = format!("{}_CONFIG", prefix.to_ascii_uppercase());
                if !error.contains(&engine_var) || !error.contains("POTENTIAL_CONFIG") {
                    failures.push(format!(
                        "profile-config {label}: error '{error}' must name {engine_var} and POTENTIAL_CONFIG"
                    ));
                }
            }
        }
    };
    check_case(
        "cpmdc-beats-generic",
        "cpmdc",
        &[
            ("POTENTIAL_CONFIG", "/ambient/generic.bin"),
            ("CPMDC_CONFIG", "/generated/cpmd.bin"),
        ],
        Some("/generated/cpmd.bin"),
        &mut failures,
    );
    check_case(
        "nwchemc-beats-generic",
        "nwchemc",
        &[
            ("POTENTIAL_CONFIG", "/ambient/generic.bin"),
            ("NWCHEMC_CONFIG", "/generated/nwchem.bin"),
        ],
        Some("/generated/nwchem.bin"),
        &mut failures,
    );
    check_case(
        "generic-fallback",
        "cpmdc",
        &[("POTENTIAL_CONFIG", "/ambient/generic.bin")],
        Some("/ambient/generic.bin"),
        &mut failures,
    );
    check_case(
        "empty-engine-falls-back",
        "cpmdc",
        &[
            ("CPMDC_CONFIG", ""),
            ("POTENTIAL_CONFIG", "/ambient/generic.bin"),
        ],
        Some("/ambient/generic.bin"),
        &mut failures,
    );
    check_case("both-missing", "nwchemc", &[], None, &mut failures);
    check_case(
        "both-empty",
        "nwchemc",
        &[("NWCHEMC_CONFIG", ""), ("POTENTIAL_CONFIG", "")],
        None,
        &mut failures,
    );
    failures
}

fn check_profile_engine() -> Vec<String> {
    let mut failures = check_profile_config_precedence();
    failures.extend(check_cpmd_energy_precision());
    let (libraries, missing) = profile_libraries();
    #[cfg(feature = "profile")]
    {
        failures.extend(check_profile_negation());
        for gap in &missing {
            failures.push(format!(
                "profile-engine: {gap} is not a file, and the named library was not evaluated"
            ));
        }
        if libraries.is_empty() && missing.is_empty() {
            println!(
                "profile-engine: skipped, libnwchemc.so and libcpmdc.so are absent (POTENTIAL_LIBRARY, RGPOT_NWCHEMC_ENGINE, RGPOT_CPMDC_ENGINE, or ./libnwchemc.so). NWChem and CPMD are not on this machine, so the live session was not evaluated"
            );
        }
        for (prefix, path) in &libraries {
            match prefix.as_str() {
                "cpmdc" => failures.extend(check_cpmd_session(path)),
                "nwchemc" => failures.extend(check_nwchem_session(path)),
                _ => failures.push(format!(
                    "profile-engine: {prefix} library {} is present but this test has no live session runner",
                    path.display()
                )),
            }
        }
        failures
    }
    #[cfg(not(feature = "profile"))]
    {
        // The profile module runs capnpc. A library that is present still
        // has to be named rather than ignored.
        if libraries.is_empty() && missing.is_empty() {
            println!(
                "profile-engine: skipped, libnwchemc.so and libcpmdc.so are absent (POTENTIAL_LIBRARY, RGPOT_NWCHEMC_ENGINE, RGPOT_CPMDC_ENGINE, or ./libnwchemc.so), and this build has no profile feature (it needs capnpc)"
            );
            failures
        } else {
            failures.extend(
                missing
                    .iter()
                    .map(|gap| format!("profile-engine: {gap} is not a file")),
            );
            for (prefix, path) in &libraries {
                failures.push(format!(
                    "profile-engine: {prefix} library {} is present, but this build has no profile feature (it needs capnpc)",
                    path.display()
                ));
            }
            failures
        }
    }
}

/// `CONVERGENCE ORBITALS` (`tolog`) on the CPMD water deck, in atomic units.
///
/// Per the CPMD Manual (CPMD Consortium, *CPMD Manual*, Version 4.3,
/// Section `&CPMD`, keyword `CONVERGENCE ORBITALS`), the first argument
/// `tolog` (default `1.0e-5`) is the convergence criterion on the largest
/// wavefunction (orbital) gradient element `GNMAX = max |dE/dc|` in atomic
/// units, not a total-energy tolerance in Hartree. The optional second
/// argument (`DELE`, total-energy change in Hartree) is not exposed by
/// `rgpot`'s `CPMDCpmdSection::set_convergence_orbitals`.
///
/// Because the Kohn-Sham energy is variational at converged orbitals, a
/// residual orbital gradient `g` shifts the energy quadratically as
/// `(1/2) g^T H^{-1} g` via the unknown electronic Hessian `H`; `tolog`
/// therefore cannot be converted into a Hartree energy uncertainty without
/// spectral information that the profile interface does not provide. The
/// orbital threshold is kept tight (`1.0e-7` a.u.) so wavefunctions are
/// well converged, while the energy-precision term uses only the floating-
/// point floor (`cpmd_energy_precision`).
const CPMD_ORBITAL_GRADIENT_THRESHOLD: f64 = 1.0e-7;

/// Energy precision floor for the CPMD finite-difference check.
///
/// Drops any `CONVERGENCE ORBITALS` Hartree term because `CONVERGENCE
/// ORBITALS` bounds the orbital gradient `GNMAX` (a.u.), not the total
/// energy (see [`CPMD_ORBITAL_GRADIENT_THRESHOLD`]).
fn cpmd_energy_precision(energy: f64) -> f64 {
    force_sign::unit_in_the_last_place(energy)
}

fn check_cpmd_energy_precision() -> Vec<String> {
    let mut failures = Vec::new();
    let sample_energy_ev = -467.746;
    let precision = cpmd_energy_precision(sample_energy_ev);
    let ulp = force_sign::unit_in_the_last_place(sample_energy_ev);
    let bogus_hartree_term = CPMD_ORBITAL_GRADIENT_THRESHOLD * hartree_ev();
    if precision != ulp {
        failures.push(format!(
            "cpmd-energy-precision: expected one ulp ({ulp:.3e}), got {precision:.3e}"
        ));
    }
    if !precision.is_finite() || precision >= bogus_hartree_term {
        failures.push(format!(
            "cpmd-energy-precision: {precision:.3e} must not include the orbital-gradient threshold {bogus_hartree_term:.3e}"
        ));
    }
    failures
}

#[cfg(feature = "profile")]
/// DFT `convergence energy` on the water deck, in Hartree.
///
/// NWChem 7.3 `dft_rdinput` stores an unset `dft:e_conv` as 1e-6
/// Hartree. The deck sets that value. The step and the noise term are
/// that threshold.
const NWCHEM_ENERGY_THRESHOLD_HARTREE: f64 = 1.0e-6;

#[cfg(feature = "profile")]
/// Water in the yz plane, with the hydrogens mirrored in y.
///
/// The three x slopes and the oxygen y slope are zero. A component
/// is counted only when the derived bound is smaller than the slope,
/// so those four stay uncounted.
const CPMD_WATER: [f64; 9] = [
    0.0, 0.0, 0.1173, 0.0, 0.7572, -0.4692, 0.0, -0.7572, -0.4692,
];

#[cfg(feature = "profile")]
const CPMD_BOX: [f64; 9] = [10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0];

#[cfg(feature = "profile")]
fn hartree_threshold(threshold_ha: f64, energy: f64) -> f64 {
    (threshold_ha * hartree_ev()).max(force_sign::unit_in_the_last_place(energy))
}

#[cfg(feature = "profile")]
fn cpmd_water_config(pseudo_dir: &std::path::Path) -> Result<Vec<u8>, String> {
    use rgpot_core::Potentials_capnp::potential_config;
    let mut message = capnp20::message::Builder::new_default();
    {
        let config = message.init_root::<potential_config::Builder>();
        let mut params = config.init_cpmd();
        params.set_functional("BLYP");
        params.set_cut_off_ry(50.0);
        params.set_charge(0);
        params.set_multiplicity(1);
        params.set_task("gradient");
        let mut sections = params.reborrow().init_input_sections(4);
        {
            let section = sections.reborrow().get(0);
            let mut cpmd = section.init_cpmd();
            cpmd.set_optimize_wavefunction(true);
            cpmd.set_convergence_orbitals(CPMD_ORBITAL_GRADIENT_THRESHOLD);
            cpmd.set_max_step(40);
            cpmd.set_center_molecule_off(true);
        }
        {
            let section = sections.reborrow().get(1);
            let mut dft = section.init_dft();
            dft.set_functional("BLYP");
            dft.set_lsd(false);
            dft.set_old_code(true);
        }
        {
            let section = sections.reborrow().get(2);
            let mut system = section.init_system();
            system.set_symmetry(0);
            system.set_angstrom(true);
            system.set_cut_off_ry(50.0);
            let mut cell = system.reborrow().init_cell(6);
            for (index, value) in [10.0, 1.0, 1.0, 0.0, 0.0, 0.0].iter().enumerate() {
                cell.set(index as u32, *value);
            }
            system.set_poisson_solver("HOCKNEY");
        }
        {
            let section = sections.reborrow().get(3);
            let mut atoms = section.init_atoms();
            let mut pseudopotentials = atoms.reborrow().init_pseudopotentials(2);
            let oxygen = pseudo_dir.join("O_MT_BLYP.psp");
            let hydrogen = pseudo_dir.join("H_CVB_BLYP.psp");
            let oxygen = oxygen
                .to_str()
                .ok_or_else(|| "the oxygen pseudopotential path is not utf-8".to_string())?;
            let hydrogen = hydrogen
                .to_str()
                .ok_or_else(|| "the hydrogen pseudopotential path is not utf-8".to_string())?;
            {
                let mut entry = pseudopotentials.reborrow().get(0);
                entry.set_element("O");
                entry.set_path(oxygen);
                entry.set_lmax(1);
            }
            {
                let mut entry = pseudopotentials.reborrow().get(1);
                entry.set_element("H");
                entry.set_path(hydrogen);
                entry.set_lmax(0);
            }
        }
    }
    let mut bytes = Vec::new();
    capnp20::serialize::write_message(&mut bytes, &message)
        .map_err(|error| format!("could not write the CPMD config: {error}"))?;
    Ok(bytes)
}

#[cfg(feature = "profile")]
fn check_cpmd_session(library: &std::path::Path) -> Vec<String> {
    let pseudo_dir = match std::env::var("CPMDC_PSEUDO_DIR") {
        Ok(dir) if std::path::Path::new(&dir).is_dir() => std::path::PathBuf::from(dir),
        _ => {
            return vec![
                "profile-engine: libcpmdc.so is present but CPMDC_PSEUDO_DIR is not a directory"
                    .into(),
            ];
        }
    };
    let bytes = match cpmd_water_config(&pseudo_dir) {
        Ok(bytes) => bytes,
        Err(error) => return vec![error],
    };
    let config = match tempfile::NamedTempFile::new() {
        Ok(file) => file,
        Err(error) => return vec![format!("could not create the CPMD config file: {error}")],
    };
    if let Err(error) = std::fs::write(config.path(), &bytes) {
        return vec![format!("could not write the CPMD config: {error}")];
    }
    // SAFETY: the process is single threaded here. The profile loader
    // reads these variables once, when the session is created.
    unsafe {
        std::env::set_var("POTENTIAL_LIBRARY", library);
        std::env::set_var("CPMDC_CONFIG", config.path());
    }
    let mut engine = profile_engine::ProfileEngine::load("cpmdc", vec![8, 1, 1], Some(CPMD_BOX));
    check_points(
        "cpmd",
        &[&CPMD_WATER],
        |_, energy| cpmd_energy_precision(energy),
        None,
        |coordinates| {
            let point = ndarray::ArrayView1::from(coordinates);
            let (energy, gradient) = engine
                .eval(point)
                .ok_or_else(|| "the CPMD session returned no energy".to_string())?;
            Ok((energy, gradient.to_vec()))
        },
    )
}

#[cfg(feature = "profile")]
fn nwchem_water_config(nwchem_top: &str, scratch: &std::path::Path) -> Result<Vec<u8>, String> {
    use rgpot_core::Potentials_capnp::n_w_chem_input_stanza;
    use rgpot_core::Potentials_capnp::potential_config;
    let block = format!(
        "dft\n  xc b3lyp\n  direct\n  convergence energy {NWCHEM_ENERGY_THRESHOLD_HARTREE:.0e}\n  iterations 40\nend\n"
    );
    let scratch = scratch
        .to_str()
        .ok_or_else(|| "the NWChem scratch path is not utf-8".to_string())?;
    let mut message = capnp20::message::Builder::new_default();
    {
        let config = message.init_root::<potential_config::Builder>();
        let mut params = config.init_nwchem();
        params.set_basis("sto-3g");
        params.set_theory("dft");
        params.set_scf_type("rhf");
        params.set_charge(0);
        params.set_multiplicity(1);
        params.set_task("gradient");
        params.set_memory_mb(400);
        params.set_nwchem_root(nwchem_top);
        params.set_scratch_dir(scratch);
        params.set_permanent_dir(scratch);
        {
            let mut stanzas = params.reborrow().init_input_stanzas(1);
            let mut stanza = stanzas.reborrow().get(0);
            stanza.set_kind(n_w_chem_input_stanza::Kind::Dft);
            let mut dft = stanza.reborrow().init_dft();
            dft.set_xc("b3lyp");
            dft.set_direct(true);
            dft.set_iterations(40);
            dft.set_energy_conv(NWCHEM_ENERGY_THRESHOLD_HARTREE);
        }
        let mut blocks = params.reborrow().init_input_blocks(1);
        blocks.set(0, block.as_str());
    }
    let mut bytes = Vec::new();
    capnp20::serialize::write_message(&mut bytes, &message)
        .map_err(|error| format!("could not write the NWChem config: {error}"))?;
    Ok(bytes)
}

#[cfg(feature = "profile")]
fn check_nwchem_session(library: &std::path::Path) -> Vec<String> {
    let nwchem_top = match std::env::var("NWCHEM_TOP") {
        Ok(dir)
            if std::path::Path::new(&dir)
                .join("src/basis/libraries")
                .is_dir() =>
        {
            dir
        }
        _ => {
            return vec![
                "profile-engine: libnwchemc.so is present but NWCHEM_TOP does not contain src/basis/libraries"
                    .into(),
            ];
        }
    };
    let scratch = match tempfile::tempdir() {
        Ok(dir) => dir,
        Err(error) => {
            return vec![format!(
                "could not create the NWChem scratch directory: {error}"
            )];
        }
    };
    let bytes = match nwchem_water_config(&nwchem_top, scratch.path()) {
        Ok(bytes) => bytes,
        Err(error) => return vec![error],
    };
    let config = match tempfile::NamedTempFile::new() {
        Ok(file) => file,
        Err(error) => return vec![format!("could not create the NWChem config file: {error}")],
    };
    if let Err(error) = std::fs::write(config.path(), &bytes) {
        return vec![format!("could not write the NWChem config: {error}")];
    }
    // SAFETY: the process is single threaded here. The profile loader
    // reads these variables once, when the session is created.
    unsafe {
        std::env::set_var("POTENTIAL_LIBRARY", library);
        std::env::set_var("NWCHEMC_CONFIG", config.path());
    }
    let mut engine = profile_engine::ProfileEngine::load("nwchemc", vec![8, 1, 1], None);
    check_points(
        "nwchem",
        &[&CPMD_WATER],
        |_, energy| hartree_threshold(NWCHEM_ENERGY_THRESHOLD_HARTREE, energy),
        None,
        |coordinates| {
            let point = ndarray::ArrayView1::from(coordinates);
            let (energy, gradient) = engine
                .eval(point)
                .ok_or_else(|| "the NWChem session returned no energy".to_string())?;
            Ok((energy, gradient.to_vec()))
        },
    )
}

#[cfg(feature = "profile")]
fn check_profile_negation() -> Vec<String> {
    let geometry = WATER[0];
    let energy = geometry.iter().map(|value| value * value).sum();
    let forces: Vec<f64> = geometry.iter().map(|value| -2.0 * value).collect();
    let (published, slope) =
        profile_engine::optimizer_value_gradient(rgpot_core::profile::ProfileEvaluation {
            energy,
            forces,
        });
    let slope = slope.as_slice().unwrap();
    if published != energy {
        return vec!["profile-negation changed the energy".into()];
    }
    let precision = force_sign::unit_in_the_last_place(energy);
    println!("profile-negation energy precision {precision:.6e} (one ulp of {energy:.12})");
    let (lengths, step_limits) = match uniform_lengths(geometry, None) {
        Ok(limits) => limits,
        Err(error) => return vec![error],
    };
    match force_sign::compare_slope(
        "profile-negation",
        0,
        geometry,
        slope,
        energy,
        precision,
        &lengths,
        &step_limits,
        |point| Ok(point.iter().map(|value| value * value).sum()),
    ) {
        Ok(row) => {
            println!("{row}");
            Vec::new()
        }
        Err(error) => vec![error],
    }
}
