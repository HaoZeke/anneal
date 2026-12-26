//! Build an eindir objective from an rgpot potential.
//!
//! Anneal does not evaluate XTB or CuH2. rgpot owns the kernel; eindir
//! owns the objective surface; this file only constructs the IS-A handle
//! the search already knows how to take.
//!
//! Sign convention at the engine boundary: every engine symbol loaded here
//! (`rgpot_xtb_force`, `rgpot_cuh2_force`) writes the force, -∂E/∂x in
//! eV/Å, and the callbacks publish that buffer to rgpot unchanged. rgpot
//! negates it once to make the objective gradient ∂E/∂x. Nothing between
//! the engine and rgpot negates again.

#![allow(dead_code)]

use anneal_core::catalog::FreshEvaluation;
use anneal_core::catalog::molecular::{GFN2_ACCURACY, GFN2_MAX_ITERATIONS, RGPOT_XTB_ENGINE_REV};
use anneal_core::compatibility::{AbiStamp, EngineDescriptor, ProtocolVersion};
use anneal_core::methods::cluster_hopping::{OVERLAP_CALL_LIMIT, element_call_floor};
use eindir_core::Bounds;
use eindir_core::ffi::{EindirObjectiveWrapper, eindir_core_abi_compatible, eindir_objective_t};
use eindir_core::gradient::{DifferentiableObjective, Gradient};
use eindir_core::objective::Objective;
use libloading::{Library, Symbol};
use rgpot_core::eindir::{
    rgpot_eindir_abi_stamp, rgpot_potential_free_eindir, rgpot_potential_new_eindir,
};
use rgpot_core::status::rgpot_status_t;
use rgpot_core::tensor::{rgpot_tensor_data, rgpot_tensor_owned_cpu_f64_2d};
use rgpot_core::types::{rgpot_force_input_t, rgpot_force_out_t};
use std::ffi::c_void;
use std::fs::File;
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Pair distance below which a geometry is an overlap, not a physical contact.
/// Same threshold the cluster walk uses before it will record a molecular quench.
pub(crate) const OVERLAP_SEPARATION_A: f64 = 0.35;
/// Same gate as `OVERLAP_CALL_LIMIT`. Below a covalent O–H, above the shell
/// where xtb's SCC fails.
pub(crate) const OVERLAP_CALL_LIMIT_A: f64 = OVERLAP_CALL_LIMIT;

/// Bit 0 of the engine word `rgpot_xtb_last_eval_flags`.
///
/// rgpot sets it when xtb smears a non-converged SCC and still returns
/// success. The word belongs to the engine library since rgpot commit
/// `ac6f6f5f`, which is in no release up to 3.9.0. The symbol is resolved
/// with `dlsym` and is absent on every other engine.
const RGPOT_XTB_EVAL_SCC_RESCUED: u64 = 0x1;

fn scc_was_rescued(flags: u64) -> bool {
    flags & RGPOT_XTB_EVAL_SCC_RESCUED != 0
}

static SCC_REJECTED: AtomicUsize = AtomicUsize::new(0);
static GEOMETRY_REJECTED: AtomicUsize = AtomicUsize::new(0);

/// How many xtb calls were rejected because the SCC did not return a finite result.
pub(crate) fn scc_rejected_count() -> usize {
    SCC_REJECTED.load(Ordering::Relaxed)
}

/// How many calls were refused before xtb because two atoms occupied the same place.
pub(crate) fn geometry_rejected_count() -> usize {
    GEOMETRY_REJECTED.load(Ordering::Relaxed)
}

fn note_scc_rejected(instance_count: &mut usize, min_pair_a: f64) {
    *instance_count += 1;
    let n = SCC_REJECTED.fetch_add(1, Ordering::Relaxed) + 1;
    eprintln!("scc_rejected {n} min_pair_A {min_pair_a:.6}");
    let _ = io::stderr().flush();
}

fn note_geometry_rejected(min_pair_a: f64) {
    let n = GEOMETRY_REJECTED.fetch_add(1, Ordering::Relaxed) + 1;
    eprintln!("geometry_rejected {n} min_pair_A {min_pair_a:.6}");
    let _ = io::stderr().flush();
}

/// Whether the xtb handle refuses `positions` before it reaches xtb.
///
/// A caller that charges per call asks this first, so a geometry the handle
/// will not evaluate costs nothing.
pub(crate) fn refuses_geometry(positions: &[f64], atomic_numbers: &[i32]) -> bool {
    geometry_has_short_pair(positions, atomic_numbers, OVERLAP_CALL_LIMIT_A)
}

fn geometry_has_short_pair(positions: &[f64], atomic_numbers: &[i32], absolute: f64) -> bool {
    let n = positions.len() / 3;
    if atomic_numbers.len() < n {
        return min_pair_distance_a(positions) <= absolute;
    }
    (0..n).any(|a| {
        ((a + 1)..n).any(|b| {
            let za = u32::try_from(atomic_numbers[a]).unwrap_or(0);
            let zb = u32::try_from(atomic_numbers[b]).unwrap_or(0);
            let floor = element_call_floor(za, zb, absolute);
            pair_distance_a(positions, a, b) <= floor
        })
    })
}

/// Bond length at which a dimer scan of element `z` starts.
///
/// One scan step past the pair's call floor, so the first probe is a call
/// the handle makes. A fixed start inside that floor, 1.0 A for Si, is
/// refused as NaN and ends the scan before it begins.
pub(crate) fn dimer_scan_start(z: i32) -> f64 {
    let z = u32::try_from(z).unwrap_or(0);
    1.05 * element_call_floor(z, z, OVERLAP_CALL_LIMIT_A)
}

/// The gradient a search may certify an answer with, or `None`.
///
/// A geometry the handle refuses, a call the budget cannot pay for and an
/// evaluation with a non-finite energy or gradient give no gradient. A
/// zero vector in their place would read as a converged stationary point.
/// `refused` and `charge` run first, and `evaluate` only when both allow it.
pub(crate) fn certified_gradient(
    refused: bool,
    charge: impl FnOnce() -> bool,
    evaluate: impl FnOnce() -> (f64, ndarray::Array1<f64>),
) -> Option<ndarray::Array1<f64>> {
    if refused || !charge() {
        return None;
    }
    let (energy, gradient) = evaluate();
    (energy.is_finite() && gradient.iter().all(|value| value.is_finite())).then_some(gradient)
}

fn min_pair_distance_a(positions: &[f64]) -> f64 {
    let n = positions.len() / 3;
    if n < 2 {
        return f64::INFINITY;
    }
    let mut best = f64::INFINITY;
    for i in 0..n {
        for j in (i + 1)..n {
            best = best.min(pair_distance_a(positions, i, j));
        }
    }
    best
}

fn pair_distance_a(positions: &[f64], a: usize, b: usize) -> f64 {
    let dx = positions[3 * a] - positions[3 * b];
    let dy = positions[3 * a + 1] - positions[3 * b + 1];
    let dz = positions[3 * a + 2] - positions[3 * b + 2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

const GFN2: i32 = 3;
const RGPOT_XTB_RC_SCC_NOT_CONVERGED: i32 = -4;

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn scc_failure(
        _pot: *mut c_void,
        _n: i64,
        _positions: *const f64,
        _atomic_numbers: *const i32,
        _gradient: *mut f64,
        _energy: *mut f64,
        _variance: *mut f64,
        _cell: *const f64,
    ) -> i32 {
        RGPOT_XTB_RC_SCC_NOT_CONVERGED
    }

    unsafe extern "C" fn scc_failure_with_stale_answer(
        _pot: *mut c_void,
        n: i64,
        _positions: *const f64,
        _atomic_numbers: *const i32,
        gradient: *mut f64,
        energy: *mut f64,
        variance: *mut f64,
        _cell: *const f64,
    ) -> i32 {
        unsafe {
            *energy = -475.186;
            *variance = 0.0;
            std::slice::from_raw_parts_mut(gradient, 3 * n as usize).fill(0.0);
        }
        RGPOT_XTB_RC_SCC_NOT_CONVERGED
    }

    unsafe extern "C" fn reset_noop(_pot: *mut c_void) {}

    unsafe extern "C" fn engine_rejected(
        _pot: *mut c_void,
        _n: i64,
        _positions: *const f64,
        _atomic_numbers: *const i32,
        _gradient: *mut f64,
        energy: *mut f64,
        _variance: *mut f64,
        _cell: *const f64,
    ) -> i32 {
        unsafe { *energy = -1.0 };
        -2
    }

    unsafe extern "C" fn engine_dies(
        _pot: *mut c_void,
        _n: i64,
        _positions: *const f64,
        _atomic_numbers: *const i32,
        _gradient: *mut f64,
        _energy: *mut f64,
        _variance: *mut f64,
        _cell: *const f64,
    ) -> i32 {
        unsafe { _exit(1) }
    }

    fn pair_call(force: XtbForce) -> (Result<(f64, f64), rgpot_status_t>, usize, Vec<f64>) {
        let mut worker = XtbWorker::spawn(force, reset_noop, std::ptr::null_mut());
        let mut forces = vec![0.0; 6];
        let mut counted = 0;
        let evaluation = worker.evaluate(
            2,
            &[0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            &[14, 14],
            &[0.0; 9],
            &mut forces,
        );
        let answer = answer_or_reject(evaluation, &mut forces, 2.0, &mut counted);
        worker.shutdown();
        (answer, counted, forces)
    }

    #[test]
    fn every_engine_failure_is_counted_and_returns_no_energy() {
        for (name, force) in [
            ("not converged, rc -4", scc_failure as XtbForce),
            ("rejected, rc -2", engine_rejected as XtbForce),
            ("dead worker", engine_dies as XtbForce),
        ] {
            let (answer, counted, forces) = pair_call(force);
            assert!(answer.is_err(), "{name} returned an energy");
            assert_eq!(counted, 1, "{name} was not counted in scc_rejected");
            assert!(forces.iter().all(|value| value.is_nan()), "{name}");
        }
    }

    #[test]
    fn stale_scc_outputs_do_not_cross_the_objective_boundary() {
        use eindir_core::gradient::DifferentiableObjective;

        let objective = RgpotObjective::xtb_from_symbols(
            &[14, 14],
            [60.0, 0.0, 0.0, 0.0, 60.0, 0.0, 0.0, 0.0, 60.0],
            OVERLAP_CALL_LIMIT_A,
            None,
            std::ptr::null_mut(),
            scc_failure_with_stale_answer,
            reset_noop,
            reset_noop,
        );
        let coordinates = ndarray::Array1::from(vec![0.0, 0.0, 0.0, 2.3, 0.0, 0.0]);
        let (energy, gradient) = objective.wrapper().value_and_gradient(coordinates.view());

        assert!(!energy.is_finite());
        assert!(gradient.iter().all(|value| !value.is_finite()));
        assert_eq!(objective.scc_rejected_count(), 1);
    }

    #[test]
    fn an_unconverged_scc_is_its_own_status_and_other_failures_are_not() {
        for (name, force, expected) in [
            (
                "not converged, rc -4",
                scc_failure as XtbForce,
                rgpot_status_t::RGPOT_SCC_NOT_CONVERGED,
            ),
            (
                "rejected, rc -2",
                engine_rejected as XtbForce,
                rgpot_status_t::RGPOT_INTERNAL_ERROR,
            ),
            (
                "dead worker",
                engine_dies as XtbForce,
                rgpot_status_t::RGPOT_INTERNAL_ERROR,
            ),
        ] {
            let (answer, counted, _) = pair_call(force);
            assert_eq!(answer, Err(expected), "{name}");
            assert_eq!(counted, 1, "{name} was not counted in scc_rejected");
        }
    }

    #[test]
    fn descriptor_maps_the_eindir_stamp_and_optional_build_identity() {
        let stamp = eindir_core::ffi::eindir_abi_stamp_t {
            abi_major: 1,
            abi_minor: 2,
            objective_layout: 3,
            objective_size: 64,
            objective_align: 8,
            dlpack_major: 1,
            dlpack_minor: 4,
            features: 0b101,
        };
        let descriptor = descriptor_from_stamp("xtb", stamp, Some("rgpot@abc123"));
        assert_eq!(descriptor.engine_id, "rgpot.xtb");
        assert_eq!(descriptor.protocol_family, "rgpot.potentials");
        assert_eq!(descriptor.protocol, ProtocolVersion::new(1, 0));
        assert_eq!(descriptor.abi.layout_revision, 3);
        assert_eq!(descriptor.abi.objective_size, 64);
        assert_eq!(descriptor.abi.objective_align, 8);
        assert_eq!(descriptor.abi.dlpack_minor, 4);
        assert_eq!(descriptor.abi.features, 0b101);
        assert_eq!(descriptor.build_identity.as_deref(), Some("rgpot@abc123"));
    }

    unsafe extern "C" fn rescued_smear(
        _pot: *mut std::ffi::c_void,
        n: i64,
        _positions: *const f64,
        _atomic_numbers: *const i32,
        gradient: *mut f64,
        energy: *mut f64,
        variance: *mut f64,
        _cell: *const f64,
    ) -> i32 {
        unsafe {
            *energy = -12.5;
            *variance = 0.0;
            std::slice::from_raw_parts_mut(gradient, 3 * n as usize).fill(0.0);
        }
        0
    }

    unsafe extern "C" fn reset_noop(_pot: *mut std::ffi::c_void) {}

    unsafe extern "C" fn flags_rescued(_pot: *const std::ffi::c_void) -> u64 {
        RGPOT_XTB_EVAL_SCC_RESCUED
    }

    /// A finite rc 0 with a zero force is still unconverged when the engine
    /// says it smeared the SCC. That answer is not a target, a best, or a
    /// recordable energy.
    #[test]
    fn a_rescued_scc_is_rejected_as_unconverged() {
        use eindir_core::gradient::DifferentiableObjective;

        let objective = RgpotObjective::xtb_from_symbols(
            &[1, 1],
            [60.0, 0.0, 0.0, 0.0, 60.0, 0.0, 0.0, 0.0, 60.0],
            OVERLAP_CALL_LIMIT_A,
            None,
            std::ptr::null_mut(),
            rescued_smear,
            reset_noop,
            reset_noop,
            Some(flags_rescued),
        );
        let coordinates = ndarray::Array1::from(vec![0.0, 0.0, 0.0, 2.3, 0.0, 0.0]);
        let (energy, _gradient) = objective.wrapper().value_and_gradient(coordinates.view());
        assert!(
            !energy.is_finite(),
            "rescued SCC energy {energy} was finite"
        );
        assert!(objective.scc_rejected_count() >= 1);

        let mut ledger = anneal_core::methods::cluster_hopping::Ledger::new(4);
        ledger.stop_below(-1.0);
        assert!(
            !ledger.below_target(energy),
            "a rescued SCC counted as a target hit"
        );
        ledger.record(energy, coordinates.view());
        assert!(
            ledger.best.is_infinite() && ledger.best.is_sign_positive(),
            "a rescued SCC became the best {}",
            ledger.best
        );
        assert!(ledger.best_state.is_none());
    }

    /// Ammonia tetramer at 300 K does not converge its GFN2 SCC. The closest
    /// pair is a normal N-H near 1.010 A. The engine smears it and reports a
    /// finite energy; that energy must not cross the objective. Water at the
    /// same settings is a converged SCC.
    #[test]
    fn the_linked_engine_rejects_a_rescued_ammonia_scc() {
        use eindir_core::gradient::DifferentiableObjective;

        let Some(path) = std::env::var_os("RGPOT_XTB_ENGINE").filter(|value| !value.is_empty())
        else {
            eprintln!("RGPOT_XTB_ENGINE is unset; the rescued SCC is not checked");
            return;
        };
        let lib = unsafe { libloading::Library::new(&path) }.expect("dlopen RGPOT_XTB_ENGINE");
        let exports_flags = unsafe {
            lib.get::<XtbEvalFlags>(b"rgpot_xtb_last_eval_flags\0")
                .is_ok()
        };
        if !exports_flags {
            eprintln!(
                "rgpot_xtb_last_eval_flags is absent; an engine built from rgpot ac6f6f5f has it"
            );
            return;
        }
        let previous = std::env::var("RGPOT_XTB_ETEMP").ok();
        // The objective reads the variable when it is constructed below.
        unsafe { std::env::set_var("RGPOT_XTB_ETEMP", "300") };
        let box_ = [60.0, 0.0, 0.0, 0.0, 60.0, 0.0, 0.0, 0.0, 60.0];
        let ammonia_z = [7, 1, 1, 1, 7, 1, 1, 1, 7, 1, 1, 1, 7, 1, 1, 1];
        let ammonia = [
            -1.66532428,
            0.54889027,
            -2.03940010,
            0.11165024,
            2.04946110,
            1.43904553,
            -0.42884806,
            2.72524649,
            0.30972045,
            1.43338889,
            2.19082068,
            0.90531718,
            0.53411760,
            1.59058476,
            -4.48817656,
            -0.62302497,
            2.69900828,
            -3.26741719,
            1.34429373,
            3.32407404,
            -1.22950979,
            -0.35527480,
            1.88804157,
            -4.87298828,
            1.47996713,
            0.55484625,
            3.71752121,
            1.28956128,
            -0.72444169,
            2.95951158,
            -0.20031872,
            0.12475055,
            3.35919321,
            1.70295493,
            -0.38386526,
            4.03334277,
            -2.71341888,
            -5.98849237,
            1.22333256,
            -1.72758892,
            -6.21046903,
            1.63826395,
            -1.69113306,
            -6.08127583,
            -0.32892162,
            -2.20633610,
            -6.61433582,
            0.61469530,
        ];
        let gap = min_pair_distance_a(&ammonia);
        assert!(
            (gap - 1.010).abs() < 0.001,
            "ammonia min pair {gap:.6} A is not 1.010 A"
        );
        let pot = RgpotObjective::xtb(&ammonia_z, box_);
        let (energy, gradient) = pot
            .wrapper()
            .value_and_gradient(ndarray::ArrayView1::from(&ammonia));
        assert!(
            !energy.is_finite(),
            "rescued ammonia SCC energy {energy} crossed the objective"
        );
        assert!(gradient.iter().all(|value| !value.is_finite()));
        assert!(pot.scc_rejected_count() >= 1);

        let water_z = [8, 1, 1];
        let water = [
            0.0, 0.0, 0.1173, 0.0, 0.7572, -0.4692, 0.0, -0.7572, -0.4692,
        ];
        let pot = RgpotObjective::xtb(&water_z, box_);
        let (energy, gradient) = pot
            .wrapper()
            .value_and_gradient(ndarray::ArrayView1::from(&water));
        assert!(energy.is_finite(), "water SCC was rejected as unconverged");
        assert!(gradient.iter().all(|value| value.is_finite()));
        assert_eq!(pot.scc_rejected_count(), 0);
        match previous {
            Some(value) => unsafe { std::env::set_var("RGPOT_XTB_ETEMP", value) },
            None => unsafe { std::env::remove_var("RGPOT_XTB_ETEMP") },
        }
    }

    #[test]
    fn species_guard_uses_covalent_radii() {
        let compressed_si = [0.0, 0.0, 0.0, 1.40, 0.0, 0.0];
        let at_floor_si = [0.0, 0.0, 0.0, 1.60, 0.0, 0.0];
        let physical_si = [0.0, 0.0, 0.0, 2.20, 0.0, 0.0];
        assert!(refuses_geometry(&compressed_si, &[14, 14]));
        assert!(!refuses_geometry(&at_floor_si, &[14, 14]));
        assert!(!refuses_geometry(&physical_si, &[14, 14]));

        let carbon_triple_bond = [0.0, 0.0, 0.0, 1.20, 0.0, 0.0];
        assert!(!refuses_geometry(&carbon_triple_bond, &[6, 6]));
    }

    #[test]
    fn a_physical_h2_is_called_and_a_collapsed_pair_is_not() {
        let physical = [0.0, 0.0, 0.0, 0.741, 0.0, 0.0];
        let collapsed = [0.0, 0.0, 0.0, 0.20, 0.0, 0.0];
        assert!(!refuses_geometry(&physical, &[1, 1]));
        assert!(refuses_geometry(&collapsed, &[1, 1]));
        assert!(element_call_floor(1, 1, OVERLAP_CALL_LIMIT_A) < 0.741);
        assert!(0.20 <= element_call_floor(1, 1, 0.0));
    }

    #[test]
    fn water_driver_guard_refuses_a_pair_below_its_declared_limit() {
        let water = [0.0, 0.0, 0.0, 0.957, 0.0, 0.0, 1.297, 0.0, 0.0];
        assert!(geometry_has_short_pair(
            &water,
            &[8, 1, 1],
            OVERLAP_SEPARATION_A
        ));
    }

    #[test]
    fn a_physical_water_bond_is_called_and_a_collapsed_pair_is_not() {
        let water = [8, 1, 1];
        let bond = |oh: f64| [0.0, 0.0, 0.0, oh, 0.0, 0.0, -0.24, 0.93, 0.0];
        assert!(!refuses_geometry(&bond(0.957), &water));
        assert!(!refuses_geometry(&bond(0.97), &water));
        assert!(!refuses_geometry(&bond(0.85), &water));
        assert!(refuses_geometry(&bond(0.60), &water));

        let collapsed_oo = [0.0, 0.0, 0.0, 0.9, 0.0, 0.0];
        assert!(refuses_geometry(&collapsed_oo, &[8, 8]));
    }

    #[test]
    fn a_geometry_the_call_floor_opened_is_not_refused() {
        use anneal_core::methods::cluster_hopping::CallFloor;
        for elements in [vec![14u32; 3], vec![6; 3], vec![8, 1, 1]] {
            let floor = CallFloor {
                absolute: OVERLAP_CALL_LIMIT_A,
                elements: Some(&elements),
            };
            let mut x = ndarray::Array1::from(vec![0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.1, 0.15, 0.0]);
            let numbers: Vec<i32> = elements.iter().map(|&z| z as i32).collect();
            assert!(refuses_geometry(x.as_slice().unwrap(), &numbers));
            assert!(floor.open(&mut x, None));
            assert!(
                !refuses_geometry(x.as_slice().unwrap(), &numbers),
                "{elements:?}"
            );
        }
    }

    #[test]
    fn a_dimer_scan_starts_outside_the_call_floor() {
        for z in [1, 6, 7, 8, 14, 16, 29] {
            let start = dimer_scan_start(z);
            let dimer = [0.0, 0.0, 0.0, start, 0.0, 0.0];
            assert!(!refuses_geometry(&dimer, &[z, z]), "z = {z} at {start}");
            let floor = element_call_floor(z as u32, z as u32, OVERLAP_CALL_LIMIT_A);
            assert!(start > floor, "z = {z}");
        }
        assert!(refuses_geometry(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0], &[14, 14]));
        assert!(dimer_scan_start(14) > 1.55);
    }

    #[test]
    fn a_refused_or_nan_call_gives_no_gradient() {
        use ndarray::Array1;
        let finite = || (-1.0, Array1::from(vec![0.1, -0.2]));
        let answer = certified_gradient(false, || true, finite);
        assert_eq!(answer, Some(Array1::from(vec![0.1, -0.2])));

        let mut charged = false;
        let mut evaluated = false;
        let refused = certified_gradient(
            true,
            || {
                charged = true;
                true
            },
            || {
                evaluated = true;
                finite()
            },
        );
        assert!(refused.is_none() && !charged && !evaluated);

        let mut evaluated = false;
        let unpaid = certified_gradient(
            false,
            || false,
            || {
                evaluated = true;
                finite()
            },
        );
        assert!(unpaid.is_none() && !evaluated);

        let nan_energy = certified_gradient(false, || true, || (f64::NAN, Array1::zeros(2)));
        assert!(nan_energy.is_none());
        let nan_gradient =
            certified_gradient(false, || true, || (-1.0, Array1::from(vec![f64::NAN, 0.0])));
        assert!(nan_gradient.is_none());
    }

    #[test]
    fn worker_rejects_a_reported_scc_failure() {
        let mut worker = XtbWorker::spawn(scc_failure, reset_noop, std::ptr::null_mut());
        let mut gradient = [0.0; 6];
        let result = worker.evaluate(
            2,
            &[0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            &[14, 14],
            &[0.0; 9],
            &mut gradient,
        );
        assert!(matches!(result, Err(WorkerFail::SccNotConverged)));
        worker.shutdown();
    }
}

#[repr(C)]
struct XtbConfig {
    method: i32,
    accuracy: f64,
    electronic_temperature: f64,
    max_iterations: i32,
    charge: f64,
    uhf: i32,
}

type XtbCreate = unsafe extern "C" fn(*const XtbConfig, *mut u8, usize) -> *mut c_void;
pub(crate) type XtbDestroy = unsafe extern "C" fn(*mut c_void);
pub(crate) type XtbReset = unsafe extern "C" fn(*mut c_void);
type XtbSetWarmMove = unsafe extern "C" fn(*mut c_void, f64);
type XtbWarmMove = unsafe extern "C" fn(*const c_void) -> f64;
type XtbEvalFlags = unsafe extern "C" fn(*const c_void) -> u64;
pub(crate) type XtbForce = unsafe extern "C" fn(
    *mut c_void,
    i64,
    *const f64,
    *const i32,
    *mut f64,
    *mut f64,
    *mut f64,
    *const f64,
) -> i32;
type Cuh2Force =
    unsafe extern "C" fn(i32, *const f64, *const i32, *const f64, *mut f64, *mut f64) -> i32;

unsafe extern "C" {
    fn fork() -> i32;
    fn pipe(fds: *mut i32) -> i32;
    fn close(fd: i32) -> i32;
    fn read(fd: i32, buf: *mut c_void, count: usize) -> isize;
    fn write(fd: i32, buf: *const c_void, count: usize) -> isize;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    fn _exit(code: i32) -> !;
}

fn write_full(fd: i32, mut bytes: &[u8]) -> bool {
    while !bytes.is_empty() {
        let n = unsafe { write(fd, bytes.as_ptr() as *const c_void, bytes.len()) };
        if n <= 0 {
            return false;
        }
        bytes = &bytes[n as usize..];
    }
    true
}

fn read_full(fd: i32, bytes: &mut [u8]) -> bool {
    let mut filled = 0;
    while filled < bytes.len() {
        let n = unsafe {
            read(
                fd,
                bytes[filled..].as_mut_ptr() as *mut c_void,
                bytes.len() - filled,
            )
        };
        if n <= 0 {
            return false;
        }
        filled += n as usize;
    }
    true
}

/// Child side of one xtb evaluator. `ERROR STOP` ends this process only.
///
/// One pot serves every geometry. A restart drops the engine's stored
/// guess; the engine decides when a later geometry may reuse it.
unsafe fn xtb_worker_main(
    force: XtbForce,
    reset: XtbReset,
    flags: Option<XtbEvalFlags>,
    pot: *mut c_void,
    incoming: i32,
    outgoing: i32,
) -> ! {
    unsafe { reset(pot) };
    loop {
        let mut n_bytes = [0u8; 8];
        if !read_full(incoming, &mut n_bytes) {
            unsafe { _exit(0) };
        }
        let n = u64::from_ne_bytes(n_bytes);
        if n == u64::MAX {
            unsafe { reset(pot) };
            let rc = 0i32;
            if !write_full(outgoing, &rc.to_ne_bytes()) {
                unsafe { _exit(0) };
            }
            continue;
        }
        if n == 0 || n > 10_000 {
            unsafe { _exit(0) };
        }
        let n_atoms = n as usize;
        let mut positions = vec![0.0f64; 3 * n_atoms];
        let mut atomic_numbers = vec![0i32; n_atoms];
        let mut cell = [0.0f64; 9];
        let pos_bytes = unsafe {
            std::slice::from_raw_parts_mut(positions.as_mut_ptr() as *mut u8, positions.len() * 8)
        };
        let z_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                atomic_numbers.as_mut_ptr() as *mut u8,
                atomic_numbers.len() * 4,
            )
        };
        let cell_bytes =
            unsafe { std::slice::from_raw_parts_mut(cell.as_mut_ptr() as *mut u8, 9 * 8) };
        if !read_full(incoming, pos_bytes)
            || !read_full(incoming, z_bytes)
            || !read_full(incoming, cell_bytes)
        {
            unsafe { _exit(0) };
        }
        let mut forces = vec![0.0f64; 3 * n_atoms];
        let mut energy = 0.0f64;
        let mut variance = 0.0f64;
        let rc = unsafe {
            force(
                pot,
                n as i64,
                positions.as_ptr(),
                atomic_numbers.as_ptr(),
                forces.as_mut_ptr(),
                &mut energy,
                &mut variance,
                cell.as_ptr(),
            )
        };
        let eval_flags = match flags {
            Some(flags) => unsafe { flags(pot) },
            None => 0,
        };
        let mut message = Vec::with_capacity(4 + 8 + 8 + 8 + forces.len() * 8);
        message.extend_from_slice(&rc.to_ne_bytes());
        message.extend_from_slice(&energy.to_ne_bytes());
        message.extend_from_slice(&variance.to_ne_bytes());
        let force_bytes =
            unsafe { std::slice::from_raw_parts(forces.as_ptr() as *const u8, forces.len() * 8) };
        message.extend_from_slice(force_bytes);
        message.extend_from_slice(&eval_flags.to_ne_bytes());
        if !write_full(outgoing, &message) {
            unsafe { _exit(0) };
        }
    }
}

enum WorkerFail {
    Dead,
    SccNotConverged,
    Rejected,
}

struct XtbWorker {
    pid: i32,
    to_child: i32,
    from_child: i32,
    force: XtbForce,
    reset: XtbReset,
    flags: Option<XtbEvalFlags>,
    pot: *mut c_void,
}

impl XtbWorker {
    fn spawn(
        force: XtbForce,
        reset: XtbReset,
        pot: *mut c_void,
        flags: Option<XtbEvalFlags>,
    ) -> Self {
        unsafe {
            let mut to_child = [0i32; 2];
            let mut from_child = [0i32; 2];
            if pipe(to_child.as_mut_ptr()) != 0 || pipe(from_child.as_mut_ptr()) != 0 {
                panic!("xtb worker pipe failed");
            }
            let pid = fork();
            if pid < 0 {
                panic!("xtb worker fork failed");
            }
            if pid == 0 {
                close(to_child[1]);
                close(from_child[0]);
                xtb_worker_main(force, reset, flags, pot, to_child[0], from_child[1]);
            }
            close(to_child[0]);
            close(from_child[1]);
            Self {
                pid,
                to_child: to_child[1],
                from_child: from_child[0],
                force,
                reset,
                flags,
                pot,
            }
        }
    }

    fn shutdown(&mut self) {
        if self.pid <= 0 {
            return;
        }
        let pid = self.pid;
        self.pid = 0;
        unsafe {
            close(self.to_child);
            close(self.from_child);
            let mut status = 0;
            // WNOHANG: a child that already died from ERROR STOP must be reaped
            // without signalling a pid that the kernel may have reused.
            if waitpid(pid, &mut status, 1) == 0 {
                kill(pid, 9);
                waitpid(pid, &mut status, 0);
            }
        }
    }

    /// One energy and force. A dead child is replaced; the geometry is not retried.
    fn evaluate(
        &mut self,
        n: usize,
        positions: &[f64],
        atomic_numbers: &[i32],
        cell: &[f64],
        forces: &mut [f64],
    ) -> Result<(f64, f64), WorkerFail> {
        match self.exchange(n, positions, atomic_numbers, cell, forces) {
            Ok(answer) => Ok(answer),
            Err(WorkerFail::SccNotConverged) => Err(WorkerFail::SccNotConverged),
            Err(WorkerFail::Rejected) => Err(WorkerFail::Rejected),
            Err(WorkerFail::Dead) => {
                let force = self.force;
                let reset = self.reset;
                let flags = self.flags;
                let pot = self.pot;
                self.shutdown();
                *self = Self::spawn(force, reset, pot, flags);
                Err(WorkerFail::Dead)
            }
        }
    }

    fn exchange(
        &mut self,
        n: usize,
        positions: &[f64],
        atomic_numbers: &[i32],
        cell: &[f64],
        forces: &mut [f64],
    ) -> Result<(f64, f64), WorkerFail> {
        let mut request =
            Vec::with_capacity(8 + positions.len() * 8 + atomic_numbers.len() * 4 + 72);
        request.extend_from_slice(&(n as u64).to_ne_bytes());
        let pos_bytes = unsafe {
            std::slice::from_raw_parts(positions.as_ptr() as *const u8, positions.len() * 8)
        };
        let z_bytes = unsafe {
            std::slice::from_raw_parts(
                atomic_numbers.as_ptr() as *const u8,
                atomic_numbers.len() * 4,
            )
        };
        let cell_bytes = unsafe { std::slice::from_raw_parts(cell.as_ptr() as *const u8, 72) };
        request.extend_from_slice(pos_bytes);
        request.extend_from_slice(z_bytes);
        request.extend_from_slice(cell_bytes);
        if !write_full(self.to_child, &request) {
            return Err(WorkerFail::Dead);
        }
        let mut header = [0u8; 4 + 8 + 8];
        if !read_full(self.from_child, &mut header) {
            return Err(WorkerFail::Dead);
        }
        let rc = i32::from_ne_bytes(header[0..4].try_into().unwrap());
        let energy = f64::from_ne_bytes(header[4..12].try_into().unwrap());
        let variance = f64::from_ne_bytes(header[12..20].try_into().unwrap());
        let force_bytes = unsafe {
            std::slice::from_raw_parts_mut(forces.as_mut_ptr() as *mut u8, forces.len() * 8)
        };
        if !read_full(self.from_child, force_bytes) {
            return Err(WorkerFail::Dead);
        }
        let mut flag_bytes = [0u8; 8];
        if !read_full(self.from_child, &mut flag_bytes) {
            return Err(WorkerFail::Dead);
        }
        let eval_flags = u64::from_ne_bytes(flag_bytes);
        if rc == RGPOT_XTB_RC_SCC_NOT_CONVERGED {
            return Err(WorkerFail::SccNotConverged);
        }
        // A smeared rescue is a finite rc 0. It is the same failure as a
        // non-zero return: not a target, a best, or an answer.
        if rc != 0
            || scc_was_rescued(eval_flags)
            || !energy.is_finite()
            || forces.iter().any(|value| !value.is_finite())
        {
            return Err(WorkerFail::Rejected);
        }
        let _ = variance;
        Ok((energy, variance))
    }

    /// A new search on this pot. The engine drops its stored guess.
    fn restart(&mut self) -> bool {
        if !write_full(self.to_child, &u64::MAX.to_ne_bytes()) {
            return false;
        }
        let mut rc = [0u8; 4];
        read_full(self.from_child, &mut rc)
    }
}

struct XtbKernel {
    _lib: Option<Library>,
    pot: *mut c_void,
    destroy: XtbDestroy,
    worker: XtbWorker,
    evaluations: usize,
    /// SCC failures on this handle, including a rescued success.
    scc_rejected: usize,
    atomic_numbers: Vec<i32>,
    /// Calls with a pair at or inside this distance are refused before xtb.
    overlap_limit_a: f64,
    /// Force buffer reused across calls. The owned DLPack tensor copies
    /// it before the callback returns.
    scratch: Vec<f64>,
}

impl Drop for XtbKernel {
    fn drop(&mut self) {
        self.worker.shutdown();
        unsafe { (self.destroy)(self.pot) };
    }
}

struct Cuh2Kernel {
    _lib: Library,
    force: Symbol<'static, Cuh2Force>,
}

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn descriptor_from_stamp(
    backend: &str,
    stamp: eindir_core::ffi::eindir_abi_stamp_t,
    build_identity: Option<&str>,
) -> EngineDescriptor {
    let mut descriptor = EngineDescriptor::with_family(
        format!("rgpot.{backend}"),
        "rgpot.potentials",
        ProtocolVersion::new(1, 0),
        AbiStamp::from_eindir_stamp(stamp),
    );
    descriptor.build_identity = build_identity
        .filter(|identity| !identity.is_empty())
        .map(str::to_owned);
    descriptor
}

fn engine_descriptor(backend: &str) -> EngineDescriptor {
    let build_identity = std::env::var("RGPOT_BUILD_IDENTITY").ok();
    descriptor_from_stamp(backend, rgpot_eindir_abi_stamp(), build_identity.as_deref())
}

pub(crate) fn emit_engine_manifest(backend: &str) {
    let descriptor = engine_descriptor(backend);
    println!(
        "engine_manifest={}",
        serde_json::to_string(&descriptor).expect("engine descriptor must serialize")
    );
}

fn first_existing(cands: &[PathBuf]) -> PathBuf {
    cands
        .iter()
        .find(|p| !p.as_os_str().is_empty() && p.exists())
        .cloned()
        .unwrap_or_else(|| cands[cands.len() - 1].clone())
}

/// Status of an unconverged SCC.
///
/// The git pin defines `RGPOT_SCC_NOT_CONVERGED`. The registry release
/// does not, so a build whose manifest has no git source reports
/// `RGPOT_INTERNAL_ERROR` for the same failure.
fn scc_failure_status() -> rgpot_status_t {
    rgpot_status_t::RGPOT_SCC_NOT_CONVERGED
}

/// The worker's answer, or the status of an evaluation that gave no energy.
///
/// An unconverged SCC, a rejected answer and a dead worker are the same to
/// the search: the call was charged and returned nothing, so each is counted
/// as an SCC rejection and leaves no force behind. Only the status differs.
/// An unconverged SCC is [`scc_failure_status`]; the other two are
/// `RGPOT_INTERNAL_ERROR`.
fn answer_or_reject(
    evaluation: Result<(f64, f64), WorkerFail>,
    scratch: &mut [f64],
    min_pair_a: f64,
    scc_rejected: &mut usize,
) -> Result<(f64, f64), rgpot_status_t> {
    match evaluation {
        Ok(answer) => Ok(answer),
        Err(failure) => {
            note_scc_rejected(scc_rejected, min_pair_a);
            scratch.fill(f64::NAN);
            Err(match failure {
                WorkerFail::SccNotConverged => scc_failure_status(),
                WorkerFail::Dead | WorkerFail::Rejected => rgpot_status_t::RGPOT_INTERNAL_ERROR,
            })
        }
    }
}

unsafe extern "C" fn xtb_callback(
    user: *mut c_void,
    input: *const rgpot_force_input_t,
    output: *mut rgpot_force_out_t,
) -> rgpot_status_t {
    let kernel = unsafe { &mut *(user as *mut XtbKernel) };
    let inp = unsafe { &*input };
    let out = unsafe { &mut *output };
    let n = match unsafe { inp.n_atoms() } {
        Some(n) => n,
        None => return rgpot_status_t::RGPOT_INVALID_PARAMETER,
    };
    let pos = unsafe { rgpot_tensor_data(inp.positions) } as *const f64;
    let z = unsafe { rgpot_tensor_data(inp.atomic_numbers) } as *const i32;
    let boxp = unsafe { rgpot_tensor_data(inp.box_matrix) } as *const f64;
    if pos.is_null() || z.is_null() || boxp.is_null() {
        return rgpot_status_t::RGPOT_INVALID_PARAMETER;
    }
    if kernel.scratch.len() != 3 * n {
        kernel.scratch.resize(3 * n, 0.0);
    }
    kernel.scratch.fill(0.0);
    kernel.evaluations += 1;
    let positions = unsafe { std::slice::from_raw_parts(pos, 3 * n) };
    let atomic_numbers = unsafe { std::slice::from_raw_parts(z, n) };
    let cell = unsafe { std::slice::from_raw_parts(boxp, 9) };
    let min_pair = min_pair_distance_a(positions);
    if geometry_has_short_pair(positions, atomic_numbers, kernel.overlap_limit_a) {
        // xtb's SCC aborts when a trial step stacks two atoms. That geometry
        // is not an energy the search can record. The caller turns the error
        // into an uphill step and shortens it, so a finite quench stays eligible.
        note_geometry_rejected(min_pair);
        return rgpot_status_t::RGPOT_INTERNAL_ERROR;
    }
    if let Some(path) = env_path("RGPOT_XTB_TRACE")
        && let Ok(mut trace) = File::create(path)
    {
        let _ = writeln!(trace, "{n}");
        let _ = writeln!(trace, "rgpot xtb evaluation {}", kernel.evaluations);
        for i in 0..n {
            let _ = writeln!(
                trace,
                "{} {:.17e} {:.17e} {:.17e}",
                atomic_numbers[i],
                positions[3 * i],
                positions[3 * i + 1],
                positions[3 * i + 2]
            );
        }
    }
    let evaluation =
        kernel
            .worker
            .evaluate(n, positions, atomic_numbers, cell, &mut kernel.scratch);
    let (energy, var) = match answer_or_reject(
        evaluation,
        &mut kernel.scratch,
        min_pair,
        &mut kernel.scc_rejected,
    ) {
        Ok(answer) => answer,
        Err(status) => {
            out.energy = f64::NAN;
            out.variance = f64::NAN;
            out.forces =
                unsafe { rgpot_tensor_owned_cpu_f64_2d(kernel.scratch.as_ptr(), n as i64, 3) };
            return status;
        }
    };
    out.energy = energy;
    out.variance = var;
    // rgpot_xtb_force already writes the force, -∂E/∂x. Publish it unchanged.
    out.forces = unsafe { rgpot_tensor_owned_cpu_f64_2d(kernel.scratch.as_ptr(), n as i64, 3) };
    rgpot_status_t::RGPOT_SUCCESS
}

unsafe extern "C" fn cuh2_callback(
    user: *mut c_void,
    input: *const rgpot_force_input_t,
    output: *mut rgpot_force_out_t,
) -> rgpot_status_t {
    let kernel = unsafe { &*(user as *const Cuh2Kernel) };
    let inp = unsafe { &*input };
    let out = unsafe { &mut *output };
    let n = match unsafe { inp.n_atoms() } {
        Some(n) => n,
        None => return rgpot_status_t::RGPOT_INVALID_PARAMETER,
    };
    let pos = unsafe { rgpot_tensor_data(inp.positions) } as *const f64;
    let z = unsafe { rgpot_tensor_data(inp.atomic_numbers) } as *const i32;
    let boxp = unsafe { rgpot_tensor_data(inp.box_matrix) } as *const f64;
    if pos.is_null() || z.is_null() || boxp.is_null() {
        return rgpot_status_t::RGPOT_INVALID_PARAMETER;
    }
    let mut forces = vec![0.0; 3 * n];
    let mut energy = 0.0;
    let rc = unsafe { (kernel.force)(n as i32, pos, z, boxp, forces.as_mut_ptr(), &mut energy) };
    if rc != 0 || !energy.is_finite() {
        return rgpot_status_t::RGPOT_INTERNAL_ERROR;
    }
    out.energy = energy;
    out.variance = 0.0;
    out.forces = unsafe { rgpot_tensor_owned_cpu_f64_2d(forces.as_ptr(), n as i64, 3) };
    rgpot_status_t::RGPOT_SUCCESS
}

unsafe extern "C" fn drop_xtb(p: *mut c_void) {
    if !p.is_null() {
        drop(unsafe { Box::from_raw(p as *mut XtbKernel) });
    }
}

unsafe extern "C" fn drop_cuh2(p: *mut c_void) {
    if !p.is_null() {
        drop(unsafe { Box::from_raw(p as *mut Cuh2Kernel) });
    }
}

/// An rgpot potential viewed as an eindir objective.
pub(crate) struct RgpotObjective {
    pot: *mut rgpot_core::eindir::rgpot_potential_t,
    /// The GFN2 kernel, when this handle is xtb. Null for CuH2.
    xtb: *mut XtbKernel,
    dim: usize,
}

// SAFETY: the handle is uniquely owned and rgpot declares its embedded
// potential Send. Callers serialize evaluation because the handle is not Sync.
unsafe impl Send for RgpotObjective {}

pub(crate) struct CheckedObjective<'a> {
    inner: EindirObjectiveWrapper<'a>,
}

impl Objective<f64> for CheckedObjective<'_> {
    fn dim(&self) -> usize {
        Objective::dim(&self.inner)
    }

    fn bounds(&self) -> &Bounds<f64> {
        self.inner.bounds()
    }

    fn eval(&self, x: ndarray::ArrayView1<f64>) -> f64 {
        self.inner.eval(x)
    }
}

impl Gradient<f64> for CheckedObjective<'_> {
    fn dim(&self) -> usize {
        Gradient::dim(&self.inner)
    }

    fn grad(&self, x: ndarray::ArrayView1<f64>) -> ndarray::Array1<f64> {
        self.value_and_gradient(x).1
    }
}

impl DifferentiableObjective<f64> for CheckedObjective<'_> {
    fn value_and_gradient(&self, x: ndarray::ArrayView1<f64>) -> (f64, ndarray::Array1<f64>) {
        let energy = self.inner.eval(x);
        if !energy.is_finite() {
            return (f64::NAN, ndarray::Array1::from_elem(x.len(), f64::NAN));
        }
        let gradient = self.inner.grad(x);
        if gradient.len() != x.len() || gradient.iter().any(|value| !value.is_finite()) {
            return (f64::NAN, ndarray::Array1::from_elem(x.len(), f64::NAN));
        }
        (energy, gradient)
    }
}

impl Drop for RgpotObjective {
    fn drop(&mut self) {
        unsafe { rgpot_potential_free_eindir(self.pot) };
    }
}

impl RgpotObjective {
    /// How many xtb calls on this objective failed to return a finite SCC result.
    pub(crate) fn scc_rejected_count(&self) -> usize {
        if self.xtb.is_null() {
            return 0;
        }
        unsafe { (*self.xtb).scc_rejected }
    }

    pub(crate) fn refuses_geometry(&self, coordinates: &[f64]) -> bool {
        if self.xtb.is_null() {
            return false;
        }
        let kernel = unsafe { &*self.xtb };
        let refused =
            geometry_has_short_pair(coordinates, &kernel.atomic_numbers, kernel.overlap_limit_a);
        if refused {
            note_geometry_rejected(min_pair_distance_a(coordinates));
        }
        refused
    }

    pub(crate) fn wrapper(&self) -> CheckedObjective<'_> {
        let stamp = rgpot_eindir_abi_stamp();
        assert_eq!(
            unsafe { eindir_core_abi_compatible(&stamp) },
            1,
            "rgpot/eindir ABI stamp is incompatible with anneal's eindir boundary"
        );
        let obj = unsafe { &*(self.pot as *const eindir_objective_t) };
        CheckedObjective {
            inner: unsafe { EindirObjectiveWrapper::new(obj) },
        }
    }

    pub(crate) fn fresh_evaluation(&self, coordinates: &[f64]) -> Result<FreshEvaluation, String> {
        if coordinates.len() != self.dim || coordinates.iter().any(|value| !value.is_finite()) {
            return Err("rgpot coordinate dimension or values are invalid".into());
        }
        let objective = self.wrapper();
        let (energy, gradient) =
            objective.value_and_gradient(ndarray::ArrayView1::from(coordinates));
        if !energy.is_finite()
            || gradient.len() != self.dim
            || gradient.iter().any(|value| !value.is_finite())
        {
            return Err("rgpot returned an invalid energy or gradient".into());
        }
        Ok(FreshEvaluation {
            energy,
            forces: gradient.iter().map(|value| -*value).collect(),
        })
    }

    pub(crate) fn xtb(atmnrs: &[i32], box_: [f64; 9]) -> Self {
        Self::xtb_engine(atmnrs, box_, OVERLAP_CALL_LIMIT_A, None)
    }

    /// `xtb` with another refusal distance, for a caller that cannot take a
    /// refused call as an uphill step. Below it the call is refused; above
    /// it a failed SCC comes back from the forked worker as a failed call.
    pub(crate) fn xtb_with_overlap_limit(
        atmnrs: &[i32],
        box_: [f64; 9],
        overlap_limit_a: f64,
    ) -> Self {
        Self::xtb_engine(atmnrs, box_, overlap_limit_a, None)
    }

    /// Every call starts its SCC from xtb's own guess, as an xtb process
    /// does. The engine otherwise reuses the previous call's wavefunction
    /// within its warm move, and on a near-degenerate cluster that guess
    /// can converge to another SCC solution.
    pub(crate) fn xtb_fresh(atmnrs: &[i32], box_: [f64; 9]) -> Self {
        Self::xtb_engine(atmnrs, box_, OVERLAP_CALL_LIMIT_A, Some(0.0))
    }

    fn xtb_engine(
        atmnrs: &[i32],
        box_: [f64; 9],
        overlap_limit_a: f64,
        warm_move: Option<f64>,
    ) -> Self {
        let path = first_existing(&[
            env_path("RGPOT_XTB_ENGINE").unwrap_or_default(),
            PathBuf::from("libxtb_engine.so"),
        ]);
        let lib = unsafe { Library::new(&path) }
            .unwrap_or_else(|e| panic!("dlopen {}: {e}", path.display()));
        let create: Symbol<XtbCreate> =
            unsafe { lib.get(b"rgpot_xtb_create\0") }.expect("rgpot_xtb_create");
        let destroy: Symbol<XtbDestroy> =
            unsafe { lib.get(b"rgpot_xtb_destroy\0") }.expect("rgpot_xtb_destroy");
        let force: Symbol<XtbForce> =
            unsafe { lib.get(b"rgpot_xtb_force\0") }.expect("rgpot_xtb_force");
        let reset: Symbol<XtbReset> =
            unsafe { lib.get(b"rgpot_xtb_reset\0") }.unwrap_or_else(|_| {
                panic!("rgpot xtb engine {RGPOT_XTB_ENGINE_REV} is required for rgpot_xtb_reset")
            });
        // Optional. Only an engine built from rgpot `ac6f6f5f` exports
        // `rgpot_xtb_last_eval_flags`. A missing word is not a rescue.
        let flags: Option<XtbEvalFlags> =
            unsafe { lib.get::<XtbEvalFlags>(b"rgpot_xtb_last_eval_flags\0") }
                .ok()
                .map(|symbol| *symbol);
        // A dissociated monomer is refused before this call. A bound
        // geometry whose SCC does not converge, including one the engine
        // rescued by smearing, is an unconverged evaluation.
        let cfg = XtbConfig {
            method: GFN2,
            accuracy: GFN2_ACCURACY,
            electronic_temperature: std::env::var("RGPOT_XTB_ETEMP")
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(300.0),
            max_iterations: GFN2_MAX_ITERATIONS,
            charge: 0.0,
            uhf: 0,
        };
        let mut err = [0u8; 256];
        let pot = unsafe { create(&cfg, err.as_mut_ptr(), err.len()) };
        if pot.is_null() {
            panic!("rgpot_xtb_create failed: {}", String::from_utf8_lossy(&err));
        }
        if let Some(angstrom) = warm_move {
            // The worker is forked from this process and inherits the setting.
            let set_warm: Symbol<XtbSetWarmMove> =
                unsafe { lib.get(b"rgpot_xtb_set_warm_move\0") }.expect("rgpot_xtb_set_warm_move");
            let get_warm: Symbol<XtbWarmMove> =
                unsafe { lib.get(b"rgpot_xtb_warm_move\0") }.expect("rgpot_xtb_warm_move");
            unsafe { set_warm(pot, angstrom) };
            assert_eq!(
                unsafe { get_warm(pot) },
                angstrom,
                "rgpot_xtb_set_warm_move"
            );
        }
        let force_fn: XtbForce = *force;
        let reset_fn: XtbReset = *reset;
        let destroy_fn: XtbDestroy = *destroy;
        let handle = Self::xtb_from_symbols(
            atmnrs,
            box_,
            overlap_limit_a,
            Some(lib),
            pot,
            force_fn,
            reset_fn,
            destroy_fn,
            flags,
        );
        println!("  eindir objective from rgpot xtb ({})", path.display());
        let _ = std::io::Write::flush(&mut std::io::stdout());
        handle
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn xtb_from_symbols(
        atmnrs: &[i32],
        box_: [f64; 9],
        overlap_limit_a: f64,
        lib: Option<Library>,
        pot: *mut c_void,
        force_fn: XtbForce,
        reset_fn: XtbReset,
        destroy_fn: XtbDestroy,
        flags_fn: Option<XtbEvalFlags>,
    ) -> Self {
        let worker = XtbWorker::spawn(force_fn, reset_fn, pot, flags_fn);
        let kernel = Box::new(XtbKernel {
            _lib: lib,
            pot,
            destroy: destroy_fn,
            worker,
            evaluations: 0,
            scc_rejected: 0,
            atomic_numbers: atmnrs.to_vec(),
            overlap_limit_a,
            scratch: Vec::new(),
        });
        let kernel_ptr = Box::into_raw(kernel);
        let n = atmnrs.len();
        let low = vec![-80.0; 3 * n];
        let high = vec![80.0; 3 * n];
        let handle = unsafe {
            rgpot_potential_new_eindir(
                xtb_callback,
                kernel_ptr as *mut c_void,
                Some(drop_xtb),
                n,
                atmnrs.as_ptr(),
                box_.as_ptr(),
                low.as_ptr(),
                high.as_ptr(),
            )
        };
        assert!(!handle.is_null(), "rgpot_potential_new_eindir xtb");
        Self {
            pot: handle,
            xtb: kernel_ptr,
            dim: 3 * n,
        }
    }

    /// Drop the engine's stored guess. The calculator stays.
    ///
    /// A new search on this pot starts cold. The engine, not anneal,
    /// decides whether a later geometry may reuse the previous guess.
    pub(crate) fn restart(&mut self) {
        if self.xtb.is_null() {
            return;
        }
        let kernel = unsafe { &mut *self.xtb };
        if !kernel.worker.restart() {
            let force = kernel.worker.force;
            let reset = kernel.worker.reset;
            let flags = kernel.worker.flags;
            let pot = kernel.worker.pot;
            kernel.worker.shutdown();
            kernel.worker = XtbWorker::spawn(force, reset, pot, flags);
        }
    }

    /// SCC failures on this handle, including a rescued success.
    pub(crate) fn scc_rejected_count(&self) -> usize {
        if self.xtb.is_null() {
            0
        } else {
            unsafe { (*self.xtb).scc_rejected }
        }
    }

    pub(crate) fn cuh2(atmnrs: &[i32], box_: [f64; 9]) -> Self {
        let path = first_existing(&[
            env_path("RGPOT_CUH2_LIBRARY").unwrap_or_default(),
            PathBuf::from("librgpot_cuh2.so"),
        ]);
        let lib = unsafe { Library::new(&path) }
            .unwrap_or_else(|e| panic!("dlopen {}: {e}", path.display()));
        let force: Symbol<Cuh2Force> =
            unsafe { lib.get(b"rgpot_cuh2_force\0") }.expect("rgpot_cuh2_force");
        let force =
            unsafe { std::mem::transmute::<Symbol<Cuh2Force>, Symbol<'static, Cuh2Force>>(force) };
        let kernel = Box::new(Cuh2Kernel { _lib: lib, force });
        let n = atmnrs.len();
        let low = vec![-80.0; 3 * n];
        let high = vec![80.0; 3 * n];
        let handle = unsafe {
            rgpot_potential_new_eindir(
                cuh2_callback,
                Box::into_raw(kernel) as *mut c_void,
                Some(drop_cuh2),
                n,
                atmnrs.as_ptr(),
                box_.as_ptr(),
                low.as_ptr(),
                high.as_ptr(),
            )
        };
        assert!(!handle.is_null(), "rgpot_potential_new_eindir cuh2");
        println!("  eindir objective from rgpot cuh2 ({})", path.display());
        let _ = std::io::Write::flush(&mut std::io::stdout());
        Self {
            pot: handle,
            xtb: std::ptr::null_mut(),
            dim: 3 * n,
        }
    }
}
