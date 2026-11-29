//! Cost per frame of the leader-class rows: anneal's own expansion against featomic's.
//!
//!     leader_rows_cost [--repeat K] INPUT.xyz [INPUT.xyz ...]
//!
//! Prints, per file, the atoms, the mean seconds per frame of
//! `local_nu3_z` and of the featomic-backed rows (after one warm call that
//! builds the calculator), the first-call time, and the largest row
//! difference relative to the largest row entry.

use anneal_core::leader_classes::featomic_rows;
use anneal_core::soap::{SoapSpec, local_nu3_z};
use ndarray::ArrayView1;
use std::time::Instant;

fn z_of(symbol: &str) -> u32 {
    match symbol {
        "H" => 1,
        "B" => 5,
        "C" => 6,
        "N" => 7,
        "O" => 8,
        "F" => 9,
        "Mg" => 12,
        "Si" => 14,
        "P" => 15,
        "S" => 16,
        "Cl" => 17,
        "Br" => 35,
        other => panic!("unknown element {other}"),
    }
}

fn main() {
    anneal_core::install_rgpot_kernels!();
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut repeat = 20usize;
    if let Some(i) = args.iter().position(|a| a == "--repeat") {
        repeat = args[i + 1].parse().expect("repeat count");
        args.drain(i..i + 2);
    }
    let spec = SoapSpec {
        rcut_nn: 3.5,
        ..SoapSpec::default()
    };
    for path in &args {
        let text = std::fs::read_to_string(path).expect("readable xyz");
        let mut z = Vec::new();
        let mut x = Vec::new();
        for line in text.lines().skip(2) {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 4 {
                continue;
            }
            z.push(z_of(parts[0]));
            for p in &parts[1..4] {
                x.push(p.parse::<f64>().expect("coordinate"));
            }
        }
        let start = Instant::now();
        let first = featomic_rows::rows(&x, Some(&z), spec);
        let first_call = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut own = local_nu3_z(ArrayView1::from(x.as_slice()), spec, Some(&z));
        for _ in 1..repeat {
            own = local_nu3_z(ArrayView1::from(x.as_slice()), spec, Some(&z));
        }
        let t_own = start.elapsed().as_secs_f64() / repeat as f64;
        let start = Instant::now();
        let mut feat = first;
        for _ in 0..repeat {
            feat = featomic_rows::rows(&x, Some(&z), spec);
        }
        let t_feat = start.elapsed().as_secs_f64() / repeat as f64;
        let scale = own.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        let worst = own
            .iter()
            .zip(feat.iter())
            .fold(0.0_f64, |a, (p, q)| a.max((p - q).abs()));
        println!(
            "{path} atoms {} anneal {t_own:.3e} s featomic {t_feat:.3e} s first {first_call:.3e} s ratio {:.2} rel_diff {:.2e}",
            z.len(),
            t_feat / t_own,
            worst / scale
        );
    }
}
