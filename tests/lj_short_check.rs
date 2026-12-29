//! Short recommended-preset searches. A molecular quench change that
//! also moves these is a change to the species-free walk.
//!
//! `Config::recommended` keeps the pair-spectrum merge. It does not
//! switch on the SOAP-packing key: that key belongs to
//! `Config::packing_superbasin`. The recorded minima moved when
//! acceptance, proposals, and the depth-rewarded arm draw switched to
//! the portable libm, and again when the recommended quench cap went
//! from 200 steps to 1000 (`d756085b`). A frozen frame is not part of
//! this walk.
//!
//! The fivefold residual uses the built-in assignment on every build
//! (`81d6bffc`). Linking IRA does not change this walk, so the
//! feature build keeps the Hungarian record.
//!
//! The records belong to the quench of rgmin 1.6.2. It compensates its dot
//! products and ends a line search at the rounding of the energy, so both
//! walks part from the ones recorded with rgmin 0.5.2.
//!
//! The generic packing candidates are offered after 36 hops, and these
//! 2500-call walks end first, so the default pins do not see them. The two
//! cases with `Some(0)` offer them at the first hop. They reach the minima
//! recorded with rgmin 0.5.2, to the last bit. LJ38 is the global minimum.
//! Only the counts of hops and quenches moved, because a quench of rgmin 2
//! takes other steps.

use anneal_core::methods::cluster_hopping::{Config, Ledger};
use anneal_core::methods::cluster_search::search;
use anneal_core::potentials::PairPotential;

struct Case {
    n: usize,
    seed: u64,
    budget: usize,
    packing_deferral: Option<usize>,
    best: f64,
    hops: usize,
    converged: usize,
    capped: usize,
}

const fn case(
    n: usize,
    seed: u64,
    packing_deferral: Option<usize>,
    best: f64,
    walk: (usize, usize, usize),
) -> Case {
    Case {
        n,
        seed,
        budget: 2500,
        packing_deferral,
        best,
        hops: walk.0,
        converged: walk.1,
        capped: walk.2,
    }
}

#[test]
fn lj38_and_lj98_short_searches_stay_put() {
    anneal_core::install_rgpot_kernels!();
    // The walk is (hops, converged, capped).
    let cases = [
        case(38, 1, None, -173.252_378_399_038_12, (31, 26, 24)),
        case(98, 7, None, -520.107_879_398_663_6, (11, 10, 8)),
        case(38, 1, Some(0), -173.928_426_584_850_03, (14, 23, 17)),
        case(98, 7, Some(0), -531.883_176_996_307_8, (5, 12, 14)),
    ];
    anneal_core::install_rgpot_kernels!();
    let mut records = Vec::new();
    for Case {
        n,
        seed,
        budget,
        packing_deferral: deferral,
        best,
        hops,
        converged,
        capped,
    } in &cases
    {
        let mut cfg = Config::recommended(*n);
        if let Some(deferral) = deferral {
            cfg.packing_deferral = *deferral;
        }
        assert!(cfg.target_energy.is_none());
        assert!(cfg.species.is_none());
        assert_ne!(
            cfg.keying,
            anneal_core::methods::cluster_hopping::Keying::SoapPacking
        );
        let pot = PairPotential::lennard_jones(*n);
        let mut ledger = Ledger::new(*budget);
        let (out, stats) = search(&pot, &cfg, &mut ledger, *seed).expect("finite");
        records.push(format!(
            "LJ{n} {deferral:?} {:.16} {} {} {} {}",
            out.best,
            out.hops,
            stats.converged,
            stats.capped,
            ledger.spent()
        ));
        assert!(
            (out.best - best).abs() < 1e-9,
            "LJ{n} {deferral:?} {:.16} hops {} conv {} cap {}",
            out.best,
            out.hops,
            stats.converged,
            stats.capped
        );
        assert_eq!(out.hops, *hops);
        assert_eq!(stats.converged, *converged);
        assert_eq!(stats.capped, *capped);
    }
    let expected = "\
LJ38 None -173.2523783990381219 31 26 24 2500
LJ98 None -520.1078793986636128 11 10 8 2500
LJ38 Some(0) -173.9284265848500297 14 23 17 2500
LJ98 Some(0) -531.8831769963067018 5 12 14 2500";
    assert_eq!(records.join("\n"), expected);
}
