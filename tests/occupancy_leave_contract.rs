//! Occupancy extras Leave by drawing another packing or they Walk.
//! A same-family quench is Refuse. Leave is not a covering of the
//! occupied tangent and it is not a box start.

#[test]
fn catalog_min_families_override_requires_a_parsed_floor() {
    let source = include_str!("../src/catalog_rpc/server.rs");
    let floor = source
        .split("fn occupancy_floor(")
        .nth(1)
        .expect("occupancy_floor must exist");
    let body = floor
        .split("fn leftover_census_dwell(")
        .next()
        .expect("floor ends at leftover dwell");
    assert!(
        body.contains("parse()"),
        "an empty CATALOG_MIN_FAMILIES must not skip the Fiedler floor"
    );
    assert!(
        !body.contains("is_ok()"),
        "presence of CATALOG_MIN_FAMILIES is not a paper-floor override"
    );
    assert!(
        body.contains("occupancy_landfold_from_book"),
        "the book landfold community count is the secondary family floor"
    );
    assert!(
        body.contains("sparsified_book"),
        "peeled book communities drive Leave F"
    );
    assert!(
        !body.contains("occupancy_ring_from_book"),
        "Franzblau ring class is a Leave lens, not a retire floor"
    );
}

#[test]
fn packing_census_uses_the_sparsified_book() {
    let source = include_str!("../src/catalog_rpc/server.rs");
    let body = source
        .split("fn packing_census_saturated(")
        .nth(1)
        .expect("packing_census_saturated must exist")
        .split("fn occupancy_funnel_ei_exhausted(")
        .next()
        .expect("packing census ends at funnel EI");
    assert!(
        body.contains("sparsified_book"),
        "packing saturation is Chao1 on the landfold-sparsified book"
    );
    assert!(
        body.contains(".holes"),
        "Leave continues only while the sparsified book has holes"
    );
}

#[test]
fn occupancy_report_emits_the_landfold_book_map() {
    let source = include_str!("../src/catalog_rpc/server.rs");
    let report = source
        .split("fn report_occupancy_gt(")
        .nth(1)
        .expect("occupancy report must exist")
        .split("fn record_energy(")
        .next()
        .expect("occupancy report must end at energy recording");
    assert!(
        report.contains("sparsified.saturated()"),
        "reported packing_sat is the sparsified book, not leftover n1 Chao1"
    );
    assert!(
        !report.contains("packing.chao1_complete()"),
        "leftover well singletons are not the packing stop"
    );
    assert!(
        report.contains("report_occupancy_landfold"),
        "the book landfold map must be written for the figure path"
    );
    assert!(
        report.contains("landfold_holes"),
        "occupancy_gt must report whether the sparsified book still has holes"
    );
    assert!(
        report.contains("\\\"kind\\\":\\\"occupancy_landfold\\\""),
        "plot records are occupancy_landfold JSONL"
    );
}

#[test]
fn occupancy_fes_report_uses_independent_well_arrivals_only() {
    let source = include_str!("../src/catalog_rpc/server.rs");
    let report = source
        .split("fn report_occupancy_gt(")
        .nth(1)
        .expect("occupancy report must exist")
        .split("fn record_energy(")
        .next()
        .expect("occupancy report must end at energy recording");
    assert!(
        report.contains("occupancy_fes_delta(&scientific.packing.occupied_well_counts())"),
        "packing FES must use independent leftover-well counts"
    );
    assert!(
        !report.contains("occupancy_fes_from_wells"),
        "last, best, and catalog containers are not occupancy samples"
    );
    assert!(report.contains("\\\"fes_delta\\\""));
    assert!(
        report.contains("sparsified.fes_minima"),
        "fes_minima is the book-map FES, not last/best containers"
    );
    assert!(report.contains("\\\"fes_minima\\\""));
    assert!(!report.contains("\\\"fes_map_delta\\\""));
}

#[test]
fn occupancy_fes_report_key_tracks_the_discrete_gap() {
    let source = include_str!("../src/catalog_rpc/server.rs");
    let report = source
        .split("fn report_occupancy_gt(")
        .nth(1)
        .expect("occupancy report must exist")
        .split("fn record_energy(")
        .next()
        .expect("occupancy report must end at energy recording");
    let key = report
        .split("let key = OccupancyGtKey {")
        .nth(1)
        .expect("occupancy report suppression key must exist")
        .split("};")
        .next()
        .expect("occupancy report suppression key must close");
    assert!(
        key.contains("fes_delta_bits: fes_delta.map(f64::to_bits)"),
        "a changed FES gap must emit a new occupancy report"
    );
}

#[test]
fn leftover_census_dwell_requires_the_sat_streak() {
    let source = include_str!("../src/catalog_rpc/server.rs");
    let dwell = source
        .split("fn leftover_census_dwell(")
        .nth(1)
        .expect("leftover_census_dwell must exist")
        .split("fn report_occupancy_gt(")
        .next()
        .expect("leftover dwell ends at occupancy report");
    assert!(
        dwell.contains("leftover_dwell_from_census"),
        "live leftover_dwell is leftover_dwell_from_census, not a one-shot nick"
    );
    assert!(
        dwell.contains("leftover_sat_streak"),
        "leftover_dwell must require the consecutive leftover-sat streak"
    );
}

#[test]
fn catalog_rpc_keeps_the_recommended_hop() {
    let source = include_str!("../examples/lj_cluster_search.rs");
    let after_opts = source
        .split("apply_boolean_options(&mut cfg, &opts);")
        .nth(1)
        .expect("boolean options apply before hop identity");
    let hop = after_opts
        .split("cfg.anneal_diversity")
        .next()
        .expect("recommended hop identity ends at diversity");
    assert!(
        !hop.contains("apply_occupancy_superbasin"),
        "catalog talking must keep Config::recommended; SOAP packing superbasin is the Mackay shelf"
    );
}

#[test]
fn live_leave_gate_does_not_document_the_4000_hop_floor() {
    let hop = include_str!("../examples/lj_cluster_search.rs");
    assert!(
        !hop.contains("First 4000 hops stay on the walk"),
        "live Leave comment must name LEAVE_CROSSING_HOPS, not the expired 4000-hop floor"
    );
    assert!(
        hop.contains("measured crossing floor (LEAVE_CROSSING_HOPS)"),
        "live Leave comment must name the crossing-floor constant"
    );
    let occupancy = include_str!("../src/catalog/occupancy.rs");
    let dwell_docs = occupancy
        .split("pub const LEFTOVER_SAT_DWELL")
        .next()
        .expect("LEFTOVER_SAT_DWELL must exist")
        .rsplit("/// Consecutive leftover-sat")
        .next()
        .expect("LEFTOVER_SAT_DWELL docs must start at the consecutive-sat sentence");
    assert!(
        dwell_docs.contains("leftover_dwell_from_census"),
        "LEFTOVER_SAT_DWELL docs name leftover_dwell_from_census as live dwell"
    );
    assert!(
        !dwell_docs.contains("leftover_hatch_stable"),
        "LEFTOVER_SAT_DWELL is the census streak, not leftover_hatch_stable"
    );
}

#[test]
fn occupancy_fes_report_does_not_advance_leftover_dwell() {
    let source = include_str!("../src/catalog_rpc/server.rs");
    let report = source
        .split("fn report_occupancy_gt(")
        .nth(1)
        .expect("occupancy report must exist")
        .split("fn record_energy(")
        .next()
        .expect("occupancy report must end at energy recording");
    assert!(
        !report.contains("leftover_sat_streak"),
        "diagnostic report changes must not advance the retirement dwell"
    );
}

#[test]
fn occupancy_leave_refuse_is_not_a_box_start() {
    let source = include_str!("../src/methods/cluster_hopping.rs");
    let after = source
        .split("if leave == Some(crate::catalog::OccupancyLeaveAdopt::Refuse)")
        .nth(1)
        .expect("refuse arm must exist");
    let arm = after
        .split("if leave == Some(crate::catalog::OccupancyLeaveAdopt::HoleStep)")
        .next()
        .expect("refuse arm must end at HoleStep");
    assert!(
        !arm.contains("random_cluster"),
        "same-family occupancy Leave must stay or packing-kick, not box-start"
    );
}

#[test]
fn occupancy_leave_action_does_not_fall_back_to_a_random_cluster() {
    let source = include_str!("../examples/lj_cluster_search.rs");
    let leave = source
        .split("PolicyAction::Leave =>")
        .skip(1)
        .find(|chunk| chunk.contains("occupancy_leave_by_birth"))
        .expect("occupancy extras Leave arm must exist");
    let arm = leave
        .split("PolicyAction::Explore =>")
        .next()
        .expect("Leave arm must end at Explore");
    assert!(
        !arm.contains("random_cluster"),
        "occupancy extras Leave OtherFamily or Walk, not a random cluster"
    );
    assert!(
        arm.contains("occupied_family_count"),
        "OtherFamily draws another occupied leader-class family, not an isomer bin"
    );
    assert!(
        arm.contains("current_energy"),
        "OtherFamily adopts a deeper packing, not an amorphous cell above the live well"
    );
    assert!(
        arm.contains("OccupancyLeaveTarget::Ridge"),
        "a book with one packing climbs the ridge"
    );
    assert!(
        !arm.contains("step_away_fivefold"),
        "Leave is not a named morphology hop"
    );
    let server = include_str!("../src/catalog_rpc/server.rs");
    assert!(
        server.contains("scientific.packing.occupied_packing_count()"),
        "PolicyState occupied_family_count is occupied packing communities, not leader-class cells"
    );
    let policy_state = server
        .split("CatalogOperation::PolicyState")
        .nth(1)
        .and_then(|chunk| chunk.split("CatalogOperation::PopulationSubmit").next())
        .expect("PolicyState arm must exist");
    assert!(
        !policy_state.contains("report_occupancy_gt"),
        "PolicyState must not fold, floor, or report GT on the hop path"
    );
    assert!(
        !policy_state.contains("occupancy_floor("),
        "PolicyState must not recompute the occupancy floor"
    );
    assert!(
        !policy_state.contains("occupancy_funnel_ei_exhausted("),
        "PolicyState must not feed the funnel"
    );
    let basin = server
        .split("fn exact_basin_for(")
        .nth(1)
        .and_then(|chunk| chunk.split("fn query_basin_for_descriptor(").next())
        .expect("exact_basin_for must exist");
    let packing = basin
        .find("basin_for_packing_community")
        .expect("packing-community short-circuit");
    let ira = basin
        .find("equivalent_structures")
        .expect("IRA remains the novel-packing witness");
    assert!(
        packing < ira,
        "same packing reuses the basin; IRA is only for a new family"
    );
    assert!(
        basin.contains("occupied_packing_count() <= 1"),
        "a one-packing book does not IRA every icosahedral isomer"
    );
    assert!(
        server.contains("q_ei_family_entry"),
        "WAVE OtherFamily draws cycle q-EI, not a single highest-EI family"
    );
    assert!(
        server.contains("let same_basin = previous == Some(observation.basin_id)")
            && server.contains("if !same_basin && observe_ride_source"),
        "a repeat visit of the same basin must not rebuild the ride source"
    );
    let offer = server
        .split("Catalog offers are search evidence")
        .nth(1)
        .and_then(|chunk| chunk.split("CatalogOperation::RecordTransition").next())
        .expect("OfferCandidate arm must exist");
    assert!(
        offer.contains("packing.version()") && offer.contains("refresh_occupancy_diagnostics"),
        "OfferCandidate folds only when the packing book moves"
    );
    let refresh = server
        .split("fn refresh_occupancy_diagnostics(")
        .nth(1)
        .and_then(|chunk| chunk.split("fn report_occupancy_gt_throttled(").next())
        .expect("refresh_occupancy_diagnostics must exist");
    assert!(
        refresh.contains("fold_hold") && refresh.contains("return"),
        "a live fold hold must not start another occupancy fold on admission"
    );
    let community = server
        .split("fn basin_for_packing_community(")
        .nth(1)
        .and_then(|chunk| chunk.split("fn candidate_from_validated(").next())
        .expect("basin_for_packing_community must exist");
    assert!(
        community.contains("families_sharing_community"),
        "visit identity uses the cached book fold, not a fresh single-linkage"
    );
}

#[test]
fn leave_quench_keeps_the_walk_off_mu_k() {
    let source = include_str!("../src/methods/cluster_hopping.rs");
    let body = source
        .split("let leave_action = crate::catalog::is_occupancy_leave_action")
        .nth(1)
        .expect("Leave quench arm must exist")
        .split("if leave == Some(crate::catalog::OccupancyLeaveAdopt::HoleStep)")
        .next()
        .expect("Leave quench arm ends at HoleStep");
    assert!(
        body.contains("leaves_packing"),
        "Leave adopt is the packing community, not a rise in packing-mean span"
    );
    assert!(
        !body.contains("occupancy_leave_new_class"),
        "the cell grain is not the Leave polish or adopt bit"
    );
    assert!(
        !body.contains("leave_occupied_packing"),
        "leftover-SOAP requench is a projector onto the occupied packing"
    );
    assert!(
        !body.contains("leave_packing_ridge") && !body.contains("leave_packing_starts"),
        "Leave does not cover the occupied packing tangent"
    );
    assert!(
        body.contains("relax(ledger, state.view()"),
        "Leave quenches the offered destination"
    );
    assert!(
        body.contains("leave_av_walk"),
        "Leave walks packing hops from the live well, not a cover of the occupied tangent"
    );
    assert!(
        !body.contains("shs_av_starts") && !body.contains("farthest_packing_cover"),
        "sphere covers quench back into the occupied funnel"
    );
}

#[test]
fn leave_climb_evaluates_curvature_at_the_offered_seed() {
    use anneal_core::methods::activation::{Activation, activate_from_origin};
    use ndarray::array;

    let origin = array![
        -0.4, -0.4, -0.4, 0.4, 0.4, -0.4, 0.4, -0.4, 0.4, -0.4, 0.4, 0.4
    ];
    let seed = &origin * 1.3;
    let config = Activation {
        max_steps: 0,
        ..Activation::default()
    };
    let mut evaluated = Vec::new();
    let result = activate_from_origin(
        seed.view(),
        origin.view(),
        |point| {
            evaluated.push(point.to_owned());
            Some(point.mapv(|value| 3.0 * value))
        },
        &config,
    )
    .expect("the offered seed has non-rigid curvature modes");

    assert!(!evaluated.is_empty());
    assert_eq!(result.evaluations, evaluated.len());
    assert_eq!(result.state, seed);
    assert_eq!(result.steps, 0);
    assert!((result.lambda - 3.0).abs() < 1e-7);
    for point in evaluated {
        let from_seed = (&point - &seed).mapv(|value| value * value).sum().sqrt();
        let from_origin = (&point - &origin).mapv(|value| value * value).sum().sqrt();
        assert!(from_seed <= config.epsilon * 1.01);
        assert!(from_origin > 0.4);
    }
}

#[test]
fn a_one_packing_book_climbs_the_ridge() {
    let source = include_str!("../examples/lj_cluster_search.rs");
    let leave = source
        .split("PolicyAction::Leave =>")
        .skip(1)
        .find(|chunk| chunk.contains("occupancy_leave_by_birth"))
        .expect("occupancy extras Leave arm must exist");
    let arm = leave
        .split("PolicyAction::Explore =>")
        .next()
        .expect("Leave arm must end at Explore");
    assert!(
        arm.contains("OccupancyLeaveTarget::Ridge"),
        "a one-packing book sends extras up the ridge, not around the ico shelf"
    );
    assert!(
        arm.contains("catalog_ridge"),
        "the hop loop must see a ridge action"
    );
    let hop = include_str!("../src/methods/cluster_hopping.rs");
    assert!(
        hop.contains("catalog_ridge") && hop.contains("ape_local_seed"),
        "catalog_ridge is an APE dimer seeded on a highlighted atom"
    );
    assert!(
        hop.contains("occupied_unseen_share"),
        "an overshoot with unseen local classes is kept; the other packing is not a target"
    );
    assert!(
        hop.contains("action == \"soap_push\"") && hop.contains("activate("),
        "a SOAP push follows the ridge from the pulled-back geometry"
    );
}

#[test]
fn catalog_incumbent_installs_without_a_mid_hop_gradient() {
    let source = include_str!("../src/methods/cluster_hopping.rs");
    let body = source
        .split("let published_prize = action == \"catalog_incumbent\"")
        .nth(1)
        .expect("published prize adopt must exist");
    let recordable = body
        .split("if recordable {")
        .next()
        .expect("recordable gate must follow the prize bit");
    assert!(
        recordable.contains("published_prize"),
        "a heard catalog prize installs even when the chain is mid-hop"
    );
}

#[test]
fn checkpoint_hears_the_book_before_leave_defers() {
    let source = include_str!("../examples/lj_cluster_search.rs");
    let checkpoint = source
        .split("fn run_capnp_catalog(")
        .nth(1)
        .expect("catalog replica driver must exist")
        .split("let mut checkpoint = |snapshot: ChainCheckpoint<'_>| {")
        .nth(1)
        .expect("catalog checkpoint callback must exist")
        .split("let outcome = run_with_bias_at_checkpoints")
        .next()
        .expect("catalog checkpoint callback must end at the run");
    let hear = checkpoint
        .split("if leave_defers(leave_quiet, leave_patience, leave_crossing)")
        .next()
        .expect("leave_defers must exist");
    assert!(
        hear.contains("INCUMBENT_SAMPLE_DRAW") && hear.contains("SPARSE_SAMPLE_DRAW"),
        "a replica hears the catalog prize and a sparse packing before Leave is allowed"
    );
    assert!(
        hear.contains("catalog_incumbent"),
        "a deeper heard packing is adopted without PolicyState Leave"
    );
    assert!(
        !hear.contains("\"catalog_leave\""),
        "catalog_leave refuses a Marks landing the throwaway book chains to ico"
    );
    assert!(
        hear.contains("nearby_packing") && hear.contains("ape_highlight_queue"),
        "an extra in an occupied region queues local environment classes"
    );
    assert!(
        hear.contains("ape seed atom") && hear.contains("catalog_ridge"),
        "the extra seeds a dimer on a highlighted atom"
    );
    assert!(
        !hear.contains("occupied_superbasin") && !hear.contains("detach"),
        "an occupied extra is the Leave, not a roster retire"
    );
    assert!(
        hear.contains("best_energy()") && hear.contains("1e-3"),
        "hear compares the published prize to the replica floor, not the mid-hop energy"
    );
    let compact: String = hear.split_whitespace().collect();
    assert!(
        !compact.contains("current_energy()-1e-3") && !compact.contains("current_energy()- 1e-3"),
        "mid-hop current energy sits above the ico floor and would yank every walk back"
    );
}

#[test]
fn occupied_packing_extras_do_not_reseed_a_random_cluster() {
    let source = include_str!("../examples/lj_cluster_search.rs");
    let extra = source
        .split("extra_of_occupied_packing")
        .nth(2)
        .expect("extra-of-occupied-packing arm must exist");
    let arm = extra
        .split("slice_sequence = slice_sequence")
        .next()
        .expect("extra arm must end at the slice record");
    assert!(
        !arm.contains("random_cluster"),
        "occupied-packing extras Leave a hole, they do not box-start"
    );
}

#[test]
fn putative_saturated_does_not_latch_the_done_line() {
    let source = include_str!("../examples/lj_cluster_search.rs");
    let retire = source
        .split("if occupancy_retire_at(")
        .nth(1)
        .expect("retire latch must exist");
    let after_retire = retire
        .split("let policy_trace = cooperative")
        .next()
        .expect("retire block must end at the policy trace");
    assert!(
        after_retire.contains("announced_putative"),
        "CatalogSaturated putative must not share the done latch"
    );
    assert!(
        !after_retire
            .split("return CheckpointAction::Retire")
            .nth(1)
            .expect("putative print follows Retire")
            .contains("announced_done = true"),
        "putative saturated must not suppress a later done mixing line"
    );
}

#[test]
fn slice_diagnostics_report_the_validated_local_best() {
    let source = include_str!("../examples/lj_cluster_search.rs");
    let checkpoint = source
        .split("fn run_capnp_catalog(")
        .nth(1)
        .expect("catalog replica driver must exist")
        .split("let mut checkpoint = |snapshot: ChainCheckpoint<'_>| {")
        .nth(1)
        .expect("catalog checkpoint callback must exist")
        .split("let outcome = run_with_bias_at_checkpoints")
        .next()
        .expect("catalog checkpoint callback must end at the run");
    let compact: String = checkpoint.split_whitespace().collect();
    assert!(
        compact.contains("energy:finite_trace_energy(snapshot.best_energy())"),
        "slice diagnostics must expose the validated local best"
    );
    assert!(
        !compact.contains("energy:Some(snapshot.current_energy())"),
        "leaving a target basin within one slice must not erase its encounter"
    );
    assert!(
        !compact.contains("energy:Some(parent.energy)")
            && !compact.contains("trace.energy=Some(candidate.energy)"),
        "an unvalidated remote candidate is not a local target encounter"
    );
    assert!(
        !compact.contains("checkpoint_charged,snapshot.current_energy(),"),
        "early checkpoint exits must retain the validated local best"
    );
}

#[test]
fn foreign_parent_population_reseed_is_not_a_box_start() {
    let source = include_str!("../examples/lj_cluster_search.rs");
    let extra = source
        .split("if foreign_parent {")
        .nth(1)
        .expect("foreign-parent population reseed arm must exist");
    let arm = extra
        .split("slice_sequence = slice_sequence")
        .next()
        .expect("foreign-parent arm must end at the slice record");
    assert!(
        !arm.contains("random_cluster"),
        "Feynman-Kac extras Leave a SOAP hole or packing kick, not a box start"
    );
}
