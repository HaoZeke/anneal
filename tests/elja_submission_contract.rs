use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;

#[test]
fn hard_lj_arrays_default_to_the_partition_limit() {
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("scripts")
        .join("elja_submit_jcc_lj.sh");
    let source = fs::read_to_string(&script)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", script.display()));

    assert!(
        source.contains(r#"--time="${ELJA_TIME:-2-00:00:00}""#),
        "hard-LJ arrays must default to the s-normal two-day limit"
    );
}

#[test]
fn hard_lj_arrays_submit_causal_pairs_at_paper_budgets() {
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("scripts")
        .join("elja_submit_jcc_lj.sh");
    let source = fs::read_to_string(&script)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", script.display()));

    assert!(
        source.contains("RUNNER=$ROOT/scripts/elja_jcc_lj_causal_pair.sh"),
        "hard-LJ arrays must use the paired shared/private causal runner"
    );
    assert!(
        source.contains("for n in 38 55 75 98 102 104; do"),
        "hard-LJ arrays must cover every analyzed cluster"
    );
    for (system, budget) in [
        (38, 400_000),
        (55, 1_000_000),
        (75, 4_000_000),
        (98, 4_000_000),
        (102, 4_000_000),
        (104, 4_000_000),
    ] {
        assert!(
            source.contains(&format!("[{system}]={budget}")),
            "LJ{system} must use a per-replica budget of {budget}"
        );
    }
    assert!(
        source.contains(r#""$RUNNER" "$n" "$budget" slurm-array "$radius" "$arm""#),
        "the causal runner must receive system, budget, index, radius, and arm"
    );
    assert!(
        source.contains(r#"--cpus-per-task="${ELJA_CPUS_PER_TASK:-8}""#),
        "both arms must reserve capacity for four workers and four coordinators"
    );
}

#[test]
fn hard_lj_arrays_accept_an_isolated_campaign_name() {
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("scripts")
        .join("elja_submit_jcc_lj.sh");
    let source = fs::read_to_string(&script)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", script.display()));

    assert!(
        source.contains(r#"CAMPAIGN=${JCC_CAMPAIGN:-jcc-2026-${STAGE}}"#),
        "hard-LJ arrays must permit a caller-selected campaign namespace"
    );
    assert!(
        source.contains(r#"CATALOG_CAMPAIGN=${CAMPAIGN}"#),
        "the selected namespace must reach every ensemble array"
    );
    assert!(
        source.contains(r#"JCC_QUALIFIER_PYTHON=${QUALIFIER_PYTHON}"#),
        "the validated launcher Python must reach every ensemble qualifier"
    );
}

#[test]
fn hard_lj_manifests_pin_every_scientific_input() {
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("scripts")
        .join("elja_jcc_lj_causal_pair.sh");
    let source = fs::read_to_string(&script)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", script.display()));

    for required in [
        r#"source_commit=%s\n"#,
        r#"catalog_topology=%s\n"#,
        r#"brain_topology=%s\n"#,
        r#"wave=%s\n"#,
        r#"resolved_config_sha256=%s\n"#,
        r#"binary_sha256=%s\n"#,
        r#"server_sha256=%s\n"#,
        r#"runner_sha256=%s\n"#,
        r#"qualifier_sha256=%s\n"#,
        r#"calibration_sha256=%s\n"#,
        r#"ANNEAL_RESOLVED_CONFIG=$worker/resolved-config.json"#,
        r#""$QUALIFIER_PYTHON" "$QUALIFIER""#,
    ] {
        assert!(
            source.contains(required),
            "hard-LJ manifest is missing provenance field {required}"
        );
    }
}

#[test]
fn hard_lj_campaigns_bind_structural_coordination_only() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let submitter = fs::read_to_string(root.join("scripts/elja_submit_jcc_lj.sh"))
        .unwrap_or_else(|error| panic!("failed to read LJ submitter: {error}"));
    let runner = fs::read_to_string(root.join("scripts/elja_jcc_lj_causal_pair.sh"))
        .unwrap_or_else(|error| panic!("failed to read LJ runner: {error}"));

    for (name, value) in [
        ("CATALOG_SHARED_SCREEN", "1"),
        ("CATALOG_SHARED_BIAS", "0"),
        ("CATALOG_ENTROPIC_BIAS", "0"),
        ("CATALOG_HISTO_SCREEN", "0"),
        ("CATALOG_SEAM_LADDER", "1"),
        ("CATALOG_FRONTIER_EXCHANGE", "0"),
        ("CATALOG_COOP_WELLS", "1"),
        ("CATALOG_BRIDGE", "0"),
        ("CATALOG_DIFFICULTY", "0"),
        ("CATALOG_PACKING_PAVE", "0"),
    ] {
        assert!(
            submitter.contains(&format!("{name}={value}")),
            "the LJ submitter must bind {name}={value}"
        );
        assert!(
            runner.contains(&format!("require_protocol_value {name} {value}")),
            "the LJ runner must reject a conflicting {name}"
        );
        let manifest_name = name.strip_prefix("CATALOG_").unwrap().to_ascii_lowercase();
        assert!(
            runner.contains(&format!("{manifest_name}=%s\\n")),
            "the LJ manifest must record {name}"
        );
    }

    let campaign = fs::read_to_string(root.join("examples/lj_cluster_search.rs"))
        .unwrap_or_else(|error| panic!("failed to read the LJ search entry: {error}"));
    assert!(
        !campaign.contains("floor_exit"),
        "the sealed LJ entry must not call the icosahedron floor search"
    );
    assert!(
        runner.contains(r#"exec "$BIN" "$N" "$PER_REPLICA_BUDGET" 1 rec"#),
        "the sealed arm must be the plain recommended mechanism list"
    );
    assert!(
        !runner.contains("twophase"),
        "the sealed arm must not request a diameter penalty"
    );

    for forbidden in [
        "CATALOG_TEMP_LADDER",
        "CATALOG_MD_ENGINE",
        "CATALOG_BRAIN_LISTEN",
        "CATALOG_BRAIN_PEERS",
        "CATALOG_BRAIN_PORT_BASE",
    ] {
        assert!(
            runner.contains(&format!("reject_protocol_variable {forbidden}")),
            "the production LJ runner must reject inherited {forbidden}"
        );
    }
}

#[test]
fn molecular_build_produces_every_paired_campaign_executable() {
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("scripts")
        .join("elja_build_rgpot_ex.sh");
    let source = fs::read_to_string(&script)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", script.display()));

    for example in [
        "molecular_cluster",
        "slab_adsorption",
        "bank_server",
        "bank_peek",
    ] {
        assert!(
            source.contains(&format!("--example {example}")),
            "Elja molecular build must compile {example}"
        );
        assert!(
            source.contains(&format!("target/release/examples/{example}")),
            "Elja molecular build must verify {example}"
        );
    }
}

#[test]
fn causal_campaigns_bind_source_to_built_artifacts() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let lj_build = fs::read_to_string(root.join("scripts/elja_build_lj.sh"))
        .unwrap_or_else(|error| panic!("failed to read LJ build: {error}"));
    assert!(
        lj_build.contains("cargo build --offline --locked --release"),
        "the LJ build must use the committed dependency graph"
    );
    let lj_submit = fs::read_to_string(root.join("scripts/elja_submit_jcc_lj.sh"))
        .unwrap_or_else(|error| panic!("failed to read LJ submitter: {error}"));
    let lj_runner = fs::read_to_string(root.join("scripts/elja_jcc_lj_causal_pair.sh"))
        .unwrap_or_else(|error| panic!("failed to read LJ runner: {error}"));
    for (name, source) in [("LJ submitter", lj_submit), ("LJ runner", lj_runner)] {
        assert!(
            source.contains("SOURCE_COMMIT=$SOURCE_COMMIT does not match HEAD=$HEAD"),
            "{name} must compare the recorded source with Git HEAD"
        );
        assert!(
            source.contains("sha256sum -c BUILD_SHA256SUMS"),
            "{name} must verify the LJ build artifact seal"
        );
        assert!(
            source.contains("git diff --quiet HEAD --"),
            "{name} must reject tracked source changes"
        );
    }

    let molecular_build = fs::read_to_string(root.join("scripts/elja_build_rgpot_ex.sh"))
        .unwrap_or_else(|error| panic!("failed to read molecular build: {error}"));
    assert!(
        molecular_build.contains("git diff --quiet HEAD --")
            && molecular_build.contains("git rev-parse HEAD >SOURCE_COMMIT"),
        "the molecular build must bind its artifacts to a clean source commit"
    );
    assert!(
        molecular_build.contains("MOLSLAB_BUILD_SHA256SUMS"),
        "the molecular build must seal engines, drivers, bank, and inspector"
    );
    assert!(
        molecular_build.contains("cargo build --offline --locked --release"),
        "the molecular build must use the committed dependency graph"
    );
    for script in ["elja_submit_jcc_molslab.sh", "elja_jcc_molslab_ensemble.sh"] {
        let source = fs::read_to_string(root.join("scripts").join(script))
            .unwrap_or_else(|error| panic!("failed to read {script}: {error}"));
        assert!(
            source.contains("SOURCE_COMMIT=$SOURCE_COMMIT does not match HEAD=$HEAD"),
            "{script} must compare the recorded source with Git HEAD"
        );
        assert!(
            source.contains("sha256sum -c MOLSLAB_BUILD_SHA256SUMS"),
            "{script} must verify the molecular build artifact seal"
        );
        assert!(
            source.contains("git diff --quiet HEAD --"),
            "{script} must reject tracked source changes"
        );
    }
}

#[test]
fn production_builders_use_the_committed_dependency_graph() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for script in [
        "elja_build_brains.sh",
        "elja_build_lj.sh",
        "elja_build_rgpot_ex.sh",
        "terra_build_brains.sh",
        "terra_build_lj.sh",
    ] {
        let source = fs::read_to_string(root.join("scripts").join(script))
            .unwrap_or_else(|error| panic!("failed to read {script}: {error}"));
        let logical_lines = source.replace("\\\n", " ");
        for command in logical_lines
            .lines()
            .filter(|line| line.contains("cargo build ") || line.contains("cargo test "))
        {
            assert!(
                command.contains("--locked"),
                "{script} must use the committed dependency graph: {command}"
            );
        }
    }
}

#[test]
fn terra_molecular_builder_seals_exact_sources_engines_and_drivers() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let script = root.join("scripts/terra_build_rgpot_ex.sh");
    let source = fs::read_to_string(&script)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", script.display()));

    for required in [
        "SLURM_JOB_ID",
        "EXPECTED_COMMIT",
        "RGPOT_EXPECTED_COMMIT",
        "git diff --quiet HEAD --",
        "git -C \"$RGPOT\" diff --quiet HEAD --",
        "install --locked -e xtbbld",
        "run --locked -e xtbbld meson setup",
        "run --locked -e xtbbld meson compile",
        "-Dwith_xtb=true",
        "-Dwith_fortran_pots=enabled",
        "cargo build --locked --release",
        "rgpot_xtb_force",
        "rgpot_cuh2_force",
        "engines/libxtb_engine.so",
        "engines/librgpot_cuh2.so",
        "git rev-parse HEAD >SOURCE_COMMIT",
        "RGPOT_SOURCE_COMMIT",
        "MOLSLAB_BUILD_SHA256SUMS",
        "molecular_cluster\" 2 20 1",
        "slab_adsorption\"",
        "cuh2_fcc_slab.con\" 15 1",
    ] {
        assert!(
            source.contains(required),
            "Terra molecular builder is missing {required}"
        );
    }
}

#[test]
fn molecular_builders_link_the_tracked_cuh2_c_abi() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let linker = root.join("scripts/link_rgpot_cuh2_engine.sh");
    let linker_source = fs::read_to_string(&linker)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", linker.display()));

    for required in [
        "CppCore/rgpot/fortran/rgpot_cuh2_capi.f90",
        "git ls-files --error-unmatch",
        "librgpot_fortran_kernels.a",
        "libvesin_fortran.a",
        "libvesin_internal.a",
        "-Wl,-u,rgpot_cuh2_force",
        "--version-script",
        "rgpot_cuh2_force",
        "rgpot_fortran_last_error",
        "nm -D --defined-only",
    ] {
        assert!(
            linker_source.contains(required),
            "CuH2 engine linker is missing {required}"
        );
    }

    for builder in ["elja_build_rgpot_ex.sh", "terra_build_rgpot_ex.sh"] {
        let source = fs::read_to_string(root.join("scripts").join(builder))
            .unwrap_or_else(|error| panic!("failed to read {builder}: {error}"));
        for required in [
            "scripts/link_rgpot_cuh2_engine.sh",
            "scripts/rgpot_cuh2.exports",
            "run --locked -e xtbbld",
        ] {
            assert!(source.contains(required), "{builder} is missing {required}");
        }
    }

    let exports = fs::read_to_string(root.join("scripts/rgpot_cuh2.exports"))
        .expect("failed to read the CuH2 export map");
    for symbol in [
        "rgpot_cuh2_force;",
        "rgpot_fortran_last_error;",
        "local: *;",
    ] {
        assert!(
            exports.contains(symbol),
            "CuH2 export map is missing {symbol}"
        );
    }
}

#[test]
fn molecular_builders_reject_nonignored_source_changes() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for builder in ["elja_build_rgpot_ex.sh", "terra_build_rgpot_ex.sh"] {
        let source = fs::read_to_string(root.join("scripts").join(builder))
            .unwrap_or_else(|error| panic!("failed to read {builder}: {error}"));
        assert!(
            source.contains("status --porcelain=v1 --untracked-files=all"),
            "{builder} must reject tracked and nonignored untracked source changes"
        );
    }
}

#[test]
fn molecular_builders_scan_complete_dynamic_symbol_tables() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for builder in ["elja_build_rgpot_ex.sh", "terra_build_rgpot_ex.sh"] {
        let source = fs::read_to_string(root.join("scripts").join(builder))
            .unwrap_or_else(|error| panic!("failed to read {builder}: {error}"));
        assert!(
            source.contains("dynamic_symbol_is_defined"),
            "{builder} must inspect dynamic symbols without an early-exit pipeline"
        );
        assert!(
            !source.lines().any(|line| {
                line.contains("nm -D") && line.contains('|') && line.contains("grep")
            }),
            "{builder} must not combine nm with an early-exit grep under pipefail"
        );
    }
}

#[test]
fn strict_pipefail_scripts_do_not_short_circuit_producers() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for entry in fs::read_dir(root.join("scripts")).expect("failed to list scripts") {
        let path = entry.expect("failed to inspect script entry").path();
        if !matches!(
            path.extension().and_then(|extension| extension.to_str()),
            Some("sh" | "sbatch")
        ) {
            continue;
        }
        let source = fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()));
        for (index, line) in source.lines().enumerate() {
            assert!(
                !(line.contains('|') && line.contains("grep") && line.contains("-q")),
                "{}:{} uses early-exit grep on a pipefail producer",
                path.display(),
                index + 1
            );
            assert!(
                !line.contains("| head"),
                "{}:{} uses head to short-circuit a pipefail producer",
                path.display(),
                index + 1
            );
        }
    }
}

#[test]
fn legacy_campaigns_preserve_seal_failures_without_kinetic_peers() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let runner = fs::read_to_string(root.join("scripts/elja_jcc_lj_ensemble.sh"))
        .expect("failed to read legacy LJ ensemble runner");
    for required in [
        r#"mapfile -d '' artifacts"#,
        r#"find . -type f ! -name SHA256SUMS -print0 | sort -z"#,
        r#"sha256sum "${artifacts[@]}" >SHA256SUMS"#,
    ] {
        assert!(
            runner.contains(required),
            "legacy LJ ensemble runner is missing {required}"
        );
    }
    assert!(
        !runner.contains("xargs -0 sha256sum"),
        "legacy LJ ensemble sealing must preserve sha256sum failures"
    );

    let many = fs::read_to_string(root.join("scripts/elja_jcc_lj_many_chains.sh"))
        .expect("failed to read many-chain runner");
    assert!(
        !many.contains("CATALOG_BRAIN_"),
        "many-chain structural discovery must not start a kinetic-network peer layer"
    );
}

#[test]
fn molecular_campaigns_bind_rgpot_source_and_lockfile() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for builder in ["elja_build_rgpot_ex.sh", "terra_build_rgpot_ex.sh"] {
        let source = fs::read_to_string(root.join("scripts").join(builder))
            .unwrap_or_else(|error| panic!("failed to read {builder}: {error}"));
        for required in [
            "RGPOT_EXPECTED_COMMIT",
            "git -C \"$RGPOT\" diff --quiet HEAD --",
            "install --locked -e xtbbld",
            "run --locked -e xtbbld meson",
            "RGPOT_SOURCE_COMMIT",
            "RGPOT_PIXI_LOCK_SHA256",
            "MOLSLAB_BUILD_SHA256SUMS",
        ] {
            assert!(source.contains(required), "{builder} is missing {required}");
        }
    }

    for script in ["elja_submit_jcc_molslab.sh", "elja_jcc_molslab_ensemble.sh"] {
        let source = fs::read_to_string(root.join("scripts").join(script))
            .unwrap_or_else(|error| panic!("failed to read {script}: {error}"));
        for required in [
            "RGPOT_SOURCE_COMMIT",
            "RGPOT_PIXI_LOCK_SHA256",
            "git -C \"$RGPOT\" diff --quiet HEAD --",
            "sha256sum \"$RGPOT/pixi.lock\"",
        ] {
            assert!(source.contains(required), "{script} is missing {required}");
        }
    }

    let runner = fs::read_to_string(root.join("scripts/elja_jcc_molslab_ensemble.sh"))
        .unwrap_or_else(|error| panic!("failed to read molecular runner: {error}"));
    assert!(runner.contains(r#"rgpot_source_commit=%s\n"#));
    assert!(runner.contains(r#"rgpot_pixi_lock_sha256=%s\n"#));
}

#[test]
fn molecular_ensembles_are_isolated_paired_slurm_runs() {
    let runner = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("scripts")
        .join("elja_jcc_molslab_ensemble.sh");
    let source = fs::read_to_string(&runner)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", runner.display()));

    for required in [
        r#"REPLICAS=4"#,
        r#"127.0.0.1:0"#,
        r#"private_endpoints"#,
        r#"BANK_SHARING=$ARM"#,
        r#"BANK_RPC=${private_endpoints[$replica]}"#,
        r#"export OMP_NUM_THREADS=1"#,
        r#"export OPENBLAS_NUM_THREADS=1"#,
        r#"export MKL_NUM_THREADS=1"#,
        r#"grep -F -q "capnp bank ""#,
        r#"grep -F -q " own walk""#,
        r#"source_commit=%s\n"#,
        r#"soap_mode=%s\n"#,
        r#"requested_options=%s\n"#,
        r#"resolved_config_sha256=%s\n"#,
        r#"binary_sha256=%s\n"#,
        r#"engine_sha256=%s\n"#,
        r#"ANNEAL_SOAP_MODE=$SOAP_MODE"#,
        r#"ANNEAL_RESOLVED_CONFIG=$worker/resolved-config.json"#,
        r#"from target_tol import DEFAULT_HIT_TOL; print(DEFAULT_HIT_TOL)"#,
        r#"TARGET_TOLERANCE=$DEFAULT_HIT_TOL"#,
        r#"export TARGET_TOL=$TARGET_TOLERANCE"#,
        r#"target_tolerance=%s\n"#,
        r#"bank_sync=charged_slices\n"#,
        r#"touch "$OUT/TERMINAL_OK""#,
        r#"mapfile -d '' artifacts"#,
        r#"find . -type f ! -name SHA256SUMS -print0 | sort -z"#,
        r#"sha256sum "${artifacts[@]}" >SHA256SUMS"#,
    ] {
        assert!(
            source.contains(required),
            "molecule/slab ensemble runner is missing contract {required}"
        );
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let scripts = root.join("scripts");
    let output = Command::new("python3")
        .env(
            "PYTHONPATH",
            format!("{}{}", scripts.display(), {
                std::env::var("PYTHONPATH")
                    .map(|path| format!(":{path}"))
                    .unwrap_or_default()
            }),
        )
        .args([
            "-c",
            "from target_tol import DEFAULT_HIT_TOL; print(DEFAULT_HIT_TOL)",
        ])
        .output()
        .expect("python3 must resolve DEFAULT_HIT_TOL");
    assert!(
        output.status.success(),
        "DEFAULT_HIT_TOL probe failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let resolved = String::from_utf8_lossy(&output.stdout).trim().to_string();
    assert_eq!(
        resolved, "0.001",
        "ensemble runner must use target_tol.DEFAULT_HIT_TOL (got {resolved})"
    );
}

#[test]
fn molecular_submission_pairs_every_system_and_arm() {
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("scripts")
        .join("elja_submit_jcc_molslab.sh");
    let source = fs::read_to_string(&script)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", script.display()));

    for system in ["h2o2", "h2o4", "h2o6", "cuh2"] {
        assert!(
            source.contains(&format!("{system}:")),
            "molecule/slab submission omits {system}"
        );
    }
    assert!(source.contains("for arm in shared control"));
    assert!(source.contains("for soap_mode in flexible off"));
    assert!(source.contains(r#"CAMPAIGN=${JCC_CAMPAIGN:-jcc-2026-${STAGE}}"#));
    assert!(
        source.contains(r#"--cpus-per-task="${ELJA_CPUS_PER_TASK:-8}""#),
        "both arms must reserve capacity for four workers and four banks"
    );
}

#[test]
fn physical_drivers_accept_and_record_every_soap_mode() {
    for driver in ["molecular_cluster.rs", "slab_adsorption.rs"] {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("examples")
            .join(driver);
        let source = fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()));
        for required in [
            "ANNEAL_SOAP_MODE",
            "ANNEAL_RESOLVED_CONFIG",
            "SoapProposalMode::Flexible",
            "SoapProposalMode::Rigid",
            "SoapProposalMode::Off",
            "resolved_json()",
        ] {
            assert!(source.contains(required), "{driver} omits {required}");
        }
    }
}

#[test]
fn molecular_driver_keeps_the_measured_quench_defaults() {
    let example = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("molecular_cluster.rs");
    let source = fs::read_to_string(&example)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", example.display()));

    assert!(
        !source.contains("cfg.screen_steps = 6;"),
        "the molecular driver must not replace the measured screening quench with six steps"
    );
    assert!(
        !source.contains("cfg.relax_steps = 60;"),
        "the molecular driver must not cap a full molecular quench at sixty steps"
    );
    assert!(
        source.contains("screen/full/check"),
        "molecular campaign output must expose where charged quench work went"
    );
}

#[test]
fn slab_driver_reports_quench_accounting() {
    let driver = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("slab_adsorption.rs");
    let source = fs::read_to_string(&driver)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", driver.display()));

    for field in [
        "stats.screen_charged",
        "stats.full_charged",
        "stats.check_charged",
        "stats.screens",
        "stats.capped",
    ] {
        assert!(
            source.contains(field),
            "slab driver must report quench accounting field {field}"
        );
    }
}

#[test]
fn cooperative_driver_honours_a_hop_cap() {
    let driver = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("lj_cluster_search.rs");
    let source = fs::read_to_string(&driver)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", driver.display()));
    assert!(
        source.contains("CATALOG_MAX_HOPS"),
        "cooperative driver must honour a hop cap so many-chain explore is hops, not a short ledger"
    );
    assert!(
        source.contains("run_cfg.max_hops = Some(hops)"),
        "CATALOG_MAX_HOPS must set Config::max_hops"
    );
}

#[test]
fn occupancy_many_chains_communicate_through_the_same_pes_catalog() {
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("scripts")
        .join("elja_jcc_lj_many_chains.sh");
    let source = fs::read_to_string(&script)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", script.display()));

    assert!(
        source.contains("export CATALOG_RPC=\"$endpoint\""),
        "many-chain workers must communicate through their same-PES catalog"
    );
    assert!(
        !source.contains("CATALOG_BRAIN_"),
        "many-chain workers must not infer a kinetic graph during structural discovery"
    );
}

#[test]
fn causal_lj_array_has_no_kinetic_graph_brain() {
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("scripts")
        .join("elja_jcc_lj_causal_pair.sh");
    let source = fs::read_to_string(&script)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", script.display()));

    assert!(
        source.contains("brain_topology=none"),
        "the manifest must state that no kinetic-network consensus layer is active"
    );
    assert!(
        !source.contains("brain_endpoint") && !source.contains("export CATALOG_BRAIN_"),
        "the causal LJ runner must leave kinetic-network inference to the downstream analysis"
    );
}

#[test]
fn occupancy_driver_compiles_brains_into_the_bank_rpc_build() {
    let driver = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("lj_cluster_search.rs");
    let source = fs::read_to_string(&driver)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", driver.display()));

    let listen = source
        .find(r#"std::env::var("CATALOG_BRAIN_LISTEN")"#)
        .expect("worker must read CATALOG_BRAIN_LISTEN");
    let prelude = &source[listen.saturating_sub(250)..listen];
    assert!(
        prelude.contains(r#"#[cfg(feature = "bank-rpc")]"#),
        "occupancy is featomic,ira,bank-rpc; brains gated on nng-transport never start"
    );
    assert!(
        !prelude.contains("nng-transport"),
        "nng-transport is not an occupancy feature; brains must not require it"
    );
}

#[test]
fn diagnostic_probe_scale_is_independent_of_adaptive_search_difficulty() {
    let source = include_str!("../examples/lj_cluster_search.rs");
    let probe_action = source
        .find("action: \"probe\".to_owned(),")
        .expect("production must schedule diagnostic probes");
    let proposal = &source[..probe_action];
    let arguments = &proposal[proposal.rfind("fixed_probe_trial(").unwrap()..];
    assert!(
        !arguments.contains("difficulty_gain"),
        "fixed-probe return counts require one proposal distribution"
    );
}

#[test]
fn diagnostic_probes_precede_adaptive_checkpoint_actions_and_require_a_minimum() {
    let source = include_str!("../examples/lj_cluster_search.rs");
    let checkpoint = &source[source
        .find("let mut checkpoint = |snapshot: ChainCheckpoint<'_>|")
        .unwrap()..];
    let action = checkpoint.find("action: \"probe\".to_owned(),").unwrap();
    for competing_action in [
        "if core_class.is_some()",
        "if rides_enabled",
        "let hear_enabled",
    ] {
        assert!(
            action < checkpoint.find(competing_action).unwrap(),
            "a due diagnostic must not be starved by {competing_action}"
        );
    }
    let scheduling = &checkpoint[..action];
    let due = &scheduling[scheduling
        .rfind("if probe_due")
        .expect("retain a due probe until it can execute")..];
    assert!(
        due.contains("snapshot.current_gradient().is_some()"),
        "return evidence needs a validated source minimum"
    );
    assert!(
        due.contains("probe_due = false"),
        "execution must clear the pending probe"
    );
    assert!(
        checkpoint.contains("probe_due |= checkpoint_sequence.is_multiple_of(probe_interval)"),
        "an invalid source must not lose the due diagnostic"
    );
}

#[test]
fn evidence_only_ablation_bypasses_catalog_geometry_policy() {
    let source = include_str!("../examples/lj_cluster_search.rs");
    assert!(source.contains("CATALOG_EVIDENCE_ONLY"));
    let checkpoint = source
        .rsplit_once("let mut checkpoint = |snapshot: ChainCheckpoint<'_>|")
        .unwrap()
        .1;
    let evidence = checkpoint.find("if evidence_only {").unwrap();
    let ordinary = checkpoint
        .find("checkpoint_sequence = checkpoint_sequence")
        .unwrap();
    let body = &checkpoint[evidence..ordinary];
    assert!(
        body.contains(".record_work("),
        "ablation must charge every local objective call"
    );
    assert!(body.contains("last_charged = snapshot.charged()"));
    assert!(body.contains("return CheckpointAction::Continue"));
    assert!(checkpoint[..evidence].contains(".post_surface_evidence("));
    assert!(!body.contains("BoundaryProposal"));
    assert!(!body.contains("ProbeProposal"));
}

#[test]
fn production_lj_driver_does_not_consume_kinetic_boundary_crossings() {
    let driver = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("lj_cluster_search.rs");
    let source = fs::read_to_string(&driver)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", driver.display()));

    assert!(
        !source.contains(".try_boundary_crossing("),
        "PES-local acquisition must not be selected by a reconstructed kinetic boundary"
    );
}

#[test]
fn shared_catalog_checkpoint_proposes_an_aligned_boundary_crossing() {
    let driver = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("lj_cluster_search.rs");
    let source = fs::read_to_string(&driver)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", driver.display()));

    assert!(
        source.contains("if sharing"),
        "only a shared catalog may request a crossing"
    );
    assert!(
        source.contains(".boundary_crossing("),
        "a shared checkpoint must request one observed crossing"
    );
    assert!(
        source.contains("boundary_crossing_trial("),
        "the proposal must be the aligned displacement"
    );
    assert!(
        source.contains("action: \"boundary\""),
        "the charged proposal must be named boundary"
    );
}

#[test]
fn cooperative_share_optimization_is_one_quench_not_ten() {
    let driver = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("lj_cluster_search.rs");
    let source = fs::read_to_string(&driver)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", driver.display()));

    assert!(
        source.contains("run_cfg.polish_records = run_cfg.relax_steps;"),
        "cooperative share-tolerance optimization must be one quench, not ten"
    );
    assert!(
        !source.contains("polish_records = run_cfg.relax_steps.saturating_mul(10)"),
        "ten full quenches per record spend a short replica on one improvement"
    );
}

#[test]
fn occupancy_brains_sbatch_require_family_floor_and_leftover_well_stop() {
    let scripts = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scripts");
    let cases = [
        ("terra_lj38_occ_brains.sbatch", "38 400000 13"),
        ("terra_lj75_occ_brains.sbatch", "75 4000000 1"),
        ("terra_lj98_occ_brains.sbatch", "98 4000000 0"),
        ("elja_lj38_occ_brains.sbatch", "38 400000 0"),
        ("elja_lj75_occ_brains.sbatch", "75 4000000 0"),
        ("elja_lj98_occ_brains.sbatch", "98 4000000 0"),
    ];
    for (name, launch) in cases {
        let source = fs::read_to_string(scripts.join(name))
            .unwrap_or_else(|error| panic!("failed to read {name}: {error}"));
        assert!(
            !source.contains("CATALOG_MIN_FAMILIES"),
            "{name} must not override the Fiedler-and-leader-class family floor"
        );
        assert!(
            source.contains("export CATALOG_WAVE=24"),
            "{name} must set CATALOG_WAVE=24"
        );
        assert!(
            source.contains(&format!("elja_jcc_lj_many_chains.sh {launch}")),
            "{name} must launch paper-budget ensemble {launch}"
        );
        assert!(
            source.contains(r#"grep -a -F -q "$symbol""#)
                && source.contains("occupancy min families")
                && source.contains("occupancy leave archive hole"),
            "{name} must grep the binary for occupancy min families and occupancy leave archive hole"
        );
        assert!(
            source.contains(r#"grep -a -F -q "Refuse""#)
                && source.contains(r#"grep -a -F -q "gt stop packing""#),
            "{name} must grep the binary for Refuse or gt stop packing"
        );
    }
}

#[test]
fn marks_submit_pins_the_crossing_floor_commit() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let submit = fs::read_to_string(root.join("scripts/elja_submit_occ_marks.sh"))
        .unwrap_or_else(|error| panic!("failed to read marks submit: {error}"));
    assert!(
        submit.contains("NEED=9dde60d5130623c7862e29181697508af4dc2ba8"),
        "marks submit must require a descendant of leftover-dwell 9dde60d"
    );
    assert!(
        submit.contains("merge-base --is-ancestor"),
        "marks submit must accept later walk-fix commits on that line"
    );
    assert!(
        submit.contains("anneal-occ-9dde60d"),
        "marks submit must use an isolated tree, not anneal-stop"
    );
    assert!(
        !submit.contains("lj75-shared-0002"),
        "marks submit must not write sealed ensemble 0002"
    );
    assert!(
        !submit.contains("lj75-shared-0003"),
        "marks submit must not write sealed ensemble 0003"
    );
    assert!(
        submit.contains("lj75-occ-dwell"),
        "marks submit must write the leftover-dwell campaign, not anneal-stop"
    );
    let hops = fs::read_to_string(root.join("scripts/elja_lj75_occ_marks.sbatch"))
        .unwrap_or_else(|error| panic!("failed to read marks hops: {error}"));
    assert!(
        !hops.contains("--mem="),
        "f2zw: omit --mem on the Marks hops allocation"
    );
    assert!(
        hops.contains("elja_jcc_lj_many_chains.sh 75 4000000"),
        "Marks hops must use the paper 4e6 budget"
    );
    assert!(
        hops.contains("CATALOG_WAVE=24"),
        "Marks hops must use WAVE 24"
    );
}

#[test]
fn marks_build_and_submit_bind_source_to_binaries() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let build = fs::read_to_string(root.join("scripts/elja_build_lj.sh"))
        .unwrap_or_else(|error| panic!("failed to read LJ build: {error}"));
    assert!(
        build.contains("git diff --quiet HEAD --"),
        "the build must reject tracked source changes"
    );
    assert!(
        build.contains("git rev-parse HEAD >SOURCE_COMMIT"),
        "the build must derive SOURCE_COMMIT from the checkout it compiles"
    );
    assert!(
        build.contains("sha256sum") && build.contains("BUILD_SHA256SUMS"),
        "the build must seal the campaign executables in a checksum manifest"
    );

    let submit = fs::read_to_string(root.join("scripts/elja_submit_occ_marks.sh"))
        .unwrap_or_else(|error| panic!("failed to read Marks submit: {error}"));
    assert!(
        submit.contains("git -C \"$ROOT\" rev-parse HEAD")
            && submit.contains("SOURCE_COMMIT=$SRC does not match HEAD=$HEAD"),
        "submission must compare the recorded source to the checkout HEAD"
    );
    assert!(
        submit.contains("sha256sum -c BUILD_SHA256SUMS"),
        "submission must verify the exact executables emitted by the build"
    );
}

#[test]
fn terra_audit_build_binds_the_census_calibrator_to_source() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let build = fs::read_to_string(root.join("scripts/terra_build_brains.sh"))
        .unwrap_or_else(|error| panic!("failed to read Terra build: {error}"));

    assert!(
        build.contains("--example lj_census_calibration"),
        "the Terra audit build must compile the production census calibrator"
    );
    assert!(
        build.contains("target/release/examples/lj_census_calibration"),
        "the Terra audit build must hash the production census calibrator"
    );
    assert!(
        build.contains("seeded-random-cluster-quench-v1"),
        "the Terra audit build must reject a calibrator without target-blind provenance"
    );
}

#[cfg(unix)]
#[test]
fn census_calibration_runner_is_executable() {
    let script =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scripts/elja_jcc_lj_calibration.sh");
    let mode = fs::metadata(&script)
        .unwrap_or_else(|error| panic!("failed to stat {}: {error}", script.display()))
        .permissions()
        .mode();
    assert_ne!(
        mode & 0o111,
        0,
        "the calibration submitter invokes the runner as an executable"
    );
}

#[test]
fn census_calibration_campaign_covers_every_analyzed_lj_system() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let runner = fs::read_to_string(root.join("scripts/elja_jcc_lj_calibration.sh"))
        .unwrap_or_else(|error| panic!("failed to read calibration runner: {error}"));
    let submitter = fs::read_to_string(root.join("scripts/elja_submit_jcc_calibration.sh"))
        .unwrap_or_else(|error| panic!("failed to read calibration submitter: {error}"));
    let finalizer = fs::read_to_string(root.join("scripts/elja_jcc_finalize_calibration.sh"))
        .unwrap_or_else(|error| panic!("failed to read calibration finalizer: {error}"));

    assert!(
        runner.contains("38|55|75|98|102|104)"),
        "the calibration runner must accept every hard-LJ analysis system"
    );
    for system in [38, 55, 75, 98, 102, 104] {
        assert!(
            submitter.contains(&format!("[{system}]={system}00000")),
            "the calibration submitter must assign a deterministic LJ{system} seed"
        );
    }
    assert!(
        submitter.contains("for n in 38 55 75 98 102 104; do"),
        "the calibration submitter must launch every hard-LJ analysis system"
    );
    assert!(
        finalizer.contains("for n in 38 55 75 98 102 104; do"),
        "the calibration finalizer must validate every hard-LJ analysis system"
    );
}

#[test]
fn elja_jobs_use_the_node_scratch_disk() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let scratch = fs::read_to_string(root.join("scripts/elja_scratch.sh"))
        .unwrap_or_else(|error| panic!("failed to read scratch helper: {error}"));
    assert!(
        scratch.contains("scratchlocation=/scratch/users"),
        "Elja scratch is /scratch/users on the compute node"
    );
    assert!(
        scratch.contains("/users/home"),
        "the helper must recognise the home filer"
    );
    assert!(
        scratch.contains("--bwlimit=40000"),
        "copies back to the filer use the documented cap"
    );
    assert!(
        !scratch.contains("/users/home/rog32/var/scratch"),
        "a home directory named scratch is not the node disk"
    );
    for script in [
        "scripts/elja_build_lj.sh",
        "scripts/elja_build_brains.sh",
        "scripts/elja_leave_ridge.sbatch",
        "scripts/elja_rgmin_quench.sbatch",
    ] {
        let source = fs::read_to_string(root.join(script))
            .unwrap_or_else(|error| panic!("failed to read {script}: {error}"));
        assert!(
            source.contains("elja_enter_scratch"),
            "{script} must run the cargo target on the node scratch disk"
        );
    }
    let profile = fs::read_to_string(root.join("profiles/elja/config.yaml"))
        .unwrap_or_else(|error| panic!("failed to read Elja profile: {error}"));
    assert!(
        profile.contains("executor: slurm") && profile.contains("jobs: 4"),
        "the Elja profile is one Snakemake process with a job cap"
    );
    assert!(
        profile.contains("/scratch/users/$USER"),
        "the profile must name the node scratch disk"
    );
}

#[test]
fn elja_hyperqueue_is_one_allocation_on_node_scratch() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let pilot = fs::read_to_string(root.join("scripts/elja_hq_pilot.sh"))
        .unwrap_or_else(|error| panic!("failed to read pilot: {error}"));
    for required in [
        "--max-worker-count 1",
        "--exclusive",
        "--no-dry-run",
        "--no-hyper-threading",
        "/scratch/users/$USER/hq",
        "elja_hq_one.sh",
    ] {
        assert!(pilot.contains(required), "pilot missing {required}");
    }
    assert!(
        !pilot.contains("--cwd"),
        "the pilot must not set a HyperQueue work directory on the filer"
    );
    let one = fs::read_to_string(root.join("scripts/elja_hq_one.sh"))
        .unwrap_or_else(|error| panic!("failed to read task: {error}"));
    assert!(
        one.contains("elja_enter_scratch") && one.contains("elja_publish"),
        "a task runs on the node scratch disk and copies one log back"
    );
    for script in [
        "elja_hq_sci_rec.sh",
        "elja_hq_sci_bank.sh",
        "elja_hq_sci_escape.sh",
        "elja_hq_sci_feat.sh",
        "elja_hq_sci_mol.sh",
        "elja_hq_sci_molslab_bank.sh",
        "elja_hq_sci_pack.sh",
        "elja_hq_sci_sb.sh",
        "elja_hq_sci_slab.sh",
        "elja_hq_sci_bankrpc.sh",
    ] {
        let source = fs::read_to_string(root.join("scripts").join(script))
            .unwrap_or_else(|error| panic!("failed to read {script}: {error}"));
        let refuse = source
            .find("exit 2")
            .unwrap_or_else(|| panic!("{script} must refuse"));
        let submit = source
            .find("hq submit")
            .unwrap_or_else(|| panic!("{script} should keep the old submit after the refusal"));
        assert!(refuse < submit, "{script} must exit before hq submit");
    }
    let pilot_refuse = pilot
        .find("refusing: a seed is one Slurm job")
        .unwrap_or_else(|| panic!("the HyperQueue pilot must refuse a packed node"));
    let alloc = pilot
        .find("hq alloc add")
        .unwrap_or_else(|| panic!("pilot should keep the old allocation text after the refusal"));
    assert!(
        pilot_refuse < alloc,
        "the pilot must exit before it requests an allocation"
    );
    let qcg = fs::read_to_string(root.join("scripts/elja_qcg_cell.py"))
        .unwrap_or_else(|error| panic!("failed to read QCG cell: {error}"));
    for required in [
        "uv run --script",
        "qcg-pilotjob>=0.13",
        "cyclopts>=3",
        "/scratch/users/",
        "--bwlimit=40000",
        "model=\"default\"",
        "SLURM_JOB_ID",
        "submit refuses without --yes",
    ] {
        assert!(qcg.contains(required), "QCG cell missing {required}");
    }
}
